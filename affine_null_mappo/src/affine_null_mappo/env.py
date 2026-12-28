"""Leader cooperation in the affine velocity subspace."""
from dataclasses import asdict

import gymnasium as gym
import numpy as np
from robot_rl.controllers.formation import DistributedFollowerController, limit_speed
from robot_rl.controllers.safety_qp import LeaderSafetyQP
from robot_rl.tasks.formation_navigation.env import FormationPyBulletEnv

from .control import basis, minimum_covers, ordered_formation, common_limit, project
from .observations import ObservationEncoder


ACTION_MODE = "leader_velocity_2d_nullspace"


class MAPPOEnv(FormationPyBulletEnv):
    def __init__(self, *, randomize_leaders=False, leader_indices=None, **kwargs):
        if randomize_leaders and leader_indices is not None:
            raise ValueError("Choose either fixed or randomized leaders.")
        super().__init__(**kwargs)
        try:
            self.covers = minimum_covers(self.formation)
            self._randomize_leaders = randomize_leaders
            self._leader_rng = np.random.default_rng()
            self.set_leaders(self.covers[0] if leader_indices is None else leader_indices)
        except Exception:
            self.close()
            raise

    def set_leaders(self, indices):
        f, self.robot_order = ordered_formation(tuple(indices))
        self.formation = f
        k = self.n_leaders = f.n_leaders
        n = self.num_robots = f.n_agents if self.enable_followers else k
        if self.enable_followers and k == n:
            raise ValueError("Use --no-followers when selecting every robot.")
        if self.enable_followers and self.follower_control_mode != "distributed":
            raise ValueError("Use distributed followers.")
        if self._cbf is not None and self.enable_followers and self.neighbor_velocity_source != "command":
            raise ValueError("Coefficient CBF with followers requires current commands.")
        self._nominal_leader_offsets = f.nominal[:k] - f.nominal[:n].mean(axis=0)
        self._active_edges = tuple(edge for edge in f.edges if max(edge) < n)
        self._leader_pairs = np.triu_indices(k, k=1)
        self._pair_indices = np.triu_indices(n, k=1)
        self._follower_control = None  # No delayed command cache on a cover.
        self.local_law = DistributedFollowerController(f)
        self.N = basis(f.nominal)[:2*n]
        # Recompute only when the leader set or its ordering changes.
        self.N_leaders = self.N[:2*k]
        self.velocity_to_alpha = np.linalg.pinv(self.N_leaders)
        design = np.c_[f.nominal[:k], np.ones(k)]
        self.reject = np.eye(k) - design @ np.linalg.pinv(design)
        if self._cbf is not None:
            self._cbf = LeaderSafetyQP(n, max(self.task.leader_speed, self.task.follower_speed),
                                       self.task.minimum_team_distance)
        self.encoder = ObservationEncoder(self)
        self.observation_space = self.encoder.space
        self.action_space = gym.spaces.Box(-1., 1., (2*k,), dtype=np.float32)
        self.follower_routes = self.encoder.routes

    def residual(self, values):
        return float(np.linalg.norm(self.reject @ values[:self.n_leaders], axis=1).max())

    def reset(self, *, seed=None, options=None):
        if self._randomize_leaders:
            if seed is not None:
                self._leader_rng = np.random.default_rng(seed)
            self.set_leaders(self.covers[self._leader_rng.integers(len(self.covers))])
        self.encoder.origin = None
        self.peak_position = self.peak_residual = self.peak_command = 0.
        self.failed_steps = self.clips = 0
        # The base reset places nominal offsets around the sampled start.
        # Center only the active robots for spawning, keeping the canonical
        # seven-node coordinates for policy features and the affine basis.
        if self.enable_followers:
            return super().reset(seed=seed, options=options)
        nominal = self.formation.nominal
        self.formation.nominal = nominal - nominal[:self.n_leaders].mean(axis=0)
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self.formation.nominal = nominal

    def _observe(self, states):
        if self.encoder.origin is None:
            self._previous_action = np.zeros(2*self.n_leaders)
            self.encoder.start_episode(states[0])
            self._frame = self.encoder.frame
            self._heading = self.encoder.heading
        self.world.draw_formation(states[0], self._active_edges)
        return self.encoder.encode(states)

    def _advance_control(self, proposals):
        initial = self.world.robot_states()
        pos = initial[0]
        k, task = self.n_leaders, self.task
        goal = self._goal - pos.mean(axis=0)
        scale = self.parking.speed_scale(np.linalg.norm(goal)) if self.parking else 1.
        limits = np.full(self.num_robots, task.follower_speed, dtype=float)
        limits[:k] = task.leader_speed * scale
        # Synchronous exchange of (vx, vy) in robot_order. Each leader can
        # reproduce the same least-squares fit from this ordered snapshot.
        self.last_proposals = proposals.astype(float) * (task.leader_speed * scale)
        alpha = self.velocity_to_alpha @ self.last_proposals.ravel()
        # Independent clipping after projection would break affine compatibility.
        alpha = common_limit(alpha, self.N, limits)
        if self._cbf is not None:
            distances, normals = self.world.obstacle_barriers(pos)
            ctx = self._cbf.context(pos, self._frame, goal, distances, normals)
            bias = np.zeros_like(pos, dtype=float)
            if self.enable_followers:
                bias[k:] = (self.formation.follower_map @ pos[:k] - pos[k:]) @ self._frame.T
            alpha, self._cbf_info = project(alpha, self.N, bias.ravel(), limits, ctx, self._cbf)
        self.last_alpha = alpha
        local = (self.N_leaders @ alpha).reshape(k, 2)
        self._previous_action = local.ravel() / task.leader_speed
        commands = self.last_leader_commands = local @ self._frame
        self.world.command_robots(0, commands, initial[2], self._heading)
        self.follower_peak, self.saturations = 0., 0

        def update(substep):
            positions, measured, yaws, _ = self.world.robot_states() if substep else initial
            # All incident neighbors are leaders. No command from an earlier tick.
            messages = commands if self.neighbor_velocity_source == "command" else measured
            raw = self.local_law.follower_velocities(positions.astype(float, copy=False), messages)
            self.saturations += int(np.sum(np.linalg.norm(raw, axis=1) > task.follower_speed + 1e-6))
            self.last_followers = limit_speed(raw, task.follower_speed)
            self.follower_peak = max(self.follower_peak, float(np.linalg.norm(self.last_followers, axis=1).max()))
            self.world.command_robots(k, self.last_followers, yaws, self._heading)

        return self.world.advance(task.physics_substeps, self._control_stride,
                                  update if self.enable_followers else None)

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping the environment.")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError(f"Expected {self.action_space.shape} finite (vx, vy) pairs flattened in leader order.")
        action = np.clip(action, -1, 1)

        self._steps += 1

        contact = self._advance_control(action.reshape(self.n_leaders, 2))
        states = self.world.robot_states()
        positions = states[0]
        formation = self._measure_formation(positions)
        collision = contact or self._geometry_violation(positions)
        max_robot_speed = float(np.linalg.norm(states[1], axis=1).max())
        in_goal = formation.goal_distance < self.task.goal_tolerance
        if in_goal and self._goal_entry_step is None:
            self._goal_entry_step = self._steps
            self._goal_entry_speed = max_robot_speed
        holding_goal = (
            collision is None
            and in_goal
            and formation.shape_error <= self.task.success_shape_error
            and formation.tracking_error <= self.task.success_tracking_error
            and max_robot_speed <= self._stop_speed
        )
        self._goal_hold_steps = self._goal_hold_steps + 1 if holding_goal else 0
        self._longest_goal_hold = max(self._longest_goal_hold, self._goal_hold_steps)
        success = self._goal_hold_steps >= self._hold_required
        terms = self._reward_terms(states, formation, success, bool(collision), max_robot_speed=max_robot_speed)
        self._goal_distance = formation.goal_distance
        terminated = bool(success or collision)
        parking_timeout = (self.parking is not None and self._goal_entry_step is not None
                           and self._steps - self._goal_entry_step >= self.parking.approach_steps)
        truncated = not terminated and (parking_timeout or self._steps >= self.max_steps)
        self._needs_reset = terminated or truncated
        info = {
            "is_success": bool(success),
            "goal_distance": formation.goal_distance,
            "max_robot_speed": max_robot_speed,
            "goal_hold_steps": self._goal_hold_steps,
            "formation_error": formation.tracking_error,
            "shape_error": formation.shape_error,
            "reward_terms": asdict(terms),
            "reason": collision or ("Success" if success else "Parking_Timeout" if truncated and parking_timeout
                                    else "Timeout" if truncated else ""),
        }
        if terminated or truncated:
            info["longest_goal_hold"] = self._longest_goal_hold
            info["goal_entry_speed"] = self._goal_entry_speed
            info["parking_practice"] = self._parking_practice
        info.update(self._cbf_info)
        info.update(affine_position_residual_m=self.residual(positions),
                    affine_command_residual=self.residual(self.last_leader_commands),
                    follower_peak_command=self.follower_peak,
                    follower_saturations=self.saturations)
        self.peak_position = max(self.peak_position, info["affine_position_residual_m"])
        self.peak_residual = max(self.peak_residual, info["affine_command_residual"])
        self.peak_command = max(self.peak_command, self.follower_peak)
        self.clips += self.saturations
        self.failed_steps += int(info.get("cbf_solver_failed", False))
        return self._observe(states), terms.total, terminated, truncated, info

    def observe_parking(self, choose_action, steps):
        """Continue a successful episode for evaluation, until a collision or the window ends."""
        if not self._needs_reset or self._goal_hold_steps < self._hold_required:
            raise RuntimeError("The parking window requires a successful terminal state.")
        records = []
        obs = self.encoder.encode(self.world.robot_states())
        try:
            for _ in range(steps):
                self._needs_reset = False
                obs, _, _, _, info = self.step(choose_action(obs))
                records.append(info)
                if info["reason"] in ("Crash_Team", "Crash_Obstacle", "Wall_Out"):
                    break
        finally:
            self._needs_reset = True
        return records


def make_env(environment, practice=0.0, render_mode=None, randomize_leaders=False, leader_indices=None):
    if environment.followers and environment.follower_control != "distributed":
        raise ValueError("MAPPO with followers requires follower_control: distributed.")
    return MAPPOEnv(render_mode=render_mode, parking_practice_probability=practice,
                    randomize_leaders=randomize_leaders, leader_indices=leader_indices,
                    **environment.env_kwargs())
