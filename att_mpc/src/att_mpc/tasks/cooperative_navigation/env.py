"""Autonomous Ranger agents in the existing affine_rl scenes."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from robot_rl.controllers.formation import AffineFormation
from robot_rl.maps.layouts import OBSTACLE_COURSES, OPEN_COURSE
from robot_rl.tasks.formation_navigation.config import DEFAULT_TASK

from ...controllers.mpc import PredictiveFilter
from ...sim.world import UnicycleWorld
from .config import EnvironmentConfig
from .observations import LocalObservations, SCAN_SIZE, STATE_SIZE
from .rewards import rewards


class CooperativeNavigationEnv(gym.Env):
    """Joint Gymnasium interface; per-agent observations and rewards are kept separately."""

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, settings=EnvironmentConfig(), render_mode=None):
        super().__init__()
        self.settings = settings
        self.render_mode = render_mode
        self.task = DEFAULT_TASK
        self.formation = AffineFormation()
        self.n_leaders = self.formation.n_leaders
        self.num_robots = self.formation.n_agents if settings.followers else self.n_leaders
        self.nominal = self.formation.nominal[:self.num_robots]
        self.slot_offsets = self.nominal - self.nominal.mean(axis=0)
        self.leader_offsets = self.nominal[:self.n_leaders]
        if not settings.followers:
            self.leader_offsets = self.leader_offsets - self.leader_offsets.mean(axis=0)
        self.active_edges = tuple(edge for edge in self.formation.edges if max(edge) < self.num_robots)
        self.course = OPEN_COURSE if settings.stage == 1 else OBSTACLE_COURSES[settings.map]
        self.world = UnicycleWorld(render_mode, self.task.physics_time_step)
        distance = np.linalg.norm(self.nominal[:, None] - self.nominal, axis=-1)
        np.fill_diagonal(distance, np.inf)
        self.neighbors = np.argsort(distance, axis=1, kind="stable")[:, :2]
        self.reference = np.take_along_axis(distance, self.neighbors, axis=1)
        self.observations = LocalObservations(
            self.world, self.neighbors, self.reference, settings.lidar_range,
            settings.max_linear_speed, settings.max_yaw_rate,
        )
        self.pairs = np.triu_indices(self.num_robots, k=1)
        self.observation_space = spaces.Dict({
            "state": spaces.Box(-np.inf, np.inf, (self.num_robots, STATE_SIZE), dtype=np.float32),
            "lidar": spaces.Box(0.0, 1.0, (self.num_robots, SCAN_SIZE), dtype=np.float32),
        })
        self.action_space = spaces.Box(
            np.tile(np.array([0.0, -1.0], dtype=np.float32), (self.num_robots, 1)),
            np.ones((self.num_robots, 2), dtype=np.float32),
        )
        self.action_scale = np.array([settings.max_linear_speed, settings.max_yaw_rate])
        self.filters = [
            PredictiveFilter(dt=self.task.physics_time_step * self.task.physics_substeps,
                             horizon=settings.mpc_horizon, max_speed=settings.max_linear_speed,
                             max_yaw_rate=settings.max_yaw_rate, iterations=settings.mpc_iterations,
                             team_distance=self.task.minimum_team_distance, obstacle_radius=0.40,
                             arena=self.course.half_extents if settings.walls else None)
            for _ in range(self.num_robots)
        ] if settings.mpc else []
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start, self.goal = map(np.asarray, self.course.sample_endpoints(self.np_random))
        delta = self.goal - start
        forward = delta / np.linalg.norm(delta)
        self.frame = np.array([forward, [-forward[1], forward[0]]])
        heading = float(np.arctan2(delta[1], delta[0]))
        initial = self.nominal @ self.frame + start
        self.slot_goals = self.slot_offsets @ self.frame + self.goal
        obstacle_seed = int(self.np_random.integers(2**32)) if self.settings.stage == 2 else None
        self.world.reset_scene(self.course, self.goal, walls=self.settings.walls, obstacle_seed=obstacle_seed)
        self.world.spawn_robots(initial, heading, self.n_leaders)
        self.world.focus(initial.mean(axis=0))
        self.steps = self.hold_steps = self.longest_hold = 0
        self.goal_entry_step = self.goal_entry_speed = None
        self.previous = np.zeros((self.num_robots, 2))
        for controller in self.filters:
            controller.reset()
        positions, _, yaw, _ = self.world.robot_states()
        self.prev_slot_distance = np.linalg.norm(self.slot_goals - positions, axis=1)
        observation, self.closest_points = self.observations.encode(
            positions, yaw, self.goal, self.previous, slot_goals=self.slot_goals,
        )
        self._needs_reset = False
        return observation, {}

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping.")
        command = np.asarray(action, dtype=np.float32)
        if command.shape != self.action_space.shape or not np.isfinite(command).all():
            raise ValueError("Expected one finite [forward speed, yaw rate] action per Ranger.")
        proposal = np.clip(command, self.action_space.low, self.action_space.high) * self.action_scale
        executed = proposal.copy()
        failures = 0
        if self.filters:
            positions, _, yaw, _ = self.world.robot_states()
            for i, controller in enumerate(self.filters):
                state = np.r_[positions[i], yaw[i]]
                result = controller.solve(state, proposal[i], positions[self.neighbors[i]], self.closest_points[i])
                executed[i] = result.command
                failures += not result.success
        self.previous = executed

        def apply_twists(_substep):
            self.world.command_twists(executed)

        contact = self.world.advance(self.task.physics_substeps, self.task.distributed_substeps, apply_twists)
        self.steps += 1
        positions, velocities, yaw, _ = self.world.robot_states()
        pair_distance = np.linalg.norm(positions[self.pairs[0]] - positions[self.pairs[1]], axis=1)
        collision = contact
        if collision is None and min(pair_distance) < self.task.minimum_team_distance:
            collision = "Crash_Team"
        if collision is None and self.settings.walls and np.any(np.abs(positions) >= self.course.half_extents):
            collision = "Wall_Out"

        centroid_distance = float(np.linalg.norm(self.goal - positions.mean(axis=0)))
        speeds = np.linalg.norm(velocities, axis=1)
        max_speed = float(speeds.max())
        leaders = positions[:self.n_leaders]
        desired = self.formation.desired_positions(leaders) if self.settings.followers else leaders
        residual = positions[self.n_leaders:] - desired[self.n_leaders:]
        tracking = float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))) if residual.size else 0.0
        leader_residual = (leaders - desired.mean(axis=0)) @ self.frame.T - self.leader_offsets
        shape_error = float(np.sqrt(np.mean(np.sum(leader_residual**2, axis=1))))
        in_goal = centroid_distance < self.task.goal_tolerance
        if in_goal and self.goal_entry_step is None:
            self.goal_entry_step, self.goal_entry_speed = self.steps, max_speed
        ready_to_park = (collision is None and in_goal
                         and tracking <= self.task.success_tracking_error
                         and shape_error <= self.task.success_shape_error)
        holding = ready_to_park and max_speed <= self.task.goal_stop_speed
        self.hold_steps = self.hold_steps + 1 if holding else 0
        self.longest_hold = max(self.longest_hold, self.hold_steps)
        success = self.hold_steps >= self.task.goal_hold_steps
        terminated = bool(success or collision)
        truncated = not terminated and self.steps >= self.settings.max_steps
        self._needs_reset = terminated or truncated
        distance_error = np.linalg.norm(positions[self.neighbors] - positions[:, None, :], axis=-1) - self.reference
        slot_distance = np.linalg.norm(self.slot_goals - positions, axis=1)
        agent_rewards = rewards(
            distance_error, centroid_distance, proposal, executed,
            prev_slot_distance=self.prev_slot_distance, slot_distance=slot_distance,
            speeds=speeds, shape_error=shape_error, ready_to_park=ready_to_park,
            holding=holding, success=success, collision=collision,
        )
        self.prev_slot_distance = slot_distance
        observation, self.closest_points = self.observations.encode(
            positions, yaw, self.goal, executed, slot_goals=self.slot_goals,
        )
        self.world.draw_formation(positions, self.active_edges)
        info = {
            "agent_rewards": agent_rewards,
            "nominal_action": proposal,
            "executed_action": executed,
            "mpc_failures": int(failures),
            "mpc_interventions": int(np.count_nonzero(np.linalg.norm(executed - proposal, axis=1) > 1e-4)),
            "min_team_distance": float(min(pair_distance)),
            "neighbor_distance_error": float(np.abs(distance_error).mean()),
            "reason": collision or ("Success" if success else "Timeout" if truncated else ""),
            "is_success": bool(success),
            "goal_distance": centroid_distance,
            "max_robot_speed": max_speed,
            "goal_hold_steps": self.hold_steps,
            "longest_goal_hold": self.longest_hold,
            "goal_entry_speed": self.goal_entry_speed,
            "formation_error": tracking,
            "shape_error": shape_error,
        }
        return observation, float(agent_rewards.mean()), terminated, truncated, info

    def close(self):
        self.world.close()
