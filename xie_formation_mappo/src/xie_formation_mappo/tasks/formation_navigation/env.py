"""Independent Ranger control on the existing affine_rl task geometry."""

from dataclasses import replace

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from robot_rl.controllers.formation import AffineFormation, limit_speed
from robot_rl.maps.layouts import OPEN_COURSE, OBSTACLE_COURSES
from robot_rl.tasks.formation_navigation.config import DEFAULT_TASK

from ...sim.world import DYNAMIC_RADIUS, FormationWorld
from .observations import FEATURES, MAX_DYNAMIC, ObservationEncoder
from .rewards import FormationReward


COLLISIONS = {"Crash_Team", "Wall_Out", "Crash_Obstacle", "Crash_Dynamic"}


class FormationNavigationEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, settings, render_mode=None):
        super().__init__()
        self.settings = settings
        self.render_mode = render_mode
        course = OBSTACLE_COURSES[settings.map]
        self.course = OPEN_COURSE if settings.scenario == "open" else course
        if settings.scenario == "dynamic":
            self.course = replace(course, obstacles=None)
        self.task = DEFAULT_TASK
        self.formation = AffineFormation()
        self.n_leaders = self.formation.n_leaders
        self.agents = self.formation.n_agents if settings.followers else self.n_leaders
        self.nominal = self.formation.nominal[:self.agents]
        self.leader_offsets = self.nominal[:self.n_leaders]
        if not settings.followers:
            self.leader_offsets = self.leader_offsets - self.leader_offsets.mean(axis=0)
        self.active_edges = tuple(edge for edge in self.formation.edges if max(edge) < self.agents)
        self.world = FormationWorld(render_mode, self.task.physics_time_step)
        self.encoder = ObservationEncoder(self.agents, settings.observation_range, settings.speed)
        self.reward = FormationReward(self.nominal, settings.reward_weights, self.task.goal_tolerance)
        self.pairs = np.triu_indices(self.agents, k=1)
        self.action_space = spaces.Box(-1.0, 1.0, (self.agents, 2), dtype=np.float32)
        shapes = {"self": (), "neighbors": (self.agents - 1,), "static": (), "dynamic": (MAX_DYNAMIC,)}
        self.observation_space = spaces.Dict({
            **{key: spaces.Box(-np.inf, np.inf, (self.agents, *shapes[key], size), dtype=np.float32)
               for key, size in FEATURES.items()},
            "dynamic_mask": spaces.Box(0, 1, (self.agents, MAX_DYNAMIC), dtype=bool),
        })
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start, self.goal = map(np.asarray, self.course.sample_endpoints(self.np_random))
        direction = self.goal - start
        forward = direction / np.linalg.norm(direction)
        self.frame = np.array([forward, [-forward[1], forward[0]]])
        self.heading = float(np.arctan2(direction[1], direction[0]))
        initial = self.nominal @ self.frame + start
        active = self.settings.scenario != "open"
        obstacle_seed = int(self.np_random.integers(2**32)) if active else None
        self.world.reset_scene(self.course, self.goal, walls=self.settings.walls, obstacle_seed=obstacle_seed)
        self.world.spawn_robots(initial, self.heading, self.n_leaders)
        if self.settings.scenario in ("mixed", "dynamic"):
            self.world.add_crossings(start, self.goal, self.course, self.np_random,
                                     self.settings.dynamic_count, self.settings.dynamic_speed)
        self.world.focus(initial.mean(axis=0))
        self.previous = np.zeros((self.agents, 2))
        self.steps = self.hold = 0
        self._needs_reset = False
        return self._observe(self.world.robot_states()), {}

    def _observe(self, states):
        return self.encoder.encode(self.world, states, self.goal, self.frame, self.previous)

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before step().")
        command = np.asarray(action, dtype=np.float32)
        if command.shape != self.action_space.shape or not np.isfinite(command).all():
            raise ValueError(f"Expected a finite ({self.agents}, 2) action.")
        velocity = limit_speed(np.clip(command, -1, 1) * self.settings.speed, self.settings.speed) @ self.frame
        collision = self.world.advance_commands(velocity, self.heading, self.task.physics_substeps,
                                                self.task.distributed_substeps)
        self.steps += 1
        states = self.world.robot_states()
        positions, velocities = states[:2]
        distance = np.linalg.norm(positions[:, None] - positions, axis=-1)
        separation = float(distance[self.pairs].min())
        if collision is None and separation < self.task.minimum_team_distance:
            collision = "Crash_Team"
        if collision is None and self.settings.walls and np.any(np.abs(positions) >= self.course.half_extents):
            collision = "Wall_Out"
        goal_distance = float(np.linalg.norm(positions.mean(axis=0) - self.goal))
        speed = float(np.linalg.norm(velocities, axis=1).max())
        leaders = positions[:self.n_leaders]
        desired = self.formation.desired_positions(leaders) if self.settings.followers else leaders
        tracking = positions[self.n_leaders:] - desired[self.n_leaders:]
        tracking_error = float(np.sqrt(np.mean(np.sum(tracking**2, axis=1)))) if tracking.size else 0.0
        shape = (leaders - desired.mean(axis=0)) @ self.frame.T - self.leader_offsets
        shape_error = float(np.sqrt(np.mean(np.sum(shape**2, axis=1))))
        reached = goal_distance < self.task.goal_tolerance and collision is None
        holding = (reached and speed <= self.task.goal_stop_speed
                   and tracking_error <= self.task.success_tracking_error
                   and shape_error <= self.task.success_shape_error)
        self.hold = self.hold + 1 if holding else 0
        success = self.hold >= self.task.goal_hold_steps
        terminated = bool(collision or success)
        truncated = not terminated and self.steps >= self.settings.max_steps
        self._needs_reset = terminated or truncated

        clearance = self.world.point_clearances(positions) - 0.40
        dynamic_positions, _ = self.world.dynamic_states()
        if len(dynamic_positions):
            dynamic_distance = np.linalg.norm(positions[:, None] - dynamic_positions, axis=-1).min(axis=1)
            clearance = np.minimum(clearance, dynamic_distance - DYNAMIC_RADIUS - 0.40)
        np.fill_diagonal(distance, np.inf)
        clearance = np.minimum(clearance, distance.min(axis=1) - self.task.minimum_team_distance)
        rewards, scores, laplacian_error = self.reward.evaluate(
            positions, velocities, self.goal, clearance, velocity, self.previous,
            self.settings.speed, collision, success,
        )
        self.previous = velocity
        self.world.draw_formation(positions, self.active_edges)
        info = {
            "reason": collision or ("Success" if success else "Timeout" if truncated else ""),
            "is_success": bool(success), "reached": bool(reached),
            "agent_rewards": rewards, "objectives": scores, "goal_distance": goal_distance,
            "max_robot_speed": speed, "min_team_distance": separation, "formation_error": tracking_error,
            "shape_error": shape_error, "laplacian_error": laplacian_error, "goal_hold_steps": self.hold,
        }
        return self._observe(states), float(rewards.mean()), terminated, truncated, info

    def close(self):
        self.world.close()
