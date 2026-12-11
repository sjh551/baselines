"""PyBullet scene adapter with deterministic, collidable moving obstacles."""

from dataclasses import dataclass

import numpy as np
import pybullet as p

from robot_rl.sim.world import BulletWorld


DYNAMIC_RADIUS = 0.35
_DYNAMIC_HEIGHT = 0.70


@dataclass(frozen=True)
class Crossing:
    body: int
    center: np.ndarray
    direction: np.ndarray
    half_length: float
    phase: float

    def distance_to_parallel_path(self, center, half_length):
        """Minimum distance between the two swept center segments."""
        delta = center - self.center
        along = float(delta @ self.direction)
        lateral = delta - along * self.direction
        gap_on_axis = max(0.0, abs(along) - self.half_length - half_length)
        return float(np.hypot(np.linalg.norm(lateral), gap_on_axis))


class FormationWorld(BulletWorld):
    def reset_scene(self, course, goal, *, walls, obstacle_seed):
        super().reset_scene(course, goal, walls=walls, obstacle_seed=obstacle_seed)
        self.crossings = []
        self.clock = 0.0

    def add_crossings(self, start, goal, course, rng, count, speed):
        self.dynamic_speed = speed
        delta = goal - start
        forward = delta / np.linalg.norm(delta)
        lateral = np.array([-forward[1], forward[0]])
        collision = {"radius": DYNAMIC_RADIUS, "height": _DYNAMIC_HEIGHT}
        visual = {"radius": DYNAMIC_RADIUS, "length": _DYNAMIC_HEIGHT}
        shapes = self._make_shapes(p.GEOM_CYLINDER, collision, visual, (0.95, 0.27, 0.12, 1))
        extents = np.asarray(course.half_extents)
        fractions = np.linspace(0.20, 0.80, count) if count > 1 else [0.4]
        for fraction in fractions:
            half_length = 1.15
            offsets = np.linspace(-half_length, half_length, 20)
            origins = start + fraction * delta
            nearby = [(longitudinal, transverse) for longitudinal in np.linspace(-3, 3, 19)
                      for transverse in (0.0, -0.8, 0.8)]
            for longitudinal, transverse in rng.permutation(nearby):
                center = origins + longitudinal * forward + transverse * lateral
                path = center + offsets[:, None] * lateral
                in_arena = np.all(np.abs(path) <= extents - DYNAMIC_RADIUS - 0.1)
                clear_static = np.min(self.point_clearances(path)) >= DYNAMIC_RADIUS + 0.1
                clear_crossings = all(
                    np.linalg.norm(center - previous.center) > 2 * DYNAMIC_RADIUS + 0.5
                    and previous.distance_to_parallel_path(center, half_length) >= 2 * DYNAMIC_RADIUS
                    for previous in self.crossings
                )
                if in_arena and clear_static and clear_crossings:
                    break
            else:
                raise RuntimeError("No free moving-obstacle path at the requested density for this scene seed.")
            phase = float(rng.uniform(0, 4 * half_length))
            body = self._place_barrier((*center, _DYNAMIC_HEIGHT / 2), shapes)
            self.crossings.append(Crossing(body, center, lateral, half_length, phase))
            self.obstacle_ids.add(body)
        self._move_crossings()

    def dynamic_states(self):
        positions, velocities = [], []
        for crossing in self.crossings:
            half = crossing.half_length
            phase = (crossing.phase + self.clock * self.dynamic_speed) % (4 * half)
            offset = phase - half if phase < 2 * half else 3 * half - phase
            positions.append(crossing.center + offset * crossing.direction)
            sign = 1.0 if phase < 2 * half else -1.0
            velocities.append(sign * self.dynamic_speed * crossing.direction)
        return np.asarray(positions).reshape(-1, 2), np.asarray(velocities).reshape(-1, 2)

    def _move_crossings(self):
        positions, _ = self.dynamic_states()
        for crossing, position in zip(self.crossings, positions, strict=True):
            p.resetBasePositionAndOrientation(
                crossing.body, (*position, _DYNAMIC_HEIGHT / 2), (0, 0, 0, 1), physicsClientId=self.client_id,
            )

    def _collision_reason(self):
        reason = self.contact_reason()
        if reason == "Crash_Obstacle":
            for crossing in self.crossings:
                contacts = p.getContactPoints(bodyA=crossing.body, physicsClientId=self.client_id)
                if any(contact[2] in self.robot_ids for contact in contacts):
                    return "Crash_Dynamic"
        return reason

    def advance_commands(self, velocities, heading, substeps, control_stride):
        def update(substep):
            self.clock += self.time_step
            if self.crossings:
                self._move_crossings()
            if substep % control_stride == 0:
                yaws = self.robot_states()[2]
                self.command_robots(0, velocities, yaws, heading)

        # Move obstacle geometry before every physical step with the shared collision checks.
        reason = self.advance(substeps, 1, update)
        return self._collision_reason() if reason == "Crash_Obstacle" else reason
