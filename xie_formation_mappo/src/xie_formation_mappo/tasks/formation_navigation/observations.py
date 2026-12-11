"""Encode typed observations in the common initial task frame."""

import numpy as np


FEATURES = {"self": 14, "neighbors": 5, "static": 9, "dynamic": 7}
MAX_DYNAMIC = 5


class ObservationEncoder:
    def __init__(self, count, radius, speed_limit):
        self.count = count
        self.radius = radius
        self.speed_limit = speed_limit
        self.others = np.stack([np.delete(np.arange(count), i) for i in range(count)])
        self.grid = np.array([(x, y) for x in (-0.65, 0.0, 0.65) for y in (-0.65, 0.0, 0.65)])

    def encode(self, world, states, goal, frame, previous):
        positions, velocities, yaw, yaw_rate = states
        center = positions.mean(axis=0)
        forward = frame[0]
        frame_yaw = np.arctan2(forward[1], forward[0])
        angles = yaw - frame_yaw
        goal_vector = (goal - center) @ frame.T / self.radius
        centered_positions = (positions - center) @ frame.T / self.radius
        relative_position = (positions[self.others] - positions[:, None]) @ frame.T
        relative_velocity = (velocities[self.others] - velocities[:, None]) @ frame.T
        neighbor_features = np.concatenate((
            np.linalg.norm(relative_position, axis=-1)[..., None] / self.radius,
            relative_position / self.radius,
            relative_velocity / self.speed_limit,
        ), axis=-1)
        own = np.column_stack((
            centered_positions, velocities @ frame.T / self.speed_limit,
            np.cos(angles), np.sin(angles), yaw_rate, np.broadcast_to(goal_vector, (self.count, 2)),
            goal_vector - centered_positions,
            previous @ frame.T / self.speed_limit,
            np.arange(self.count) / max(self.count - 1, 1),
        ))
        grid_points = positions[:, None] + self.grid[None] @ frame
        distances = world.point_clearances(grid_points.reshape(-1, 2)).reshape(self.count, -1)
        static = np.minimum(distances / self.radius, 1.0)
        dynamic_positions, dynamic_velocities = world.dynamic_states()
        count = len(dynamic_positions)
        dynamic = np.zeros((self.count, MAX_DYNAMIC, FEATURES["dynamic"]))
        dynamic_mask = np.ones((self.count, MAX_DYNAMIC), dtype=bool)
        if count:
            relative = (dynamic_positions[None] - positions[:, None]) @ frame.T
            speed = np.broadcast_to(dynamic_velocities @ frame.T, relative.shape)
            distance = np.linalg.norm(relative, axis=-1)
            relative_speed = speed - (velocities @ frame.T)[:, None]
            dynamic[:, :count] = np.concatenate((
                distance[..., None] / self.radius, relative / self.radius,
                relative_speed / self.speed_limit, speed / self.speed_limit,
            ), axis=-1)
            dynamic_mask[:, :count] = distance > self.radius
            dynamic[dynamic_mask] = 0
        return {
            "self": own.astype(np.float32), "neighbors": neighbor_features.astype(np.float32),
            "static": static.astype(np.float32), "dynamic": dynamic.astype(np.float32),
            "dynamic_mask": dynamic_mask,
        }
