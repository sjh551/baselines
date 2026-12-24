"""Local body-frame observations and closest LiDAR returns."""

import numpy as np


SCAN_SIZE = 40
STATE_SIZE = 13


def polar(vectors, yaw):
    distance = np.linalg.norm(vectors, axis=-1)
    angle = np.arctan2(vectors[..., 1], vectors[..., 0]) - yaw
    return distance, ((angle + np.pi) % (2 * np.pi) - np.pi) / np.pi


class LocalObservations:
    def __init__(self, world, neighbors, reference, ranges, max_linear_speed, max_yaw_rate):
        self.world = world
        self.neighbors = neighbors
        self.reference = reference
        self.range = ranges
        self.scale = np.array([max_linear_speed, max_yaw_rate])
        self.bearings = np.linspace(-np.pi, np.pi, SCAN_SIZE, endpoint=False)

    def encode(self, positions, yaw, goal, previous_command, slot_goals=None):
        headings = yaw[:, None] + self.bearings
        directions = np.stack((np.cos(headings), np.sin(headings)), axis=-1)
        origins = np.broadcast_to(positions[:, None, :], directions.shape)
        ends = origins + self.range * directions
        height = np.full((*origins.shape[:-1], 1), 0.22)
        fractions = self.world.ray_fractions(
            np.concatenate((origins, height), axis=-1).reshape(-1, 3),
            np.concatenate((ends, height), axis=-1).reshape(-1, 3),
        ).reshape(len(positions), SCAN_SIZE)
        best = fractions.argmin(axis=1)
        rows = np.arange(len(positions))
        nearest = fractions[rows, best]
        hits = origins[rows, best] + (self.range * nearest[:, None]) * directions[rows, best]
        points = [point if fraction < 1.0 else None for point, fraction in zip(hits, nearest, strict=True)]
        distances, angles = polar(positions[self.neighbors] - positions[:, None, :], yaw[:, None])
        targets = goal if slot_goals is None else slot_goals
        goal_dist, goal_angle = polar(targets - positions, yaw)
        centroid_distance = np.linalg.norm(goal - positions.mean(axis=0))
        state = np.column_stack((
            distances / self.range, angles, self.reference / self.range,
            goal_dist / self.range, goal_angle, np.full(len(positions), centroid_distance / self.range),
            nearest, np.where(nearest < 1.0, self.bearings[best] / np.pi, 0.0),
            previous_command / self.scale,
        ))
        return {"state": state.astype(np.float32), "lidar": fractions.astype(np.float32)}, points
