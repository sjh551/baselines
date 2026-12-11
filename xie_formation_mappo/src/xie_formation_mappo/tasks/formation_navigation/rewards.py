"""Four reward components adapted to planar Ranger dynamics."""

import numpy as np


OBJECTIVES = ("formation", "flight", "obstacle", "action")


def laplacian(positions, normalized):
    adjacency = np.linalg.norm(positions[:, None] - positions, axis=-1)
    degree = adjacency.sum(axis=-1)
    if not normalized:
        return np.diag(degree) - adjacency
    inverse = np.maximum(degree, 1e-8) ** -0.5
    return np.eye(len(positions)) - inverse[:, None] * adjacency * inverse


class FormationReward:
    def __init__(self, nominal, weights, goal_tolerance):
        self.weights = np.asarray(weights)
        self.goal_tolerance = goal_tolerance
        self.nominal_norm = laplacian(nominal, True)
        self.nominal_size = laplacian(nominal, False)
        self.size_scale = np.linalg.norm(self.nominal_size)

    def evaluate(self, positions, velocities, goal, clearance, commands, previous, speed_limit, collision, success):
        shape = float(np.linalg.norm(laplacian(positions, True) - self.nominal_norm))
        size = float(np.linalg.norm(laplacian(positions, False) - self.nominal_size))
        formation_score = 0.5 / (1 + (10 * shape)**2) + 0.5 / (1 + (4 * size / self.size_scale)**2)
        goal_vector = goal - positions.mean(axis=0)
        distance = np.linalg.norm(goal_vector)
        desired_speed = speed_limit * np.clip((distance - self.goal_tolerance) / 2.0, 0.0, 1.0)
        target = desired_speed * goal_vector / max(distance, 1e-8)
        velocity_error = np.linalg.norm(velocities - target, axis=1) / speed_limit
        flight_score = 1 / (1 + velocity_error**2)
        obstacle_score = np.clip(clearance / 0.9, 0.0, 1.0)
        effort = np.linalg.norm(commands, axis=1) / speed_limit
        change = np.linalg.norm(commands - previous, axis=1) / speed_limit
        smooth_score = 0.25 / (1 + effort**2) + 0.75 / (1 + 4 * change**2)
        scores = np.column_stack((np.full(len(positions), formation_score), flight_score,
                                  obstacle_score, smooth_score))
        components = scores - 1.0  # Staying put cannot accumulate a positive survival return.
        if collision:
            scores[:, 2] = 0
            components[:, 2] -= 20.0
        if success:
            components[:, 1] += 20.0
            components[:, 0] += 10.0
        reward = components @ self.weights
        return reward.astype(np.float32), scores.mean(axis=0), size
