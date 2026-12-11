"""Behavior-based rewards with a shared arrival and collision condition."""

import numpy as np


def rewards(distance_error, centroid_distance, nominal, executed, *, success, collision):
    if collision or success:
        return np.full(len(distance_error), -7000.0 if collision else 300.0, dtype=np.float32)
    distance_error = np.abs(distance_error)
    formation = -2.0 * np.where(distance_error >= 0.05, distance_error, 0.0).sum(axis=-1)
    intervention = -5.0 * np.abs(nominal - executed).sum(axis=-1)
    return (formation - 3.5 * centroid_distance + intervention).astype(np.float32)
