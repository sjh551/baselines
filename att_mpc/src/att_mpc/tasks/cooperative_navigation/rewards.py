"""Behavior-based rewards adapted to 30-48 m courses and stopped-hold arrival."""

import numpy as np


def rewards(
    distance_error,
    centroid_distance,
    nominal,
    executed,
    *,
    prev_slot_distance,
    slot_distance,
    speeds,
    shape_error=0.0,
    ready_to_park=False,
    holding=False,
    success=False,
    collision=None,
):
    count = len(distance_error)
    if collision:
        return np.full(count, -60.0, dtype=np.float32)
    if success:
        return np.full(count, 120.0, dtype=np.float32)

    progress = 4.0 * (prev_slot_distance - slot_distance)
    urgency = -0.10 - 0.15 * np.minimum(slot_distance / 5.0, 1.0)

    err = np.abs(distance_error)
    formation = -0.35 * np.minimum(np.where(err >= 0.05, err, 0.0), 4.0).sum(axis=-1)
    formation = formation - 0.50 * min(max(shape_error - 0.35, 0.0), 4.0)

    intervention = -0.30 * np.abs(nominal - executed).sum(axis=-1)

    desired_speed = np.where(
        slot_distance > 0.45,
        np.clip(0.55 * (slot_distance - 0.25), 0.08, 1.0),
        0.0,
    )
    braking = np.where(
        slot_distance < 3.5,
        -0.8 * np.maximum(executed[:, 0] - desired_speed, 0.0) ** 2,
        0.0,
    )
    slot_stop = np.where(
        slot_distance <= 0.55,
        0.8 * (1.0 - np.minimum(speeds / 0.05, 1.0)) - 0.8 * executed[:, 0] - 0.25 * np.abs(executed[:, 1]),
        0.0,
    )

    park_bonus = np.zeros(count, dtype=np.float64)
    if ready_to_park:
        stillness = 1.0 - np.minimum(speeds / 0.05, 1.0)
        park_bonus = 1.5 * stillness - 1.0 * executed[:, 0] - 0.3 * np.abs(executed[:, 1])
        if holding:
            park_bonus = park_bonus + 3.0

    return (progress + urgency + formation + intervention + braking + slot_stop + park_bonus).astype(np.float32)
