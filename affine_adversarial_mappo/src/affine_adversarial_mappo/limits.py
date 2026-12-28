"""Hard constraints for a single obstacle on a transverse segment."""
from dataclasses import asdict, dataclass
from math import ceil, isfinite, sqrt
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Limits:
    radius: float = 0.35
    half_width: float = 1.25
    max_speed: float = 0.35
    max_acceleration: float = 0.50
    travel_budget: float = 3.0
    sensing_range: float = 6.0
    clean_probability: float = 0.2
    team_rollouts: int = 3
    learning_rate: float = 1e-4
    entropy_coef: float = 0.005

    def __post_init__(self):
        caps = dict(radius=0.5, half_width=2., max_speed=0.5, max_acceleration=1.,
                    travel_budget=5., sensing_range=7., learning_rate=1., entropy_coef=1.)
        for key, upper in caps.items():
            x = getattr(self, key)
            if type(x) not in (float, int) or not isfinite(x) or not 0 < x <= upper:
                raise ValueError(f"{key} must be in (0, {upper}].")
        if type(self.clean_probability) not in (float, int) or not 0 <= self.clean_probability < 1:
            raise ValueError("clean_probability must be in [0, 1).")
        if type(self.team_rollouts) is not int or self.team_rollouts < 1:
            raise ValueError("team_rollouts must be a positive integer.")

    @classmethod
    def load(cls, path):
        try:
            return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        except TypeError as exc:
            raise ValueError(f"Invalid adversary configuration: {exc}") from exc

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False), encoding="utf-8")


def find_anchor(env, positions, limits, rng):
    """Certify clearance of the *whole* lane, including between samples."""
    origin, frame = env.encoder.origin, env.encoder.frame
    count = 1 + ceil(2 * limits.half_width / 0.2)
    pad = limits.half_width / (count - 1)  # clearance is 1-Lipschitz
    lane = np.linspace(-limits.half_width, limits.half_width, count)[:, None] * frame[1]
    for i in range(256):
        # Prefer an early encounter, even if the policy cannot yet finish the map.
        distance = rng.uniform(5., 6.5 if i < 32 else min(22., env._goal_distance - 6.))
        lateral = 1.2 if i < 128 else 3.5
        anchor = origin + np.array([distance, rng.uniform(-lateral, lateral)]) @ frame
        points = anchor + lane
        if env.world.point_clearances(points).min() < limits.radius + 0.5 + pad:
            continue
        if np.linalg.norm(points[:, None] - positions, axis=-1).min() < limits.radius + 2.0 + pad:
            continue
        if np.linalg.norm(points - env.goal_position, axis=-1).min() < limits.radius + 5.0 + pad:
            continue
        return anchor
    raise RuntimeError("No clear crossing lane for this map. Reduce the width or radius.")


class Motion:
    def __init__(self, limits):
        self.limits = limits
        self.offset = self.speed = self.travel = self.peak_speed = 0.

    def advance(self, command, dt):
        # Reserve enough space to brake before either boundary, even if
        # the next policy output keeps demanding maximum speed.
        cfg = self.limits
        dv = cfg.max_acceleration * dt
        target = command * cfg.max_speed
        speed = min(self.speed + dv, max(self.speed - dv, target))
        sign = 1 if speed >= 0 else -1
        room = max(0., min(cfg.half_width - sign * self.offset, cfg.travel_budget - self.travel))
        # |v| dt + v^2/(2a) <= room. The bound changes by at most a*dt
        # at the next substep when braking is necessary.
        cap = sqrt(dv * dv + 2 * cfg.max_acceleration * room) - dv
        self.speed = sign * min(abs(speed), cfg.max_speed, cap)
        self.offset += self.speed * dt
        self.travel += abs(self.speed) * dt
        self.peak_speed = max(self.peak_speed, abs(self.speed))
