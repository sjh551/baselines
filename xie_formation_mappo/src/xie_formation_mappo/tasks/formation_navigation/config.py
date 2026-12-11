"""Scenario and control settings for Ranger teams."""

from dataclasses import dataclass
from math import isfinite
from robot_rl.maps.layouts import OBSTACLE_COURSES


SCENARIOS = ("open", "static", "dynamic", "mixed")


@dataclass(frozen=True)
class EnvironmentConfig:
    scenario: str
    map: str
    walls: bool
    max_steps: int
    speed: float
    observation_range: float
    dynamic_count: int
    dynamic_speed: float
    reward_weights: tuple
    # Older configs and checkpoints without this field describe seven cars.
    followers: bool = True

    def __post_init__(self):
        if self.scenario not in SCENARIOS or self.map not in OBSTACLE_COURSES:
            raise ValueError("Expected an available scenario and affine_rl map.")
        if type(self.followers) is not bool:
            raise ValueError("followers must be a boolean.")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        if type(self.dynamic_count) is not int or not 1 <= self.dynamic_count <= 5:
            raise ValueError("dynamic_count must be an integer in [1, 5].")
        if any(not isfinite(v) or v <= 0 for v in (self.speed, self.observation_range, self.dynamic_speed)):
            raise ValueError("Speeds and observation range must be positive and finite.")
        weights = tuple(float(w) for w in self.reward_weights)
        if len(weights) != 4 or any(not isfinite(w) or w < 0 for w in weights) or abs(sum(weights) - 1) > 1e-6:
            raise ValueError("Reward weights must be four nonnegative values summing to one.")
        object.__setattr__(self, "reward_weights", weights)
