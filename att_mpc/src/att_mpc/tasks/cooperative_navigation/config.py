"""Task configuration for ATT-MPC on affine_rl scenes."""

from dataclasses import dataclass
import math

from robot_rl.maps.layouts import DEFAULT_OBSTACLE_MAP, OBSTACLE_COURSES


@dataclass(frozen=True)
class EnvironmentConfig:
    stage: int = 2
    map: str = DEFAULT_OBSTACLE_MAP
    walls: bool = True
    max_steps: int = 1500
    lidar_range: float = 7.0
    mpc: bool = True
    max_linear_speed: float = 1.0
    max_yaw_rate: float = 0.75
    mpc_horizon: int = 20
    mpc_iterations: int = 30
    # Older configs and checkpoints without this field describe seven cars.
    followers: bool = True

    def __post_init__(self):
        if self.stage not in (1, 2) or self.map not in OBSTACLE_COURSES:
            raise ValueError("Expected stage 1 or 2 and a configured affine_rl map.")
        if type(self.followers) is not bool:
            raise ValueError("followers must be a boolean.")
        for value in (self.max_steps, self.mpc_horizon, self.mpc_iterations):
            if type(value) is not int or value < 1:
                raise ValueError("Episode, horizon and iteration limits must be positive integers.")
        for value in (self.lidar_range, self.max_linear_speed, self.max_yaw_rate):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("LiDAR range and control limits must be positive and finite.")
