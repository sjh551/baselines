"""Experiment configuration shared by training, search and evaluation."""

import torch
import yaml

from ..tasks.formation_navigation.config import EnvironmentConfig
from ..tasks.formation_navigation.rewards import OBJECTIVES


def load_config(path):
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if set(config) != {"environment", "training", "mappo", "evaluation"}:
        raise ValueError("Expected environment, training, mappo and evaluation sections.")
    EnvironmentConfig(**config["environment"])
    thresholds = config["evaluation"]["satisfaction"]
    if set(thresholds) != set(OBJECTIVES) or any(not 0 <= v <= 1 for v in thresholds.values()):
        raise ValueError("The satisfaction thresholds must cover all four objectives and be in [0, 1].")
    return config


def apply_environment_options(config, args):
    for key in ("scenario", "map", "max_steps", "dynamic_count", "followers"):
        value = getattr(args, key, None)
        if value is not None:
            config["environment"][key] = value


def device_for(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name
