"""Read and validate the baseline's experiment settings."""

from pathlib import Path

import torch
import yaml


def load_config(path: Path):
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    expected = {"environment", "training", "sac", "evaluation"}
    if set(cfg) != expected:
        raise ValueError(f"Expected YAML sections {sorted(expected)}.")
    return cfg


def override_environment(config, args):
    for name in ("stage", "map", "mpc", "max_steps", "followers"):
        value = getattr(args, name, None)
        if value is not None:
            config["environment"][name] = value


def select_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name
