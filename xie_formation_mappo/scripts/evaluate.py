"""Evaluate a saved policy on fixed PyBullet layout seeds."""

import argparse
from pathlib import Path

import torch

import _project  # noqa: F401

from xie_formation_mappo.tasks.formation_navigation.config import SCENARIOS
from xie_formation_mappo.training.config import apply_environment_options, device_for
from xie_formation_mappo.training.evaluation import evaluate_policy, save_report
from xie_formation_mappo.training.policy import FormationPolicy
from xie_formation_mappo.training.runner import read_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--map")
    parser.add_argument("--dynamic-count", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = device_for(args.device)
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    snapshot = read_checkpoint(args.checkpoint)
    config = snapshot["experiment"]
    apply_environment_options(config, args)
    policy = FormationPolicy().to(device)
    policy.load_state_dict(snapshot["policy"])
    count = config["evaluation"]["episodes"] if args.episodes is None else args.episodes
    seed = config["evaluation"]["first_seed"] if args.first_seed is None else args.first_seed
    report = evaluate_policy(policy, config, first_seed=seed, episodes=count, render=args.render)
    report["checkpoint"] = str(args.checkpoint.resolve())
    report["checkpoint_step"] = snapshot["step"]
    path = args.output or args.checkpoint.parent / "evaluation.json"
    save_report(path, report)
    print(f"evaluation={path} success_rate={report['success_rate']:.3f} "
          f"collision_rate={report['collision_rate']:.3f} satisfaction_rate={report['satisfaction_rate']:.3f}")


if __name__ == "__main__":
    main()
