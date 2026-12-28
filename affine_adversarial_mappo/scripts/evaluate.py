"""Paired evaluation or PyBullet replay of the team and a frozen obstacle."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from _project import MAPPO
from affine_adversarial_mappo.arena import MODES
from affine_adversarial_mappo.evaluation import evaluate
from affine_mappo.training import device_for
from robot_rl.training.config import add_environment_arguments, experiment_from_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--opponent-from", type=Path, help="Use the same frozen opponent for different teams.")
    parser.add_argument("--mode", choices=("all", *MODES), default="all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--sustained-parking", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    exp = experiment_from_args(parser, args, MAPPO / "configs/experiments/formation_mappo.yaml",
                               model=args.checkpoint)
    task = exp.environment
    if args.max_steps is not None:
        task = replace(task, max_steps=args.max_steps)
    seeds = exp.evaluation.seeds[:args.episodes]
    if args.first_seed is not None:
        seeds = range(args.first_seed, args.first_seed + args.episodes)
    if args.episodes < 1 or len(seeds) != args.episodes or min(seeds) < 0:
        parser.error("Specify positive --episodes and a nonnegative --first-seed for extra episodes.")
    modes = MODES if args.mode == "all" else (args.mode,)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        task.validate()
        report = evaluate(args.checkpoint, task, seeds, modes, device_for(args.device),
                          args.opponent_from, args.sustained_parking, args.render)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    path = args.output or args.checkpoint.parent / f"{args.checkpoint.stem}_{args.mode}_evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for mode, entry in report["results"].items():
        print(mode, json.dumps(entry["summary"]))
    print(f"evaluation={path.resolve()}")


if __name__ == "__main__":
    main()
