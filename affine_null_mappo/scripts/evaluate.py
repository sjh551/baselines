"""Evaluate MAPPO on the original affine_rl task metrics and test seeds."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

import torch

from _project import ROOT
from affine_null_mappo.env import ACTION_MODE, make_env
from affine_null_mappo.evaluation import COLLISIONS, evaluate_episode, summarize_parking
from affine_null_mappo.training import device_for, load_policy
from robot_rl.training.config import add_environment_arguments, experiment_from_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--sample-actions", action="store_true")
    parser.add_argument("--sustained-parking", action="store_true",
                        help="After the first successful stop, keep policy control for five simulation seconds.")
    parser.add_argument("--leaders", help="Comma-separated zero-based cover indices, e.g. 0,1,4,5.")
    parser.add_argument("--randomize-leaders", action="store_true",
                        help="Randomly sample a minimum vertex cover each episode.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    experiment = experiment_from_args(parser, args, ROOT / "configs/experiments/formation_mappo.yaml",
                                      model=args.checkpoint)
    cfg = experiment.environment
    seeds = experiment.evaluation.seeds
    count = len(seeds) if args.episodes is None else args.episodes
    if count < 1:
        parser.error("--episodes must be positive.")
    if args.first_seed is not None:
        seeds = range(args.first_seed, args.first_seed + count)
    elif count > len(seeds):
        parser.error("Specify --first-seed for evaluation beyond the configured seed list.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        policy = load_policy(args.checkpoint, device_for(args.device))
    except ValueError as exc:
        parser.error(str(exc))
    leader_indices = tuple(int(x) for x in args.leaders.split(",")) if args.leaders else None
    if leader_indices is None and not args.randomize_leaders:
        leader_indices = policy.leader_indices
        args.randomize_leaders = policy.randomize_leaders
    env = make_env(cfg, randomize_leaders=args.randomize_leaders, leader_indices=leader_indices)
    try:
        episodes = [evaluate_episode(env, policy, seed, sample_actions=args.sample_actions,
                                     sustained_parking=args.sustained_parking) for seed in seeds[:count]]
    finally:
        env.close()

    reasons = Counter(row["reason"] for row in episodes)
    report = {
        "task": {**cfg.run_settings(), "action": ACTION_MODE, "observation_frame": "episode_start_to_final_goal"},
        "checkpoint": str(args.checkpoint.resolve()), "deterministic": not args.sample_actions,
        "episodes": episodes,
        "summary": {
            "success_rate": fmean(row["success"] for row in episodes),
            "collision_rate": sum(reasons[key] for key in COLLISIONS) / count,
            "mean_tracking_error_m": fmean(row["mean_tracking_error_m"] for row in episodes),
            "mean_return": fmean(row["return"] for row in episodes),
            "termination_counts": dict(reasons),
        },
    }
    if args.sustained_parking:
        report["summary"]["parking"] = summarize_parking(episodes)
    filename = "mappo_parking_evaluation.json" if args.sustained_parking else "mappo_evaluation.json"
    output = args.output or args.checkpoint.parent / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["summary"]), flush=True)
    print(f"evaluation={output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
