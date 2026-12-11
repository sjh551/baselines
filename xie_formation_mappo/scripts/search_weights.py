"""Train independent MAPPO candidates and select weights by validation satisfaction."""

import argparse
from pathlib import Path

from _project import ROOT

from xie_formation_mappo.training.config import load_config
from xie_formation_mappo.training.pipeline import search_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/formation_mappo.yaml")
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--timesteps", type=int, help="Training budget for each candidate")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.smoke:
        args.candidates, args.timesteps, args.episodes = 2, 12, 1
        config["environment"]["max_steps"] = 8
        config["training"].update(rollout_steps=6, num_envs=1, device="cpu")
        config["mappo"].update(epochs=1, minibatch_steps=6)
    elif args.timesteps is None:
        parser.error("Specify --timesteps per candidate or use --smoke.")
    search_weights(config, ROOT, candidates=args.candidates, timesteps=args.timesteps,
                   episodes=args.episodes, first_seed=args.first_seed, output_dir=args.output_dir.resolve(),
                   diagnostic=args.smoke)


if __name__ == "__main__":
    main()
