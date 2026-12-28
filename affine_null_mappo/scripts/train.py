"""Train or resume the shared MAPPO actor producing planar velocities."""
import argparse
from dataclasses import replace
from pathlib import Path

from _project import ROOT
from affine_null_mappo.training import train
from robot_rl.training.config import add_environment_arguments, experiment_from_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--timesteps", type=int, help="Additional environment transitions.")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--reset-action-std", type=float)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume-from", type=Path, help="Restore model, optimizer and reward statistics.")
    source.add_argument("--init-from", type=Path, help="Initialize weights for a new stage or run.")
    parser.add_argument("--smoke", action="store_true", help="32 transitions with real CPU updates and checkpoints.")
    parser.add_argument("--randomize-leaders", action="store_true",
                        help="Randomly sample a minimum vertex cover from the 7-robot nominal formation each episode.")
    parser.add_argument("--leaders", help="Fixed zero-based cover, e.g. 0,1,4,5.")
    args = parser.parse_args()
    default = ROOT / "configs/experiments/formation_mappo.yaml"
    experiment = experiment_from_args(parser, args, default, model=args.resume_from or args.init_from)
    if args.smoke:
        experiment = replace(
            experiment, training=replace(experiment.training, device="cpu", num_envs=args.num_envs or 1,
                                         timesteps=32, checkpoint_steps=16),
            environment=replace(experiment.environment, max_steps=min(experiment.environment.max_steps, 8)),
            ppo=replace(experiment.ppo, rollout_steps=16, batch_size=8, n_epochs=2),
        )
    try:
        experiment.validate()
        train(experiment, ROOT, resume=args.resume_from, initialize=args.init_from,
              randomize_leaders=args.randomize_leaders,
              leader_indices=tuple(map(int, args.leaders.split(","))) if args.leaders else None)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
