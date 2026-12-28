"""Stage 1: original open MAPPO. Stage 2: alternate the team and a constrained opponent."""
import argparse
from dataclasses import replace
from pathlib import Path

from _project import ROOT, MAPPO
from affine_mappo.training import train as train_open
from affine_adversarial_mappo.limits import Limits
from affine_adversarial_mappo.training import train
from robot_rl.training.config import add_environment_arguments, experiment_from_args, model_run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument("--adversary-config", type=Path)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--timesteps", type=int, help="Additional transitions across both players.")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--reset-action-std", type=float)
    parser.add_argument("--smoke", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init-from", type=Path, help="Start with team weights only.")
    source.add_argument("--resume-from", type=Path, help="Continue a run, including optimizer states.")
    args = parser.parse_args()
    exp = experiment_from_args(parser, args, MAPPO / "configs/experiments/formation_mappo.yaml",
                               model=args.resume_from)
    if args.smoke:
        exp = replace(exp, training=replace(exp.training, num_envs=args.num_envs or 1, device="cpu",
                                            timesteps=32, checkpoint_steps=8),
                      environment=replace(exp.environment, max_steps=8),
                      ppo=replace(exp.ppo, rollout_steps=8, n_epochs=2, batch_size=8))
    try:
        exp.validate()
        if exp.environment.stage == 1:
            if args.adversary_config:
                parser.error("Stage 1 stays open. Use --stage 2 for the crossing obstacle.")
            train_open(exp, ROOT, resume=args.resume_from, initialize=args.init_from)
            return
        default = (model_run_dir(args.resume_from) / "adversary.yaml" if args.resume_from
                   else ROOT / "configs/experiments/adversary.yaml")
        limits = Limits.load(args.adversary_config or default)
        if args.smoke:
            limits = replace(limits, clean_probability=0.)
        train(exp, ROOT, limits, resume=args.resume_from, initialize=args.init_from)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
