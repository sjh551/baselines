"""Train ATT-MPC on affine_rl maps."""

import argparse
from pathlib import Path

from _project import ROOT

from att_mpc.training.config import load_config, override_environment
from att_mpc.training.runner import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/att_mpc.yaml")
    parser.add_argument("--stage", type=int, choices=(1, 2))
    parser.add_argument("--map")
    parser.add_argument("--followers", action=argparse.BooleanOptionalAction, default=None,
                        help="Choose seven policy-controlled cars or only the three leader-indexed cars")
    parser.add_argument("--max-steps", type=int, help="Override the episode step limit")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--num-envs", type=int, help="Number of parallel PyBullet worker processes")
    parser.add_argument("--update-every", type=int, help="Environment steps per SAC gradient update")
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--output-dir", type=Path, help="Parent directory for a new run")
    parser.add_argument("--init-from", type=Path, help="Transfer a previously trained ATT or ATT-MPC checkpoint")
    parser.add_argument("--mpc", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--smoke", action="store_true", help="Short CPU run with real updates; save only with --output-dir")
    args = parser.parse_args()
    config = load_config(args.config)
    override_environment(config, args)
    for name in ("seed", "device", "num_envs", "update_every", "timesteps", "output_dir"):
        value = getattr(args, name)
        if value is not None:
            config["training"][name] = str(value.resolve()) if isinstance(value, Path) else value
    if args.smoke:
        config["training"].update(timesteps=12, warmup_steps=4, num_envs=1, update_every=1, device="cpu")
        config["sac"].update(batch_size=4, replay_size=64)
        if not args.output_dir:
            config["training"]["output_dir"] = None
    train(config, ROOT, init_from=args.init_from)


if __name__ == "__main__":
    main()
