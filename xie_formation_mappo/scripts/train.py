"""Train the adapted Xie et al. formation MAPPO policy."""

import argparse
from pathlib import Path

from _project import ROOT

from xie_formation_mappo.tasks.formation_navigation.config import SCENARIOS
from xie_formation_mappo.training.config import apply_environment_options, load_config
from xie_formation_mappo.training.pipeline import train_curriculum
from xie_formation_mappo.training.runner import read_checkpoint, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/formation_mappo.yaml")
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--map")
    parser.add_argument("--followers", action=argparse.BooleanOptionalAction, default=None,
                        help="Choose seven policy-controlled cars or only the three leader-indexed cars")
    parser.add_argument("--max-steps", type=int, help="Override the episode step limit")
    parser.add_argument("--dynamic-count", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--init-from", type=Path, help="Load policy/value weights and restart optimizer")
    parser.add_argument("--curriculum", action="store_true", help="Train open, static and optionally mixed periods")
    parser.add_argument("--curriculum-steps", nargs="+", type=int, metavar="STEPS",
                        help="Step budgets for OPEN STATIC [MIXED]")
    parser.add_argument("--smoke", action="store_true", help="Perform a short update on CPU")
    args = parser.parse_args()
    if args.curriculum and (args.scenario or args.timesteps):
        parser.error("--curriculum uses --curriculum-steps and its own scenario order.")
    if args.curriculum_steps and not args.curriculum:
        parser.error("--curriculum-steps requires --curriculum.")
    config = load_config(args.config)
    apply_environment_options(config, args)
    for key in ("seed", "device", "timesteps", "num_envs", "output_dir"):
        value = getattr(args, key)
        if value is not None:
            config["training"][key] = str(value.resolve()) if isinstance(value, Path) else value
    budgets = args.curriculum_steps or config["training"]["curriculum_steps"]
    if args.curriculum and (len(budgets) not in (2, 3) or any(steps < 1 for steps in budgets)):
        parser.error("The curriculum requires a positive budget for each of OPEN STATIC [MIXED].")
    if args.smoke:
        config["training"].update(timesteps=12, rollout_steps=6, num_envs=1, device="cpu")
        config["mappo"].update(epochs=1, minibatch_steps=6)
        if not args.output_dir:
            config["training"]["output_dir"] = None
        budgets = [12] * len(budgets)
    initial = None
    if args.init_from is not None:
        snapshot = read_checkpoint(args.init_from)
        source = snapshot["experiment"]["environment"]
        if source.get("followers", True) != config["environment"].get("followers", True):
            parser.error("Stage transfer requires the same --followers/--no-followers setting as the checkpoint.")
        initial = snapshot["policy"]
    if args.curriculum:
        train_curriculum(config, ROOT, budgets, initial)
    else:
        train(config, ROOT, initial)


if __name__ == "__main__":
    main()
