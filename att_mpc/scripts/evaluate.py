"""Run deterministic evaluation of an ATT-MPC checkpoint."""

import argparse
from pathlib import Path

from _project import ROOT

from att_mpc.training.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stage", type=int, choices=(1, 2))
    parser.add_argument("--map")
    parser.add_argument("--mpc", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--max-steps", type=int, help="Override episode horizon for diagnostics")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
