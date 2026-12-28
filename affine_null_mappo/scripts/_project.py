"""Locate the sibling affine_rl source tree."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
AFFINE_ROOT = ROOT.parents[1] / "affine_rl"
if not (AFFINE_ROOT / "src" / "robot_rl").is_dir():
    raise FileNotFoundError(f"Expected affine_rl at {AFFINE_ROOT}")
sys.path[:0] = [str(ROOT / "src"), str(AFFINE_ROOT / "src")]
