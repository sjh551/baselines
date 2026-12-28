"""Find the training project and the unmodified MAPPO baseline."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MAPPO = ROOT.parent / "affine_mappo"
for project in (ROOT.parents[1] / "affine_rl", MAPPO, ROOT):
    src = project / "src"
    if not src.is_dir():
        raise FileNotFoundError(f"Missing source tree: {src}")
    sys.path.insert(0, str(src))
