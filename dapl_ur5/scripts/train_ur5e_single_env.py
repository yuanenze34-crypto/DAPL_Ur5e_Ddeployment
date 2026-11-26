#!/usr/bin/env python3
"""Register the isolated UR5e task and delegate to Isaac Lab's RSL-RL trainer.

The upstream trainer is not modified.  This wrapper only adds the local task
registration before executing the pinned Isaac Lab v2.2.0 training script.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB_ROOT = PROJECT_ROOT / "vendor" / "IsaacLab"
TRAIN_SCRIPT = ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py"


def main() -> None:
    if not TRAIN_SCRIPT.is_file():
        raise FileNotFoundError(f"Pinned Isaac Lab trainer is missing: {TRAIN_SCRIPT}")

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(TRAIN_SCRIPT.parent))

    # Registration is intentionally light-weight; configuration is resolved
    # only after the upstream trainer has launched Isaac Sim.
    import dapl_ur5.isaaclab_tasks  # noqa: F401

    sys.argv[0] = str(TRAIN_SCRIPT)
    runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")


if __name__ == "__main__":
    main()
