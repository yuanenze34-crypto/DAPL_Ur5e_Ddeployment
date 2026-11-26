#!/usr/bin/env python3
"""Print blockers for the paper-derived UR5e training configuration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dapl_ur5.training_config import evaluate_training_readiness, load_training_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "ur5e_dapl_training.json")
    args = parser.parse_args()
    config = load_training_config(args.config)
    report = evaluate_training_readiness(config, ROOT.parent)
    print(json.dumps(report.as_dict(), indent=2))
    return 0 if report.ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
