#!/usr/bin/env python3
"""Run the isolated, read-only host probe from a source checkout."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dapl_ur5.host_probe import main


if __name__ == "__main__":
    main()

