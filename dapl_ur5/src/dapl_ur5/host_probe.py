"""Read-only environment probe with no robot motion or file mutation."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _command(args: list[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=10, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def collect_host_report(path: Path | None = None) -> dict[str, Any]:
    target = (path or Path.cwd()).resolve()
    usage = shutil.disk_usage(target)
    packages = {
        name: importlib.util.find_spec(module) is not None
        for name, module in {
            "numpy": "numpy",
            "torch": "torch",
            "pyrealsense2": "pyrealsense2",
            "ur_rtde_control": "rtde_control",
            "ur_rtde_receive": "rtde_receive",
            "isaaclab": "isaaclab",
        }.items()
    }
    return {
        "probe_kind": "read_only",
        "platform": platform.platform(),
        "python": {"version": sys.version, "executable": sys.executable},
        "disk": {"path": str(target), "total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free},
        "packages": packages,
        "nvidia_smi": _command(["nvidia-smi"]),
        "realsense_cli_present": shutil.which("rs-enumerate-devices") is not None,
        "rtde_ip_configured": bool(os.environ.get("DAPL_UR5_ROBOT_IP")),
    }


def main() -> None:
    print(json.dumps(collect_host_report(), indent=2, sort_keys=True))

