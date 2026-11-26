#!/usr/bin/env python3
"""Bring-up checker for the laboratory UR5 without commanding motion.

This program configures no controller state. It verifies the selected local
Python environment, network endpoints, Dashboard identity, RTDE receive path,
camera availability, calibration matrix, and explicit motion-safety gates.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DEFAULT_CONFIG = ROOT / "config" / "lab_ur5.json"
DEFAULT_REPORT = ROOT / "runtime" / "setup_report.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from robot_status import dashboard_query, rtde_snapshot


REQUIRED_MODULES = ("numpy", "rtde_receive", "rtde_control", "pyrealsense2")
MOTION_GATES = (
    "motion_enabled",
    "tcp_verified",
    "payload_verified",
    "workspace_verified",
    "joint_limits_verified",
    "emergency_stop_procedure_verified",
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def module_checks() -> dict[str, bool]:
    return {name: importlib.util.find_spec(name) is not None for name in REQUIRED_MODULES}


def port_open(ip: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def camera_devices() -> list[dict[str, str]]:
    try:
        import pyrealsense2 as rs
    except ImportError:
        return []

    devices: list[dict[str, str]] = []
    for device in rs.context().query_devices():
        item: dict[str, str] = {}
        for key, info in (
            ("name", rs.camera_info.name),
            ("serial", rs.camera_info.serial_number),
            ("firmware", rs.camera_info.firmware_version),
        ):
            try:
                item[key] = device.get_info(info)
            except RuntimeError:
                item[key] = "unknown"
        devices.append(item)
    return devices


def calibration_check(relative_path: str | None) -> dict[str, Any]:
    if not relative_path:
        return {"ok": False, "error": "no calibration file selected"}
    path = REPO_ROOT / relative_path
    if not path.is_file():
        return {"ok": False, "path": str(path), "error": "file does not exist"}
    try:
        import numpy as np

        matrix = np.loadtxt(path)
        if matrix.shape != (4, 4):
            raise ValueError("matrix is not 4x4")
        rotation = matrix[:3, :3]
        orthogonality_error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
        determinant = float(np.linalg.det(rotation))
        last_row_error = float(np.max(np.abs(matrix[3] - np.array([0.0, 0.0, 0.0, 1.0]))))
        finite = bool(np.all(np.isfinite(matrix)))
        structurally_valid = (
            finite
            and orthogonality_error < 1e-5
            and abs(determinant - 1.0) < 1e-5
            and last_row_error < 1e-8
        )
        return {
            "ok": structurally_valid,
            "path": str(path),
            "rotation_orthogonality_max_error": orthogonality_error,
            "rotation_determinant": determinant,
            "last_row_max_error": last_row_error,
            "note": "structural validation only; not a reprojection/physical accuracy check",
        }
    except Exception as exc:
        return {"ok": False, "path": str(path), "error": str(exc)}


def dashboard_matches(config: dict[str, Any], dashboard: dict[str, str]) -> bool:
    expected = config["robot"]
    return (
        dashboard.get("get robot model") == expected["model"]
        and dashboard.get("get serial number") == expected["serial_number"]
        and "NORMAL" in dashboard.get("safetymode", "")
    )


def motion_gate_report(safety: dict[str, Any]) -> dict[str, Any]:
    gates = {name: bool(safety.get(name, False)) for name in MOTION_GATES}
    return {"gates": gates, "ready": all(gates.values())}


def build_report(config: dict[str, Any], include_rtde: bool = True) -> dict[str, Any]:
    ip = config["robot"]["ip"]
    network = config["network"]
    modules = module_checks()
    ports = {
        "dashboard": port_open(ip, int(network["dashboard_port"])),
        "rtde_receive": port_open(ip, int(network["rtde_receive_port"])),
        "gripper": port_open(ip, int(network["gripper_port"])),
    }

    dashboard: dict[str, str] | dict[str, Any]
    try:
        dashboard = dashboard_query(ip, int(network["dashboard_port"]))
    except OSError as exc:
        dashboard = {"error": str(exc)}

    rtde: dict[str, Any]
    if include_rtde and modules.get("rtde_receive") and ports["rtde_receive"]:
        try:
            rtde = rtde_snapshot(ip)
        except Exception as exc:
            rtde = {"error": str(exc)}
    else:
        rtde = {"skipped": True}

    selected_calibration = config.get("calibration", {}).get("selected_by_existing_code")
    cameras = camera_devices() if modules.get("pyrealsense2") else []
    calibration = calibration_check(selected_calibration)
    motion = motion_gate_report(config.get("safety", {}))
    dashboard_ok = "error" not in dashboard and dashboard_matches(config, dashboard)  # type: ignore[arg-type]
    stationary = False
    if "actual_qd_rad_s" in rtde and "actual_tcp_speed" in rtde:
        joint_speed = max(abs(float(value)) for value in rtde["actual_qd_rad_s"])
        tcp_speed = max(abs(float(value)) for value in rtde["actual_tcp_speed"])
        stationary = math.isfinite(joint_speed) and math.isfinite(tcp_speed) and joint_speed < 1e-4 and tcp_speed < 1e-4

    read_only_ready = (
        all(modules.values())
        and ports["dashboard"]
        and ports["rtde_receive"]
        and dashboard_ok
        and "error" not in rtde
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "READ_ONLY_SETUP_NO_MOTION",
        "python": {"executable": sys.executable, "version": sys.version.split()[0]},
        "configured_robot": config["robot"],
        "modules": modules,
        "ports": ports,
        "dashboard": dashboard,
        "rtde_receive": rtde,
        "stationary": stationary,
        "realsense_devices": cameras,
        "calibration": calibration,
        "read_only_ready": read_only_ready,
        "motion": motion,
        "motion_ready": read_only_ready and motion["ready"] and bool(cameras) and bool(calibration.get("ok")),
    }


def print_summary(report: dict[str, Any]) -> None:
    print("UR5 setup summary")
    print("  robot:", report["configured_robot"]["model"], report["configured_robot"]["ip"])
    print("  python:", report["python"]["executable"], report["python"]["version"])
    print("  modules:", "OK" if all(report["modules"].values()) else "MISSING")
    print("  ports:", report["ports"])
    print("  identity/safety:", report["dashboard"].get("get robot model"), report["dashboard"].get("safetymode"))
    print("  stationary:", report["stationary"])
    print("  RealSense devices:", len(report["realsense_devices"]))
    print("  calibration matrix structure:", report["calibration"].get("ok", False))
    print("  read-only ready:", report["read_only_ready"])
    print("  motion ready:", report["motion_ready"])
    if not report["motion_ready"]:
        false_gates = [name for name, value in report["motion"]["gates"].items() if not value]
        print("  motion blocked by:", ", ".join(false_gates) or "camera/calibration/read-only checks")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safe laboratory UR5 setup checker")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--no-rtde", action="store_true", help="skip RTDE receive snapshot")
    parser.add_argument("--json", action="store_true", help="print full JSON report")
    parser.add_argument("--require-motion-ready", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(load_json(args.config), include_rtde=not args.no_rtde)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_summary(report)
        print("  report:", args.report)
    if args.require_motion_ready:
        return 0 if report["motion_ready"] else 2
    return 0 if report["read_only_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

