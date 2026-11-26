#!/usr/bin/env python3
"""Read a UR controller's state without creating an RTDE control connection.

BASELINE_ONLY: this program never imports ``rtde_control`` and contains no
motion, I/O-register, gripper, unlock, power, brake, load, or play command.
Run it in an environment containing ``ur_rtde`` (currently ``dipn_real``).
"""

from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "lab_ur5.json"

READ_ONLY_DASHBOARD_COMMANDS = (
    "PolyscopeVersion",
    "robotmode",
    "safetymode",
    "get serial number",
    "get robot model",
    "get loaded program",
    "programState",
)


def dashboard_query(ip: str, port: int = 29999, timeout: float = 3.0) -> dict[str, str]:
    answers: dict[str, str] = {}
    with socket.create_connection((ip, port), timeout=timeout) as connection:
        stream = connection.makefile("rwb", buffering=0)
        answers["greeting"] = stream.readline().decode("utf-8", "replace").strip()
        for command in READ_ONLY_DASHBOARD_COMMANDS:
            stream.write((command + "\n").encode("ascii"))
            answers[command] = stream.readline().decode("utf-8", "replace").strip()
        stream.write(b"quit\n")
        answers["quit"] = stream.readline().decode("utf-8", "replace").strip()
    return answers


def rtde_snapshot(ip: str) -> dict[str, object]:
    try:
        import rtde_receive
    except ImportError as exc:
        raise SystemExit(
            "rtde_receive is unavailable. Run with "
            "/path/to/lab_user/miniforge3/envs/dipn_real/bin/python"
        ) from exc

    receiver = rtde_receive.RTDEReceiveInterface(ip)
    try:
        return {
            "actual_q_rad": list(receiver.getActualQ()),
            "actual_qd_rad_s": list(receiver.getActualQd()),
            "actual_tcp_pose_m_axis_angle": list(receiver.getActualTCPPose()),
            "actual_tcp_speed": list(receiver.getActualTCPSpeed()),
            "actual_tcp_force": list(receiver.getActualTCPForce()),
            "robot_mode_code": receiver.getRobotMode(),
            "safety_mode_code": receiver.getSafetyMode(),
            "runtime_state_code": receiver.getRuntimeState(),
        }
    finally:
        receiver.disconnect()


def load_config(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only UR robot status")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ip", help="override the configured robot IP")
    parser.add_argument("--dashboard-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    configured_ip = config["robot"]["ip"]  # type: ignore[index]
    ip = args.ip or configured_ip
    report: dict[str, object] = {
        "mode": "READ_ONLY_NO_MOTION",
        "ip": ip,
        "dashboard": dashboard_query(ip),
    }
    if not args.dashboard_only:
        report["rtde_receive"] = rtde_snapshot(ip)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

