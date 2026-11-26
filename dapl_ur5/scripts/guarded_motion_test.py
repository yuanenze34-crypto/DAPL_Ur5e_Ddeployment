#!/usr/bin/env python3
"""Minimal, reversible UR5 wrist-joint motion test.

Default mode is dry-run. Actual motion requires ``--execute`` and an exact
confirmation phrase. This is hardware bring-up, not DAPL behavior.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "lab_ur5.json"
CONFIRMATION = "WORKSPACE_CLEAR_ESTOP_READY"


def load_config() -> dict[str, Any]:
    with CONFIG.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dashboard_status(ip: str, timeout: float = 3.0) -> dict[str, str]:
    commands = (
        "is in remote control",
        "robotmode",
        "safetymode",
        "programState",
        "get robot model",
        "get serial number",
    )
    result: dict[str, str] = {}
    with socket.create_connection((ip, 29999), timeout=timeout) as connection:
        stream = connection.makefile("rwb", buffering=0)
        result["greeting"] = stream.readline().decode("utf-8", "replace").strip()
        for command in commands:
            stream.write((command + "\n").encode("ascii"))
            result[command] = stream.readline().decode("utf-8", "replace").strip()
        stream.write(b"quit\n")
        stream.readline()
    return result


def validate_status(
    config: dict[str, Any],
    dashboard: dict[str, str],
    q: list[float],
    qd: list[float],
    *,
    require_remote: bool = True,
) -> None:
    expected = config["robot"]
    if dashboard.get("get robot model") != expected["model"]:
        raise RuntimeError("robot model does not match the verified configuration")
    if dashboard.get("get serial number") != expected["serial_number"]:
        raise RuntimeError("robot serial number does not match the verified configuration")
    if "RUNNING" not in dashboard.get("robotmode", ""):
        raise RuntimeError("robot is not in RUNNING mode")
    if "NORMAL" not in dashboard.get("safetymode", ""):
        raise RuntimeError("robot safety mode is not NORMAL")
    if require_remote and dashboard.get("is in remote control", "").strip().lower() != "true":
        raise RuntimeError("robot controller is not in remote-control mode")
    if len(q) != 6 or len(qd) != 6:
        raise RuntimeError("expected exactly six UR5 joints")
    if not all(math.isfinite(value) for value in q + qd):
        raise RuntimeError("robot state contains a non-finite value")
    if max(abs(value) for value in qd) > 1e-3:
        raise RuntimeError("robot is not stationary")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guarded UR5 joint-6 motion test")
    parser.add_argument("--degrees", type=float, default=1.0, help="wrist-3 displacement; maximum 2 degrees")
    parser.add_argument("--speed", type=float, default=0.05, help="joint speed in rad/s; maximum 0.10")
    parser.add_argument("--acceleration", type=float, default=0.05, help="joint acceleration in rad/s^2; maximum 0.10")
    parser.add_argument("--hold", type=float, default=1.0, help="seconds before returning; maximum 3")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm", default="", help="must equal the documented confirmation phrase")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.1 <= abs(args.degrees) <= 2.0:
        raise SystemExit("--degrees must be between 0.1 and 2.0")
    if not 0.001 <= args.speed <= 0.10:
        raise SystemExit("--speed must be between 0.001 and 0.10 rad/s")
    if not 0.001 <= args.acceleration <= 0.10:
        raise SystemExit("--acceleration must be between 0.001 and 0.10 rad/s^2")
    if not 0.0 <= args.hold <= 3.0:
        raise SystemExit("--hold must be between 0 and 3 seconds")

    try:
        import rtde_receive
    except ImportError as exc:
        raise SystemExit("run this script in the dipn_real environment") from exc

    config = load_config()
    ip = config["robot"]["ip"]
    receiver = rtde_receive.RTDEReceiveInterface(ip)
    controller = None
    origin: list[float] | None = None
    moved = False
    try:
        origin = list(receiver.getActualQ())
        qd = list(receiver.getActualQd())
        dashboard = dashboard_status(ip)
        validate_status(config, dashboard, origin, qd)
        target = origin.copy()
        target[5] += math.radians(args.degrees)
        print(json.dumps({
            "mode": "EXECUTE" if args.execute else "DRY_RUN",
            "ip": ip,
            "joint": 6,
            "origin_rad": origin,
            "target_rad": target,
            "delta_degrees": args.degrees,
            "speed_rad_s": args.speed,
            "acceleration_rad_s2": args.acceleration,
            "will_return_to_origin": True,
        }, indent=2))

        if not args.execute:
            print("DRY RUN ONLY: no control connection created and no motion sent")
            return 0
        if args.confirm != CONFIRMATION:
            raise SystemExit("execution refused: confirmation phrase is missing or incorrect")

        import rtde_control

        controller = rtde_control.RTDEControlInterface(ip)
        if not controller.moveJ(target, args.speed, args.acceleration):
            raise RuntimeError("outbound wrist motion did not report success")
        moved = True
        measured_target = list(receiver.getActualQ())
        target_error = max(abs(actual - desired) for actual, desired in zip(measured_target, target))
        if target_error > 0.002:
            raise RuntimeError(
                "controller returned success but measured target error is "
                f"{target_error:.6f} rad"
            )
        print(json.dumps({
            "target_reached": True,
            "measured_target_rad": measured_target,
            "target_max_error_rad": target_error,
        }, indent=2))
        time.sleep(args.hold)
        if not controller.moveJ(origin, args.speed, args.acceleration):
            raise RuntimeError("return motion did not report success")
        measured_return = list(receiver.getActualQ())
        return_error = max(abs(actual - desired) for actual, desired in zip(measured_return, origin))
        if return_error > 0.002:
            raise RuntimeError(f"measured return error is {return_error:.6f} rad")
        moved = False
        print(json.dumps({
            "returned_to_origin": True,
            "measured_return_rad": measured_return,
            "return_max_error_rad": return_error,
        }, indent=2))
        print("Motion test verified at target and at the original joint pose")
        return 0
    finally:
        if controller is not None:
            if moved and origin is not None:
                try:
                    controller.moveJ(origin, args.speed, args.acceleration)
                except Exception:
                    pass
            try:
                controller.stopScript()
            except Exception:
                pass
            controller.disconnect()
        receiver.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())

