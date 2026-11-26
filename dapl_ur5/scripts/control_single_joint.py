#!/usr/bin/env python3
"""Control exactly one UR5 joint relative to the current measured state.

The other five joint targets are copied verbatim from the current RTDE reading.
Default mode is dry-run. Hardware motion requires remote-control mode,
``--execute``, and the exact confirmation phrase.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from guarded_motion_test import CONFIRMATION, dashboard_status, load_config, validate_status


MAX_DELTA_DEGREES = 5.0
ARRIVAL_TOLERANCE_RAD = 0.002
UNCHANGED_TOLERANCE_RAD = 0.002


def make_single_joint_target(
    current_q: Sequence[float], joint_number: int, delta_degrees: float
) -> list[float]:
    if len(current_q) != 6:
        raise ValueError("expected exactly six current joint positions")
    if joint_number not in range(1, 7):
        raise ValueError("joint number must be from 1 to 6")
    if not math.isfinite(delta_degrees) or not 0.1 <= abs(delta_degrees) <= MAX_DELTA_DEGREES:
        raise ValueError(f"delta must be between 0.1 and {MAX_DELTA_DEGREES} degrees")
    target = [float(value) for value in current_q]
    target[joint_number - 1] += math.radians(delta_degrees)
    return target


def verify_single_joint_result(
    origin: Sequence[float],
    target: Sequence[float],
    measured: Sequence[float],
    joint_number: int,
) -> dict[str, float | bool]:
    if not (len(origin) == len(target) == len(measured) == 6):
        raise ValueError("origin, target, and measured vectors must all contain six joints")
    selected = joint_number - 1
    selected_error = abs(float(measured[selected]) - float(target[selected]))
    other_errors = [
        abs(float(measured[index]) - float(origin[index]))
        for index in range(6)
        if index != selected
    ]
    other_max_error = max(other_errors, default=0.0)
    return {
        "selected_joint_arrived": selected_error <= ARRIVAL_TOLERANCE_RAD,
        "other_joints_unchanged": other_max_error <= UNCHANGED_TOLERANCE_RAD,
        "selected_joint_error_rad": selected_error,
        "other_joints_max_error_rad": other_max_error,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Move one UR5 joint while preserving the other five joint targets"
    )
    parser.add_argument("--joint", type=int, required=True, choices=range(1, 7))
    parser.add_argument("--delta-degrees", type=float, required=True)
    parser.add_argument("--speed", type=float, default=0.05, help="maximum 0.10 rad/s")
    parser.add_argument("--acceleration", type=float, default=0.05, help="maximum 0.10 rad/s^2")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.001 <= args.speed <= 0.10:
        raise SystemExit("--speed must be between 0.001 and 0.10 rad/s")
    if not 0.001 <= args.acceleration <= 0.10:
        raise SystemExit("--acceleration must be between 0.001 and 0.10 rad/s^2")

    try:
        import rtde_receive
    except ImportError as exc:
        raise SystemExit("run this script in the dipn_real environment") from exc

    config = load_config()
    ip = config["robot"]["ip"]
    receiver = rtde_receive.RTDEReceiveInterface(ip)
    controller = None
    origin: list[float] | None = None
    try:
        origin = list(receiver.getActualQ())
        qd = list(receiver.getActualQd())
        dashboard = dashboard_status(ip)
        # Reading and planning remain available in Local mode. Motion never does.
        validate_status(config, dashboard, origin, qd, require_remote=args.execute)
        target = make_single_joint_target(origin, args.joint, args.delta_degrees)

        unchanged_targets = all(
            target[index] == origin[index]
            for index in range(6)
            if index != args.joint - 1
        )
        plan: dict[str, Any] = {
            "mode": "EXECUTE" if args.execute else "DRY_RUN",
            "ip": ip,
            "remote_control": dashboard.get("is in remote control", "").strip().lower() == "true",
            "selected_joint": args.joint,
            "delta_degrees": args.delta_degrees,
            "current_q_rad": origin,
            "current_q_degrees": [math.degrees(value) for value in origin],
            "target_q_rad": target,
            "target_q_degrees": [math.degrees(value) for value in target],
            "other_five_targets_copied_exactly": unchanged_targets,
            "speed_rad_s": args.speed,
            "acceleration_rad_s2": args.acceleration,
        }
        print(json.dumps(plan, indent=2))

        if not args.execute:
            print("DRY RUN ONLY: no control connection created and no motion sent")
            return 0
        if args.confirm != CONFIRMATION:
            raise SystemExit("execution refused: confirmation phrase is missing or incorrect")

        import rtde_control

        controller = rtde_control.RTDEControlInterface(ip)
        if not controller.moveJ(target, args.speed, args.acceleration):
            raise RuntimeError("moveJ did not report success")
        measured = list(receiver.getActualQ())
        verification = verify_single_joint_result(origin, target, measured, args.joint)
        verification["measured_q_rad"] = measured
        print(json.dumps(verification, indent=2))
        if not verification["selected_joint_arrived"]:
            raise RuntimeError("selected joint did not reach its target")
        if not verification["other_joints_unchanged"]:
            raise RuntimeError("one or more non-selected joints changed beyond tolerance")
        print("Single-joint motion verified; the other five joints remained unchanged")
        return 0
    finally:
        if controller is not None:
            try:
                controller.stopScript()
            except Exception:
                pass
            controller.disconnect()
        receiver.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())

