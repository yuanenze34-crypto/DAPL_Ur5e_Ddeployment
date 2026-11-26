#!/usr/bin/env python3
"""Move the lab Robotiq gripper to a verified raw position."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from close_gripper_once import (
    GRIPPER_PORT,
    LOW_FORCE,
    LOW_SPEED,
    ROBOT_IP,
    RobotiqGripper,
    activate_without_calibration,
    wait_until,
)


SAFE_MIN_POSITION = 30
SAFE_MAX_POSITION = 227


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Set the physical Robotiq gripper position")
    parser.add_argument("--position", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not SAFE_MIN_POSITION <= args.position <= SAFE_MAX_POSITION:
        raise SystemExit(
            f"position must be within the measured lab range "
            f"[{SAFE_MIN_POSITION}, {SAFE_MAX_POSITION}]"
        )

    gripper = RobotiqGripper(ROBOT_IP, GRIPPER_PORT)
    gripper.connect(socket_timeout=1.0)
    try:
        before = {
            "active": gripper.is_active(),
            "fault": gripper._get_var(gripper.FLT),
            "position": gripper.get_current_position(),
        }
        if before["fault"] != 0:
            raise RuntimeError(f"gripper has fault code {before['fault']}")

        activate_without_calibration(gripper)
        acknowledged, requested = gripper.move(
            args.position,
            speed=LOW_SPEED,
            force=LOW_FORCE,
        )
        if not acknowledged:
            raise RuntimeError("gripper did not acknowledge the position command")

        final: dict[str, int] = {}

        def movement_finished() -> bool:
            final.update(
                requested=gripper._get_var(gripper.PRE),
                position=gripper.get_current_position(),
                object_status=gripper._get_var(gripper.OBJ),
                fault=gripper._get_var(gripper.FLT),
            )
            if final["fault"] != 0:
                raise RuntimeError(f"gripper reported fault code {final['fault']}")
            return final["requested"] == requested and final["object_status"] != 0

        wait_until(gripper, movement_finished, 10.0, "gripper position motion")
        result = {
            "hardware_command": "SET_POSITION",
            "robot_ip": ROBOT_IP,
            "arm_joint_command_sent": False,
            "speed": LOW_SPEED,
            "force": LOW_FORCE,
            "before": before,
            "after": final,
            "position_error": abs(final["position"] - requested),
            "target_reached": abs(final["position"] - requested) <= 5,
        }
        print(json.dumps(result, indent=2))
        if not result["target_reached"]:
            raise RuntimeError("gripper stopped before reaching the requested position")
        return 0
    finally:
        gripper.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
