#!/usr/bin/env python3
"""Activate, close, and verify the lab Robotiq gripper once.

This program talks only to the Robotiq socket service. It does not create an
RTDE control connection and cannot command any UR5 arm joint.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ur_tools"))

from ur_tools.ur_control.robotiq_gripper import RobotiqGripper


ROBOT_IP = "127.0.0.1"
GRIPPER_PORT = 63352
CLOSE_POSITION = 255
LOW_SPEED = 64
LOW_FORCE = 20


def wait_until(gripper: RobotiqGripper, predicate, timeout: float, description: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise TimeoutError(f"timed out waiting for {description}")


def activate_without_calibration(gripper: RobotiqGripper) -> None:
    if gripper.is_active():
        return
    if not gripper._set_var(gripper.ACT, 0):
        raise RuntimeError("gripper did not acknowledge reset")
    if not gripper._set_var(gripper.ATR, 0):
        raise RuntimeError("gripper did not acknowledge auto-release reset")
    wait_until(
        gripper,
        lambda: gripper._get_var(gripper.ACT) == 0
        and gripper._get_var(gripper.STA) == 0,
        3.0,
        "gripper reset",
    )
    if not gripper._set_var(gripper.ACT, 1):
        raise RuntimeError("gripper did not acknowledge activation")
    wait_until(
        gripper,
        lambda: gripper._get_var(gripper.ACT) == 1
        and gripper._get_var(gripper.STA) == 3,
        8.0,
        "gripper activation",
    )


def main() -> int:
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
            CLOSE_POSITION,
            speed=LOW_SPEED,
            force=LOW_FORCE,
        )
        if not acknowledged:
            raise RuntimeError("gripper did not acknowledge the close command")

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

        wait_until(gripper, movement_finished, 10.0, "gripper close motion")
        result = {
            "hardware_command": "CLOSE",
            "robot_ip": ROBOT_IP,
            "arm_joint_command_sent": False,
            "speed": LOW_SPEED,
            "force": LOW_FORCE,
            "before": before,
            "after": final,
            "closed_to_limit": final["position"] >= CLOSE_POSITION - 5,
            "stopped_on_object": final["object_status"] in (1, 2),
        }
        print(json.dumps(result, indent=2))
        return 0
    finally:
        gripper.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
