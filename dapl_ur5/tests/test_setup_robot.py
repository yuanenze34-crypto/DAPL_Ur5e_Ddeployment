import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_robot.py"
SPEC = importlib.util.spec_from_file_location("setup_robot", SCRIPT)
setup_robot = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(setup_robot)


def test_all_motion_gates_must_be_true():
    safety = {name: True for name in setup_robot.MOTION_GATES}
    assert setup_robot.motion_gate_report(safety)["ready"]
    safety["tcp_verified"] = False
    assert not setup_robot.motion_gate_report(safety)["ready"]


def test_current_calibration_matrix_is_structurally_valid():
    result = setup_robot.calibration_check(
        "ur_tools/ur_tools/camera/cam2base_pose.txt"
    )
    assert result["ok"]
    assert abs(result["rotation_determinant"] - 1.0) < 1e-5


def test_dashboard_identity_requires_model_serial_and_normal_safety():
    config = {"robot": {"model": "UR5", "serial_number": "123"}}
    dashboard = {
        "get robot model": "UR5",
        "get serial number": "123",
        "safetymode": "Safetymode: NORMAL",
    }
    assert setup_robot.dashboard_matches(config, dashboard)
    dashboard["get robot model"] = "UR5e"
    assert not setup_robot.dashboard_matches(config, dashboard)

