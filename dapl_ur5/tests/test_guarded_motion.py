import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "guarded_motion_test.py"
SPEC = importlib.util.spec_from_file_location("guarded_motion_test", SCRIPT)
guarded = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(guarded)


def test_accepts_verified_stationary_ur5():
    config = {"robot": {"model": "UR5", "serial_number": "123"}}
    dashboard = {
        "get robot model": "UR5",
        "get serial number": "123",
        "robotmode": "Robotmode: RUNNING",
        "safetymode": "Safetymode: NORMAL",
        "is in remote control": "true",
    }
    guarded.validate_status(config, dashboard, [0.0] * 6, [0.0] * 6)


def test_rejects_moving_or_wrong_robot():
    config = {"robot": {"model": "UR5", "serial_number": "123"}}
    dashboard = {
        "get robot model": "UR5e",
        "get serial number": "123",
        "robotmode": "Robotmode: RUNNING",
        "safetymode": "Safetymode: NORMAL",
        "is in remote control": "true",
    }
    with pytest.raises(RuntimeError, match="model"):
        guarded.validate_status(config, dashboard, [0.0] * 6, [0.0] * 6)

    dashboard["get robot model"] = "UR5"
    with pytest.raises(RuntimeError, match="stationary"):
        guarded.validate_status(config, dashboard, [0.0] * 6, [0.0, 0.0, 0.0, 0.0, 0.0, 0.01])


def test_rejects_local_control_mode():
    config = {"robot": {"model": "UR5", "serial_number": "123"}}
    dashboard = {
        "get robot model": "UR5",
        "get serial number": "123",
        "robotmode": "Robotmode: RUNNING",
        "safetymode": "Safetymode: NORMAL",
        "is in remote control": "false",
    }
    with pytest.raises(RuntimeError, match="remote-control"):
        guarded.validate_status(config, dashboard, [0.0] * 6, [0.0] * 6)


def test_read_only_validation_allows_local_control_mode():
    config = {"robot": {"model": "UR5", "serial_number": "TEST_ROBOT_SERIAL"}}
    dashboard = {
        "get robot model": "UR5",
        "get serial number": "TEST_ROBOT_SERIAL",
        "robotmode": "Robotmode: RUNNING",
        "safetymode": "Safetymode: NORMAL",
        "is in remote control": "false",
    }
    guarded.validate_status(
        config,
        dashboard,
        [0.0] * 6,
        [0.0] * 6,
        require_remote=False,
    )

