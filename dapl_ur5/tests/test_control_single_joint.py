import importlib.util
import math
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "control_single_joint.py"
SPEC = importlib.util.spec_from_file_location("control_single_joint", SCRIPT)
control = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(control)


def test_only_selected_joint_target_changes():
    origin = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    target = control.make_single_joint_target(origin, 4, 2.0)
    assert target[:3] == origin[:3]
    assert target[4:] == origin[4:]
    assert target[3] == pytest.approx(origin[3] + math.radians(2.0))


def test_result_verifies_other_joints_unchanged():
    origin = [0.0] * 6
    target = control.make_single_joint_target(origin, 6, 1.0)
    result = control.verify_single_joint_result(origin, target, target, 6)
    assert result["selected_joint_arrived"]
    assert result["other_joints_unchanged"]


def test_result_rejects_non_selected_joint_motion():
    origin = [0.0] * 6
    target = control.make_single_joint_target(origin, 6, 1.0)
    measured = target.copy()
    measured[0] = 0.01
    result = control.verify_single_joint_result(origin, target, measured, 6)
    assert not result["other_joints_unchanged"]


def test_rejects_invalid_joint_or_large_delta():
    with pytest.raises(ValueError, match="joint number"):
        control.make_single_joint_target([0.0] * 6, 7, 1.0)
    with pytest.raises(ValueError, match="delta"):
        control.make_single_joint_target([0.0] * 6, 1, 10.0)

