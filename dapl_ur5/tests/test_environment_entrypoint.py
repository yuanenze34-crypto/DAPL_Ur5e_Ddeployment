import importlib.util
from pathlib import Path


ENTRYPOINT = (
    Path(__file__).resolve().parents[2]
    / "vft"
    / "vft_and_model"
    / "third_party"
    / "vft"
    / "environment_dapl_ur5e.py"
)
SPEC = importlib.util.spec_from_file_location("environment_dapl_ur5e", ENTRYPOINT)
entrypoint = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(entrypoint)


def test_entrypoint_exports_complete_environment_api():
    assert entrypoint.EnvironmentDAPLUR5e is entrypoint.DAPLUR5eEnvironment
    assert entrypoint.OBJECT_POINT_COUNT == 512
    assert entrypoint.ENVIRONMENT_POINT_COUNT == 512
    assert entrypoint.END_EFFECTOR_POINT_COUNT == 256
    assert entrypoint.POINT_FEATURE_DIM == 7


def test_entrypoint_status_is_read_only_and_reports_missing_gates():
    status = entrypoint.adaptation_status()
    assert not status["motion_enabled"]
    assert not status["complete_dapl_reproduction"]
    assert status["dimensions"]["action"] == 6
    assert status["dimensions"]["robot_state"] == 12
    assert "joint_lower_rad" in status["missing_hardware_bounds"]
