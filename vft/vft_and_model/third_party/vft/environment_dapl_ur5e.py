#!/usr/bin/env python3
"""Single entry point for the DAPL-to-UR5/UR5e environment adaptation.

This file is intentionally separate from ``environment_real.py``. It exposes
the complete DAPL robot-environment API implemented during UR adaptation while
keeping the tested implementation in ``dapl_ur5/src`` as the single source of
truth.

Provenance
----------
PAPER_SPEC
    DAPL point-cloud, proprioception, goal, residual-action, action-scale, and
    Cartesian-clipping contracts.
UR5_ADAPTATION
    Six joint positions, six joint velocities, six residual actions, and a
    strict six-by-six UR Jacobian.
BASELINE_ONLY
    The optional UR RTDE ``servoJ`` backend. It is not the impedance controller
    used by the DAPL paper and must not be presented as a complete reproduction.

Import this file instead of modifying the historical VFT environment::

    from environment_dapl_ur5e import (
        DAPLUR5eConfig,
        DAPLUR5eEnvironment,
        URRTDEServoJBackend,
    )

Hardware execution remains disabled unless the environment configuration,
verified joint limits, and per-step confirmation are all supplied explicitly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _find_research_arm_root() -> Path:
    current = Path(__file__).resolve().parent
    for candidate in (current, *current.parents):
        source = candidate / "dapl_ur5" / "src" / "dapl_ur5"
        if source.is_dir():
            return candidate
    raise ImportError("could not locate dapl_ur5/src from environment_dapl_ur5e.py")


RESEARCH_ARM_ROOT = _find_research_arm_root()
DAPL_SOURCE_ROOT = RESEARCH_ARM_ROOT / "dapl_ur5" / "src"
LAB_CONFIG_PATH = RESEARCH_ARM_ROOT / "dapl_ur5" / "config" / "lab_ur5.json"

if str(DAPL_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(DAPL_SOURCE_ROOT))

from dapl_ur5.environment_ur5e import (  # noqa: E402
    DAPLUR5eConfig,
    DAPLUR5eEnvironment,
    DAPLUR5eObservation,
    END_EFFECTOR_POINT_COUNT,
    ENVIRONMENT_POINT_COUNT,
    JacobianProvider,
    JointPositionActuator,
    PHYSICS_PARAMETER_DIM,
    OBJECT_POINT_COUNT,
    POINT_FEATURE_DIM,
    SCENE_POINT_COUNT,
    UR5eActionPlan,
    UR5eStepResult,
    URRTDEServoJBackend,
    relative_goal_pose_9,
    rotation_6d,
    rotation_matrix_from_rotvec,
    tcp_pose_to_hand_state,
)


EnvironmentDAPLUR5e = DAPLUR5eEnvironment


def load_lab_configuration() -> dict:
    """Load the verified robot manifest without opening a hardware connection."""
    with LAB_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def adaptation_status() -> dict:
    """Return a non-motion manifest suitable for setup diagnostics."""
    manifest = load_lab_configuration()
    environment = manifest["dapl_ur5e_environment"]
    return {
        "entry_point": str(Path(__file__).resolve()),
        "implementation": str(
            DAPL_SOURCE_ROOT / "dapl_ur5" / "environment_ur5e.py"
        ),
        "robot": manifest["robot"],
        "dimensions": {
            "object_point_cloud": [OBJECT_POINT_COUNT, POINT_FEATURE_DIM],
            "environment_point_cloud": [ENVIRONMENT_POINT_COUNT, POINT_FEATURE_DIM],
            "end_effector_point_cloud": [END_EFFECTOR_POINT_COUNT, POINT_FEATURE_DIM],
            "physics_parameters": PHYSICS_PARAMETER_DIM,
            "hand_state": environment["hand_state_dimension"],
            "robot_state": environment["robot_state_dimension"],
            "relative_goal": environment["relative_goal_dimension"],
            "action": environment["action_dimension"],
        },
        "action_scale_rad": environment["action_scale_rad"],
        "paper_controller": environment["paper_controller"],
        "available_controller": environment["available_controller"],
        "motion_enabled": bool(
            manifest["safety"]["motion_enabled"]
            and environment["execution_enabled"]
        ),
        "missing_hardware_bounds": [
            name
            for name in (
                "max_translation_m",
                "max_rotation_rad",
                "joint_lower_rad",
                "joint_upper_rad",
            )
            if environment[name] is None
        ],
        "complete_dapl_reproduction": False,
    }


def main() -> int:
    """Print adaptation status only; never connect to or move the robot."""
    print(json.dumps(adaptation_status(), indent=2))
    return 0


__all__ = [
    "DAPLUR5eConfig",
    "DAPLUR5eEnvironment",
    "DAPLUR5eObservation",
    "END_EFFECTOR_POINT_COUNT",
    "ENVIRONMENT_POINT_COUNT",
    "EnvironmentDAPLUR5e",
    "JacobianProvider",
    "JointPositionActuator",
    "PHYSICS_PARAMETER_DIM",
    "OBJECT_POINT_COUNT",
    "POINT_FEATURE_DIM",
    "SCENE_POINT_COUNT",
    "UR5eActionPlan",
    "UR5eStepResult",
    "URRTDEServoJBackend",
    "adaptation_status",
    "load_lab_configuration",
    "relative_goal_pose_9",
    "rotation_6d",
    "rotation_matrix_from_rotvec",
    "tcp_pose_to_hand_state",
]


if __name__ == "__main__":
    raise SystemExit(main())
