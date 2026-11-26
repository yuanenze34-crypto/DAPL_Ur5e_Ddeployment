"""Strict UR5 observation and action contracts.

UR5_ADAPTATION: DAPL reports 14 robot-state and 7 previous-action entries for
the seven-axis Franka. A six-axis UR arm instead uses 12 robot-state and 6
previous-action entries. No truncation or padding is accepted here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


UR5_DOF = 6
ROBOT_STATE_DIM = 2 * UR5_DOF
HAND_STATE_DIM = 9
GOAL_POSE_DIM = 9


def _vector(name: str, value: ArrayLike, size: int) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value")
    return array.copy()


@dataclass(frozen=True)
class JointResidualAction:
    """A six-joint residual position command in radians."""

    delta_q: NDArray[np.float64]

    def __init__(self, delta_q: ArrayLike) -> None:
        object.__setattr__(self, "delta_q", _vector("delta_q", delta_q, UR5_DOF))


@dataclass(frozen=True)
class UR5Observation:
    """Robot-dependent portion of a future DAPL-style observation."""

    joint_position: NDArray[np.float64]
    joint_velocity: NDArray[np.float64]
    hand_state: NDArray[np.float64]
    relative_goal_pose: NDArray[np.float64]
    previous_action: NDArray[np.float64]

    def __init__(
        self,
        joint_position: ArrayLike,
        joint_velocity: ArrayLike,
        hand_state: ArrayLike,
        relative_goal_pose: ArrayLike,
        previous_action: ArrayLike,
    ) -> None:
        object.__setattr__(self, "joint_position", _vector("joint_position", joint_position, UR5_DOF))
        object.__setattr__(self, "joint_velocity", _vector("joint_velocity", joint_velocity, UR5_DOF))
        object.__setattr__(self, "hand_state", _vector("hand_state", hand_state, HAND_STATE_DIM))
        object.__setattr__(self, "relative_goal_pose", _vector("relative_goal_pose", relative_goal_pose, GOAL_POSE_DIM))
        object.__setattr__(self, "previous_action", _vector("previous_action", previous_action, UR5_DOF))

    @property
    def robot_state(self) -> NDArray[np.float64]:
        return np.concatenate((self.joint_position, self.joint_velocity))

    @property
    def policy_state(self) -> NDArray[np.float64]:
        """State excluding point-cloud/dynamics features and sim-only physics."""
        return np.concatenate(
            (self.hand_state, self.robot_state, self.relative_goal_pose, self.previous_action)
        )

