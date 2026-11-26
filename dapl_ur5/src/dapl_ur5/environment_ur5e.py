"""DAPL paper contracts adapted to a six-axis UR5/UR5e.

PAPER_SPEC:
* scene points use ``(x, y, z, mass, vx, vy, vz)`` features;
* robot observations contain joint position, joint velocity, a 9-D hand state,
  a 9-D relative goal pose, and the previous joint residual;
* actions are joint-position residuals, scaled and Cartesian-clipped through a
  damped pseudoinverse before a compliant position controller executes them.

UR5_ADAPTATION:
* the 7-DoF Franka action/state becomes 6-DoF / 12-D for UR5/UR5e;
* a strict six-by-six Jacobian is required;
* all hardware bounds and joint limits are explicit configuration, never
  inferred from the paper.

The optional ``URRTDEServoJBackend`` is BASELINE_ONLY. UR ``servoJ`` is a
position-servo interface, not the impedance controller used by the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .contracts import (
    GOAL_POSE_DIM,
    HAND_STATE_DIM,
    JointResidualAction,
    UR5_DOF,
    UR5Observation,
    _vector,
)
from .rtde_adapter import RTDEReceiver, RTDESnapshot, SafeRTDEAdapter
from .safety import CartesianClipResult, clip_joint_residual_cartesian


OBJECT_POINT_COUNT = 512
ENVIRONMENT_POINT_COUNT = 512
# Backwards-compatible name used by the first isolated adaptation.  In the
# paper this count is specifically the environmental-obstacle cloud, not the
# complete scene (which also contains the target object and end effector).
SCENE_POINT_COUNT = ENVIRONMENT_POINT_COUNT
END_EFFECTOR_POINT_COUNT = 256
POINT_FEATURE_DIM = 7
PHYSICS_PARAMETER_DIM = 5


class JacobianProvider(Protocol):
    def jacobian(self, joint_position: NDArray[np.float64]) -> ArrayLike: ...


class JointPositionActuator(Protocol):
    controller_kind: str

    def command_joint_position(self, target_q: NDArray[np.float64]) -> bool: ...


def _matrix(name: str, value: ArrayLike, shape: tuple[int, int]) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value")
    return array.copy()


def rotation_matrix_from_rotvec(rotation_vector: ArrayLike) -> NDArray[np.float64]:
    """Convert an axis-angle rotation vector to a three-by-three matrix."""
    rotvec = _vector("rotation_vector", rotation_vector, 3)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = rotvec / angle
    x, y, z = axis
    skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def rotation_6d(rotation_matrix: ArrayLike) -> NDArray[np.float64]:
    """Return the first two rotation columns as a continuous 6-D encoding."""
    rotation = _matrix("rotation_matrix", rotation_matrix, (3, 3))
    return np.concatenate((rotation[:, 0], rotation[:, 1]))


def tcp_pose_to_hand_state(tcp_pose_axis_angle: ArrayLike) -> NDArray[np.float64]:
    pose = _vector("tcp_pose_axis_angle", tcp_pose_axis_angle, 6)
    return np.concatenate((pose[:3], rotation_6d(rotation_matrix_from_rotvec(pose[3:]))))


def relative_goal_pose_9(current_object_pose: ArrayLike, goal_object_pose: ArrayLike) -> NDArray[np.float64]:
    """Encode ``inv(T_current) @ T_goal`` as translation plus 6-D rotation."""
    current = _matrix("current_object_pose", current_object_pose, (4, 4))
    goal = _matrix("goal_object_pose", goal_object_pose, (4, 4))
    relative = np.linalg.inv(current) @ goal
    return np.concatenate((relative[:3, 3], rotation_6d(relative[:3, :3])))


@dataclass(frozen=True)
class DAPLUR5eConfig:
    """Deployment mapping; hardware-specific bounds must be measured on site."""

    max_translation_m: float
    max_rotation_rad: float
    action_scale_rad: float = 0.01
    damping: float = 1e-3
    motion_enabled: bool = False
    joint_lower_rad: tuple[float, ...] | None = None
    joint_upper_rad: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("max_translation_m", "max_rotation_rad", "action_scale_rad", "damping"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.action_scale_rad > 0.1:
            raise ValueError("action_scale_rad exceeds the paper curriculum maximum of 0.1 rad")
        if (self.joint_lower_rad is None) != (self.joint_upper_rad is None):
            raise ValueError("joint lower and upper limits must be supplied together")
        if self.joint_lower_rad is not None and self.joint_upper_rad is not None:
            lower = _vector("joint_lower_rad", self.joint_lower_rad, UR5_DOF)
            upper = _vector("joint_upper_rad", self.joint_upper_rad, UR5_DOF)
            if np.any(lower >= upper):
                raise ValueError("every lower joint limit must be below its upper limit")


@dataclass(frozen=True)
class DAPLUR5eObservation:
    object_point_cloud: NDArray[np.float64]
    environment_point_cloud: NDArray[np.float64]
    end_effector_point_cloud: NDArray[np.float64]
    physics_parameters: NDArray[np.float64]
    robot: UR5Observation

    def __init__(
        self,
        object_point_cloud: ArrayLike,
        environment_point_cloud: ArrayLike,
        end_effector_point_cloud: ArrayLike,
        physics_parameters: ArrayLike,
        robot: UR5Observation,
    ) -> None:
        object.__setattr__(
            self,
            "object_point_cloud",
            _matrix(
                "object_point_cloud",
                object_point_cloud,
                (OBJECT_POINT_COUNT, POINT_FEATURE_DIM),
            ),
        )
        object.__setattr__(
            self,
            "environment_point_cloud",
            _matrix(
                "environment_point_cloud",
                environment_point_cloud,
                (ENVIRONMENT_POINT_COUNT, POINT_FEATURE_DIM),
            ),
        )
        object.__setattr__(
            self,
            "end_effector_point_cloud",
            _matrix(
                "end_effector_point_cloud",
                end_effector_point_cloud,
                (END_EFFECTOR_POINT_COUNT, POINT_FEATURE_DIM),
            ),
        )
        object.__setattr__(
            self,
            "physics_parameters",
            _vector("physics_parameters", physics_parameters, PHYSICS_PARAMETER_DIM),
        )
        object.__setattr__(self, "robot", robot)

    def as_policy_inputs(self) -> dict[str, NDArray[np.float64]]:
        return {
            "object_point_cloud": self.object_point_cloud.copy(),
            "environment_point_cloud": self.environment_point_cloud.copy(),
            "end_effector_point_cloud": self.end_effector_point_cloud.copy(),
            "hand_state": self.robot.hand_state.copy(),
            "robot_state": self.robot.robot_state.copy(),
            "relative_goal_pose": self.robot.relative_goal_pose.copy(),
            "physics_parameters": self.physics_parameters.copy(),
            "previous_action": self.robot.previous_action.copy(),
        }


@dataclass(frozen=True)
class UR5eActionPlan:
    snapshot: RTDESnapshot
    normalized_action: NDArray[np.float64]
    normalized_action_was_clipped: bool
    scaled_action: NDArray[np.float64]
    cartesian_clip: CartesianClipResult
    target_q: NDArray[np.float64]


@dataclass(frozen=True)
class UR5eStepResult:
    plan: UR5eActionPlan
    executed: bool
    controller_kind: str | None


class DAPLUR5eEnvironment:
    """Robot-dependent DAPL environment boundary with motion off by default."""

    def __init__(
        self,
        receiver: RTDEReceiver,
        jacobian_provider: JacobianProvider,
        config: DAPLUR5eConfig,
        actuator: JointPositionActuator | None = None,
    ) -> None:
        self._adapter = SafeRTDEAdapter(receiver)
        self._jacobian_provider = jacobian_provider
        self._actuator = actuator
        self.config = config
        self._previous_action = np.zeros(UR5_DOF, dtype=np.float64)

    def reset(self) -> None:
        """Reset policy memory only; never move the physical robot."""
        self._previous_action = np.zeros(UR5_DOF, dtype=np.float64)

    def observe(
        self,
        *,
        object_point_cloud: ArrayLike,
        environment_point_cloud: ArrayLike,
        end_effector_point_cloud: ArrayLike,
        current_object_pose: ArrayLike,
        goal_object_pose: ArrayLike,
        physics_parameters: ArrayLike,
    ) -> DAPLUR5eObservation:
        snapshot = self._adapter.snapshot()
        robot = UR5Observation(
            joint_position=snapshot.q,
            joint_velocity=snapshot.qd,
            hand_state=tcp_pose_to_hand_state(snapshot.tcp_pose_axis_angle),
            relative_goal_pose=relative_goal_pose_9(current_object_pose, goal_object_pose),
            previous_action=self._previous_action,
        )
        return DAPLUR5eObservation(
            object_point_cloud=object_point_cloud,
            environment_point_cloud=environment_point_cloud,
            end_effector_point_cloud=end_effector_point_cloud,
            physics_parameters=physics_parameters,
            robot=robot,
        )

    def plan_action(self, normalized_action: ArrayLike) -> UR5eActionPlan:
        requested_normalized = _vector("normalized_action", normalized_action, UR5_DOF)
        bounded_normalized = np.clip(requested_normalized, -1.0, 1.0)
        normalized_was_clipped = not np.array_equal(requested_normalized, bounded_normalized)
        scaled = bounded_normalized * self.config.action_scale_rad
        snapshot = self._adapter.snapshot()
        jacobian = self._jacobian_provider.jacobian(snapshot.q)
        cartesian_clip = clip_joint_residual_cartesian(
            scaled,
            jacobian,
            max_translation_m=self.config.max_translation_m,
            max_rotation_rad=self.config.max_rotation_rad,
            damping=self.config.damping,
        )
        target = snapshot.q + cartesian_clip.delta_q

        if self.config.joint_lower_rad is not None and self.config.joint_upper_rad is not None:
            lower = np.asarray(self.config.joint_lower_rad, dtype=np.float64)
            upper = np.asarray(self.config.joint_upper_rad, dtype=np.float64)
            if np.any(target < lower) or np.any(target > upper):
                raise RuntimeError("planned action exceeds configured UR joint limits")

        return UR5eActionPlan(
            snapshot=snapshot,
            normalized_action=bounded_normalized,
            normalized_action_was_clipped=normalized_was_clipped,
            scaled_action=scaled,
            cartesian_clip=cartesian_clip,
            target_q=target,
        )

    def step(
        self,
        normalized_action: ArrayLike,
        *,
        execute: bool = False,
        confirm_motion: bool = False,
    ) -> UR5eStepResult:
        plan = self.plan_action(normalized_action)
        if not execute:
            return UR5eStepResult(plan=plan, executed=False, controller_kind=None)
        if not self.config.motion_enabled:
            raise RuntimeError("hardware motion is disabled by environment configuration")
        if not confirm_motion:
            raise RuntimeError("per-step motion confirmation is required")
        if self.config.joint_lower_rad is None or self.config.joint_upper_rad is None:
            raise RuntimeError("verified joint limits are required before hardware execution")
        if self._actuator is None:
            raise RuntimeError("no joint-position actuator was supplied")
        if not self._actuator.command_joint_position(plan.target_q):
            raise RuntimeError("joint-position actuator rejected the target")
        self._previous_action = plan.cartesian_clip.delta_q.copy()
        return UR5eStepResult(
            plan=plan,
            executed=True,
            controller_kind=self._actuator.controller_kind,
        )


class URRTDEServoJBackend:
    """BASELINE_ONLY RTDE Jacobian and position-servo backend.

    This is useful for interface validation. It must not be described as the
    paper's compliant impedance controller.
    """

    controller_kind = "BASELINE_ONLY_UR_RTDE_SERVOJ"

    def __init__(
        self,
        rtde_controller: Any,
        *,
        period_s: float,
        lookahead_s: float = 0.1,
        gain: float = 300.0,
    ) -> None:
        if not np.isfinite(period_s) or period_s <= 0:
            raise ValueError("period_s must be finite and positive")
        if not 0.03 <= lookahead_s <= 0.2:
            raise ValueError("lookahead_s must be in [0.03, 0.2]")
        if not 100.0 <= gain <= 2000.0:
            raise ValueError("gain must be in [100, 2000]")
        self._controller = rtde_controller
        self._period_s = float(period_s)
        self._lookahead_s = float(lookahead_s)
        self._gain = float(gain)

    def jacobian(self, joint_position: NDArray[np.float64]) -> NDArray[np.float64]:
        q = _vector("joint_position", joint_position, UR5_DOF)
        raw = np.asarray(self._controller.getJacobian(q.tolist()), dtype=np.float64)
        if raw.shape == (36,):
            raw = raw.reshape(6, 6)
        return _matrix("rtde_jacobian", raw, (6, 6))

    def command_joint_position(self, target_q: NDArray[np.float64]) -> bool:
        target = _vector("target_q", target_q, UR5_DOF)
        return bool(
            self._controller.servoJ(
                target.tolist(),
                0.0,
                0.0,
                self._period_s,
                self._lookahead_s,
                self._gain,
            )
        )
