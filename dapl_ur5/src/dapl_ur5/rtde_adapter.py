"""Dry-run-first RTDE boundary for connectivity validation.

BASELINE_ONLY: this module validates the real-robot I/O path. It is not DAPL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

from .contracts import JointResidualAction, UR5_DOF, _vector


class RTDEReceiver(Protocol):
    def getActualQ(self) -> Sequence[float]: ...
    def getActualQd(self) -> Sequence[float]: ...
    def getActualTCPPose(self) -> Sequence[float]: ...


class RTDEController(Protocol):
    def moveJ(self, q: Sequence[float], speed: float, acceleration: float) -> bool: ...


@dataclass(frozen=True)
class RTDESnapshot:
    q: NDArray[np.float64]
    qd: NDArray[np.float64]
    tcp_pose_axis_angle: NDArray[np.float64]


class SafeRTDEAdapter:
    """Adapter that refuses actuation unless two independent guards are true."""

    def __init__(self, receiver: RTDEReceiver, controller: RTDEController | None = None, *, armed: bool = False):
        self._receiver = receiver
        self._controller = controller
        self._armed = bool(armed)

    def snapshot(self) -> RTDESnapshot:
        return RTDESnapshot(
            q=_vector("actual_q", self._receiver.getActualQ(), UR5_DOF),
            qd=_vector("actual_qd", self._receiver.getActualQd(), UR5_DOF),
            tcp_pose_axis_angle=_vector("actual_tcp_pose", self._receiver.getActualTCPPose(), 6),
        )

    def command_residual(
        self,
        action: JointResidualAction,
        *,
        speed: float,
        acceleration: float,
        confirm_motion: bool = False,
    ) -> NDArray[np.float64]:
        """Return the target in dry-run mode; command only when explicitly armed."""
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        if not np.isfinite(acceleration) or acceleration <= 0:
            raise ValueError("acceleration must be finite and positive")
        target = self.snapshot().q + action.delta_q
        if not (self._armed and confirm_motion):
            return target
        if self._controller is None:
            raise RuntimeError("adapter is armed but no RTDE controller was supplied")
        self._controller.moveJ(target.tolist(), speed, acceleration)
        return target

