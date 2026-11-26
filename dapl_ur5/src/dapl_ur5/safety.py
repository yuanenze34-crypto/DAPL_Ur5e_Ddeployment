"""Pure-math safety transforms for joint residual commands."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .contracts import UR5_DOF, _vector


@dataclass(frozen=True)
class CartesianClipResult:
    delta_q: NDArray[np.float64]
    requested_delta_x: NDArray[np.float64]
    clipped_delta_x: NDArray[np.float64]
    was_clipped: bool


def clip_joint_residual_cartesian(
    delta_q: ArrayLike,
    jacobian: ArrayLike,
    max_translation_m: float,
    max_rotation_rad: float,
    damping: float = 1e-3,
) -> CartesianClipResult:
    """Clip a 6-DoF residual by the Cartesian motion predicted by ``J @ dq``.

    PAPER_SPEC: DAPL maps Cartesian excess back with a damped pseudoinverse.
    UR5_ADAPTATION: this implementation requires a 6x6 UR Jacobian and applies
    separate L2 bounds to translation and rotation. Values are intentionally not
    defaulted because safe bounds must be established on the actual robot.
    """
    dq = _vector("delta_q", delta_q, UR5_DOF)
    j = np.asarray(jacobian, dtype=np.float64)
    if j.shape != (6, UR5_DOF):
        raise ValueError(f"jacobian must have shape (6, {UR5_DOF}), got {j.shape}")
    if not np.all(np.isfinite(j)):
        raise ValueError("jacobian contains a non-finite value")
    for name, value in (
        ("max_translation_m", max_translation_m),
        ("max_rotation_rad", max_rotation_rad),
        ("damping", damping),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    requested = j @ dq
    clipped = requested.copy()
    for part, bound in ((slice(0, 3), max_translation_m), (slice(3, 6), max_rotation_rad)):
        norm = float(np.linalg.norm(clipped[part]))
        if norm > bound:
            clipped[part] *= bound / norm

    excess = requested - clipped
    was_clipped = not np.allclose(excess, 0.0, atol=1e-12, rtol=0.0)
    if was_clipped:
        regularized = j @ j.T + (damping**2) * np.eye(6)
        dq_excess = j.T @ np.linalg.solve(regularized, excess)
        dq = dq - dq_excess

    return CartesianClipResult(dq, requested, clipped, was_clipped)

