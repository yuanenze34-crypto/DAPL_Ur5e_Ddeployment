"""Dataset contracts and file-list audit for DAPL training.

PAPER_SPEC
    The world model consumes three semantic point-cloud groups at time ``t``:
    target object (512x7), environment (512x7), and end effector (256x7).
    It predicts all 1,280 point positions and velocities at ``t + 0.1 s`` and
    is conditioned on three-dimensional end-effector flow.

UR5_ADAPTATION
    World-model records remain embodiment-neutral because their action is
    Cartesian end-effector flow.  Policy records are embodiment-specific and
    must contain a six-joint UR state/action contract.

This module deliberately distinguishes static geometry assets from temporal
interaction records.  A geometry ``.npy`` cache is not accepted as a rollout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .contracts import UR5_DOF
from .environment_ur5e import (
    END_EFFECTOR_POINT_COUNT,
    ENVIRONMENT_POINT_COUNT,
    OBJECT_POINT_COUNT,
    POINT_FEATURE_DIM,
)


WORLD_MODEL_DT_S = 0.1
WORLD_MODEL_ACTION_DIM = 3
WORLD_MODEL_POINT_COUNT = (
    OBJECT_POINT_COUNT + ENVIRONMENT_POINT_COUNT + END_EFFECTOR_POINT_COUNT
)

WORLD_MODEL_ARRAY_SHAPES: Mapping[str, tuple[int, ...]] = {
    "object_points_t": (OBJECT_POINT_COUNT, POINT_FEATURE_DIM),
    "environment_points_t": (ENVIRONMENT_POINT_COUNT, POINT_FEATURE_DIM),
    "end_effector_points_t": (END_EFFECTOR_POINT_COUNT, POINT_FEATURE_DIM),
    "end_effector_flow_t": (WORLD_MODEL_ACTION_DIM,),
    "positions_t_plus_dt": (WORLD_MODEL_POINT_COUNT, 3),
    "velocities_t_plus_dt": (WORLD_MODEL_POINT_COUNT, 3),
}

UR5_POLICY_ARRAY_SHAPES: Mapping[str, tuple[int, ...]] = {
    "joint_position_t": (UR5_DOF,),
    "joint_velocity_t": (UR5_DOF,),
    "previous_action_t": (UR5_DOF,),
    "action_t": (UR5_DOF,),
}


def _array(name: str, value: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains a non-finite value")
    return result.copy()


@dataclass(frozen=True)
class DAPLWorldModelTransition:
    """One supervised world-model transition at the paper's 0.1 s horizon."""

    object_points_t: NDArray[np.float64]
    environment_points_t: NDArray[np.float64]
    end_effector_points_t: NDArray[np.float64]
    end_effector_flow_t: NDArray[np.float64]
    positions_t_plus_dt: NDArray[np.float64]
    velocities_t_plus_dt: NDArray[np.float64]

    def __init__(self, **arrays: ArrayLike) -> None:
        missing = sorted(set(WORLD_MODEL_ARRAY_SHAPES) - set(arrays))
        extra = sorted(set(arrays) - set(WORLD_MODEL_ARRAY_SHAPES))
        if missing or extra:
            raise ValueError(f"transition keys mismatch; missing={missing}, extra={extra}")
        for name, shape in WORLD_MODEL_ARRAY_SHAPES.items():
            object.__setattr__(self, name, _array(name, arrays[name], shape))

    @property
    def input_points(self) -> NDArray[np.float64]:
        """Return semantic groups in the decoder's documented point order."""
        return np.concatenate(
            (
                self.object_points_t,
                self.environment_points_t,
                self.end_effector_points_t,
            ),
            axis=0,
        )


@dataclass(frozen=True)
class DatasetFileAudit:
    file_count: int
    usd_count: int
    obj_count: int
    glb_count: int
    geometry_npy_count: int
    possible_transition_count: int
    has_readme: bool
    has_license: bool
    usable_as_simulation_assets: bool
    usable_as_world_model_transitions: bool
    usable_as_ur5_policy_rollouts: bool
    classification: str

    def as_dict(self) -> dict[str, object]:
        return {
            "file_count": self.file_count,
            "counts": {
                "usd": self.usd_count,
                "obj": self.obj_count,
                "glb": self.glb_count,
                "geometry_npy": self.geometry_npy_count,
                "possible_transitions": self.possible_transition_count,
            },
            "documentation": {
                "readme_present": self.has_readme,
                "license_present": self.has_license,
            },
            "usability": {
                "simulation_assets": self.usable_as_simulation_assets,
                "world_model_transitions": self.usable_as_world_model_transitions,
                "ur5_policy_rollouts": self.usable_as_ur5_policy_rollouts,
            },
            "classification": self.classification,
        }


_TRANSITION_SUFFIXES = (".npz", ".h5", ".hdf5", ".parquet", ".pt", ".pth")
_TRANSITION_WORDS = (
    "trajectory",
    "transition",
    "rollout",
    "episode",
    "action",
    "observation",
)


def audit_file_listing(file_names: Iterable[str]) -> DatasetFileAudit:
    """Classify a repository listing without opening or downloading assets."""
    names = [str(name).replace("\\", "/") for name in file_names]
    lower = [name.lower() for name in names]
    usd_count = sum(name.endswith(".usd") for name in lower)
    obj_count = sum(name.endswith(".obj") for name in lower)
    glb_count = sum(name.endswith(".glb") for name in lower)
    geometry_npy_count = sum(
        name.endswith(".npy")
        and ("pc_npy_cache" in name or "geometry" in Path(name).stem)
        for name in lower
    )
    possible_transition_count = sum(
        name.endswith(_TRANSITION_SUFFIXES)
        and any(word in name for word in _TRANSITION_WORDS)
        for name in lower
    )
    has_readme = any(Path(name).name.startswith("readme") for name in lower)
    has_license = any(Path(name).name.startswith(("license", "licence")) for name in lower)
    has_assets = (usd_count + obj_count + glb_count) > 0
    has_transitions = possible_transition_count > 0

    if has_assets and not has_transitions:
        classification = "STATIC_SIMULATION_ASSETS_ONLY"
    elif has_assets and has_transitions:
        classification = "MIXED_ASSETS_AND_UNVERIFIED_TRANSITIONS"
    elif has_transitions:
        classification = "UNVERIFIED_TRANSITION_FILES"
    else:
        classification = "NO_RECOGNIZED_DAPL_CONTENT"

    return DatasetFileAudit(
        file_count=len(names),
        usd_count=usd_count,
        obj_count=obj_count,
        glb_count=glb_count,
        geometry_npy_count=geometry_npy_count,
        possible_transition_count=possible_transition_count,
        has_readme=has_readme,
        has_license=has_license,
        usable_as_simulation_assets=has_assets,
        usable_as_world_model_transitions=has_transitions,
        # A listing can never prove a 6-DoF policy schema.  Policy usability is
        # granted only by explicit record validation below.
        usable_as_ur5_policy_rollouts=False,
        classification=classification,
    )


def validate_npz_record(path: str | Path, *, require_policy: bool = False) -> dict[str, object]:
    """Validate array names, shapes, and finite values in one local NPZ record."""
    record_path = Path(path)
    required = dict(WORLD_MODEL_ARRAY_SHAPES)
    if require_policy:
        required.update(UR5_POLICY_ARRAY_SHAPES)

    errors: list[str] = []
    with np.load(record_path, allow_pickle=False) as arrays:
        available = set(arrays.files)
        for name, shape in required.items():
            if name not in available:
                errors.append(f"missing array: {name}")
                continue
            value = np.asarray(arrays[name])
            if value.shape != shape:
                errors.append(f"{name}: expected {shape}, got {value.shape}")
            elif not np.all(np.isfinite(value)):
                errors.append(f"{name}: contains non-finite values")

    return {
        "path": str(record_path),
        "world_model_usable": not errors,
        "ur5_policy_usable": require_policy and not errors,
        "errors": errors,
        "world_model_dt_s": WORLD_MODEL_DT_S,
    }
