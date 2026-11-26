"""Validation and readiness checks for the isolated UR5e DAPL training spec."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import shutil
from typing import Any


@dataclass(frozen=True)
class TrainingReadiness:
    ready: bool
    blockers: tuple[str, ...]
    warnings: tuple[str, ...]
    checks: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "blockers": list(self.blockers),
            "warnings": list(self.warnings),
            "checks": self.checks,
        }


def load_training_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    errors = validate_training_config(config)
    if errors:
        raise ValueError("invalid training configuration: " + "; ".join(errors))
    return config


def validate_training_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    def expect(path: tuple[str, ...], expected: Any) -> None:
        value: Any = config
        try:
            for key in path:
                value = value[key]
        except (KeyError, TypeError):
            errors.append("missing " + ".".join(path))
            return
        if value != expected:
            errors.append(f"{'.'.join(path)} must be {expected!r}, got {value!r}")

    expect(("robot", "policy_dof"), 6)
    expect(("observation", "object_points"), [512, 7])
    expect(("observation", "environment_points"), [512, 7])
    expect(("observation", "end_effector_points"), [256, 7])
    expect(("observation", "robot_state"), 12)
    expect(("observation", "previous_action"), 6)
    expect(("world_model", "conditioning_action_dimension"), 3)
    expect(("world_model", "prediction_dt_s"), 0.1)
    expect(("policy", "action_dimension"), 6)
    expect(("policy", "dynamics_encoder_frozen_during_ppo"), True)
    expect(("ppo", "paper_parallel_environments"), 2048)
    expect(("curriculum", "rollout_interaction_steps_per_round"), 60000)
    expect(("curriculum", "world_model_steps_per_round"), 500000)
    return errors


def linear_action_scale(progress: float, *, start_rad: float = 0.1, end_rad: float = 0.01) -> float:
    """UR adaptation choice for the paper's unspecified decay duration."""
    if not 0.0 <= progress <= 1.0:
        raise ValueError("progress must be between 0 and 1")
    if not 0 < end_rad <= start_rad:
        raise ValueError("action scale must satisfy 0 < end <= start")
    return start_rad + progress * (end_rad - start_rad)


def evaluate_training_readiness(config: dict[str, Any], workspace: str | Path) -> TrainingReadiness:
    blockers: list[str] = []
    warnings: list[str] = []
    workspace_path = Path(workspace)
    free_bytes = shutil.disk_usage(workspace_path).free
    asset = config["asset_dataset"]
    robot = config["robot"]
    reward = config["reward"]

    package_checks = {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "isaaclab", "rsl_rl", "omni", "isaacsim")
    }
    simulator_available = package_checks["omni"] or package_checks["isaacsim"]
    if not package_checks["isaaclab"] or not simulator_available:
        blockers.append("Isaac Lab/Isaac Sim is not installed in the active Python environment")
    if not package_checks["rsl_rl"]:
        blockers.append("rsl_rl is not installed in the active Python environment")

    cuda_available = False
    if package_checks["torch"]:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception as error:  # pragma: no cover - environment dependent
            warnings.append(f"PyTorch CUDA probe failed: {error}")
    if not cuda_available:
        blockers.append("PyTorch cannot currently use CUDA")

    if free_bytes < 200_000_000_000:
        blockers.append("less than 200 GB free; full assets plus training outputs will not fit")
    if not asset["license_confirmed"]:
        blockers.append("dataset has no published license; author permission/license is unconfirmed")
    local_root = asset.get("local_root")
    if not local_root or not Path(local_root).is_dir():
        blockers.append("no local DAPL simulation-asset root is configured")
    if asset["usable_for_world_model_supervision"]:
        warnings.append("dataset metadata claims transitions; validate records before training")
    else:
        warnings.append("published dataset supplies assets only; interactions must be generated in simulation")

    if not robot["lab_model_matches_simulation_target"]:
        blockers.append("lab Dashboard reports UR5 while simulation target is UR5e")
    if reward["obstacle_displacement_normalizer"] is None:
        blockers.append("paper does not report obstacle displacement normalizer d_max")
    if reward["obstacle_rotation_normalizer"] is None:
        blockers.append("paper does not report obstacle rotation normalizer theta_max")
    if not config["sim_to_real"]["ur_impedance_controller_implemented"]:
        blockers.append("UR joint-position impedance deployment controller is not implemented")
    if not config["training_enabled"]:
        blockers.append("training_enabled is false by design")

    checks = {
        "packages": package_checks,
        "torch_cuda_available": cuda_available,
        "workspace_free_bytes": free_bytes,
        "asset_dataset_classification": asset["classification"],
        "asset_dataset_sha": asset["audited_sha"],
        "lab_robot": robot["lab_controller_verified_model"],
        "simulation_robot": robot["simulation_target"],
    }
    return TrainingReadiness(
        ready=not blockers,
        blockers=tuple(blockers),
        warnings=tuple(warnings),
        checks=checks,
    )
