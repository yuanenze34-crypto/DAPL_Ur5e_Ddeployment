"""Paper-specified DAPL point-dynamics model, independent of Isaac Lab.

This is a clean reimplementation from the architecture described in arXiv
2603.09882v2; it is not copied from an official DAPL release.  It provides the
trainable model boundary while Isaac Lab rollout generation remains a separate
missing integration.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .dataset_contract import WORLD_MODEL_ACTION_DIM
from .environment_ur5e import (
    END_EFFECTOR_POINT_COUNT,
    ENVIRONMENT_POINT_COUNT,
    OBJECT_POINT_COUNT,
    POINT_FEATURE_DIM,
)


@dataclass(frozen=True)
class WorldModelConfig:
    latent_dim: int = 128
    transformer_blocks: int = 12
    attention_heads: int = 8
    patches_per_group: tuple[int, int, int] = (16, 16, 8)
    neighbors_per_patch: int = 32
    prediction_dt_s: float = 0.1
    position_loss_weight: float = 1.0
    velocity_loss_weight: float = 1.0
    variance_loss_weight: float = 100.0

    def __post_init__(self) -> None:
        if self.latent_dim <= 0 or self.latent_dim % self.attention_heads:
            raise ValueError("latent_dim must be positive and divisible by attention_heads")
        if self.transformer_blocks <= 0:
            raise ValueError("transformer_blocks must be positive")
        if len(self.patches_per_group) != 3 or any(value <= 0 for value in self.patches_per_group):
            raise ValueError("patches_per_group must contain three positive counts")
        point_counts = (OBJECT_POINT_COUNT, ENVIRONMENT_POINT_COUNT, END_EFFECTOR_POINT_COUNT)
        if any(patches > points for patches, points in zip(self.patches_per_group, point_counts)):
            raise ValueError("a patch count exceeds its semantic group point count")
        if not 0 < self.neighbors_per_patch <= min(point_counts):
            raise ValueError("neighbors_per_patch is invalid")
        if self.prediction_dt_s <= 0:
            raise ValueError("prediction_dt_s must be positive")


def _gather(points: Tensor, indices: Tensor) -> Tensor:
    batch_shape = (points.shape[0],) + (1,) * (indices.ndim - 1)
    batch = torch.arange(points.shape[0], device=points.device).view(batch_shape)
    return points[batch.expand_as(indices), indices]


def farthest_point_sample(xyz: Tensor, count: int) -> Tensor:
    """Deterministic batched FPS indices for ``xyz`` with shape ``B,N,3``."""
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz must have shape (B,N,3), got {tuple(xyz.shape)}")
    batch_size, point_count, _ = xyz.shape
    if not 0 < count <= point_count:
        raise ValueError("FPS count must be in [1, point_count]")

    indices = torch.empty(batch_size, count, dtype=torch.long, device=xyz.device)
    distance = torch.full(
        (batch_size, point_count), torch.finfo(xyz.dtype).max, dtype=xyz.dtype, device=xyz.device
    )
    centroid = xyz.mean(dim=1, keepdim=True)
    farthest = torch.linalg.vector_norm(xyz - centroid, dim=-1).argmax(dim=1)
    batch = torch.arange(batch_size, device=xyz.device)
    for index in range(count):
        indices[:, index] = farthest
        selected = xyz[batch, farthest].unsqueeze(1)
        candidate_distance = ((xyz - selected) ** 2).sum(dim=-1)
        distance = torch.minimum(distance, candidate_distance)
        farthest = distance.argmax(dim=1)
    return indices


def sinusoidal_xyz_embedding(xyz: Tensor, dimension: int) -> Tensor:
    """Create a fixed sinusoidal embedding for arbitrary 3-D coordinates."""
    frequency_count = max(1, (dimension + 5) // 6)
    frequencies = torch.pow(
        xyz.new_tensor(2.0), torch.arange(frequency_count, device=xyz.device, dtype=xyz.dtype)
    )
    angles = xyz.unsqueeze(-1) * frequencies * torch.pi
    embedding = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(-2)
    if embedding.shape[-1] < dimension:
        embedding = F.pad(embedding, (0, dimension - embedding.shape[-1]))
    return embedding[..., :dimension]


class SemanticPatchTokenizer(nn.Module):
    """Tokenize object/environment/end-effector groups without cross-mixing."""

    point_counts = (OBJECT_POINT_COUNT, ENVIRONMENT_POINT_COUNT, END_EFFECTOR_POINT_COUNT)

    def __init__(self, config: WorldModelConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.latent_dim
        self.patch_encoder = nn.Sequential(
            nn.Linear(POINT_FEATURE_DIM, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )

    def forward(
        self,
        object_points: Tensor,
        environment_points: Tensor,
        end_effector_points: Tensor,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor, int]]]:
        groups = (object_points, environment_points, end_effector_points)
        tokens: list[Tensor] = []
        memberships: list[tuple[Tensor, Tensor, int]] = []
        for group, expected_count, patch_count in zip(
            groups, self.point_counts, self.config.patches_per_group
        ):
            expected = (group.shape[0], expected_count, POINT_FEATURE_DIM)
            if tuple(group.shape) != expected:
                raise ValueError(f"point group must have shape {expected}, got {tuple(group.shape)}")
            xyz = group[..., :3]
            center_indices = farthest_point_sample(xyz, patch_count)
            centers = _gather(xyz, center_indices)
            neighbor_indices = torch.cdist(centers, xyz).topk(
                self.config.neighbors_per_patch, largest=False, dim=-1
            ).indices
            patches = _gather(group, neighbor_indices).clone()
            patches[..., :3] -= centers.unsqueeze(-2)
            patch_tokens = self.patch_encoder(patches).amax(dim=-2)
            patch_tokens = patch_tokens + sinusoidal_xyz_embedding(
                centers, self.config.latent_dim
            )
            tokens.append(patch_tokens)
            memberships.append((neighbor_indices, centers, expected_count))
        return torch.cat(tokens, dim=1), memberships


class DAPLWorldModel(nn.Module):
    """Patch Transformer with action-conditioned point position/velocity heads."""

    def __init__(self, config: WorldModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or WorldModelConfig()
        dimension = self.config.latent_dim
        self.tokenizer = SemanticPatchTokenizer(self.config)
        block = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=self.config.attention_heads,
            dim_feedforward=4 * dimension,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.dynamics_encoder = nn.TransformerEncoder(
            block,
            num_layers=self.config.transformer_blocks,
            norm=nn.LayerNorm(dimension),
        )
        self.action_projection = nn.Sequential(
            nn.Linear(WORLD_MODEL_ACTION_DIM, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.action_cross_attention = nn.MultiheadAttention(
            dimension, self.config.attention_heads, dropout=0.0, batch_first=True
        )
        self.action_norm = nn.LayerNorm(dimension)
        self.local_offset_encoder = nn.Sequential(
            nn.Linear(3, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.position_head = nn.Sequential(
            nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, 3)
        )
        self.velocity_head = nn.Sequential(
            nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, 3)
        )

    def encode_points(
        self,
        object_points: Tensor,
        environment_points: Tensor,
        end_effector_points: Tensor,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor, int]]]:
        tokens, memberships = self.tokenizer(
            object_points, environment_points, end_effector_points
        )
        return self.dynamics_encoder(tokens), memberships

    def _unpatchify(
        self,
        tokens: Tensor,
        groups: tuple[Tensor, Tensor, Tensor],
        memberships: list[tuple[Tensor, Tensor, int]],
    ) -> Tensor:
        outputs: list[Tensor] = []
        token_offset = 0
        for group, patch_count, membership in zip(
            groups, self.config.patches_per_group, memberships
        ):
            neighbor_indices, centers, point_count = membership
            group_tokens = tokens[:, token_offset : token_offset + patch_count]
            token_offset += patch_count
            neighbor_xyz = _gather(group[..., :3], neighbor_indices)
            offsets = neighbor_xyz - centers.unsqueeze(-2)
            contributions = group_tokens.unsqueeze(-2) + self.local_offset_encoder(offsets)

            point_features = contributions.new_zeros(
                contributions.shape[0], point_count, contributions.shape[-1]
            )
            counts = contributions.new_zeros(contributions.shape[0], point_count, 1)
            scatter_indices = neighbor_indices.reshape(neighbor_indices.shape[0], -1)
            flat_contributions = contributions.reshape(
                contributions.shape[0], -1, contributions.shape[-1]
            )
            point_features.scatter_add_(
                1, scatter_indices.unsqueeze(-1).expand_as(flat_contributions), flat_contributions
            )
            counts.scatter_add_(
                1,
                scatter_indices.unsqueeze(-1),
                torch.ones_like(scatter_indices, dtype=contributions.dtype).unsqueeze(-1),
            )
            outputs.append(point_features / counts.clamp_min(1.0))
        return torch.cat(outputs, dim=1)

    def forward(
        self,
        object_points: Tensor,
        environment_points: Tensor,
        end_effector_points: Tensor,
        end_effector_flow: Tensor,
    ) -> dict[str, Tensor]:
        if tuple(end_effector_flow.shape) != (object_points.shape[0], WORLD_MODEL_ACTION_DIM):
            raise ValueError(
                "end_effector_flow must have shape "
                f"({object_points.shape[0]}, {WORLD_MODEL_ACTION_DIM})"
            )
        encoded, memberships = self.encode_points(
            object_points, environment_points, end_effector_points
        )
        action_token = self.action_projection(end_effector_flow).unsqueeze(1)
        action_context, _ = self.action_cross_attention(
            encoded, action_token, action_token, need_weights=False
        )
        conditioned = self.action_norm(encoded + action_context)
        point_features = self._unpatchify(
            conditioned,
            (object_points, environment_points, end_effector_points),
            memberships,
        )
        return {
            "positions_t_plus_dt": self.position_head(point_features),
            "velocities_t_plus_dt": self.velocity_head(point_features),
            "dynamics_tokens": encoded,
        }


def world_model_loss(
    predictions: dict[str, Tensor],
    target_positions: Tensor,
    target_velocities: Tensor,
    config: WorldModelConfig | None = None,
) -> dict[str, Tensor]:
    """Position + velocity + velocity-variance objective from the appendix."""
    cfg = config or WorldModelConfig()
    predicted_positions = predictions["positions_t_plus_dt"]
    predicted_velocities = predictions["velocities_t_plus_dt"]
    if predicted_positions.shape != target_positions.shape:
        raise ValueError("predicted and target position shapes differ")
    if predicted_velocities.shape != target_velocities.shape:
        raise ValueError("predicted and target velocity shapes differ")
    position = F.mse_loss(predicted_positions, target_positions)
    velocity = F.mse_loss(predicted_velocities, target_velocities)
    predicted_variance = predicted_velocities.var(dim=(0, 1), unbiased=False)
    target_variance = target_velocities.var(dim=(0, 1), unbiased=False)
    variance = F.mse_loss(predicted_variance, target_variance)
    total = (
        cfg.position_loss_weight * position
        + cfg.velocity_loss_weight * velocity
        + cfg.variance_loss_weight * variance
    )
    return {"loss": total, "position": position, "velocity": velocity, "variance": variance}
