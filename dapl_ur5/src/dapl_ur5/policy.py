"""DAPL actor-critic head adapted from seven-axis Franka to six-axis UR."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .contracts import GOAL_POSE_DIM, HAND_STATE_DIM, ROBOT_STATE_DIM, UR5_DOF
from .environment_ur5e import PHYSICS_PARAMETER_DIM
from .world_model import DAPLWorldModel


UR5_POLICY_ENV_STATE_DIM = (
    HAND_STATE_DIM
    + ROBOT_STATE_DIM
    + GOAL_POSE_DIM
    + PHYSICS_PARAMETER_DIM
    + UR5_DOF
)


class DAPLUR5ActorCritic(nn.Module):
    """Frozen dynamics encoder, state-to-token attention, and Gaussian policy."""

    def __init__(self, world_model: DAPLWorldModel, *, freeze_dynamics_encoder: bool = True) -> None:
        super().__init__()
        self.world_model = world_model
        self.freeze_dynamics_encoder = freeze_dynamics_encoder
        if freeze_dynamics_encoder:
            for parameter in self.world_model.parameters():
                parameter.requires_grad_(False)

        dimension = world_model.config.latent_dim
        heads = world_model.config.attention_heads
        self.state_query = nn.Linear(UR5_POLICY_ENV_STATE_DIM, dimension)
        self.state_cross_attention = nn.MultiheadAttention(
            dimension, heads, dropout=0.0, batch_first=True
        )
        self.fusion = nn.Sequential(
            nn.Linear(dimension + UR5_POLICY_ENV_STATE_DIM, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
        )
        self.actor = nn.Sequential(nn.Linear(128, 64), nn.ELU(), nn.Linear(64, UR5_DOF))
        self.critic = nn.Sequential(nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.zeros(UR5_DOF))

    @staticmethod
    def environment_state(
        hand_state: Tensor,
        robot_state: Tensor,
        relative_goal_pose: Tensor,
        physics_parameters: Tensor,
        previous_action: Tensor,
    ) -> Tensor:
        state = torch.cat(
            (hand_state, robot_state, relative_goal_pose, physics_parameters, previous_action),
            dim=-1,
        )
        if state.ndim != 2 or state.shape[-1] != UR5_POLICY_ENV_STATE_DIM:
            raise ValueError(
                f"environment state must have shape (B,{UR5_POLICY_ENV_STATE_DIM}), "
                f"got {tuple(state.shape)}"
            )
        return state

    def forward(
        self,
        *,
        object_points: Tensor,
        environment_points: Tensor,
        end_effector_points: Tensor,
        hand_state: Tensor,
        robot_state: Tensor,
        relative_goal_pose: Tensor,
        physics_parameters: Tensor,
        previous_action: Tensor,
    ) -> dict[str, Tensor]:
        state = self.environment_state(
            hand_state,
            robot_state,
            relative_goal_pose,
            physics_parameters,
            previous_action,
        )
        context = torch.no_grad() if self.freeze_dynamics_encoder else torch.enable_grad()
        with context:
            tokens, _ = self.world_model.encode_points(
                object_points, environment_points, end_effector_points
            )
        query = self.state_query(state).unsqueeze(1)
        attended, _ = self.state_cross_attention(query, tokens, tokens, need_weights=False)
        fused = self.fusion(torch.cat((attended.squeeze(1), state), dim=-1))
        mean = self.actor(fused)
        return {
            "action_mean": mean,
            "action_log_std": self.log_std.expand_as(mean),
            "value": self.critic(fused),
            "policy_features": fused,
        }
