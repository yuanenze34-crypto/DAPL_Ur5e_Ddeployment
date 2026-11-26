import torch

from dapl_ur5.policy import DAPLUR5ActorCritic, UR5_POLICY_ENV_STATE_DIM
from dapl_ur5.world_model import DAPLWorldModel, WorldModelConfig, world_model_loss


def tiny_world_model():
    return DAPLWorldModel(
        WorldModelConfig(
            latent_dim=16,
            transformer_blocks=1,
            attention_heads=4,
            patches_per_group=(2, 2, 1),
            neighbors_per_patch=4,
        )
    )


def point_groups(batch=1):
    return (
        torch.randn(batch, 512, 7),
        torch.randn(batch, 512, 7),
        torch.randn(batch, 256, 7),
    )


def test_world_model_uses_3d_flow_and_predicts_1280_points():
    model = tiny_world_model()
    object_points, environment_points, ee_points = point_groups()
    output = model(object_points, environment_points, ee_points, torch.zeros(1, 3))
    assert output["positions_t_plus_dt"].shape == (1, 1280, 3)
    assert output["velocities_t_plus_dt"].shape == (1, 1280, 3)
    assert output["dynamics_tokens"].shape == (1, 5, 16)
    losses = world_model_loss(
        output,
        torch.zeros(1, 1280, 3),
        torch.zeros(1, 1280, 3),
        model.config,
    )
    assert losses["loss"].ndim == 0


def test_policy_outputs_six_actions_and_freezes_world_model():
    world_model = tiny_world_model()
    policy = DAPLUR5ActorCritic(world_model)
    object_points, environment_points, ee_points = point_groups()
    output = policy(
        object_points=object_points,
        environment_points=environment_points,
        end_effector_points=ee_points,
        hand_state=torch.zeros(1, 9),
        robot_state=torch.zeros(1, 12),
        relative_goal_pose=torch.zeros(1, 9),
        physics_parameters=torch.zeros(1, 5),
        previous_action=torch.zeros(1, 6),
    )
    assert UR5_POLICY_ENV_STATE_DIM == 41
    assert output["action_mean"].shape == (1, 6)
    assert output["action_log_std"].shape == (1, 6)
    assert output["value"].shape == (1, 1)
    assert not any(parameter.requires_grad for parameter in world_model.parameters())
