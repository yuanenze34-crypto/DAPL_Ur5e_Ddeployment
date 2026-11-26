import numpy as np
import pytest

from dapl_ur5.environment_ur5e import (
    DAPLUR5eConfig,
    DAPLUR5eEnvironment,
    END_EFFECTOR_POINT_COUNT,
    ENVIRONMENT_POINT_COUNT,
    OBJECT_POINT_COUNT,
    POINT_FEATURE_DIM,
    URRTDEServoJBackend,
    relative_goal_pose_9,
    tcp_pose_to_hand_state,
)


class FakeReceiver:
    def getActualQ(self):
        return [0.1, -0.2, 0.3, -0.4, 0.5, -0.6]

    def getActualQd(self):
        return [0.0] * 6

    def getActualTCPPose(self):
        return [0.4, -0.5, 0.2, 0.0, 0.0, 0.0]


class IdentityKinematics:
    def jacobian(self, joint_position):
        assert np.asarray(joint_position).shape == (6,)
        return np.eye(6)


class FakeActuator:
    controller_kind = "fake-impedance"

    def __init__(self):
        self.targets = []

    def command_joint_position(self, target_q):
        self.targets.append(np.asarray(target_q).copy())
        return True


def make_config(**overrides):
    values = {
        "max_translation_m": 0.005,
        "max_rotation_rad": 0.01,
        "action_scale_rad": 0.01,
    }
    values.update(overrides)
    return DAPLUR5eConfig(**values)


def test_hand_and_relative_goal_use_nine_dimensions():
    hand = tcp_pose_to_hand_state([0.4, -0.5, 0.2, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(hand, [0.4, -0.5, 0.2, 1, 0, 0, 0, 1, 0])

    current = np.eye(4)
    goal = np.eye(4)
    goal[:3, 3] = [0.1, -0.2, 0.3]
    relative = relative_goal_pose_9(current, goal)
    np.testing.assert_allclose(relative, [0.1, -0.2, 0.3, 1, 0, 0, 0, 1, 0])


def test_observation_matches_ur5e_paper_adaptation_dimensions():
    env = DAPLUR5eEnvironment(FakeReceiver(), IdentityKinematics(), make_config())
    observation = env.observe(
        object_point_cloud=np.zeros((OBJECT_POINT_COUNT, POINT_FEATURE_DIM)),
        environment_point_cloud=np.zeros((ENVIRONMENT_POINT_COUNT, POINT_FEATURE_DIM)),
        end_effector_point_cloud=np.zeros((END_EFFECTOR_POINT_COUNT, POINT_FEATURE_DIM)),
        current_object_pose=np.eye(4),
        goal_object_pose=np.eye(4),
        physics_parameters=np.ones(5),
    )
    inputs = observation.as_policy_inputs()
    assert inputs["object_point_cloud"].shape == (512, 7)
    assert inputs["environment_point_cloud"].shape == (512, 7)
    assert inputs["end_effector_point_cloud"].shape == (256, 7)
    assert inputs["hand_state"].shape == (9,)
    assert inputs["robot_state"].shape == (12,)
    assert inputs["relative_goal_pose"].shape == (9,)
    assert inputs["physics_parameters"].shape == (5,)
    assert inputs["previous_action"].shape == (6,)


def test_action_is_scaled_and_cartesian_clipped_for_six_joints():
    env = DAPLUR5eEnvironment(FakeReceiver(), IdentityKinematics(), make_config())
    plan = env.plan_action([2.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    assert plan.normalized_action_was_clipped
    np.testing.assert_allclose(plan.normalized_action, [1, 0, 0, 0, 0, -1])
    np.testing.assert_allclose(plan.scaled_action, [0.01, 0, 0, 0, 0, -0.01])
    np.testing.assert_allclose(
        plan.cartesian_clip.delta_q,
        [0.005, 0, 0, 0, 0, -0.01],
        atol=1e-8,
    )


def test_dry_run_never_calls_actuator_and_hardware_has_three_guards():
    actuator = FakeActuator()
    env = DAPLUR5eEnvironment(
        FakeReceiver(), IdentityKinematics(), make_config(), actuator=actuator
    )
    result = env.step(np.zeros(6))
    assert not result.executed
    assert actuator.targets == []

    with pytest.raises(RuntimeError, match="disabled"):
        env.step(np.zeros(6), execute=True, confirm_motion=True)

    enabled_without_limits = DAPLUR5eEnvironment(
        FakeReceiver(),
        IdentityKinematics(),
        make_config(motion_enabled=True),
        actuator=actuator,
    )
    with pytest.raises(RuntimeError, match="joint limits"):
        enabled_without_limits.step(np.zeros(6), execute=True, confirm_motion=True)


def test_enabled_environment_executes_only_after_confirmation():
    actuator = FakeActuator()
    config = make_config(
        motion_enabled=True,
        joint_lower_rad=(-2.0,) * 6,
        joint_upper_rad=(2.0,) * 6,
    )
    env = DAPLUR5eEnvironment(FakeReceiver(), IdentityKinematics(), config, actuator)
    with pytest.raises(RuntimeError, match="confirmation"):
        env.step(np.zeros(6), execute=True)
    result = env.step(np.zeros(6), execute=True, confirm_motion=True)
    assert result.executed
    assert result.controller_kind == "fake-impedance"
    assert len(actuator.targets) == 1


class FakeRTDEController:
    def __init__(self):
        self.servo_targets = []

    def getJacobian(self, joint_position):
        return np.eye(6).reshape(-1).tolist()

    def servoJ(self, target, speed, acceleration, period, lookahead, gain):
        self.servo_targets.append((target, speed, acceleration, period, lookahead, gain))
        return True


def test_rtde_servoj_backend_is_explicitly_baseline_only():
    controller = FakeRTDEController()
    backend = URRTDEServoJBackend(controller, period_s=0.02)
    np.testing.assert_array_equal(backend.jacobian(np.zeros(6)), np.eye(6))
    assert backend.command_joint_position(np.zeros(6))
    assert backend.controller_kind.startswith("BASELINE_ONLY")
    assert len(controller.servo_targets) == 1
