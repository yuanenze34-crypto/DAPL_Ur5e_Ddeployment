import numpy as np
import pytest

from dapl_ur5.contracts import JointResidualAction, UR5Observation


def test_observation_has_six_axis_dimensions():
    observation = UR5Observation(
        joint_position=np.zeros(6),
        joint_velocity=np.ones(6),
        hand_state=np.zeros(9),
        relative_goal_pose=np.zeros(9),
        previous_action=np.zeros(6),
    )
    assert observation.robot_state.shape == (12,)
    assert observation.policy_state.shape == (36,)


def test_rejects_franka_action_instead_of_truncating():
    with pytest.raises(ValueError, match="shape"):
        JointResidualAction(np.zeros(7))

