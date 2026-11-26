import numpy as np

from dapl_ur5.safety import clip_joint_residual_cartesian


def test_identity_jacobian_clips_translation_and_rotation_separately():
    result = clip_joint_residual_cartesian(
        delta_q=np.array([0.2, 0.0, 0.0, 0.0, 0.3, 0.0]),
        jacobian=np.eye(6),
        max_translation_m=0.05,
        max_rotation_rad=0.1,
        damping=1e-6,
    )
    assert result.was_clipped
    np.testing.assert_allclose(result.delta_q, [0.05, 0, 0, 0, 0.1, 0], atol=1e-8)


def test_small_action_is_unchanged():
    action = np.full(6, 0.001)
    result = clip_joint_residual_cartesian(action, np.eye(6), 0.01, 0.01)
    assert not result.was_clipped
    np.testing.assert_array_equal(result.delta_q, action)

