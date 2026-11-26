import numpy as np

from dapl_ur5.dataset_contract import (
    DAPLWorldModelTransition,
    UR5_POLICY_ARRAY_SHAPES,
    WORLD_MODEL_ARRAY_SHAPES,
    audit_file_listing,
    validate_npz_record,
)


def valid_arrays():
    return {name: np.zeros(shape) for name, shape in WORLD_MODEL_ARRAY_SHAPES.items()}


def test_world_model_transition_has_1280_ordered_points():
    arrays = valid_arrays()
    arrays["object_points_t"][:, 0] = 1
    arrays["environment_points_t"][:, 0] = 2
    arrays["end_effector_points_t"][:, 0] = 3
    transition = DAPLWorldModelTransition(**arrays)
    assert transition.input_points.shape == (1280, 7)
    assert np.all(transition.input_points[:512, 0] == 1)
    assert np.all(transition.input_points[512:1024, 0] == 2)
    assert np.all(transition.input_points[1024:, 0] == 3)


def test_static_geometry_cache_is_not_misclassified_as_trajectory():
    audit = audit_file_listing(
        [
            "flattened_usds/a/object.usd",
            "normalized_glbs/a.glb",
            "usds/a/pc_npy_cache/a_geometry.npy",
            "embodiments/hand.obj",
        ]
    )
    assert audit.usable_as_simulation_assets
    assert not audit.usable_as_world_model_transitions
    assert not audit.usable_as_ur5_policy_rollouts
    assert audit.classification == "STATIC_SIMULATION_ASSETS_ONLY"


def test_npz_validator_separates_world_model_and_ur5_policy(tmp_path):
    world_path = tmp_path / "transition.npz"
    np.savez(world_path, **valid_arrays())
    world = validate_npz_record(world_path)
    assert world["world_model_usable"]
    assert not world["ur5_policy_usable"]

    full = valid_arrays()
    full.update({name: np.zeros(shape) for name, shape in UR5_POLICY_ARRAY_SHAPES.items()})
    policy_path = tmp_path / "ur5_transition.npz"
    np.savez(policy_path, **full)
    policy = validate_npz_record(policy_path, require_policy=True)
    assert policy["world_model_usable"]
    assert policy["ur5_policy_usable"]
