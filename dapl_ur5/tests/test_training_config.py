import json
from pathlib import Path

import pytest

from dapl_ur5.training_config import linear_action_scale, validate_training_config


CONFIG = Path(__file__).resolve().parents[1] / "config" / "ur5e_dapl_training.json"


def test_paper_and_ur5_dimensions_are_kept_separate():
    config = json.loads(CONFIG.read_text())
    assert validate_training_config(config) == []
    assert config["world_model"]["conditioning_action_dimension"] == 3
    assert config["policy"]["action_dimension"] == 6
    assert config["observation"]["robot_state"] == 12
    assert not config["asset_dataset"]["usable_for_world_model_supervision"]
    assert not config["training_enabled"]


def test_action_scale_decay_has_paper_endpoints():
    assert linear_action_scale(0.0) == pytest.approx(0.1)
    assert linear_action_scale(0.5) == pytest.approx(0.055)
    assert linear_action_scale(1.0) == pytest.approx(0.01)
