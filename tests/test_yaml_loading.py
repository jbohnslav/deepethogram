from pathlib import Path

import pytest
import yaml

from deepethogram import projects
from setup_data import archive_path


def test_project_config_rejects_python_tags(tmp_path):
    config_path = tmp_path / "project_config.yaml"
    config_path.write_text("project:\n  class_names: [background, groom]\n  notes: !!python/name:builtins.str ''\n")

    with pytest.raises(yaml.constructor.ConstructorError):
        projects.get_classes_from_project(tmp_path)


@pytest.mark.parametrize("filename", ["config.yaml", "hyperparameters.yaml"])
def test_model_discovery_rejects_python_tags(tmp_path, filename):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / filename).write_text(
        "model: flow_generator\narch: TinyMotionNet\nreduction_factor: !!python/name:builtins.str ''\n"
    )

    with pytest.raises(yaml.constructor.ConstructorError):
        projects.get_weights_from_model_path(tmp_path)


def test_model_discovery_loads_archived_pretrained_metadata():
    models = projects.get_weights_from_model_path(Path(archive_path) / "models")

    assert {"MotionNet", "TinyMotionNet", "TinyMotionNet3D"} <= models["flow_generator"].keys()
    assert {"resnet18", "resnet50", "resnet3d_34"} <= models["feature_extractor"].keys()
