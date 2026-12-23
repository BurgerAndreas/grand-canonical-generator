from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from grand_canonical_generator.checkpointing import (
    CHECKPOINT_METADATA_KEY,
    CHECKPOINT_SCHEMA_VERSION,
    apply_sampling_overrides,
    attach_checkpoint_metadata,
    config_for_checkpoint_inference,
    config_for_checkpoint_training_resume,
    embed_checkpoint_metadata,
    load_checkpoint_config,
    load_model_checkpoint,
)


def complete_config():
    return OmegaConf.create(
        {
            "representation": "pointcloud",
            "seed": 7,
            "data": {"root_path": "/training/data", "max_particles": 16},
            "model": {"backbone": {"width": 64}},
            "trainer": {"do_train": True, "trainer": {"devices": 1}},
        }
    )


def write_checkpoint(path, cfg):
    module = SimpleNamespace()
    attach_checkpoint_metadata(module, cfg)
    checkpoint = {"state_dict": {}}
    embed_checkpoint_metadata(module, checkpoint)
    torch.save(checkpoint, path)
    return checkpoint


def test_saved_config_applies_sampling_overrides(tmp_path):
    path = tmp_path / "model.ckpt"
    write_checkpoint(path, complete_config())

    loaded, source = config_for_checkpoint_inference(
        path,
        sampling_overrides=["seed=11", "data.root_path=/evaluation/data"],
    )

    assert source == "embedded"
    assert loaded.model.backbone.width == 64
    assert loaded.seed == 11
    assert loaded.data.root_path == "/evaluation/data"


def test_sampling_integrator_override_updates_resolved_aliases():
    config = complete_config()
    for path in (
        "integrator.integrator.insertion_schedule_integration",
        "model.integrator.insertion_schedule_integration",
        "model.module.integrator.insertion_schedule_integration",
    ):
        OmegaConf.update(config, path, "euler", force_add=True)

    loaded = apply_sampling_overrides(
        config,
        [
            "integrator.integrator.insertion_schedule_integration="
            "analytic_schedule_factor"
        ],
    )

    assert (
        loaded.integrator.integrator.insertion_schedule_integration
        == "analytic_schedule_factor"
    )
    assert (
        loaded.model.integrator.insertion_schedule_integration
        == "analytic_schedule_factor"
    )
    assert (
        loaded.model.module.integrator.insertion_schedule_integration
        == "analytic_schedule_factor"
    )


def test_architecture_override_is_rejected():
    with pytest.raises(ValueError, match="sampling overrides only"):
        apply_sampling_overrides(complete_config(), ["model.backbone.width=256"])


def test_training_resume_uses_saved_config_and_safe_runtime_overrides(tmp_path):
    path = tmp_path / "model.ckpt"
    config = complete_config()
    OmegaConf.update(config, "trainer.checkpoint_path", None, force_add=True)
    OmegaConf.update(config, "trainer.trainer.max_steps", 100, force_add=True)
    OmegaConf.update(
        config,
        "integrator.integrator.num_integration_steps",
        50,
        force_add=True,
    )
    OmegaConf.update(
        config,
        "model.deterministic_graph_reductions",
        False,
        force_add=True,
    )
    write_checkpoint(path, config)

    loaded, source, applied, ignored = config_for_checkpoint_training_resume(
        path,
        task_overrides=[
            "experiment=changed_preset",
            "data.max_particles=160",
            "model.backbone.width=256",
            "trainer.trainer.max_steps=200",
            "model.deterministic_graph_reductions=true",
            "integrator.integrator.num_integration_steps=80",
        ],
    )

    assert source == "embedded"
    assert loaded.trainer.checkpoint_path == str(path)
    assert loaded.data.max_particles == 16
    assert loaded.model.backbone.width == 64
    assert loaded.trainer.trainer.max_steps == 200
    assert loaded.model.deterministic_graph_reductions is True
    assert loaded.integrator.integrator.num_integration_steps == 80
    assert len(applied) == 3
    assert ignored == (
        "experiment=changed_preset",
        "data.max_particles=160",
        "model.backbone.width=256",
    )


def test_newer_checkpoint_schema_is_rejected(tmp_path):
    path = tmp_path / "future.ckpt"
    torch.save(
        {
            CHECKPOINT_METADATA_KEY: {
                "schema_version": CHECKPOINT_SCHEMA_VERSION + 1,
                "resolved_config": {},
            }
        },
        path,
    )

    with pytest.raises(RuntimeError, match="newer than supported"):
        load_checkpoint_config(path)


def test_checkpoint_without_embedded_config_is_missing(tmp_path):
    path = tmp_path / "existing.ckpt"
    torch.save({"state_dict": {}}, path)
    loaded, source = load_checkpoint_config(path)

    assert source == "missing"
    assert loaded is None


def test_weight_loader_rejects_other_unexpected_keys(tmp_path):
    path = tmp_path / "unknown.ckpt"
    module = torch.nn.Module()
    module.current = torch.nn.Linear(2, 1)
    state = dict(module.state_dict())
    state["model.backbone.unexpected.weight"] = torch.ones(1)
    torch.save({"state_dict": state}, path)

    with pytest.raises(RuntimeError, match="Unexpected"):
        load_model_checkpoint(module, path)


def test_weight_loader_rejects_retired_parameter_names(tmp_path):
    module = torch.nn.Module()
    module.backbone = torch.nn.Module()
    module.backbone.radius_graph_updates = torch.nn.Linear(2, 1)
    state = {
        key.replace("radius_graph_updates", "geometry_message_layers"): value
        for key, value in module.state_dict().items()
    }
    path = tmp_path / "renamed.ckpt"
    torch.save({"state_dict": state}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_model_checkpoint(module, path)


def test_weight_loader_rejects_missing_parameters(tmp_path):
    module = torch.nn.Module()
    module.current = torch.nn.Linear(2, 1)
    path = tmp_path / "missing_parameter.ckpt"
    torch.save({"state_dict": {}}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_model_checkpoint(module, path)
