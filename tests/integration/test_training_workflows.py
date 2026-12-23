"""Real data, model, optimizer, checkpoint resume, and sampling for each family."""

import signal
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import run as training
from grand_canonical_generator.checkpointing import (
    config_for_checkpoint_training_resume,
)
from grand_canonical_generator.sampling import build_sampling_module

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def workflow_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    # Match the cluster launcher for checkpoints created by this test.
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    old_threads = torch.get_num_threads()
    old_signals = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM)}
    torch.set_num_threads(2)
    yield tmp_path
    torch.set_num_threads(old_threads)
    for s, handler in old_signals.items():
        signal.signal(s, handler)


def configuration(experiment, directory):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(
            config_name="default",
            overrides=[
                f"experiment={experiment}",
                "train_recipe=lj_offline_step",
                "model.backbone.d_model=32",
                "model.backbone.out_node_nf=16",
                "model.backbone.num_layers=1",
                "model.backbone.nhead=4",
                "trainer.trainer.accelerator=cpu",
                "trainer.trainer.precision=32-true",
                "trainer.trainer.max_steps=3",
                "+trainer.trainer.log_every_n_steps=1",
                "logging.enabled=false",
                "model.module.periodic_position_loss=false",
                "data.datamodule.batch_size.train=2",
                "data.datamodule.batch_size.test=2",
                "data.datamodule.num_workers.train=0",
                "data.datamodule.num_workers.val=0",
                "data.datamodule.num_workers.test=0",
                "integrator.integrator.num_integration_steps=3",
            ],
        )
    OmegaConf.set_struct(cfg, False)
    cfg.logging = {"enabled": False}
    cfg.trainer.trainer.enable_progress_bar = False
    cfg.trainer.trainer.enable_model_summary = False
    cfg.callbacks = {
        "step_checkpoint": {
            "dirpath": str(directory / "checkpoints"),
            "every_n_train_steps": 1,
            "monitor": "step",
            "mode": "max",
            "save_top_k": 1,
            "save_last": False,
            "keep_latest_checkpoint_only": True,
            "verbose": False,
        }
    }
    datasets = [cfg.data.datamodule.datasets.train]
    datasets += list(cfg.data.datamodule.datasets.val) + list(
        cfg.data.datamodule.datasets.test
    )
    for dataset in datasets:
        dataset.archive_root = None
        dataset.require_archive = False
        dataset.num_samples = 8
    return cfg


@pytest.mark.parametrize(
    "experiment", ["ideal_gas_factorized", "ideal_gas_joint", "ideal_gas_morph"]
)
def test_train_reload_resume_and_sample(experiment, workflow_config):
    directory = workflow_config
    torch.manual_seed(17)
    cfg = configuration(experiment, directory)
    module, data, trainer = training.setup(cfg, compile_model=False)
    initial = {
        name: p.detach().clone()
        for name, p in module.model.named_parameters()
        if p.requires_grad
    }
    training.train(module, data, trainer)
    assert trainer.global_step == 3
    assert torch.isfinite(trainer.callback_metrics["loss/train"])
    changed = {
        name
        for name, p in module.model.named_parameters()
        if name in initial and not torch.equal(initial[name], p)
    }
    assert any(name.startswith("backbone.") for name in changed)
    if experiment.endswith("factorized"):
        assert any(name.startswith("particle_number_model.") for name in changed)
    checkpoint = directory / "trained.ckpt"
    trainer.save_checkpoint(checkpoint)

    restored, _, _, saved_cfg = build_sampling_module([], checkpoint=checkpoint)
    assert saved_cfg.model.backbone.num_layers == 1
    for name, tensor in module.model.state_dict().items():
        torch.testing.assert_close(
            restored.model.state_dict()[name], tensor, rtol=0, atol=0
        )

    resume_cfg, source, _, _ = config_for_checkpoint_training_resume(
        checkpoint, task_overrides=["trainer.trainer.max_steps=4"]
    )
    assert source == "embedded"
    resumed, resumed_data, resumed_trainer = training.setup(
        resume_cfg, compile_model=False
    )
    training.train(resumed, resumed_data, resumed_trainer, str(checkpoint))
    assert resumed_trainer.global_step == 4
    assert torch.isfinite(resumed_trainer.callback_metrics["loss/train"])
    assert any(
        not torch.equal(p, dict(resumed.model.named_parameters())[name])
        for name, p in restored.model.named_parameters()
        if p.requires_grad
    )
    resumed_checkpoint = directory / "resumed.ckpt"
    resumed_trainer.save_checkpoint(resumed_checkpoint)
    sampler, _, _, _ = build_sampling_module([], checkpoint=resumed_checkpoint)
    sampler.eval()
    batch = next(iter(resumed_data.test_dataloader()[0]))
    with torch.no_grad():
        samples = sampler.sample(
            batch,
            0,
            sampled_particle_numbers=torch.tensor([0, 2])
            if experiment.endswith("factorized")
            else None,
        )
    assert samples.num_graphs == 2
    assert torch.isfinite(samples.x).all()
    assert (samples.a == 0).all()
    if experiment.endswith("factorized"):
        assert torch.bincount(samples.batch, minlength=2).tolist() == [0, 2]
    if cfg.data.use_pbc:
        assert (samples.x.abs() <= cfg.data.box_length / 2 + 1e-5).all()
