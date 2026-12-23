"""Shared checkpoint loading helpers for evaluation scripts."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf

from grand_canonical_generator.checkpointing import (
    config_for_checkpoint_inference,
    load_model_checkpoint,
)
from grand_canonical_generator.dataset.core.representation import (
    Representation,
    project_distributions_to_representation,
)
from grand_canonical_generator.dataset.core.vocab import setup_token_weights
from grand_canonical_generator.utils.metrics import init_metrics
from grand_canonical_generator.utils.vocab_utils import init_uniform_prior

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def register_resolvers() -> None:
    for name, fn in {
        "oc.eval": eval,
        "len": lambda x: len(x),
        "if": lambda cond, t, f: t if cond else f,
        "eq": lambda x, y: x == y,
    }.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)


def build(cfg, *, loader_split: str = "test"):
    OmegaConf.set_struct(cfg, False)
    preprocessing = hydra.utils.instantiate(cfg.data.preprocessing)
    vocab = preprocessing.vocab
    target_distributions = preprocessing.distributions
    loss_weight_distributions = deepcopy(target_distributions)
    representation = Representation(cfg.representation)
    prior_distributions = project_distributions_to_representation(
        init_uniform_prior(target_distributions), vocab, representation
    )
    cfg.data.vocab = vocab
    datamodule = hydra.utils.instantiate(
        cfg.data.datamodule,
        _recursive_=False,
        vocab=vocab,
        distributions=prior_distributions,
    )
    datamodule.setup()
    tw = cfg.model.token_weighting
    atom_w, charge_w = setup_token_weights(
        vocab=vocab,
        distributions=loss_weight_distributions,
        weight_alpha=tw.weight_alpha,
        type_loss_token_weights=tw.type_loss_token_weights,
    )
    metrics, stability, distribution_metrics, batch_metrics = init_metrics(
        train_smiles=None,
        target_n_atoms_distribution=loss_weight_distributions.n_atoms_distribution,
        atom_type_distribution=loss_weight_distributions.atom_type_distribution,
        charge_type_distribution=loss_weight_distributions.charge_type_distribution,
        atom_tokens=list(vocab.atom_tokens),
        charge_tokens=list(vocab.charge_tokens),
        allow_charged=False,
        distributions=loss_weight_distributions,
        representation=representation,
    )
    module = hydra.utils.instantiate(
        cfg.model.module,
        _recursive_=False,
        distributions=prior_distributions,
        loss_weight_distributions=loss_weight_distributions,
        atom_type_weights=atom_w,
        charge_token_weights=charge_w,
        metrics=metrics,
        stability_metrics=stability,
        distribution_metrics=distribution_metrics,
        batch_metrics=batch_metrics,
        allow_charged=False,
        representation=representation.value,
    )
    if loader_split == "train":
        loader = datamodule.train_dataloader()
    elif loader_split == "test":
        loader = datamodule.test_dataloader()[0]
    else:
        raise ValueError(f"unknown loader split: {loader_split}")
    return module, loader, loss_weight_distributions


def build_from_checkpoint(
    checkpoint: Path, sampling_overrides=(), *, loader_split: str = "test"
):
    """Build from saved training config, then apply sampling-only overrides."""
    cfg, source = config_for_checkpoint_inference(
        checkpoint,
        sampling_overrides=sampling_overrides,
    )
    module, loader, distributions = build(cfg, loader_split=loader_split)
    return module, loader, distributions, cfg, source


def load_checkpoint(module, path: Path) -> None:
    load_model_checkpoint(module, path)
