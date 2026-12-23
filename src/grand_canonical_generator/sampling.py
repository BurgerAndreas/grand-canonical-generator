"""Build Grand-Canonical Generator models for checkpoint-based sampling and evaluation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from grand_canonical_generator.checkpointing import (
    config_for_checkpoint_inference,
    load_model_checkpoint,
)
from grand_canonical_generator.utils.env import load_repo_env

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _load_repo_env() -> None:
    """Load repository environment values that are not already set."""
    repo = Path(__file__).resolve().parents[2]
    load_repo_env(repo)


def _register_resolvers() -> None:
    from omegaconf import OmegaConf

    for name, function in {
        "oc.eval": eval,
        "len": lambda value: len(value),
        "if": lambda condition, true_value, false_value: (
            true_value if condition else false_value
        ),
        "eq": lambda left, right: left == right,
    }.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, function)


def _build_module(cfg):
    """Build a sampling module without opening a training dataset."""
    import hydra
    from omegaconf import OmegaConf

    from grand_canonical_generator.dataset.core.representation import (
        Representation,
        project_distributions_to_representation,
    )
    from grand_canonical_generator.dataset.core.vocab import setup_token_weights
    from grand_canonical_generator.utils.metrics import init_metrics
    from grand_canonical_generator.utils.vocab_utils import init_uniform_prior

    OmegaConf.set_struct(cfg, False)
    preprocessing = hydra.utils.instantiate(cfg.data.preprocessing)
    vocab = preprocessing.vocab
    distributions = preprocessing.distributions
    loss_weight_distributions = deepcopy(distributions)
    representation = Representation(cfg.representation)
    token_prior = project_distributions_to_representation(
        init_uniform_prior(distributions), vocab, representation
    )
    cfg.data.vocab = vocab

    allow_charged = bool(cfg.data.get("allow_charged", False))
    metrics, stability, distribution_metrics, batch_metrics = init_metrics(
        train_smiles=None,
        target_n_atoms_distribution=loss_weight_distributions.n_atoms_distribution,
        atom_type_distribution=loss_weight_distributions.atom_type_distribution,
        charge_type_distribution=loss_weight_distributions.charge_type_distribution,
        atom_tokens=list(vocab.atom_tokens),
        charge_tokens=list(vocab.charge_tokens),
        allow_charged=allow_charged,
        distributions=loss_weight_distributions,
        representation=representation,
    )
    token_weighting = cfg.model.token_weighting
    atom_weights, charge_weights = setup_token_weights(
        vocab=vocab,
        distributions=loss_weight_distributions,
        weight_alpha=token_weighting.weight_alpha,
        type_loss_token_weights=token_weighting.type_loss_token_weights,
    )
    module = hydra.utils.instantiate(
        cfg.model.module,
        _recursive_=False,
        distributions=token_prior,
        loss_weight_distributions=loss_weight_distributions,
        atom_type_weights=atom_weights,
        charge_token_weights=charge_weights,
        metrics=metrics,
        stability_metrics=stability,
        distribution_metrics=distribution_metrics,
        batch_metrics=batch_metrics,
        allow_charged=allow_charged,
        representation=representation.value,
    )
    return module, vocab, distributions


def load_checkpoint(module, checkpoint_path) -> None:
    """Load a checkpoint with exact state-dictionary matching."""
    load_model_checkpoint(module, checkpoint_path)


def build_sampling_module(
    overrides,
    checkpoint=None,
    *,
    sampling_overrides=None,
):
    """Build a sampling module from a config or embedded checkpoint config."""
    import torch
    from hydra import compose, initialize_config_dir

    _load_repo_env()
    _register_resolvers()
    torch.set_float32_matmul_precision("medium")

    if checkpoint is not None:
        cfg, source = config_for_checkpoint_inference(
            checkpoint,
            sampling_overrides=list(sampling_overrides or []),
        )
        print(f"[build_sampling_module] using {source} checkpoint configuration")
    else:
        with initialize_config_dir(
            config_dir=str(_CONFIG_DIR), version_base="1.1"
        ):
            cfg = compose(config_name="default", overrides=list(overrides))

    module, vocab, distributions = _build_module(cfg)
    if checkpoint is not None:
        load_checkpoint(module, Path(checkpoint))
    return module, vocab, distributions, cfg
