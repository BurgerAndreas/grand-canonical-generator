"""Versioned, configuration-complete Grand-Canonical Generator checkpoint metadata."""

from __future__ import annotations

import subprocess
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    from collections.abc import Iterable

CHECKPOINT_METADATA_KEY = "morph_checkpoint"
CHECKPOINT_SCHEMA_VERSION = 1
# These settings control how samples are drawn or where evaluation data are
# read. They do not change the trained network architecture.
DEFAULT_SAMPLING_OVERRIDE_PREFIXES = (
    "seed",
    "data.root_path",
    "data.archive_root",
    "data.activity",
    "data.chemical_potential",
    "data.source_fixed_n",
    "data.prior_coordinate_family",
    "data.preprocessing.",
    "data.datamodule.batch_size.",
    "data.datamodule.num_workers.",
    "integrator.",
    "model.integrator.",
    "model.insertion_params.candidate_scoring_temperature",
    "model.module.use_ema_for_eval",
    "trainer.do_",
    "trainer.trainer.",
)

DEFAULT_TRAINING_RESUME_OVERRIDE_PREFIXES = (
    "seed",
    "trainer.checkpoint_path",
    "trainer.do_",
    "trainer.trainer.accelerator",
    "trainer.trainer.check_val_every_n_epoch",
    "trainer.trainer.devices",
    "trainer.trainer.limit_test_batches",
    "trainer.trainer.limit_train_batches",
    "trainer.trainer.limit_val_batches",
    "trainer.trainer.log_every_n_steps",
    "trainer.trainer.max_epochs",
    "trainer.trainer.max_steps",
    "trainer.trainer.max_time",
    "trainer.trainer.num_nodes",
    "trainer.trainer.num_sanity_val_steps",
    "trainer.trainer.strategy",
    "trainer.trainer.val_check_interval",
    "model.deterministic_graph_reductions",
    "integrator.integrator.num_integration_steps",
    "data.datamodule.num_workers.",
    "data.datamodule.prefetch_factor",
)

_INTEGRATOR_CONFIG_PREFIXES = (
    "integrator.integrator.",
    "model.integrator.",
    "model.module.integrator.",
)


def snapshot_resolved_config(cfg: DictConfig) -> DictConfig:
    """Return a detached configuration snapshot, resolving when possible."""
    try:
        container = OmegaConf.to_container(cfg, resolve=True)
    except Exception:
        container = OmegaConf.to_container(cfg, resolve=False)
    return OmegaConf.create(container)


def _git_commit(repo_root: Path | None = None) -> str | None:
    root = repo_root or Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def build_checkpoint_metadata(
    cfg: DictConfig,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build the metadata embedded in every newly saved model checkpoint."""
    resolved = snapshot_resolved_config(cfg)
    representation = resolved.get("representation")
    model_config = resolved.get("model")
    data_config = resolved.get("data")
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(repo_root),
        "representation": representation,
        "model_config": (
            OmegaConf.to_container(model_config, resolve=False)
            if model_config is not None
            else None
        ),
        "data_config": (
            OmegaConf.to_container(data_config, resolve=False)
            if data_config is not None
            else None
        ),
        "resolved_config": OmegaConf.to_container(resolved, resolve=False),
    }


def attach_checkpoint_metadata(module: Any, cfg: DictConfig) -> None:
    """Attach metadata that the Lightning module writes at checkpoint time."""
    module._morph_checkpoint_metadata = build_checkpoint_metadata(cfg)


def embed_checkpoint_metadata(module: Any, checkpoint: dict[str, Any]) -> None:
    """Copy attached metadata into a Lightning checkpoint payload."""
    metadata = getattr(module, "_morph_checkpoint_metadata", None)
    if metadata is not None:
        checkpoint[CHECKPOINT_METADATA_KEY] = deepcopy(metadata)


def load_checkpoint_config(
    checkpoint_path: str | Path,
    *,
    checkpoint: dict[str, Any] | None = None,
) -> tuple[DictConfig | None, str]:
    """Load the best available saved config.

    Returns ``(config, source)`` where source is ``embedded`` or ``missing``.
    """
    path = Path(checkpoint_path)
    if checkpoint is None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    metadata = checkpoint.get(CHECKPOINT_METADATA_KEY) or {}
    schema_version = metadata.get("schema_version")
    if schema_version is not None and int(schema_version) > CHECKPOINT_SCHEMA_VERSION:
        raise RuntimeError(
            f"checkpoint schema {schema_version} is newer than supported schema "
            f"{CHECKPOINT_SCHEMA_VERSION}: {path}"
        )
    resolved = metadata.get("resolved_config")
    if resolved is not None:
        return OmegaConf.create(resolved), "embedded"

    return None, "missing"


def has_complete_config(cfg: DictConfig | None) -> bool:
    """Return whether a saved config can construct a complete Grand-Canonical Generator run."""
    if cfg is None:
        return False
    return all(key in cfg for key in ("data", "model", "representation", "trainer"))


def _override_key(token: str) -> str:
    key = str(token).partition("=")[0].lstrip("+")
    return key


def _override_allowed(key: str, prefixes: tuple[str, ...]) -> bool:
    return any(
        key.startswith(prefix) if prefix.endswith((".", "_")) else key == prefix
        for prefix in prefixes
    )


def validate_sampling_overrides(
    overrides: Iterable[str],
    *,
    allowed_prefixes: Iterable[str] = DEFAULT_SAMPLING_OVERRIDE_PREFIXES,
) -> None:
    """Reject explicit overrides that can alter the trained architecture."""
    prefixes = tuple(allowed_prefixes)

    rejected = [
        _override_key(token)
        for token in overrides
        if not _override_allowed(_override_key(token), prefixes)
    ]
    if rejected:
        raise ValueError(
            "checkpoint inference accepts sampling overrides only; rejected: "
            + ", ".join(sorted(set(rejected)))
        )


def apply_sampling_overrides(
    cfg: DictConfig,
    overrides: Iterable[str],
    *,
    allowed_prefixes: Iterable[str] = DEFAULT_SAMPLING_OVERRIDE_PREFIXES,
) -> DictConfig:
    """Apply validated explicit sampling overrides to a saved configuration."""
    tokens = list(overrides)
    validate_sampling_overrides(tokens, allowed_prefixes=allowed_prefixes)
    if not tokens:
        return cfg
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(tokens))

    # Resolved checkpoint snapshots detach Hydra interpolation aliases. Keep the
    # root, model, and module integrator copies synchronized for runtime overrides.
    for token in tokens:
        key = _override_key(token)
        source_prefix = next(
            (
                prefix
                for prefix in _INTEGRATOR_CONFIG_PREFIXES
                if key.startswith(prefix)
            ),
            None,
        )
        if source_prefix is None:
            continue
        suffix = key.removeprefix(source_prefix)
        value = OmegaConf.select(
            OmegaConf.from_dotlist([token.lstrip("+")]),
            key,
        )
        for prefix in _INTEGRATOR_CONFIG_PREFIXES:
            OmegaConf.update(
                cfg,
                f"{prefix}{suffix}",
                deepcopy(value),
                merge=False,
                force_add=True,
            )
    return cfg


def config_for_checkpoint_inference(
    checkpoint_path: str | Path,
    *,
    sampling_overrides: Iterable[str] = (),
    allowed_prefixes: Iterable[str] = DEFAULT_SAMPLING_OVERRIDE_PREFIXES,
) -> tuple[DictConfig, str]:
    """Load the complete configuration saved with a checkpoint."""
    saved, source = load_checkpoint_config(checkpoint_path)
    if not has_complete_config(saved):
        raise RuntimeError(
            f"checkpoint {checkpoint_path} has no complete saved configuration"
        )
    cfg = snapshot_resolved_config(saved)
    cfg = apply_sampling_overrides(
        cfg, sampling_overrides, allowed_prefixes=allowed_prefixes
    )
    return cfg, source


def config_for_checkpoint_training_resume(
    checkpoint_path: str | Path,
    *,
    task_overrides: Iterable[str] = (),
    allowed_prefixes: Iterable[str] = DEFAULT_TRAINING_RESUME_OVERRIDE_PREFIXES,
) -> tuple[DictConfig, str, tuple[str, ...], tuple[str, ...]]:
    """Load a training config from a checkpoint and apply safe runtime overrides.

    Architecture, data, optimizer, and loss settings come from the immutable
    checkpoint snapshot. Explicit runtime controls can change through the
    allowlist. Other current Hydra overrides are reported and ignored.
    """
    saved, source = load_checkpoint_config(checkpoint_path)
    if not has_complete_config(saved):
        raise RuntimeError(
            f"checkpoint {checkpoint_path} has no complete saved configuration"
        )

    prefixes = tuple(allowed_prefixes)
    applied = []
    ignored = []
    for token in task_overrides:
        key = _override_key(token)
        if _override_allowed(key, prefixes):
            applied.append(str(token))
        else:
            ignored.append(str(token))

    cfg = snapshot_resolved_config(saved)
    OmegaConf.set_struct(cfg, False)
    if applied:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(applied))
    if "trainer" not in cfg:
        cfg.trainer = {}
    cfg.trainer.checkpoint_path = str(checkpoint_path)
    return cfg, source, tuple(applied), tuple(ignored)


def load_model_checkpoint(
    module: Any,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Load current model weights with exact parameter-name and shape matching."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    module.load_state_dict(state, strict=True)
    return checkpoint
