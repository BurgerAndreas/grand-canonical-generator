"""Hydra / Lightning run wiring: trainer callbacks and the W&B run id."""

import os
import signal
import threading
import time
import warnings
from pathlib import Path

import hydra
import wandb
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Callback
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
)

from grand_canonical_generator.utils.checkpoint_retention import (
    DEFAULT_CHECKPOINT_DIRECTORIES,
    prune_run_checkpoints,
)

_WALLTIME_CHECKPOINT_REQUESTED = False


def install_walltime_signal_handler() -> None:
    """Request a checkpoint when Slurm gives the job its preemption warning.

    The handler only flips a flag. Actual checkpoint I/O happens from a
    Lightning callback at the end of the current training batch, avoiding
    unsafe filesystem/CUDA work inside the POSIX signal handler.
    """
    def _request_checkpoint(signum, _frame):
        del signum
        global _WALLTIME_CHECKPOINT_REQUESTED
        _WALLTIME_CHECKPOINT_REQUESTED = True

    signal.signal(signal.SIGUSR1, _request_checkpoint)
    signal.signal(signal.SIGTERM, _request_checkpoint)


def _consume_walltime_checkpoint_request() -> bool:
    global _WALLTIME_CHECKPOINT_REQUESTED
    requested = _WALLTIME_CHECKPOINT_REQUESTED
    _WALLTIME_CHECKPOINT_REQUESTED = False
    return requested


class MorphModelCheckpoint(ModelCheckpoint):
    """Model checkpoint used by Grand-Canonical Generator training jobs."""

    def __init__(self, *args, keep_latest_checkpoint_only: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_latest_checkpoint_only = keep_latest_checkpoint_only

    def _save_checkpoint(self, trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        if not self.keep_latest_checkpoint_only or not trainer.is_global_zero:
            return

        checkpoint_path = Path(filepath)
        directory_names = tuple(
            dict.fromkeys(
                (*DEFAULT_CHECKPOINT_DIRECTORIES, checkpoint_path.parent.name)
            )
        )
        try:
            prune_run_checkpoints(
                checkpoint_path.parent.parent,
                directory_names=directory_names,
            )
        except OSError as error:
            warnings.warn(
                f"Could not prune old checkpoints after saving {filepath}: {error}",
                stacklevel=2,
            )


class SignalModelCheckpoint(MorphModelCheckpoint):
    """ModelCheckpoint that also saves at the next safe batch after USR1."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if not trainer.is_global_zero or not _consume_walltime_checkpoint_request():
            return
        monitor_candidates = self._monitor_candidates(trainer)
        self._save_topk_checkpoint(trainer, monitor_candidates)
        print(
            f"Received walltime signal; saved checkpoint at global step "
            f"{trainer.global_step}.",
            flush=True,
        )


def _as_python_float(value) -> float | None:
    """Convert a logged or returned loss to a host float.

    Call only from the training thread. ``.item()`` on a CUDA tensor is a
    device-to-host sync; the progress callback uses this on the step-interval
    print path, which already stalls for checkpoint I/O.
    """
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "item"):
        return float(value.item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _train_loss_from_outputs(outputs) -> float | None:
    if outputs is None:
        return None
    if isinstance(outputs, dict):
        outputs = outputs.get("loss")
    return _as_python_float(outputs)


def _train_loss_from_metrics(trainer) -> float | None:
    metrics = getattr(trainer, "callback_metrics", None) or {}
    return _as_python_float(metrics.get("loss/train"))


class PeriodicProgressPrinter(Callback):
    """Print sparse progress even while Lightning's tqdm output is buffered.

    A daemon heartbeat reports once per wall-clock interval, including while
    the trainer is blocked waiting for its first dataloader batch.  Batch-end
    reports at an exact step cadence make long-running logs easy to inspect.
    Train loss is sampled on that step cadence (a host sync) and reused on
    heartbeats so the 60 s line does not add extra device-to-host traffic.
    """

    def __init__(self, interval_seconds: float = 60.0, every_n_steps: int = 500):
        super().__init__()
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        if every_n_steps <= 0:
            raise ValueError("every_n_steps must be positive")
        self.interval_seconds = float(interval_seconds)
        self.every_n_steps = int(every_n_steps)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at = 0.0
        self._trainer = None
        self._last_train_loss: float | None = None

    def _print_progress(self, reason: str) -> None:
        trainer = self._trainer
        if trainer is None or not trainer.is_global_zero:
            return
        elapsed = max(time.monotonic() - self._started_at, 1e-9)
        step = int(trainer.global_step)
        loss_suffix = ""
        if self._last_train_loss is not None:
            loss_suffix = f", train loss={self._last_train_loss:.2e}"
        print(
            f"Training progress ({reason}): step={step}, "
            f"elapsed={elapsed / 60.0:.1f} min, average={step / elapsed:.3f} step/s"
            f"{loss_suffix}",
            flush=True,
        )

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._print_progress("heartbeat")

    def on_train_start(self, trainer, pl_module) -> None:
        del pl_module
        if not trainer.is_global_zero:
            return
        self._trainer = trainer
        self._started_at = time.monotonic()
        self._last_train_loss = None
        self._stop.clear()
        self._print_progress("start")
        self._thread = threading.Thread(
            target=self._heartbeat,
            name="grand-canonical-generator-progress-heartbeat",
            daemon=True,
        )
        self._thread.start()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        del pl_module, batch, batch_idx
        if trainer.global_step > 0 and trainer.global_step % self.every_n_steps == 0:
            loss = _train_loss_from_outputs(outputs)
            if loss is None:
                loss = _train_loss_from_metrics(trainer)
            if loss is not None:
                self._last_train_loss = loss
            self._print_progress("step interval")

    def _finish(self, reason: str) -> None:
        if self._trainer is None:
            return
        self._print_progress(reason)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None
        self._trainer = None

    def on_train_end(self, trainer, pl_module) -> None:
        del trainer, pl_module
        self._finish("finished")

    def on_exception(self, trainer, pl_module, exception) -> None:
        del trainer, pl_module, exception
        self._finish("exception")


DEFAULT_MIDFIT_VAL_EPOCHS = 1000


def midfit_validation_enabled(cfg) -> bool:
    """True only when mid-fit Lightning ``sample()`` validation is opted in."""
    if cfg is None:
        return False
    if isinstance(cfg, dict):
        trainer = cfg.get("trainer") or {}
        return bool(trainer.get("enable_midfit_validation", False))
    return bool(
        OmegaConf.select(cfg, "trainer.enable_midfit_validation", default=False)
    )


def apply_midfit_validation_policy(trainer_kwargs: dict, cfg) -> dict:
    """Disable Lightning validation during ``fit`` unless explicitly enabled.

    ``LightningModule.validation_step`` calls ``sample()``. Old Hydra / launcher
    overrides of ``limit_val_batches`` or ``check_val_every_n_epoch`` do not
    restore mid-fit eval; set ``trainer.enable_midfit_validation=true``.
    """
    if midfit_validation_enabled(cfg):
        return trainer_kwargs
    trainer_kwargs["limit_val_batches"] = 0
    trainer_kwargs["num_sanity_val_steps"] = 0
    trainer_kwargs["check_val_every_n_epoch"] = DEFAULT_MIDFIT_VAL_EPOCHS
    return trainer_kwargs


def build_callbacks(cfg: DictConfig) -> list[Callback]:
    callbacks: list[Callback] = []
    fit_validate = midfit_validation_enabled(cfg)

    if fit_validate and "early_stopping" in cfg.callbacks:
        hydra.utils.log.info("Adding callback <EarlyStopping>")
        es_cfg = cfg.callbacks.early_stopping
        # stopping_threshold (optional): halt the moment the monitored metric
        # crosses this value (>= for mode=max), independent of the plateau path.
        # Used to stop a run once validity reaches a target (e.g. 0.8).
        callbacks.append(
            EarlyStopping(
                monitor=cfg.callbacks.monitor_metric,
                mode=cfg.callbacks.monitor_metric_mode,
                patience=es_cfg.patience,
                verbose=es_cfg.verbose,
                stopping_threshold=es_cfg.get("stopping_threshold", None),
            )
        )
    elif "early_stopping" in cfg.callbacks:
        hydra.utils.log.info(
            "Skipping <EarlyStopping>: mid-fit validation is off "
            "(trainer.enable_midfit_validation=true to restore)"
        )

    if fit_validate and "model_checkpoints" in cfg.callbacks:
        hydra.utils.log.info("Adding callback <ModelCheckpoint>")
        callbacks.append(
            MorphModelCheckpoint(
                dirpath=cfg.callbacks.model_checkpoints.dirpath,
                monitor=cfg.callbacks.monitor_metric,
                mode=cfg.callbacks.monitor_metric_mode,
                save_top_k=cfg.callbacks.model_checkpoints.save_top_k,
                verbose=cfg.callbacks.model_checkpoints.verbose,
                save_last=cfg.callbacks.model_checkpoints.save_last,
                keep_latest_checkpoint_only=cfg.callbacks.model_checkpoints.get(
                    "keep_latest_checkpoint_only", False
                ),
            )
        )
    elif "model_checkpoints" in cfg.callbacks:
        hydra.utils.log.info(
            "Skipping val-monitored <ModelCheckpoint>: mid-fit validation is off"
        )

    if "every_n_epochs_checkpoint" in cfg.callbacks:
        cb_cfg = cfg.callbacks.every_n_epochs_checkpoint
        hydra.utils.log.info(
            f"Adding callback <ModelCheckpoint> for every {cb_cfg.every_n_epochs} epochs"
        )
        # Keep best-by-validation separate from latest-for-resume. Lightning only saves
        # train-epoch checkpoints when save_on_train_epoch_end=True if validation is not
        # run every epoch.
        callbacks.append(
            MorphModelCheckpoint(
                dirpath=cb_cfg.dirpath,
                every_n_epochs=cb_cfg.every_n_epochs,
                save_top_k=cb_cfg.save_top_k,
                verbose=cb_cfg.verbose,
                save_last=cb_cfg.save_last,
                save_on_train_epoch_end=cb_cfg.get("save_on_train_epoch_end", None),
                keep_latest_checkpoint_only=cb_cfg.get(
                    "keep_latest_checkpoint_only", False
                ),
            )
        )

    # Optional walltime-resume checkpoint. Submission scripts can add this
    # block dynamically without changing the default checkpoint cadence used by
    # ordinary runs. Shared retention keeps one checkpoint across all callbacks.
    if "step_checkpoint" in cfg.callbacks:
        cb_cfg = cfg.callbacks.step_checkpoint
        hydra.utils.log.info(
            "Adding callback <ModelCheckpoint> for every "
            f"{cb_cfg.every_n_train_steps} training steps"
        )
        checkpoint_cls = (
            SignalModelCheckpoint
            if cb_cfg.get("signal_checkpoint", False)
            else MorphModelCheckpoint
        )
        callbacks.append(
            checkpoint_cls(
                dirpath=cb_cfg.dirpath,
                every_n_train_steps=cb_cfg.every_n_train_steps,
                monitor=cb_cfg.get("monitor", None),
                mode=cb_cfg.get("mode", "min"),
                save_top_k=cb_cfg.save_top_k,
                verbose=cb_cfg.verbose,
                save_last=cb_cfg.get("save_last", False),
                save_on_train_epoch_end=False,
                keep_latest_checkpoint_only=cb_cfg.get(
                    "keep_latest_checkpoint_only", False
                ),
            )
        )

    if "progress" in cfg.callbacks:
        cb_cfg = cfg.callbacks.progress
        hydra.utils.log.info(
            "Adding callback <PeriodicProgressPrinter> every "
            f"{cb_cfg.interval_seconds} seconds / {cb_cfg.every_n_steps} steps"
        )
        callbacks.append(
            PeriodicProgressPrinter(
                interval_seconds=cb_cfg.interval_seconds,
                every_n_steps=cb_cfg.every_n_steps,
            )
        )

    return callbacks


def bootstrap_run_id() -> None:
    """Ensure GRAND_CANONICAL_GENERATOR_RUN_ID / WANDB_RUN_ID exist before Hydra composes (matches hydra.run.dir).

    Hydra output dir is outputs/<data>/<cfg>/<YYYY-MM-DD>/<this id>. Single-process: generates
    a wandb-style id. Multi-process (torchrun): id must be set in the environment before launch
    so every rank shares the same output directory and run.
    """
    if os.environ.get("GRAND_CANONICAL_GENERATOR_RUN_ID"):
        os.environ.setdefault("WANDB_RUN_ID", os.environ["GRAND_CANONICAL_GENERATOR_RUN_ID"])
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        raise RuntimeError(
            "Multi-process runs require GRAND_CANONICAL_GENERATOR_RUN_ID in the environment (use the same "
            "value as WANDB_RUN_ID). Example:\n"
            '  export GRAND_CANONICAL_GENERATOR_RUN_ID="$(python -c "import wandb; print(wandb.util.generate_id())")"\n'
            '  export WANDB_RUN_ID="$GRAND_CANONICAL_GENERATOR_RUN_ID"'
        )

    rid = wandb.util.generate_id()
    os.environ["GRAND_CANONICAL_GENERATOR_RUN_ID"] = rid
    os.environ["WANDB_RUN_ID"] = rid
