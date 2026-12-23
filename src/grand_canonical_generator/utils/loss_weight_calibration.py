"""Loss-weight calibration via a short probe.

Runs a configurable number of training steps that collect per-loss-term
magnitudes, then derives *balance-only* component weights that equalize each
term's contribution (geometric mean of weights = 1). The result is a set of
ratios; we deliberately do **not** rescale them to hit a target gradient norm.
The learning rate owns step size, and ``gradient_clip_val`` stays a pure spike
catch (see the LR tuner in ``grand_canonical_generator.utils.lr_tuning``).

Two probe modes (``trainer.calibrate_mode``):

- ``"loss"`` (default): read the raw per-term loss magnitudes ``Lᵢ`` that the
  lightning module already logs as ``loss/<key>`` every step, and set
  ``base_weights = geom_mean(L) / Lᵢ``. One backward per step — ~4x cheaper than
  the gradient probe for the handful of loss terms here. Start here.
- ``"grad_norm"``: read per-term gradient norms (``grad_norm/<key>``) and set
  ``base_weights = geom_mean(g) / gᵢ``. Each probe step runs one *extra* backward
  per reported loss term. Escalate to this only if per-task validation metrics
  show an imbalance the loss-based weights did not fix.

We want a *snapshot at initialization*, just a less noisy one. A single batch's
Lᵢ(0) is noisy, so we average over a handful of batches — but the moment the
model starts training, the losses drop at different rates, and a long window
would measure a moving target (faster-dropping terms get smaller averages
purely because they trained more, biasing the weights). To get the smoothing
without the bias, the probe runs with the model **frozen** by default
(``trainer.calibrate_freeze_model``, LR forced to 0): every probe batch then
measures the same init-state model, so more steps only reduce noise. Keep
``calibrate_steps`` modest regardless — a handful (≈10-50) is the sweet spot.

As a diagnostic — not a weight rescale — we still collect the realized
full-model grad-norm during the probe (``grad_2.0_norm_total``) and warn if its
mean sits near or above ``gradient_clip_val``. A norm that high means clipping
fires on most steps and becomes the de-facto LR controller; the fix is a lower
learning rate, not smaller loss weights.

Reuses logging paths already wired through the lightning module: ``loss/<key>``
is emitted every step unconditionally, and the per-loss grad-norm path
(forced to every-step cadence in grad-norm mode) deposits ``grad_norm/<key>``.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Callable

import hydra
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Callback


class _CalibrationProbeCallback(Callback):
    """Collects per-loss-term magnitudes for ``num_steps`` training batches,
    then halts the trainer by setting ``trainer.should_stop``.

    Reads ``<metric_prefix><key>`` entries from ``trainer.callback_metrics``
    (``"loss/"`` in loss mode, ``"grad_norm/"`` in grad-norm mode), keeping only
    the ``component_keys`` (so group sums and totals logged under the same
    prefix are ignored).

    Collection is gated on ``cadence`` because ``callback_metrics`` retains
    stale values between probes: the per-loss grad-norm path only refreshes
    every ``cadence`` steps, so a naive append-every-batch would duplicate each
    sample. ``loss/<key>`` refreshes every step, so loss mode uses cadence 1.
    """

    # Metric key that `lightning_module.on_before_optimizer_step` deposits for
    # the full-model (unclipped) 2-norm via `grad_norm(self, norm_type=2)`.
    TOTAL_NORM_KEY = "grad_2.0_norm_total"

    def __init__(
        self,
        num_steps: int,
        metric_prefix: str,
        component_keys,
        cadence: int = 1,
    ):
        super().__init__()
        self.num_steps = int(num_steps)
        self.metric_prefix = str(metric_prefix)
        self.component_keys = set(component_keys)
        self.cadence = int(cadence)
        self.samples: dict[str, list[float]] = {}
        # Realized full-model grad-norm at the *probe* weights, collected every
        # step. Used only for the clip-headroom diagnostic (not to scale weights).
        self.total_norm_samples: list[float] = []
        self._batches_seen = 0

    @staticmethod
    def _as_float(val) -> float:
        return (
            float(val.detach().cpu()) if isinstance(val, torch.Tensor) else float(val)
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Gate collection on the probe cadence. In grad-norm mode the per-loss
        # path fires when `global_step % cadence == 0` (inside training_step,
        # before the optimizer step); at on_train_batch_end global_step is one
        # higher, so match on batch_idx instead (single epoch, no grad accum).
        if self.cadence > 0 and (batch_idx % self.cadence) == 0:
            for key, val in trainer.callback_metrics.items():
                if not key.startswith(self.metric_prefix):
                    continue
                name = key[len(self.metric_prefix) :]
                if name not in self.component_keys:
                    continue
                self.samples.setdefault(name, []).append(self._as_float(val))

        # The full-model norm is logged every step (no cadence gate), so collect
        # it unconditionally; it's a fresh value each batch.
        total = trainer.callback_metrics.get(self.TOTAL_NORM_KEY)
        if total is not None:
            self.total_norm_samples.append(self._as_float(total))

        self._batches_seen += 1
        if self._batches_seen >= self.num_steps:
            trainer.should_stop = True


def calibrate_loss_weights(
    cfg: DictConfig,
    setup_fn: Callable[..., tuple],
    output_dir: Path | None = None,
) -> dict[str, float] | None:
    """Run a short dry pass to estimate per-loss magnitudes and derive
    balance-only component weights inversely proportional to them.

    The probe caps ``limit_train_batches``, disables sanity-val and validation,
    drops checkpointing, and turns off W&B logging via ``do_train=False`` (the
    trainer is still instantiated; ``trainer.fit`` is invoked from here). In
    grad-norm mode it additionally forces ``log_grad_norms_every_n_steps`` to a
    fixed cadence and ``grad_norms_granularity="component"``.

    Args:
        cfg: The full Hydra config. Probe steps are read from
            ``cfg.trainer.calibrate_steps`` (default 20 — a small smoothing
            window over the init-state snapshot); the probe mode from
            ``cfg.trainer.calibrate_mode`` (``"loss"`` default, or
            ``"grad_norm"``); whether to freeze the model during the probe from
            ``cfg.trainer.calibrate_freeze_model`` (default ``True``).
        setup_fn: A callable matching ``run.setup(cfg) -> (module, datamodule,
            trainer)``. Passed in to avoid an import cycle.
        output_dir: Directory to write ``loss_weights_calibrated.yaml`` into.
            Defaults to the current working directory (the Hydra run directory
            when invoked from ``run.main``).

    Returns:
        The calibrated weights dict on the global-zero rank, ``None`` on others.
    """
    num_steps = int(cfg.trainer.get("calibrate_steps", 20))
    mode = str(cfg.trainer.get("calibrate_mode", "loss"))
    freeze_model = bool(cfg.trainer.get("calibrate_freeze_model", True))
    if mode not in {"loss", "grad_norm"}:
        raise ValueError(
            f"trainer.calibrate_mode must be 'loss' or 'grad_norm', got {mode!r}"
        )
    hydra.utils.log.info(
        f"Calibrating loss weights from {num_steps} {'frozen ' if freeze_model else ''}"
        f"steps (mode={mode!r}, freeze_model={freeze_model})..."
    )

    # Deep-copy the cfg so our overrides don't leak back to the caller.
    # `to_container(resolve=True)` would eagerly resolve interpolations like
    # `${data.vocab.atom_tokens}` — but `data.vocab` is only populated inside
    # `setup_fn` when preprocessing runs, so eager resolution explodes here.
    cal_cfg = copy.deepcopy(cfg)
    OmegaConf.set_struct(cal_cfg, False)

    if mode == "grad_norm":
        # Probe every 50 steps — over a 1000-step run that yields 20 samples per
        # loss term, plenty for averaging. The grad-norm probe is ~10x slower
        # than a normal step (one extra backward per loss term), so running it
        # every step would massively slow calibration for no extra signal.
        cadence = 50
        cal_cfg.model.module.log_grad_norms_every_n_steps = cadence
        cal_cfg.model.module.grad_norms_granularity = "component"
        metric_prefix = "grad_norm/"
    else:
        # Loss mode reads `loss/<key>`, logged every step regardless of the
        # grad-norm cadence — so disable the (expensive) per-term grad probe.
        cadence = 1
        cal_cfg.model.module.log_grad_norms_every_n_steps = 0
        metric_prefix = "loss/"

    cal_cfg.trainer.trainer.max_epochs = 10**6
    cal_cfg.trainer.trainer.limit_train_batches = num_steps
    cal_cfg.trainer.trainer.num_sanity_val_steps = 0
    cal_cfg.trainer.trainer.check_val_every_n_epoch = 10**6
    # Suppress PL's default ModelCheckpoint — the model is at initialization
    # for the entire probe, so persisting it is just disk waste.
    cal_cfg.trainer.trainer.enable_checkpointing = False
    # `setup()` only builds a WandbLogger when do_train=True; disabling it
    # keeps the calibration off the experiment tracker.
    cal_cfg.trainer.do_train = False
    cal_cfg.trainer.do_validate = False
    cal_cfg.trainer.do_predict = False

    if freeze_model:
        # Force every optimizer-group LR to 0 so the model stays at its
        # initialization for the whole probe. Each probe batch then measures the
        # same init-state losses — averaging over `num_steps` reduces noise
        # without the moving-target bias a longer *training* window would
        # introduce (faster-dropping terms otherwise average smaller purely
        # because they trained more). The scheduler reads these as base_lrs and
        # keeps scaling 0 -> 0, so it stays frozen across the run.
        opt_cfg = cal_cfg.model.module.optimizer_config
        for sub in ("optimizer", "aux_optimizer", "emb_optimizer"):
            if sub in opt_cfg and "lr" in opt_cfg[sub]:
                opt_cfg[sub].lr = 0.0

    # Drop the checkpoint callbacks: the model is at initialization for the
    # whole probe, so saving its weights is pure waste of disk (and would
    # also warn about the never-logged monitor metric).
    for key in ("model_checkpoints", "every_n_epochs_checkpoint", "early_stopping"):
        if "callbacks" in cal_cfg and key in cal_cfg.callbacks:
            del cal_cfg.callbacks[key]

    # The component keys to weight are exactly the loss_weights config keys.
    component_keys = list(cfg.model.module.loss_weights.keys())

    cb = _CalibrationProbeCallback(
        num_steps=num_steps,
        metric_prefix=metric_prefix,
        component_keys=component_keys,
        cadence=cadence,
    )
    # `setup_fn` registers the callback with the Trainer at construction time,
    # which is more robust than mutating `trainer.callbacks` after PL's
    # CallbackConnector has already ordered the list.
    #
    # compile_model=False: torch.compile interacts badly with the repeated
    # `torch.autograd.grad(..., retain_graph=True)` calls of the grad-norm probe
    # (one per loss term), and the speedup is not worth it for a short probe.
    module, datamodule, trainer = setup_fn(
        cal_cfg, extra_callbacks=[cb], compile_model=False
    )

    trainer.fit(module, datamodule=datamodule)

    if not trainer.is_global_zero:
        return None

    if not cb.samples:
        what = "loss/<key>" if mode == "loss" else "grad_norm/<key>"
        raise RuntimeError(
            f"No {mode} samples were collected. Ensure the lightning module "
            f"emits '{what}' entries for the configured loss components."
        )

    mean_values = {k: sum(v) / len(v) for k, v in cb.samples.items() if v}
    std_values = {
        k: (sum((x - mean_values[k]) ** 2 for x in v) / len(v)) ** 0.5
        for k, v in cb.samples.items()
        if v
    }

    positive = [n for n in mean_values.values() if n > 0]
    if not positive:
        raise RuntimeError(f"All collected {mode} values were zero.")
    geom_mean = math.exp(sum(math.log(n) for n in positive) / len(positive))

    # Balance-only (geometric-mean=1) weights: equalize each term's contribution
    # while leaving the *relative* scale untouched. These ARE the final weights —
    # ratios only. We do not scale them to a target gradient norm; the learning
    # rate controls magnitude (see Change 1 in the module docstring).
    base_weights = {
        k: float(geom_mean / n) if n > 0 else 1.0 for k, n in mean_values.items()
    }
    weights = dict(base_weights)  # ratios only; LR controls magnitude

    # ── Diagnostic: is the realized norm already eating the clip budget? ──────
    # `total_norm_samples` is the realized full-model grad-norm at the *probe*
    # (uniform) weights. If its mean is near or above gradient_clip_val, clipping
    # fires on most steps and becomes the de-facto step-size control — that is an
    # LR problem, not a loss-weight problem.
    mean_total = (
        sum(cb.total_norm_samples) / len(cb.total_norm_samples)
        if cb.total_norm_samples
        else None
    )
    clip_val = cfg.trainer.trainer.get("gradient_clip_val", None)
    if mean_total is None:
        hydra.utils.log.warning(
            "No full-model grad-norm samples collected during calibration; "
            "skipping the gradient-clip headroom diagnostic. (Ensure the "
            "lightning module logs 'grad_2.0_norm_total'.)"
        )
    elif clip_val and mean_total > 0.7 * float(clip_val):
        hydra.utils.log.warning(
            f"Mean unclipped grad norm ({mean_total:.3g}) is close to or above "
            f"gradient_clip_val ({clip_val}). Clipping will fire on most steps "
            f"and act as your de-facto LR controller. Lower the LR rather than "
            f"the weights."
        )

    out_dir = Path(output_dir) if output_dir is not None else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "loss_weights_calibrated.yaml"
    calibration_meta = {
        "probe_mode": mode,
        "freeze_model": freeze_model,
        "num_steps": num_steps,
        "samples_collected": {k: len(v) for k, v in cb.samples.items()},
        "mean_probe_values": {k: float(v) for k, v in mean_values.items()},
        "std_probe_values": {k: float(v) for k, v in std_values.items()},
        "normalization": "geometric_mean=1 (ratios only; LR controls magnitude)",
        "geometric_mean": float(geom_mean),
        "gradient_clip_val": (float(clip_val) if clip_val else None),
        "measured_mean_total_grad_norm": (
            float(mean_total) if mean_total is not None else None
        ),
        "total_norm_samples": len(cb.total_norm_samples),
    }
    payload = {
        "calibration": calibration_meta,
        "loss_weights": {k: float(v) for k, v in weights.items()},
    }
    out_path.write_text(yaml.safe_dump(payload, sort_keys=True))

    # Full raw probe data for offline plotting / inspection: every per-term
    # sample and every full-model-norm sample (not just the summary stats).
    raw_path = out_dir / "calibration_raw.json"
    raw_path.write_text(
        json.dumps(
            {
                "meta": calibration_meta,
                "loss_weights": {k: float(v) for k, v in weights.items()},
                # {term: [value per probe step]} — Lᵢ in loss mode, grad-norm
                # in grad_norm mode.
                "per_term_samples": {
                    k: [float(x) for x in v] for k, v in cb.samples.items()
                },
                # Realized full-model (unclipped) grad-norm per probe step.
                "total_grad_norm_samples": [
                    float(x) for x in cb.total_norm_samples
                ],
            },
            indent=2,
        )
    )

    pretty_weights = "\n".join(
        f"   {k}: {v:.6g}" for k, v in sorted(weights.items())
    )
    probe_norm_str = f"{mean_total:.4g}" if mean_total is not None else "n/a"
    hydra.utils.log.info(
        f"Calibrated loss weights written to {out_path} "
        f"(raw samples: {raw_path}).\n"
        f"mode={mode!r}, freeze_model={freeze_model}, ratios only "
        f"(no global scaling; LR owns magnitude).\n"
        f"measured mean full-model grad-norm={probe_norm_str} "
        f"(gradient_clip_val={clip_val}).\n"
        f"loss_weights:\n{pretty_weights}"
    )
    return weights
