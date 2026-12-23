"""Manual log-grid learning-rate sweep for the Muon + auxiliary-AdamW setup.

Lightning's ``lr_find`` assumes a single LR knob, but our optimizer
(``MuonWithAuxAdam``) has *two* coupled regimes:

- the **Muon** group (orthogonalized hidden/backbone matrices), and
- the **AdamW-style** groups (embeddings/head matrices + scalars/biases/norms).

Muon's orthogonalized update is norm-controlled, so it tolerates and benefits
from a larger LR than the AdamW groups; the two are not swept independently.
The recommended order, which this module implements, is:

  (a) calibrate ratio-only loss weights and **freeze** them
      (``grand_canonical_generator.utils.loss_weight_calibration``),
  (b) sweep the **Muon LR** over a short log grid holding the AdamW LR fixed —
      this is the primary knob,
  (c) optionally **refine the AdamW LR** as a secondary knob with the Muon LR
      pinned to the stage-(b) winner.

Each axis is swept **adaptively**: if the best point lands on a grid edge, the
grid is extended one geometric step past that edge and re-evaluated, repeating
until the optimum is interior (or a divergence / expansion cap stops it). So the
initial grid only needs to be a reasonable starting guess — the sweep brackets
the minimum on its own.

Each trial is a short ``trainer.fit`` from initialization (W&B disabled,
checkpointing off, validation off) re-seeded identically so trials differ only
in LR. The warmup schedule is shortened so the trial actually probes near the
nominal LR rather than the tail of a 2000-step warmup. The score is the mean of
the last ``tune_lr_tail`` training-loss values.

This does NOT touch loss weights — run calibration first and freeze them, since
an LR found against different weighting would be invalid (the old, now-deleted,
weight auto-scaling entangled the two).
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
from pathlib import Path
from typing import Callable

import hydra
import pytorch_lightning as pl
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Callback


class _TrialMetricCallback(Callback):
    """Collects a scalar training metric (and per-group grad norms) for
    ``num_steps`` batches, then halts the trainer.

    Reads ``metric_key`` and any ``grad_2.0_norm_pg/<name>`` entries from
    ``trainer.callback_metrics`` each step.
    """

    PG_PREFIX = "grad_2.0_norm_pg/"

    def __init__(self, num_steps: int, metric_key: str, tail: int):
        super().__init__()
        self.num_steps = int(num_steps)
        self.metric_key = str(metric_key)
        self.tail = int(tail)
        self.values: list[float] = []
        self.pg_norms: dict[str, list[float]] = {}
        self._seen = 0

    @staticmethod
    def _as_float(val) -> float:
        return (
            float(val.detach().cpu()) if isinstance(val, torch.Tensor) else float(val)
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        val = trainer.callback_metrics.get(self.metric_key)
        if val is not None:
            self.values.append(self._as_float(val))
        for key, v in trainer.callback_metrics.items():
            if key.startswith(self.PG_PREFIX):
                self.pg_norms.setdefault(
                    key[len(self.PG_PREFIX) :], []
                ).append(self._as_float(v))
        self._seen += 1
        if self._seen >= self.num_steps:
            trainer.should_stop = True

    def score(self) -> float:
        """Mean of the last ``tail`` finite metric values (lower is better).

        Returns ``inf`` when nothing finite was collected (e.g. the run
        diverged to NaN), so a blown-up LR sorts last.
        """
        finite = [v for v in self.values if math.isfinite(v)]
        if not finite:
            return float("inf")
        tail = finite[-self.tail :] if self.tail > 0 else finite
        return sum(tail) / len(tail)

    def mean_pg_norms(self) -> dict[str, float]:
        return {
            k: (sum(v) / len(v)) for k, v in self.pg_norms.items() if v
        }


def _run_trial(
    cfg: DictConfig,
    setup_fn: Callable[..., tuple],
    *,
    muon_lr: float,
    aux_lr: float,
    emb_lr: float,
    steps: int,
    metric_key: str,
    tail: int,
    seed: int,
) -> dict:
    """Run one short trial at the given LRs.

    Returns a record with the trial LRs, the summary ``score`` and mean
    per-group grad norms, plus the full per-step ``loss_curve`` and
    ``pg_norm_curves`` for offline plotting.
    """
    # Re-seed so data order + init are identical across trials -> differences are
    # purely due to LR.
    pl.seed_everything(seed, workers=True)

    trial_cfg = copy.deepcopy(cfg)
    OmegaConf.set_struct(trial_cfg, False)

    oc = trial_cfg.model.module.optimizer_config
    oc.optimizer.lr = float(muon_lr)
    oc.aux_optimizer.lr = float(aux_lr)
    oc.emb_optimizer.lr = float(emb_lr)
    trial_cfg.model.module.log_grad_norms_every_n_steps = 0
    trial_cfg.trainer.trainer.max_epochs = 10**6
    trial_cfg.trainer.trainer.max_steps = steps
    trial_cfg.trainer.trainer.limit_train_batches = steps
    trial_cfg.trainer.trainer.num_sanity_val_steps = 0
    trial_cfg.trainer.trainer.check_val_every_n_epoch = 10**6
    trial_cfg.trainer.trainer.enable_checkpointing = False
    trial_cfg.trainer.do_train = False  # disable W&B logger in setup()
    trial_cfg.trainer.do_validate = False
    trial_cfg.trainer.do_predict = False

    for key in ("model_checkpoints", "every_n_epochs_checkpoint", "early_stopping"):
        if "callbacks" in trial_cfg and key in trial_cfg.callbacks:
            del trial_cfg.callbacks[key]

    cb = _TrialMetricCallback(num_steps=steps, metric_key=metric_key, tail=tail)
    # compile_model=False: each trial is short; compile startup would dominate.
    module, datamodule, trainer = setup_fn(
        trial_cfg, extra_callbacks=[cb], compile_model=False
    )
    trainer.fit(module, datamodule=datamodule)

    record = {
        "muon_lr": float(muon_lr),
        "aux_lr": float(aux_lr),
        "emb_lr": float(emb_lr),
        "score": float(cb.score()),
        "mean_pg_norms": {k: float(v) for k, v in cb.mean_pg_norms().items()},
        # Full per-step traces for plotting / inspection.
        "loss_curve": [float(v) for v in cb.values],
        "pg_norm_curves": {
            k: [float(x) for x in v] for k, v in cb.pg_norms.items()
        },
    }

    # Free GPU memory before the next trial.
    del module, datamodule, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return record


def _geom_ratio(grid: list[float]) -> float:
    """Multiplicative step of a (assumed roughly geometric) sorted grid.

    Used to extend the grid one ``xratio`` step past an edge. Falls back to 2.0
    for degenerate grids (single point / non-positive).
    """
    g = sorted(float(x) for x in grid)
    if len(g) < 2 or g[0] <= 0:
        return 2.0
    return (g[-1] / g[0]) ** (1.0 / (len(g) - 1))


def _sweep_axis(
    initial_grid: list[float],
    run_point: Callable[[float], dict],
    *,
    max_expansions: int,
    label: str,
    expand_low: bool = True,
    expand_high: bool = True,
) -> tuple[list[dict], dict]:
    """Evaluate ``initial_grid``, then adaptively extend past whichever edge holds
    the best (finite) score until the optimum is interior or capped.

    Each ``run_point(lr)`` returns a trial record (see ``_run_trial``); this tags
    it with the expansion ``round`` it was evaluated in. Returns
    ``(records_sorted_by_lr, best_record)``.

    Expansion stops when: the best score is interior, the best edge score is
    non-finite (diverged — don't chase it further), or ``max_expansions`` rounds
    of widening have happened. ``run_point`` is never called twice for the same
    LR (results are cached), so re-evaluating overlapping grids is free.
    """
    ratio = _geom_ratio(initial_grid)
    evaluated: dict[float, dict] = {}
    pending = sorted({float(x) for x in initial_grid})
    rnd = 0
    expansions = 0

    while pending:
        for lr in pending:
            if lr in evaluated:
                continue
            rec = run_point(lr)
            rec["round"] = rnd
            evaluated[lr] = rec
            hydra.utils.log.info(
                f"  [{label}] LR {lr:.4g} -> score={rec['score']:.5g} "
                f"(round {rnd})"
            )

        lrs = sorted(evaluated)
        best_lr = min(evaluated, key=lambda k: evaluated[k]["score"])

        pending = []
        if expansions < max_expansions and math.isfinite(
            evaluated[best_lr]["score"]
        ):
            # Only widen toward an edge that actually holds the best point.
            if expand_low and best_lr == lrs[0]:
                lo = lrs[0] / ratio
                if lo > 0 and lo not in evaluated:
                    pending.append(lo)
            if expand_high and best_lr == lrs[-1]:
                hi = lrs[-1] * ratio
                if hi not in evaluated:
                    pending.append(hi)

        if pending:
            rnd += 1
            expansions += 1
            edge = "low" if pending[0] < lrs[0] else "high"
            hydra.utils.log.info(
                f"  [{label}] best {best_lr:.4g} is on the {edge} edge; "
                f"expanding to {[f'{p:.4g}' for p in pending]} "
                f"(expansion {expansions}/{max_expansions})"
            )

    if expansions >= max_expansions and best_lr in (lrs[0], lrs[-1]):
        hydra.utils.log.warning(
            f"  [{label}] hit max_expansions ({max_expansions}) with the best LR "
            f"({best_lr:.4g}) still on a grid edge — the optimum may lie further "
            f"out. Raise trainer.tune_lr_max_expansions to keep widening."
        )

    records = [evaluated[k] for k in sorted(evaluated)]
    return records, evaluated[best_lr]


def tune_learning_rates(
    cfg: DictConfig,
    setup_fn: Callable[..., tuple],
    output_dir: Path | None = None,
) -> dict | None:
    """Manual two-stage LR sweep: Muon LR (primary), then AdamW LR (secondary).

    Config (under ``cfg.trainer``):
        tune_lr_steps:      steps per trial (default 300).
        tune_lr_metric:     metric to minimize (default ``"loss/train"``).
        tune_lr_tail:       average the last N steps for the score (default 50).
        tune_lr_seed:       seed re-applied per trial (default 0).
        tune_muon_lr_grid:  *initial* list of Muon LRs. ``null`` ->
                            ``[0.25,0.5,1,2,4] x`` the current Muon LR. The grid
                            auto-expands past an edge that holds the best score.
        tune_aux_lr_grid:   *initial* list of AdamW (aux) LRs for the refine
                            stage. ``null`` -> skip the refine stage and keep the
                            configured aux LR. The embedding-matrix LR is scaled
                            by the same factor to preserve its ratio to aux.
        tune_lr_max_expansions: max adaptive widenings per axis (default 4). Each
                            widening adds one geometric step past the live edge(s).

    Writes three artifacts to the run dir and returns a result dict on the
    global-zero rank (``None`` on other ranks):
      - ``lr_tuned.yaml``     — recommended LRs + per-trial scores + the winner's
                                per-group grad norms (lightweight, copy-paste).
      - ``lr_tuning_full.json`` — every trial's full per-step loss curve and
                                per-group grad-norm curve (round-tagged), for plotting.
      - ``lr_tuning_trials.csv`` — one flat row per trial (stage, LRs, round,
                                score, per-group mean norms) for quick plotting.
    """
    steps = int(cfg.trainer.get("tune_lr_steps", 300))
    metric_key = str(cfg.trainer.get("tune_lr_metric", "loss/train"))
    tail = int(cfg.trainer.get("tune_lr_tail", 50))
    seed = int(cfg.trainer.get("tune_lr_seed", 0))
    max_expansions = int(cfg.trainer.get("tune_lr_max_expansions", 4))

    oc = cfg.model.module.optimizer_config
    base_muon_lr = float(oc.optimizer.lr)
    base_aux_lr = float(oc.aux_optimizer.lr)
    base_emb_lr = float(oc.emb_optimizer.lr)
    # Preserve the embedding-matrix vs aux LR ratio when refining the AdamW LR.
    emb_to_aux = (base_emb_lr / base_aux_lr) if base_aux_lr > 0 else 1.0

    muon_grid = cfg.trainer.get("tune_muon_lr_grid", None)
    if muon_grid is None:
        muon_grid = [base_muon_lr * m for m in (0.25, 0.5, 1.0, 2.0, 4.0)]
    else:
        muon_grid = [float(x) for x in muon_grid]

    aux_grid = cfg.trainer.get("tune_aux_lr_grid", None)
    if aux_grid is not None:
        aux_grid = [float(x) for x in aux_grid]

    hydra.utils.log.info(
        f"LR tuning ({steps} steps/trial, metric={metric_key!r}, tail={tail}, "
        f"adaptive expansion up to {max_expansions}/axis). "
        f"Initial Muon grid={[f'{x:.3g}' for x in muon_grid]}; "
        f"AdamW aux held at {base_aux_lr:.3g}, emb {base_emb_lr:.3g}."
    )

    # ── Stage (b): sweep Muon LR (adaptive), AdamW LRs held fixed ────────────
    muon_trials, best_muon = _sweep_axis(
        muon_grid,
        lambda lr: _run_trial(
            cfg,
            setup_fn,
            muon_lr=lr,
            aux_lr=base_aux_lr,
            emb_lr=base_emb_lr,
            steps=steps,
            metric_key=metric_key,
            tail=tail,
            seed=seed,
        ),
        max_expansions=max_expansions,
        label="muon",
    )
    best_muon_lr = best_muon["muon_lr"]
    hydra.utils.log.info(
        f"Best Muon LR = {best_muon_lr:.3g} ({metric_key}={best_muon['score']:.5g})."
    )

    # ── Stage (c): optionally refine the AdamW (aux) LR (adaptive), Muon pinned ──
    aux_trials: list[dict] = []
    best_aux_lr = base_aux_lr
    best_emb_lr = base_emb_lr
    if aux_grid:
        hydra.utils.log.info(
            f"Refining AdamW LR (adaptive) with Muon LR pinned to "
            f"{best_muon_lr:.3g}. Initial grid={[f'{x:.3g}' for x in aux_grid]}."
        )
        aux_trials, best_aux = _sweep_axis(
            aux_grid,
            lambda lr: _run_trial(
                cfg,
                setup_fn,
                muon_lr=best_muon_lr,
                aux_lr=lr,
                emb_lr=lr * emb_to_aux,
                steps=steps,
                metric_key=metric_key,
                tail=tail,
                seed=seed,
            ),
            max_expansions=max_expansions,
            label="aux",
        )
        best_aux_lr = best_aux["aux_lr"]
        best_emb_lr = best_aux["emb_lr"]
        hydra.utils.log.info(
            f"Best AdamW LR = {best_aux_lr:.3g} "
            f"({metric_key}={best_aux['score']:.5g})."
        )

    # Per-group grad norms of the winning configuration — the recheck the
    # methodology calls for (is clipping disproportionately hitting one group?).
    best_pg = (
        aux_trials and min(aux_trials, key=lambda t: t["score"])["mean_pg_norms"]
    ) or best_muon["mean_pg_norms"]

    # Only rank 0 writes the artifact / emits the final guidance (each trial
    # created and tore down its own trainer, so there is no live one to query).
    is_rank_zero = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", 0))) == 0
    if not is_rank_zero:
        return None

    clip_val = cfg.trainer.trainer.get("gradient_clip_val", None)
    for name, val in best_pg.items():
        if clip_val and val > 0.7 * float(clip_val):
            hydra.utils.log.warning(
                f"Param group {name!r} mean grad norm ({val:.3g}) is near/above "
                f"gradient_clip_val ({clip_val}); clipping is hitting this group. "
                f"Lower that group's LR rather than the loss weights."
            )

    meta = {
        "steps_per_trial": steps,
        "metric": metric_key,
        "tail": tail,
        "seed": seed,
        "max_expansions": max_expansions,
        "gradient_clip_val": (float(clip_val) if clip_val else None),
        "base_lrs": {
            "muon": base_muon_lr,
            "aux": base_aux_lr,
            "emb": base_emb_lr,
        },
        # Initial grids vs the full set actually evaluated (after adaptive widening).
        "muon_initial_grid": [float(x) for x in muon_grid],
        "aux_initial_grid": ([float(x) for x in aux_grid] if aux_grid else None),
        "muon_evaluated_lrs": [float(t["muon_lr"]) for t in muon_trials],
        "aux_evaluated_lrs": [float(t["aux_lr"]) for t in aux_trials],
    }
    recommended = {
        # Drop-in under `# @package model.module.optimizer_config`.
        "optimizer": {"lr": float(best_muon_lr)},
        "aux_optimizer": {"lr": float(best_aux_lr)},
        "emb_optimizer": {"lr": float(best_emb_lr)},
    }

    out_dir = Path(output_dir) if output_dir is not None else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Lightweight YAML summary (per-trial scores only — curves stripped) for
    # quick reading and copy-paste of the recommended LRs.
    def _summary(trials):
        return [
            {k: t[k] for k in ("muon_lr", "aux_lr", "emb_lr", "round", "score")}
            for t in trials
        ]

    summary = {
        "lr_tuning": {
            **meta,
            "muon_trials": _summary(muon_trials),
            "aux_trials": _summary(aux_trials),
            "best_muon_lr": float(best_muon_lr),
            "best_aux_lr": float(best_aux_lr),
            "best_emb_lr": float(best_emb_lr),
            "best_param_group_grad_norms": {k: float(v) for k, v in best_pg.items()},
        },
        "recommended": recommended,
    }
    out_path = out_dir / "lr_tuned.yaml"
    out_path.write_text(yaml.safe_dump(summary, sort_keys=True))

    # Comprehensive JSON with every per-step loss curve and per-group grad-norm
    # curve (round-tagged), for offline plotting / inspection.
    full_path = out_dir / "lr_tuning_full.json"
    full_path.write_text(
        json.dumps(
            {
                "meta": meta,
                "recommended": recommended,
                "muon_trials": muon_trials,
                "aux_trials": aux_trials,
            },
            indent=2,
        )
    )

    # Flat CSV — one row per trial — for quick scatter/line plots without parsing
    # the nested JSON. Per-group mean grad norms are flattened into pg_<name>.
    csv_path = out_dir / "lr_tuning_trials.csv"
    pg_keys = sorted(
        {k for t in (muon_trials + aux_trials) for k in t.get("mean_pg_norms", {})}
    )
    base_cols = ["stage", "muon_lr", "aux_lr", "emb_lr", "round", "score"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(base_cols + [f"pg_{k}" for k in pg_keys])
        for stage, trials in (("muon", muon_trials), ("aux", aux_trials)):
            for t in trials:
                row = [
                    stage,
                    t["muon_lr"],
                    t["aux_lr"],
                    t["emb_lr"],
                    t.get("round", 0),
                    t["score"],
                ]
                row += [t.get("mean_pg_norms", {}).get(k, "") for k in pg_keys]
                w.writerow(row)

    result = {"summary": summary, "full_results_path": str(full_path)}

    hydra.utils.log.info(
        f"LR tuning written to {out_path}\n"
        f"  full curves: {full_path}\n"
        f"  trials CSV : {csv_path}\n"
        f"Recommended: Muon LR={best_muon_lr:.3g}, AdamW aux LR={best_aux_lr:.3g}, "
        f"emb LR={best_emb_lr:.3g}.\n"
        f"Apply via: model.module.optimizer_config.optimizer.lr={best_muon_lr:.3g} "
        f"model.module.optimizer_config.aux_optimizer.lr={best_aux_lr:.3g} "
        f"model.module.optimizer_config.emb_optimizer.lr={best_emb_lr:.3g}"
    )
    return result
