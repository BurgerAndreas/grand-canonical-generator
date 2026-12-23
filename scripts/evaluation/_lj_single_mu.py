"""Analyze single-μ LJ DiT screen: count and energy histograms vs FEASST.

Saves replottable arrays (npz) and summary metrics under ``--output-dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
PLOT_DIR = ROOT / "scripts/plotting"
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(PLOT_DIR))
from _sampling_utils import (  # noqa: E402
    build_from_checkpoint,
    load_checkpoint,
    register_resolvers,
)
from sample_cache import save_samples  # noqa: E402
from style import (  # noqa: E402
    GCMC_COLOR,
    GUIDE_COLOR,
    MODEL_COLOR,
    MODEL_COLORS,
    apply_plot_style,
    style_figure,
)
from grand_canonical_generator.eval.lj_matching import (
    bootstrap_matching_metrics,
    matching_metrics,
)
from grand_canonical_generator.checkpointing import DEFAULT_SAMPLING_OVERRIDE_PREFIXES
from grand_canonical_generator.energy.lennard_jones_energy import eval_periodic_lj_energy  # noqa: E402
BOX_LENGTH = 6.5
LJ_SIGMA = 1.0
LJ_EPSILON = 1.0
LJ_CUTOFF = 3.0
# Protocol RDF window: r/σ ∈ [0, L/2] = [0, 3.25], bin width 0.05.
PAIR_R_MAX = 0.5 * BOX_LENGTH
PAIR_BIN_WIDTH = 0.05
HARD_OVERLAP = 0.8 * LJ_SIGMA
# Histogram axis only: keep the FEASST window visible when generated U is huge.
ENERGY_PLOT_OVERFLOW = 50.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-graphs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference-split", default="val")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra override applied to every manifest row",
    )
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"empty manifest: {path}")
    # Normalize the ambiguous historical ``ot`` column at the input boundary.
    # New manifests use ``coupling`` with values such as ``periodic_ot`` or
    # ``independent``; an independent coupling is never described as OT.
    if "coupling" not in rows[0] and "ot" in rows[0]:
        for row in rows:
            row["coupling"] = row["ot"]
    required = {"name", "coupling", "lr", "run_id", "checkpoint"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"manifest missing columns {sorted(missing)}")
    return rows


def row_seed(row: dict[str, str], default: int) -> int:
    if "seed" in row and str(row["seed"]).strip():
        return int(row["seed"])
    return int(default)


def display_name(name: str) -> str:
    """Short coupling labels: ot_periodic/periodic→ot, ot_indep/independent→indep."""
    renamed = name
    # Expand/collapse legacy aliases onto the short convention.
    renamed = renamed.replace("ot_periodic_", "ot_")
    renamed = renamed.replace("periodic_ot_", "ot_")
    renamed = renamed.replace("ot_indep_", "indep_")
    renamed = renamed.replace("independent_", "indep_")
    if renamed.startswith("periodic_"):
        renamed = "ot_" + renamed[len("periodic_") :]
    if renamed.startswith("ot_periodic"):
        renamed = "ot" + renamed[len("ot_periodic") :]
    if renamed.startswith("ot_indep"):
        renamed = "indep" + renamed[len("ot_indep") :]
    return renamed


def pair_distances_in_physical_box(
    positions_physical: torch.Tensor,
    box_length: float = BOX_LENGTH,
) -> torch.Tensor:
    """Minimum-image distances for coordinates already expressed in sigma units."""
    n = int(positions_physical.shape[0])
    if n < 2:
        return torch.empty(0, dtype=torch.float32)
    delta = positions_physical[:, None, :] - positions_physical[None, :, :]
    delta = delta - box_length * torch.round(delta / box_length)
    dist = torch.linalg.norm(delta, dim=-1)
    tri = torch.triu_indices(n, n, offset=1)
    return dist[tri[0], tri[1]].to(torch.float32)


def pair_distances_physical(
    positions_model: torch.Tensor,
    box_model: float,
    box_length: float = BOX_LENGTH,
) -> torch.Tensor:
    """Minimum-image pairwise distances in physical σ units."""
    n = int(positions_model.shape[0])
    if n < 2:
        return torch.empty(0, dtype=torch.float32)
    scale = box_length / box_model
    physical = positions_model * scale
    delta = physical[:, None, :] - physical[None, :, :]
    delta = delta - box_length * torch.round(delta / box_length)
    dist = torch.linalg.norm(delta, dim=-1)
    tri = torch.triu_indices(n, n, offset=1)
    return dist[tri[0], tri[1]].to(torch.float32)


def archive_pair_distances(
    archive: dict,
    *,
    max_graphs: int | None = None,
) -> np.ndarray:
    """All MIC pair distances from an archive, in physical σ units."""
    counts = archive["counts"]
    offsets = archive["offsets"]
    positions = archive["positions"]
    box_model = float(archive["periodic_box_size"])
    n_graphs = int(counts.numel()) if max_graphs is None else min(
        int(max_graphs), int(counts.numel())
    )
    chunks: list[torch.Tensor] = []
    for index in range(n_graphs):
        start = int(offsets[index])
        stop = int(offsets[index + 1])
        chunks.append(
            pair_distances_physical(positions[start:stop], box_model)
        )
    if not chunks:
        return np.empty(0, dtype=np.float32)
    return torch.cat(chunks).numpy().astype(np.float32)


def pair_distance_edges() -> np.ndarray:
    n_bins = int(round(PAIR_R_MAX / PAIR_BIN_WIDTH))
    return np.linspace(0.0, PAIR_R_MAX, n_bins + 1)


def radial_distribution(
    distances: np.ndarray,
    edges: np.ndarray | None = None,
    *,
    box_length: float = BOX_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Isotropic \(g(r)\) via free-space shell volumes (MIC distances).

    Ideal-gas pair density in a box of volume \(V\) is approximately
    \(V_{\mathrm{shell}}/V\) for \(r\ll L/2\), with
    \(V_{\mathrm{shell}}=(4\pi/3)(r_{i+1}^3-r_i^3)\). Therefore

    \[
      g(r_i)=\frac{n_i}{N_{\mathrm{pairs}}}\cdot\frac{V}{V_{\mathrm{shell}}}.
    \]

    The ideal-gas analysis scripts use the same shell measure in a unit torus
    (\(V=1\)). Here distances are physical, so \(V=L^3\). Near \(L/2\) the
    free-space shell overestimates the MIC-available volume, so \(g(r)\) can
    fall below 1 even for an ideal gas.
    """
    edges = pair_distance_edges() if edges is None else np.asarray(edges)
    dists = np.asarray(distances, dtype=np.float64)
    dists = dists[np.isfinite(dists)]
    dists = dists[(dists >= edges[0]) & (dists <= edges[-1])]
    counts, _ = np.histogram(dists, bins=edges)
    shell = (4.0 * math.pi / 3.0) * (edges[1:] ** 3 - edges[:-1] ** 3)
    volume = float(box_length) ** 3
    denom = max(float(dists.size), 1.0) * shell
    gr = counts.astype(np.float64) * volume / denom
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, gr


def periodic_lj_energies_physical(
    positions_physical: torch.Tensor,
    graph_index: torch.Tensor,
    num_graphs: int,
    *,
    box_length: float = BOX_LENGTH,
    cutoff: float = LJ_CUTOFF,
    use_lrc: bool = True,
) -> torch.Tensor:
    """Batched pair+LRC (or pair-only) energy in physical coordinates."""
    energy_fn = eval_periodic_lj_energy(
        box_length=box_length,
        cutoff=cutoff,
        use_lrc=use_lrc,
    ).to(device=positions_physical.device)
    return energy_fn.graph_energy(
        {
            "positions": positions_physical.detach().to(dtype=torch.float64),
            "batch": graph_index,
            "num_graphs": int(num_graphs),
        }
    )


def verify_energy_formula(archive: dict, n_check: int = 32) -> dict[str, float]:
    counts = archive["counts"]
    energies = archive["energies"]
    lj_pair = archive["lj_pair_energies"]
    offsets = archive["offsets"]
    positions = archive["positions"]
    box_length = float(archive.get("box_length", BOX_LENGTH))
    cutoff = float(archive.get("lj_cutoff", LJ_CUTOFF))
    scale = float(archive.get("coordinate_std", box_length / math.sqrt(12.0)))
    n_graphs = min(n_check, int(counts.numel()))
    if n_graphs == 0:
        return {
            "n_checked": 0.0,
            "max_abs_pair_error": 0.0,
            "max_abs_total_error": 0.0,
            "mean_abs_total_error": 0.0,
        }
    physical = []
    batch = []
    for index in range(n_graphs):
        start = int(offsets[index])
        stop = int(offsets[index + 1])
        physical.append(positions[start:stop].to(torch.float64) * scale)
        batch.append(
            torch.full((int(counts[index]),), index, dtype=torch.long)
        )
    if physical:
        positions_cat = torch.cat(physical, dim=0)
        batch_cat = torch.cat(batch, dim=0)
    else:
        positions_cat = torch.zeros((0, 3), dtype=torch.float64)
        batch_cat = torch.zeros((0,), dtype=torch.long)
    total = periodic_lj_energies_physical(
        positions_cat,
        batch_cat,
        n_graphs,
        box_length=box_length,
        cutoff=cutoff,
        use_lrc=True,
    )
    pair = periodic_lj_energies_physical(
        positions_cat,
        batch_cat,
        n_graphs,
        box_length=box_length,
        cutoff=cutoff,
        use_lrc=False,
    )
    pair_err = (pair - lj_pair[:n_graphs].to(dtype=pair.dtype)).abs()
    total_err = (total - energies[:n_graphs].to(dtype=total.dtype)).abs()
    return {
        "n_checked": float(n_graphs),
        "max_abs_pair_error": float(pair_err.max()) if pair_err.numel() else 0.0,
        "max_abs_total_error": float(total_err.max()) if total_err.numel() else 0.0,
        "mean_abs_total_error": float(total_err.mean()) if total_err.numel() else 0.0,
    }


def configure(
    coupling: str,
    seed: int,
    checkpoint: Path,
    steps: int,
    defaults: str = "lj_graph_local_insertion_cfm_dit_sym_velocity",
    extra_overrides: list[str] | None = None,
):
    overrides = [
        f"experiment={defaults}",
        f"seed={seed}",
        f"task.optimal_transport={coupling}",
    ]
    if extra_overrides:
        overrides.extend(extra_overrides)
    def is_sampling_override(token: str) -> bool:
        key = token.split("=", 1)[0].lstrip("+")
        return any(
            key == prefix
            or (
                prefix.endswith((".", "_"))
                and key.startswith(prefix)
            )
            for prefix in DEFAULT_SAMPLING_OVERRIDE_PREFIXES
        )

    sampling_overrides = [
        token for token in overrides if is_sampling_override(token)
    ]
    module, loader, _, _cfg, source = build_from_checkpoint(
        checkpoint,
        sampling_overrides=sampling_overrides,
    )
    print(f"[configure] using {source} checkpoint configuration")
    load_checkpoint(module, checkpoint)
    module.integrator.num_integration_steps = int(steps)
    module.eval().cuda()
    box_model = float(module.integrator.periodic_box_size)
    return module, loader, box_model


def prior_overrides(row: dict[str, str]) -> list[str]:
    """Reconstruct the source-count prior recorded in an experiment manifest."""
    overrides: list[str] = []
    prior = str(row.get("prior", "")).strip()
    if prior in {"", "mixture", "empty_fixed_mixture"}:
        pass
    elif prior in {"empty", "empirical", "uniform", "median", "fixed"}:
        overrides.append(f"task.n_atoms_strategy={prior}")
    else:
        raise ValueError(f"unsupported manifest prior {prior!r}")
    event_model = str(row.get("event_model", "")).strip()
    if event_model:
        overrides.append(
            f"integrator.integrator.graph_insertion_event_model={event_model}"
        )
    return overrides


@torch.inference_mode()
def draw_with_energy(
    module,
    loader,
    n_graphs: int,
    seed: int,
    box_model: float,
) -> dict:
    pl.seed_everything(seed, workers=True)
    counts: list[torch.Tensor] = []
    energies: list[torch.Tensor] = []
    pair_dists: list[torch.Tensor] = []
    pair_list: list[np.ndarray] = []
    graph_min_distances: list[float] = []
    seen = 0
    for batch_idx, batch in enumerate(loader):
        batch = tuple(value.cuda(non_blocking=True) for value in batch)
        generated = module.sample(batch, batch_idx, return_traj=False)
        batch_size = min(int(batch[0].batch_size), n_graphs - seen)
        keep = generated.batch < batch_size
        positions = generated.x[keep].detach()
        graph_index = generated.batch[keep]
        graph_energy = periodic_lj_energies_physical(
            positions,
            graph_index,
            batch_size,
        )
        counts.append(
            torch.bincount(graph_index, minlength=batch_size).to(torch.int32).cpu()
        )
        energies.append(graph_energy.detach().cpu())
        for graph_idx in range(batch_size):
            x = positions[graph_index == graph_idx].detach().cpu()
            distances = pair_distances_in_physical_box(x)
            pair_dists.append(distances)
            pair_np = distances.detach().cpu().numpy().astype(np.float64)
            pair_list.append(pair_np)
            if pair_np.size:
                graph_min_distances.append(float(pair_np.min()))
            else:
                graph_min_distances.append(float("inf"))
        seen += batch_size
        if seen >= n_graphs:
            break
    pairs = (
        torch.cat(pair_dists).to(torch.float32)
        if pair_dists
        else torch.empty(0, dtype=torch.float32)
    )
    if not counts:
        return {
            "counts": torch.empty(0, dtype=torch.int32),
            "energies": torch.empty(0, dtype=torch.float32),
            "pair_distances": pairs,
            "pair_list": [],
            "graph_min_distances": np.empty(0, dtype=np.float64),
        }
    return {
        "counts": torch.cat(counts).to(torch.int32),
        "energies": torch.cat(energies).to(torch.float32),
        "pair_distances": pairs,
        "pair_list": pair_list,
        "graph_min_distances": np.asarray(graph_min_distances, dtype=np.float64),
    }


def histogram_metrics(
    generated: np.ndarray,
    reference: np.ndarray,
    *,
    kind: str,
) -> dict[str, float]:
    gen_mean = float(np.mean(generated))
    ref_mean = float(np.mean(reference))
    out = {
        f"{kind}_gen_mean": gen_mean,
        f"{kind}_ref_mean": ref_mean,
        f"{kind}_mean_abs_error": abs(gen_mean - ref_mean),
        f"{kind}_gen_std": float(np.std(generated)),
        f"{kind}_ref_std": float(np.std(reference)),
    }
    if kind == "count":
        max_n = int(max(generated.max(initial=0), reference.max(initial=0)))
        gen_hist = np.bincount(generated.astype(np.int64), minlength=max_n + 1)
        ref_hist = np.bincount(reference.astype(np.int64), minlength=max_n + 1)
        gen_p = gen_hist / max(gen_hist.sum(), 1)
        ref_p = ref_hist / max(ref_hist.sum(), 1)
        out["count_tv"] = float(0.5 * np.abs(gen_p - ref_p).sum())
    else:
        # 1-Wasserstein on sorted samples (equal weight empirical measures).
        g = np.sort(generated.astype(np.float64))
        r = np.sort(reference.astype(np.float64))
        # resample to common length via quantiles
        qs = np.linspace(0.0, 1.0, num=min(len(g), len(r), 2048), endpoint=True)
        gq = np.quantile(g, qs)
        rq = np.quantile(r, qs)
        out["energy_w1"] = float(np.mean(np.abs(gq - rq)))
        out["energy_median_abs_error"] = float(
            abs(np.median(generated) - np.median(reference))
        )
    return out


def pair_distance_metrics(
    generated: np.ndarray,
    reference: np.ndarray,
) -> dict[str, float]:
    edges = pair_distance_edges()
    gen = generated[np.isfinite(generated)]
    ref = reference[np.isfinite(reference)]
    gen = gen[(gen >= 0.0) & (gen <= PAIR_R_MAX)]
    ref = ref[(ref >= 0.0) & (ref <= PAIR_R_MAX)]
    gen_h, _ = np.histogram(gen, bins=edges, density=True)
    ref_h, _ = np.histogram(ref, bins=edges, density=True)
    # Convert density histograms to discrete PMFs over equal-width bins.
    gen_p = gen_h * PAIR_BIN_WIDTH
    ref_p = ref_h * PAIR_BIN_WIDTH
    gen_p = gen_p / max(gen_p.sum(), 1e-12)
    ref_p = ref_p / max(ref_p.sum(), 1e-12)
    centers, gen_gr = radial_distribution(generated, edges)
    _, ref_gr = radial_distribution(reference, edges)
    # Emphasize the interaction range; free-space shells near L/2 are biased.
    mask = centers <= LJ_CUTOFF
    gr_mae = float(np.mean(np.abs(gen_gr[mask] - ref_gr[mask]))) if mask.any() else float(
        "nan"
    )
    return {
        "pair_distance_tv": float(0.5 * np.abs(gen_p - ref_p).sum()),
        "pair_hard_overlap_fraction": float((generated < HARD_OVERLAP).mean())
        if generated.size
        else 0.0,
        "pair_ref_hard_overlap_fraction": float((reference < HARD_OVERLAP).mean())
        if reference.size
        else 0.0,
        "pair_gen_mean": float(gen.mean()) if gen.size else float("nan"),
        "pair_ref_mean": float(ref.mean()) if ref.size else float("nan"),
        "gr_mae_to_cutoff": gr_mae,
        "gr_gen_max": float(gen_gr.max()) if gen_gr.size else float("nan"),
        "gr_ref_max": float(ref_gr.max()) if ref_gr.size else float("nan"),
    }


def finite_energy_edges(
    ref_energies: np.ndarray,
    gen_energies: np.ndarray,
    *,
    width: float = 1.0,
    max_bins: int = 200,
    overflow: float = ENERGY_PLOT_OVERFLOW,
) -> np.ndarray:
    """Bin edges for energy histograms.

    The stored energies are unclamped. The axis is anchored on FEASST and
    only extended by ``overflow`` so generated cores do not hide the bulk.
    """
    ref_f = np.asarray(ref_energies, dtype=np.float64)
    ref_f = ref_f[np.isfinite(ref_f)]
    gen_f = np.asarray(gen_energies, dtype=np.float64)
    gen_f = gen_f[np.isfinite(gen_f)]
    if ref_f.size == 0 and gen_f.size == 0:
        return np.linspace(-10.0, 10.0, 21)
    if ref_f.size == 0:
        e_min = float(gen_f.min())
        e_max = float(gen_f.max())
    else:
        e_min = float(ref_f.min())
        e_max = float(ref_f.max())
        if gen_f.size:
            e_min = min(e_min, max(float(gen_f.min()), e_min - overflow))
            e_max = max(e_max, min(float(gen_f.max()), e_max + overflow))
    if not math.isfinite(e_min) or not math.isfinite(e_max) or e_max <= e_min:
        e_max = e_min + width
    span = e_max - e_min
    n_bins = min(max_bins, max(10, int(math.ceil(span / width)) + 2))
    pad = 0.5 * width
    return np.linspace(e_min - pad, e_max + pad, n_bins + 1)


def clip_energies_for_histogram(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Clip finite energies onto histogram edges for drawing only."""
    out = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(out)
    if finite.any() and edges.size >= 2:
        out[finite] = np.clip(out[finite], float(edges[0]), float(edges[-1]))
    return out


def plot_variant(
    name: str,
    gen_counts: np.ndarray,
    ref_counts: np.ndarray,
    gen_energies: np.ndarray,
    ref_energies: np.ndarray,
    gen_pairs: np.ndarray,
    ref_pairs: np.ndarray,
    output_dir: Path,
) -> dict[str, str]:
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.6))
    max_n = int(max(gen_counts.max(initial=0), ref_counts.max(initial=0)))
    bins_n = np.arange(0, max_n + 2) - 0.5
    axes[0].hist(
        ref_counts,
        bins=bins_n,
        density=True,
        histtype="step",
        label="FEASST",
        color=GCMC_COLOR,
        linewidth=1.6,
    )
    axes[0].hist(
        gen_counts,
        bins=bins_n,
        density=True,
        histtype="step",
        label="model",
        color=MODEL_COLOR,
        linewidth=1.6,
    )
    axes[0].set_xlabel("particle number $N$")
    axes[0].set_ylabel("probability")
    axes[0].set_title(f"{name}: count")
    axes[0].legend(frameon=False)

    edges = finite_energy_edges(ref_energies, gen_energies, width=1.0)
    axes[1].hist(
        clip_energies_for_histogram(ref_energies, edges),
        bins=edges,
        density=True,
        histtype="step",
        label="FEASST",
        color=GCMC_COLOR,
        linewidth=1.6,
    )
    axes[1].hist(
        clip_energies_for_histogram(gen_energies, edges),
        bins=edges,
        density=True,
        histtype="step",
        label="model",
        color=MODEL_COLOR,
        linewidth=1.6,
    )
    axes[1].set_xlabel(r"energy $U$ (LJ + LRC)")
    axes[1].set_ylabel("density")
    axes[1].set_title(f"{name}: energy")
    axes[1].legend(frameon=False)

    pair_edges = pair_distance_edges()
    axes[2].hist(
        ref_pairs,
        bins=pair_edges,
        density=True,
        histtype="step",
        label="FEASST",
        color=GCMC_COLOR,
        linewidth=1.6,
    )
    axes[2].hist(
        gen_pairs,
        bins=pair_edges,
        density=True,
        histtype="step",
        label="model",
        color=MODEL_COLOR,
        linewidth=1.6,
    )
    axes[2].axvline(
        HARD_OVERLAP,
        color=GUIDE_COLOR,
        linestyle="--",
        linewidth=1.0,
        label=r"$0.8\sigma$",
    )
    axes[2].set_xlabel(r"pair distance $r/\sigma$")
    axes[2].set_ylabel("density")
    axes[2].set_title(f"{name}: pairs")
    axes[2].set_xlim(0.0, PAIR_R_MAX)
    axes[2].legend(frameon=False, fontsize=8)

    centers, ref_gr = radial_distribution(ref_pairs, pair_edges)
    _, gen_gr = radial_distribution(gen_pairs, pair_edges)
    axes[3].plot(centers, ref_gr, color=GCMC_COLOR, linewidth=1.6, label="FEASST")
    axes[3].plot(centers, gen_gr, color=MODEL_COLOR, linewidth=1.6, label="model")
    axes[3].axhline(1.0, color=GUIDE_COLOR, linestyle=":", linewidth=1.0)
    axes[3].axvline(HARD_OVERLAP, color=GUIDE_COLOR, linestyle="--", linewidth=1.0)
    axes[3].set_xlabel(r"$r/\sigma$")
    axes[3].set_ylabel(r"$g(r)$")
    axes[3].set_title(f"{name}: $g(r)$")
    axes[3].set_xlim(0.0, PAIR_R_MAX)
    axes[3].legend(frameon=False, fontsize=8)

    style_figure(fig)
    stem = f"lj_single_mu_{name}_histograms"
    png = output_dir / f"{stem}.png"
    svg = output_dir / f"{stem}.svg"
    fig.savefig(png)
    fig.savefig(svg)
    plt.close(fig)
    return {"png": str(png), "svg": str(svg)}


def plot_overlay(
    samples: dict[str, dict[str, np.ndarray]],
    ref_counts: np.ndarray,
    ref_energies: np.ndarray,
    ref_pairs: np.ndarray,
    output_dir: Path,
) -> dict[str, str]:
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 3.8))
    max_n = int(
        max(
            ref_counts.max(initial=0),
            max(s["counts"].max(initial=0) for s in samples.values()),
        )
    )
    bins_n = np.arange(0, max_n + 2) - 0.5
    axes[0].hist(
        ref_counts,
        bins=bins_n,
        density=True,
        histtype="step",
        label="FEASST",
        color=GCMC_COLOR,
        linewidth=2.0,
    )
    for index, (name, sample) in enumerate(samples.items()):
        axes[0].hist(
            sample["counts"],
            bins=bins_n,
            density=True,
            histtype="step",
            label=name,
            color=MODEL_COLORS[index % len(MODEL_COLORS)],
            linewidth=1.3,
        )
    axes[0].set_xlabel("particle number $N$")
    axes[0].set_ylabel("probability")
    axes[0].set_title("Count histograms")
    axes[0].legend(frameon=False, fontsize=7)

    e_vals = [ref_energies[np.isfinite(ref_energies)]] + [
        s["energies"][np.isfinite(s["energies"])] for s in samples.values()
    ]
    e_vals = [v for v in e_vals if v.size > 0]
    edges = finite_energy_edges(ref_energies, np.concatenate(e_vals[1:]), width=1.0)
    axes[1].hist(
        clip_energies_for_histogram(ref_energies, edges),
        bins=edges,
        density=True,
        histtype="step",
        label="FEASST",
        color=GCMC_COLOR,
        linewidth=2.0,
    )
    for index, (name, sample) in enumerate(samples.items()):
        axes[1].hist(
            clip_energies_for_histogram(sample["energies"], edges),
            bins=edges,
            density=True,
            histtype="step",
            label=name,
            color=MODEL_COLORS[index % len(MODEL_COLORS)],
            linewidth=1.3,
        )
    axes[1].set_xlabel(r"energy $U$ (LJ + LRC)")
    axes[1].set_ylabel("density")
    axes[1].set_title("Energy histograms")
    axes[1].legend(frameon=False, fontsize=7)

    pair_edges = pair_distance_edges()
    axes[2].hist(
        ref_pairs,
        bins=pair_edges,
        density=True,
        histtype="step",
        label="FEASST",
        color=GCMC_COLOR,
        linewidth=2.0,
    )
    for index, (name, sample) in enumerate(samples.items()):
        axes[2].hist(
            sample["pair_distances"],
            bins=pair_edges,
            density=True,
            histtype="step",
            label=name,
            color=MODEL_COLORS[index % len(MODEL_COLORS)],
            linewidth=1.3,
        )
    axes[2].axvline(
        HARD_OVERLAP,
        color=GUIDE_COLOR,
        linestyle="--",
        linewidth=1.0,
    )
    axes[2].set_xlabel(r"pair distance $r/\sigma$")
    axes[2].set_ylabel("density")
    axes[2].set_title("Pair-distance histograms")
    axes[2].set_xlim(0.0, PAIR_R_MAX)
    axes[2].legend(frameon=False, fontsize=7)

    centers, ref_gr = radial_distribution(ref_pairs, pair_edges)
    axes[3].plot(centers, ref_gr, color=GCMC_COLOR, linewidth=2.0, label="FEASST")
    for index, (name, sample) in enumerate(samples.items()):
        _, gen_gr = radial_distribution(sample["pair_distances"], pair_edges)
        axes[3].plot(
            centers,
            gen_gr,
            color=MODEL_COLORS[index % len(MODEL_COLORS)],
            linewidth=1.3,
            label=name,
        )
    axes[3].axhline(1.0, color=GUIDE_COLOR, linestyle=":", linewidth=1.0)
    axes[3].axvline(HARD_OVERLAP, color=GUIDE_COLOR, linestyle="--", linewidth=1.0)
    axes[3].set_xlabel(r"$r/\sigma$")
    axes[3].set_ylabel(r"$g(r)$")
    axes[3].set_title(r"Radial distribution $g(r)$")
    axes[3].set_xlim(0.0, PAIR_R_MAX)
    axes[3].legend(frameon=False, fontsize=7)

    style_figure(fig)
    stem = "lj_single_mu_screen_overlay"
    png = output_dir / f"{stem}.png"
    svg = output_dir / f"{stem}.svg"
    fig.savefig(png)
    fig.savefig(svg)
    plt.close(fig)
    return {"png": str(png), "svg": str(svg)}


def main() -> None:
    args = parse_args()
    apply_plot_style()
    register_resolvers()
    torch.set_float32_matmul_precision("medium")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(args.manifest)

    archive = torch.load(
        args.archive_root / f"{args.reference_split}.pt",
        map_location="cpu",
        weights_only=True,
    )
    energy_check = verify_energy_formula(archive)
    if energy_check["max_abs_total_error"] > 1e-2:
        raise RuntimeError(
            "LJ+LRC formula disagrees with archive energies: "
            f"{energy_check}"
        )

    ref_counts = archive["counts"].numpy().astype(np.int32)
    ref_energies = archive["energies"].numpy().astype(np.float32)
    # Cap reference pair-distance sampling for speed; still dense for histogram.
    ref_pairs = archive_pair_distances(archive, max_graphs=min(4096, int(ref_counts.size)))

    samples: dict[str, dict[str, np.ndarray]] = {
        "reference": {
            "counts": ref_counts,
            "energies": ref_energies,
            "pair_distances": ref_pairs,
        }
    }
    metrics: dict[str, dict[str, float]] = {}
    plot_paths: dict[str, dict[str, str]] = {}
    sampler_settings: dict[str, dict[str, object]] = {}

    for row_idx, row in enumerate(rows):
        name = row["name"]
        checkpoint = Path(row["checkpoint"])
        train_seed = row_seed(row, args.seed)
        module, loader, box_model = configure(
            coupling=row["coupling"],
            seed=train_seed,
            checkpoint=checkpoint,
            steps=args.steps,
            experiment=str(row.get("defaults") or "lj_graph_local_insertion_cfm_dit_sym_velocity"),
            extra_overrides=[*prior_overrides(row), *args.override],
        )
        sampler_settings[name] = {
            "generated_coordinate_units": "physical",
            "minimum_interparticle_distance_model": (
                module.integrator.minimum_interparticle_distance
            ),
            "position_flow_mode": module.integrator.position_flow_mode,
            "renoise_insertions": module.integrator.renoise_insertions,
            "insertion_head_mode": module.integrator.ins_head_mode,
            "candidate_scoring_temperature": (
                module.integrator.candidate_scoring_temperature
            ),
            "graph_insertion_event_model": (
                module.integrator.graph_insertion_event_model
            ),
        }
        drawn = draw_with_energy(
            module,
            loader,
            n_graphs=args.n_graphs,
            seed=train_seed + 1000 + row_idx,
            box_model=box_model,
        )
        gen_counts = drawn["counts"].numpy()
        gen_energies = drawn["energies"].numpy()
        gen_pairs = drawn["pair_distances"].numpy()
        nonfinite = int(np.size(gen_energies) - np.isfinite(gen_energies).sum())
        if nonfinite:
            print(
                f"warning: {name} has {nonfinite} non-finite generated energies; "
                "excluding from histogram metrics"
            )
        finite_gen = gen_energies[np.isfinite(gen_energies)]
        samples[name] = {
            "counts": gen_counts,
            "energies": gen_energies,
            "pair_distances": gen_pairs,
        }
        metrics[name] = {
            **histogram_metrics(gen_counts, ref_counts, kind="count"),
            **histogram_metrics(finite_gen, ref_energies, kind="energy"),
            **pair_distance_metrics(gen_pairs, ref_pairs),
            **matching_metrics(
                generated_counts=gen_counts,
                generated_energies=gen_energies,
                generated_pair_list=drawn["pair_list"],
                generated_min_distances=drawn["graph_min_distances"],
                reference_counts=ref_counts,
                reference_energies=ref_energies,
                reference_pairs=ref_pairs,
            ),
            "intervals": bootstrap_matching_metrics(
                generated_counts=gen_counts,
                generated_energies=gen_energies,
                generated_pair_list=drawn["pair_list"],
                generated_min_distances=drawn["graph_min_distances"],
                reference_counts=ref_counts,
                reference_energies=ref_energies,
                reference_pairs=ref_pairs,
                seed=train_seed + 17,
            ),
            "lr": float(row["lr"]),
            "energy_nonfinite_fraction": float(nonfinite / max(len(gen_energies), 1)),
        }
        plot_paths[name] = plot_variant(
            display_name(name),
            gen_counts,
            ref_counts,
            gen_energies,
            ref_energies,
            gen_pairs,
            ref_pairs,
            output_dir,
        )
        del module
        torch.cuda.empty_cache()

    overlay = plot_overlay(
        {
            display_name(k): v
            for k, v in samples.items()
            if k != "reference"
        },
        ref_counts,
        ref_energies,
        ref_pairs,
        output_dir,
    )

    sample_path = save_samples(
        output_dir / "lj_single_mu_screen_samples.npz",
        samples,
        extras={
            "reference_split": np.asarray([args.reference_split]),
            "box_length": np.asarray([BOX_LENGTH], dtype=np.float32),
            "lj_cutoff": np.asarray([LJ_CUTOFF], dtype=np.float32),
            "pair_r_max": np.asarray([PAIR_R_MAX], dtype=np.float32),
            "pair_bin_width": np.asarray([PAIR_BIN_WIDTH], dtype=np.float32),
        },
    )

    # Compact arrays for easy replot without unpacking the cell dict.
    arrays_path = output_dir / "lj_single_mu_screen_hist_arrays.npz"
    packed = {
        "reference_counts": ref_counts,
        "reference_energies": ref_energies,
        "reference_pair_distances": ref_pairs,
    }
    for name, sample in samples.items():
        if name == "reference":
            continue
        label = display_name(name)
        packed[f"{label}__counts"] = sample["counts"]
        packed[f"{label}__energies"] = sample["energies"]
        packed[f"{label}__pair_distances"] = sample["pair_distances"]
    np.savez_compressed(arrays_path, **packed)

    results = {
        "manifest": str(args.manifest),
        "archive_root": str(args.archive_root),
        "reference_split": args.reference_split,
        "n_graphs": args.n_graphs,
        "steps": args.steps,
        "seed": args.seed,
        "energy_formula_check": energy_check,
        "variants": {
            display_name(row["name"]): {
                "coupling": row["coupling"],
                "lr": row["lr"],
                "run_id": row["run_id"],
                "checkpoint": row["checkpoint"],
                "sampler": sampler_settings[row["name"]],
                "metrics": metrics[row["name"]],
                "plots": plot_paths[row["name"]],
                "legacy_name": row["name"],
            }
            for row in rows
        },
        "overlay_plots": overlay,
        "artifacts": {
            "samples_npz": str(sample_path),
            "hist_arrays_npz": str(arrays_path),
            "results_json": str(output_dir / "lj_single_mu_screen_results.json"),
        },
    }
    results_path = output_dir / "lj_single_mu_screen_results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"results": str(results_path), "overlay": overlay}, indent=2))


if __name__ == "__main__":
    main()
