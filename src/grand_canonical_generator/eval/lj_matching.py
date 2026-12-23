"""Locked LJ matching-evaluation protocol.

Every future LJ ablation uses these constants, clash-excluded energy W1, and
graph bootstrap intervals. SNIS is a separate protocol and is not computed here.

See ``docs/lj_matching_eval_protocol.md``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

BOX_LENGTH = 6.5
LJ_SIGMA = 1.0
LJ_CUTOFF = 3.0
PAIR_R_MAX = 0.5 * BOX_LENGTH
PAIR_BIN_WIDTH = 0.05
HARD_OVERLAP = 0.8 * LJ_SIGMA
ENERGY_TAIL = 100.0
N_GRAPHS_PER_STATE = 2048
# DOPRI5 is the default matching-evaluation solver. ``INTEGRATION_STEPS`` is
# retained for the optional Euler comparison path.
INTEGRATION_STEPS = 200
SOLVER = "dopri5"
RTOL = 1e-4
ATOL = 1e-5
BOOTSTRAP_REPLICATES = 1000
TIME_STRATEGY = "log"
REFERENCE_SPLIT = "val"
ARCHIVE_NAME = "lj_feasst_mu_grid_v1"

STATES: tuple[tuple[str, float], ...] = (
    ("m5p625", -3.75),
    ("m4p875", -3.25),
    ("m4p5", -3.00),
    ("m4p125", -2.75),
)

RANKING_KEYS: tuple[str, ...] = (
    "count_tv",
    "n_graphs_with_clash",
    "n_energies_above_100",
    "energy_w1_clean",
    "energy_median_abs_error",
    "pair_distance_tv_clean",
    "gr_mae_clean",
)


def pair_distance_edges() -> np.ndarray:
    n_bins = int(round(PAIR_R_MAX / PAIR_BIN_WIDTH))
    return np.linspace(0.0, PAIR_R_MAX, n_bins + 1)


def protocol_record() -> dict[str, Any]:
    return {
        "name": "lj_matching_v1",
        "archive": ARCHIVE_NAME,
        "reference_split": REFERENCE_SPLIT,
        "states": [{"tag": tag, "beta_mu": beta_mu} for tag, beta_mu in STATES],
        "n_graphs_per_state": N_GRAPHS_PER_STATE,
        "integration_steps": INTEGRATION_STEPS,
        "solver": SOLVER,
        "rtol": RTOL,
        "atol": ATOL,
        "time_strategy": TIME_STRATEGY,
        "use_ema": False,
        "hard_overlap_sigma": HARD_OVERLAP,
        "energy_tail": ENERGY_TAIL,
        "energy_w1": (
            "exact 1D 1-Wasserstein; clean drops graphs with min r < 0.8 sigma"
        ),
        "energy_w2": (
            "exact 1D 2-Wasserstein; clean drops graphs with min r < 0.8 sigma"
        ),
        "pair_distance_w1": "exact 1D Wasserstein in [0, L/2]",
        "pair_distance_w2": "exact 1D Wasserstein in [0, L/2]",
        "bootstrap_unit": "generated graph",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "ranking_keys": list(RANKING_KEYS),
    }


def concat_pairs(
    pair_list: list[np.ndarray],
    mask: np.ndarray | None = None,
) -> np.ndarray:
    selected = [
        np.asarray(pairs, dtype=np.float64)
        for index, pairs in enumerate(pair_list)
        if mask is None or bool(mask[index])
    ]
    selected = [pairs[np.isfinite(pairs)] for pairs in selected if pairs.size]
    if not selected:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(selected)


def count_tv(generated: np.ndarray, reference: np.ndarray) -> float:
    generated = np.asarray(generated, dtype=np.int64)
    reference = np.asarray(reference, dtype=np.int64)
    max_n = int(max(generated.max(initial=0), reference.max(initial=0)))
    gen_hist = np.bincount(generated, minlength=max_n + 1).astype(np.float64)
    ref_hist = np.bincount(reference, minlength=max_n + 1).astype(np.float64)
    gen_p = gen_hist / max(gen_hist.sum(), 1.0)
    ref_p = ref_hist / max(ref_hist.sum(), 1.0)
    return float(0.5 * np.abs(gen_p - ref_p).sum())


def energy_w1(generated: np.ndarray, reference: np.ndarray) -> float:
    """Return the exact one-dimensional energy W1."""
    return energy_wasserstein(generated, reference)[0]


def _pair_pmf(distances: np.ndarray, edges: np.ndarray) -> np.ndarray:
    distances = np.asarray(distances, dtype=np.float64)
    distances = distances[np.isfinite(distances)]
    distances = distances[(distances >= 0.0) & (distances <= PAIR_R_MAX)]
    if distances.size == 0:
        return np.zeros(edges.size - 1, dtype=np.float64)
    hist, _ = np.histogram(distances, bins=edges, density=True)
    pmf = hist * PAIR_BIN_WIDTH
    total = pmf.sum()
    if total <= 0.0:
        return np.zeros_like(pmf)
    return pmf / total


def pair_distance_tv(generated: np.ndarray, reference: np.ndarray) -> float:
    edges = pair_distance_edges()
    gen_p = _pair_pmf(generated, edges)
    ref_p = _pair_pmf(reference, edges)
    return float(0.5 * np.abs(gen_p - ref_p).sum())


def _normalized_pair_samples(
    distances: np.ndarray,
    weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    distances = np.asarray(distances, dtype=np.float64)
    if weights is None:
        weights = np.ones(distances.size, dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != distances.shape:
            raise ValueError(
                f"pair weights have shape {weights.shape}, expected {distances.shape}"
            )
    valid = (
        np.isfinite(distances)
        & (distances >= 0.0)
        & (distances <= PAIR_R_MAX)
        & np.isfinite(weights)
        & (weights >= 0.0)
    )
    distances = distances[valid]
    weights = weights[valid]
    mass = float(weights.sum())
    if distances.size == 0 or mass <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return distances, weights / mass


def _sorted_pair_distribution(
    distances: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(distances)
    distances = distances[order]
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    cumulative /= cumulative[-1]
    cumulative[-1] = 1.0
    return distances, cumulative


def _normalized_samples(
    values: np.ndarray,
    weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if weights is None:
        weights = np.ones(values.size, dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != values.shape:
            raise ValueError(
                f"weights have shape {weights.shape}, expected {values.shape}"
            )
    valid = np.isfinite(values) & np.isfinite(weights) & (weights >= 0.0)
    values = values[valid]
    weights = weights[valid]
    mass = float(weights.sum())
    if values.size == 0 or mass <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return values, weights / mass


def _wasserstein_from_normalized(
    generated: np.ndarray,
    reference: np.ndarray,
    generated_weights: np.ndarray,
    reference_weights: np.ndarray,
) -> tuple[float, float]:
    if generated.size == 0 or reference.size == 0:
        return float("nan"), float("nan")
    generated, generated_cdf = _sorted_pair_distribution(
        generated, generated_weights
    )
    reference, reference_cdf = _sorted_pair_distribution(
        reference, reference_weights
    )
    boundaries = np.unique(
        np.concatenate(
            (
                np.asarray([0.0], dtype=np.float64),
                generated_cdf,
                reference_cdf,
            )
        )
    )
    widths = np.diff(boundaries)
    midpoints = boundaries[:-1] + 0.5 * widths
    generated_quantiles = generated[
        np.searchsorted(generated_cdf, midpoints, side="left")
    ]
    reference_quantiles = reference[
        np.searchsorted(reference_cdf, midpoints, side="left")
    ]
    distances = np.abs(generated_quantiles - reference_quantiles)
    w1 = np.dot(widths, distances)
    w2 = np.sqrt(np.dot(widths, np.square(distances)))
    return float(w1), float(w2)


def energy_wasserstein(
    generated: np.ndarray,
    reference: np.ndarray,
    generated_weights: np.ndarray | None = None,
    reference_weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return exact one-dimensional energy W1 and W2."""
    generated, generated_weights = _normalized_samples(
        generated, generated_weights
    )
    reference, reference_weights = _normalized_samples(
        reference, reference_weights
    )
    return _wasserstein_from_normalized(
        generated,
        reference,
        generated_weights,
        reference_weights,
    )


def pair_distance_wasserstein(
    generated: np.ndarray,
    reference: np.ndarray,
    generated_weights: np.ndarray | None = None,
    reference_weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return exact one-dimensional pair-distance W1 and W2.

    Both distributions use the same ``[0, PAIR_R_MAX]`` window as Pair TV.
    Optional weights support graph-weighted regular and SNIS evaluations.
    """
    generated, generated_weights = _normalized_pair_samples(
        generated, generated_weights
    )
    reference, reference_weights = _normalized_pair_samples(
        reference, reference_weights
    )
    return _wasserstein_from_normalized(
        generated,
        reference,
        generated_weights,
        reference_weights,
    )


def radial_distribution(
    distances: np.ndarray,
    edges: np.ndarray | None = None,
    *,
    box_length: float = BOX_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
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


def gr_mae(generated: np.ndarray, reference: np.ndarray) -> float:
    edges = pair_distance_edges()
    centers, gen_gr = radial_distribution(generated, edges)
    _, ref_gr = radial_distribution(reference, edges)
    mask = centers <= LJ_CUTOFF
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(gen_gr[mask] - ref_gr[mask])))


def clash_mask(graph_min_distances: np.ndarray) -> np.ndarray:
    minima = np.asarray(graph_min_distances, dtype=np.float64)
    return np.isfinite(minima) & (minima < HARD_OVERLAP)


def matching_metrics(
    *,
    generated_counts: np.ndarray,
    generated_energies: np.ndarray,
    generated_pair_list: list[np.ndarray],
    generated_min_distances: np.ndarray,
    reference_counts: np.ndarray,
    reference_energies: np.ndarray,
    reference_pairs: np.ndarray,
) -> dict[str, float]:
    """Point estimates for one chemical potential.

    Clash-excluded energy and pair metrics drop graphs with ``min r < 0.8 σ``.
    Count TV uses every graph. Raw energy W1 is stored as a tail diagnostic.
    """
    counts = np.asarray(generated_counts)
    energies = np.asarray(generated_energies, dtype=np.float64)
    minima = np.asarray(generated_min_distances, dtype=np.float64)
    clashed = clash_mask(minima)
    clean = ~clashed
    raw_pairs = concat_pairs(generated_pair_list)
    clean_pairs = concat_pairs(generated_pair_list, clean)
    clean_energies = energies[clean]
    n_graphs = int(minima.size)
    raw_pair_w1, raw_pair_w2 = pair_distance_wasserstein(
        raw_pairs, reference_pairs
    )
    clean_pair_w1, clean_pair_w2 = pair_distance_wasserstein(
        clean_pairs, reference_pairs
    )
    raw_energy_w1, raw_energy_w2 = energy_wasserstein(
        energies, reference_energies
    )
    clean_energy_w1, clean_energy_w2 = energy_wasserstein(
        clean_energies, reference_energies
    )
    return {
        "n_graphs_scored": float(n_graphs),
        "n_graphs_with_clash": float(int(clashed.sum())),
        "graph_clash_fraction": float(clashed.mean()) if n_graphs else 0.0,
        "n_graphs_below_0p2_sigma": float(int(np.sum(minima < 0.2))),
        "n_energies_above_100": float(int(np.sum(energies > ENERGY_TAIL))),
        "min_pair_distance": float(np.min(minima)) if n_graphs else float("nan"),
        "count_tv": count_tv(counts, reference_counts),
        "count_gen_mean": float(np.mean(counts)) if counts.size else float("nan"),
        "count_ref_mean": float(np.mean(reference_counts)),
        "energy_w1": raw_energy_w1,
        "energy_w1_clean": clean_energy_w1,
        "energy_w2": raw_energy_w2,
        "energy_w2_clean": clean_energy_w2,
        "energy_median_abs_error": float(
            abs(np.median(energies) - np.median(reference_energies))
        )
        if energies.size
        else float("nan"),
        "energy_gen_mean_clean": (
            float(clean_energies.mean()) if clean_energies.size else float("nan")
        ),
        "energy_ref_mean": float(np.mean(reference_energies)),
        "pair_distance_tv": pair_distance_tv(raw_pairs, reference_pairs),
        "pair_distance_tv_clean": pair_distance_tv(clean_pairs, reference_pairs),
        "pair_distance_w1": raw_pair_w1,
        "pair_distance_w1_clean": clean_pair_w1,
        "pair_distance_w2": raw_pair_w2,
        "pair_distance_w2_clean": clean_pair_w2,
        "gr_mae_to_cutoff": gr_mae(raw_pairs, reference_pairs),
        "gr_mae_clean": gr_mae(clean_pairs, reference_pairs),
        "n_graphs_clean": float(int(clean.sum())),
    }


def _subset(
    indices: np.ndarray,
    counts: np.ndarray,
    energies: np.ndarray,
    pair_list: list[np.ndarray],
    minima: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    return (
        counts[indices],
        energies[indices],
        [pair_list[int(index)] for index in indices],
        minima[indices],
    )


def bootstrap_matching_metrics(
    *,
    generated_counts: np.ndarray,
    generated_energies: np.ndarray,
    generated_pair_list: list[np.ndarray],
    generated_min_distances: np.ndarray,
    reference_counts: np.ndarray,
    reference_energies: np.ndarray,
    reference_pairs: np.ndarray,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Percentile intervals from graph resampling. The reference is held fixed."""
    counts = np.asarray(generated_counts)
    energies = np.asarray(generated_energies, dtype=np.float64)
    minima = np.asarray(generated_min_distances, dtype=np.float64)
    n_graphs = int(minima.size)
    if n_graphs == 0 or replicates < 1:
        return {}
    rng = np.random.default_rng(seed)
    collected = {key: np.empty(replicates, dtype=np.float64) for key in RANKING_KEYS}
    for replicate in range(replicates):
        indices = rng.integers(0, n_graphs, size=n_graphs)
        sample_counts, sample_energies, sample_pairs, sample_minima = _subset(
            indices, counts, energies, generated_pair_list, minima
        )
        metrics = matching_metrics(
            generated_counts=sample_counts,
            generated_energies=sample_energies,
            generated_pair_list=sample_pairs,
            generated_min_distances=sample_minima,
            reference_counts=reference_counts,
            reference_energies=reference_energies,
            reference_pairs=reference_pairs,
        )
        for key in RANKING_KEYS:
            collected[key][replicate] = metrics[key]
    intervals = {}
    for key, values in collected.items():
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            intervals[key] = {
                "median": float("nan"),
                "q025": float("nan"),
                "q975": float("nan"),
            }
            continue
        intervals[key] = {
            "median": float(np.median(finite)),
            "q025": float(np.quantile(finite, 0.025)),
            "q975": float(np.quantile(finite, 0.975)),
        }
    return intervals
