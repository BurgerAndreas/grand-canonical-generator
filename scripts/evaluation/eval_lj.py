"""Evaluate regular samples or factorized grand-canonical SNIS for LJ."""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_REFERENCE_ARCHIVE = (
    ROOT / "data/grand_canonical_lj/materialized/lj_feasst_mu_grid_v1/"
    "state_m4p125/val.pt"
)
sys.path.insert(0, str(EVAL_DIR))

from _batched_euler_snis import make_batch
from _factorized_cnf_likelihood import (
    fixed_n_metrics,
    normalized_weights,
    softmax_ess,
)
from _lj_single_mu import (
    HARD_OVERLAP,
    pair_distances_in_physical_box,
    pair_distances_physical,
)
from _transdimensional_sampling import (
    require_supported_sampling,
    sample_source_count,
)

from grand_canonical_generator.energy.lennard_jones_energy import (
    PeriodicLennardJonesEnergy,
)
from grand_canonical_generator.eval.lj_correctors import adaptive_count_allocation
from grand_canonical_generator.flow_matching.cnf_likelihood import (
    factorized_euler_velocity,
    integrate_batched_dopri5_cnf,
    integrate_batched_dopri5_coordinates,
    integrate_batched_dopri5_exact_cnf,
    integrate_batched_euler_cnf,
    integrate_batched_heun_coordinates,
)
from grand_canonical_generator.model.backbones import dit as dit_backend
from grand_canonical_generator.sampling import build_sampling_module
from grand_canonical_generator.utils.periodic import wrap_centered

# Node-count bins for stratified reporting. The particle-number model draws N
# over roughly 10 to 56 while training, and the mu-grid evaluation sits at N ~ 28.
# Thus, an aggregate
# number mixes performance at the trained density with extrapolation to nearly
# twice it. Sum aggregation makes the displacement extensive in neighbour count,
# so any degradation from it should appear in the high bin first.
COUNT_BINS: tuple[tuple[str, int, int], ...] = (
    ("n_le_24", 0, 24),
    ("n_25_31", 25, 31),
    ("n_ge_32", 32, 10**9),
)


def clash_metrics(
    pair_distances: list[np.ndarray],
    energies: np.ndarray,
) -> dict:
    """Per-graph clash counts and a clash-excluded energy W1 reference.

    ``fixed_n_metrics`` reports ``hard_overlap_fraction`` as a per-pair rate and
    an ``energy_w1`` over unfiltered energies. A single core clash reaches ~1e13,
    so the unfiltered W1 measures the worst sample rather than the distribution.
    Splitting the population lets the clash count carry the tail and the energy
    W1 describe the configurations that are physically meaningful.
    """
    minima = np.array(
        [float(p.min()) if p.size else np.inf for p in pair_distances],
        dtype=np.float64,
    )
    clashed = minima < HARD_OVERLAP
    clean = ~clashed & np.isfinite(energies)
    return {
        "n_graphs_scored": int(minima.size),
        "n_graphs_with_clash": int(clashed.sum()),
        "graph_clash_fraction": float(clashed.mean()) if minima.size else 0.0,
        "min_pair_distance": float(np.min(minima)) if minima.size else 0.0,
        "graph_min_pair_distance_p01": (
            float(np.quantile(minima[np.isfinite(minima)], 0.01))
            if np.isfinite(minima).any()
            else 0.0
        ),
        "n_graphs_clean": int(clean.sum()),
        "clean_mean_energy": (
            float(energies[clean].mean()) if clean.any() else float("nan")
        ),
    }


def graph_clash_mask(pair_distances: list[np.ndarray]) -> np.ndarray:
    minima = np.array(
        [float(p.min()) if p.size else np.inf for p in pair_distances],
        dtype=np.float64,
    )
    return minima < HARD_OVERLAP


def subset_metrics(
    mask: np.ndarray,
    energies: np.ndarray,
    pair_distances: list[np.ndarray],
    weights: np.ndarray,
    reference_mask: np.ndarray,
    reference_energies: np.ndarray,
    reference_pairs: list[np.ndarray],
) -> dict | None:
    """Metrics on a subpopulation, against the matching reference subpopulation.

    The reference must be restricted by the same node-count bin, otherwise a
    high-N generated set would be scored against an all-N reference and the
    resulting pair TV would report the density difference rather than a defect.
    """
    index = np.flatnonzero(mask)
    reference_index = np.flatnonzero(reference_mask)
    if index.size == 0 or reference_index.size == 0:
        return None
    subset_pairs = [pair_distances[i] for i in index]
    subset_energies = energies[index]
    subset_weights = weights[index]
    mass = float(subset_weights.sum())
    subset_weights = (
        subset_weights / mass if mass > 0.0 else np.full(index.size, 1.0 / index.size)
    )
    return {
        **fixed_n_metrics(
            subset_energies,
            subset_pairs,
            subset_weights,
            reference_energies[reference_index],
            [reference_pairs[i] for i in reference_index],
        ),
        **clash_metrics(subset_pairs, subset_energies),
        "weight_mass": mass,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--samples-output",
        type=Path,
        default=None,
        help="NPZ archive path. Defaults to OUTPUT with a .samples.npz suffix.",
    )
    parser.add_argument(
        "--experiment",
        default="lj_factorized",
    )
    parser.add_argument("--n-graphs", type=int, required=True)
    parser.add_argument(
        "--endpoint-counts",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Nested sample counts for the GC-SNIS convergence sweep. "
            "All counts must not exceed --n-graphs."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--snis-batch-size", type=int, default=64)
    parser.add_argument(
        "--count-proposal",
        choices=("model", "stratified", "adaptive"),
        default="model",
        help=(
            "Particle-count sampling design. 'stratified' gives every count in "
            "the model support a fixed floor and allocates the remainder in "
            "proportion to the learned particle-number model. 'adaptive' uses "
            "pilot within-sector ESS fractions to allocate the remainder."
        ),
    )
    parser.add_argument(
        "--stratified-min-per-count",
        type=int,
        default=1,
        help="Minimum samples assigned to every count under stratified sampling.",
    )
    parser.add_argument(
        "--stratified-min-probability",
        type=float,
        default=0.0,
        help=(
            "Exclude count sectors below this learned probability before "
            "stratified allocation. The omitted mass is recorded explicitly."
        ),
    )
    parser.add_argument(
        "--stratified-min-count",
        type=int,
        default=None,
        help="Optional smallest count included in a stratified allocation.",
    )
    parser.add_argument(
        "--stratified-max-count",
        type=int,
        default=None,
        help="Optional largest count included in a stratified allocation.",
    )
    parser.add_argument(
        "--adaptive-pilot-archive",
        type=Path,
        default=None,
        help="Pilot SNIS archive used to estimate each count-sector ESS fraction.",
    )
    parser.add_argument(
        "--adaptive-target-ess",
        type=float,
        default=50.0,
        help="Desired effective sample count in each adaptive count sector.",
    )
    parser.add_argument(
        "--adaptive-ess-fraction-floor",
        type=float,
        default=0.01,
        help="Lower ESS-fraction bound used to limit one sector's allocation.",
    )
    parser.add_argument(
        "--progress-dir",
        type=Path,
        default=None,
        help=(
            "Directory for atomic per-batch sample shards. Existing compatible "
            "shards are loaded, so a later job resumes without recomputation."
        ),
    )
    parser.add_argument(
        "--max-runtime-seconds",
        type=float,
        default=None,
        help=(
            "Stop cleanly after completing and saving the first batch that "
            "crosses this runtime. Intended for chains of short Slurm jobs."
        ),
    )
    parser.add_argument(
        "--sampling",
        choices=("regular", "snis"),
        default="regular",
        help="Use direct model samples by default, or likelihood-weighted SNIS.",
    )
    parser.add_argument(
        "--solver",
        choices=("dopri5", "euler", "heun"),
        default="dopri5",
        help=(
            "dopri5 gives the continuous-time flow under adaptive error "
            "control. euler gives the fixed-step map the public sampler and "
            "the mu-grid eval actually use, whose discrete log-det is an exact "
            "change of variables for that map. heun uses a fixed-step "
            "predictor-corrector for factorized regular sampling."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Euler or Heun steps; matches integrator.num_integration_steps.",
    )
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument(
        "--log-density-atol",
        type=float,
        default=1e-3,
        help="Absolute tolerance for each graph's integrated log density, in nats.",
    )
    parser.add_argument(
        "--max-step",
        type=float,
        default=None,
        help="Optional maximum adaptive DOPRI5 step size.",
    )
    parser.add_argument("--exact-vjp-chunk-size", type=int, default=16)
    parser.add_argument(
        "--vjp-backend",
        choices=("math", "deterministic_math"),
        default="deterministic_math",
        help=(
            "Likelihood VJP backend. deterministic_math keeps FP32 math "
            "SDPA and uses fixed-order graph reductions."
        ),
    )
    parser.add_argument(
        "--divergence-estimator",
        choices=("exact", "hutchinson"),
        default="exact",
        help="Divergence estimator for DOPRI5 SNIS likelihoods.",
    )
    parser.add_argument("--hutchinson-probes", type=int, default=32)
    parser.add_argument("--hutchinson-probe-seed", type=int, default=20260905)
    parser.add_argument(
        "--hutchinson-probe-family",
        choices=("rademacher", "orthogonal_gaussian"),
        default="rademacher",
    )
    parser.add_argument(
        "--beta-mu",
        type=float,
        default=None,
        help="Reduced beta-mu. Defaults to the value stored in the reference archive.",
    )
    parser.add_argument("--beta", type=float, default=2.0 / 3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow-reference-beta-mu-mismatch",
        action="store_true",
        help=(
            "Permit sampling at --beta-mu with a reference archive from another "
            "state. Reference-based metrics are then not valid."
        ),
    )
    parser.add_argument(
        "--reference-archive",
        type=Path,
        default=DEFAULT_REFERENCE_ARCHIVE,
        help=(
            "Reference archive used for metrics. Defaults to the bundled "
            "FEASST beta-mu=-2.75 validation state."
        ),
    )
    parser.add_argument("--max-reference-graphs", type=int, default=4096)
    parser.add_argument(
        "--insertion-coordinate-steps",
        type=int,
        default=None,
        help="Override the insertion-CFM Euler steps without changing training.",
    )
    parser.add_argument(
        "--disable-insertion-renoising",
        action="store_true",
        help="Place clean insertion-CFM outputs without global-time renoising.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Extra Hydra override, applied after the built-in list so it wins. "
            "Required for any checkpoint trained with a non-default backbone: "
            "build_sampling_module composes the architecture from the config "
            "and only then loads the state dict, and settings such as "
            "equivariant_output_aggregation or "
            "equivariant_output_direction_epsilon add no parameters, so a "
            "mismatch loads silently and "
            "evaluates the wrong model."
        ),
    )
    return parser.parse_args()


def load_gc_reference(
    archive_path: Path, max_graphs: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    list[np.ndarray],
    float,
    float,
]:
    """Load unconditioned FEASST configurations at one chemical potential."""
    archive = torch.load(archive_path, map_location="cpu", weights_only=True)
    beta_mu = float(archive["beta_chemical_potential"])
    n_graphs = min(int(archive["counts"].numel()), max_graphs)
    counts = archive["counts"][:n_graphs].cpu().numpy().astype(np.int64)
    energies = archive["energies"][:n_graphs].cpu().numpy().astype(np.float64)
    pair_distances = []
    positions = []
    box = float(archive["periodic_box_size"])
    for index in range(n_graphs):
        start = int(archive["offsets"][index])
        stop = int(archive["offsets"][index + 1])
        graph_positions = archive["positions"][start:stop].cpu()
        positions.append(graph_positions.numpy())
        pair_distances.append(pair_distances_physical(graph_positions, box).numpy())
    return counts, energies, pair_distances, positions, beta_mu, box


def pack_ragged(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-length graph arrays with graph offsets."""
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    for index, array in enumerate(arrays):
        offsets[index + 1] = offsets[index] + len(array)
    if not arrays:
        return np.empty(0, dtype=np.float32), offsets
    template = arrays[0]
    shape = (int(offsets[-1]), *template.shape[1:])
    packed = np.empty(shape, dtype=template.dtype)
    for index, array in enumerate(arrays):
        packed[offsets[index] : offsets[index + 1]] = array
    return packed, offsets


def unpack_ragged(values: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    """Invert :func:`pack_ragged` without copying individual arrays."""
    return [values[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    """Write an NPZ checkpoint atomically so preemption cannot corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically replace a small JSON progress manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def stratified_count_schedule(
    counts: np.ndarray,
    probabilities: np.ndarray,
    n_graphs: int,
    minimum_per_count: int,
    seed: int,
) -> np.ndarray:
    """Construct a nested, reproducible count-stratified sampling schedule.

    Complete shuffled rounds establish the requested floor. The remaining
    samples use largest-remainder allocation under the learned count law. This
    makes every sufficiently long prefix cover the full finite count support.
    """
    if minimum_per_count < 1:
        raise ValueError("stratified-min-per-count must be positive")
    required = minimum_per_count * len(counts)
    if required > n_graphs:
        raise ValueError(
            f"n-graphs={n_graphs} is smaller than {minimum_per_count} samples "
            f"for each of {len(counts)} supported counts ({required} required)"
        )
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = probabilities / probabilities.sum()
    remaining = n_graphs - required
    expected = remaining * probabilities
    extra = np.floor(expected).astype(np.int64)
    residual = remaining - int(extra.sum())
    if residual:
        order = np.argsort(-(expected - extra), kind="stable")
        extra[order[:residual]] += 1

    rng = np.random.default_rng(seed)
    pieces: list[np.ndarray] = []
    for _ in range(minimum_per_count):
        round_counts = counts.copy()
        rng.shuffle(round_counts)
        pieces.append(round_counts)
    tail = np.repeat(counts, extra)
    rng.shuffle(tail)
    pieces.append(tail)
    schedule = np.concatenate(pieces).astype(np.int64, copy=False)
    if schedule.size != n_graphs:
        raise RuntimeError("stratified count allocation did not preserve K")
    return schedule


def allocated_count_schedule(
    counts: np.ndarray,
    allocations: np.ndarray,
    minimum_per_count: int,
    seed: int,
) -> np.ndarray:
    """Create a nested schedule from fixed per-count allocations."""
    counts = np.asarray(counts, dtype=np.int64)
    allocations = np.asarray(allocations, dtype=np.int64)
    if counts.shape != allocations.shape:
        raise ValueError("counts and allocations must have equal shapes")
    if np.any(allocations < minimum_per_count):
        raise ValueError("every allocation must satisfy minimum_per_count")
    rng = np.random.default_rng(seed)
    pieces: list[np.ndarray] = []
    for _ in range(minimum_per_count):
        round_counts = counts.copy()
        rng.shuffle(round_counts)
        pieces.append(round_counts)
    tail = np.repeat(counts, allocations - minimum_per_count)
    rng.shuffle(tail)
    pieces.append(tail)
    schedule = np.concatenate(pieces).astype(np.int64, copy=False)
    if schedule.size != int(allocations.sum()):
        raise RuntimeError("allocated count schedule did not preserve K")
    return schedule


def empirical_count_log_probability(counts: torch.Tensor) -> torch.Tensor:
    """Return log of the deterministic allocation frequency for every sample."""
    frequencies = torch.bincount(counts)
    return torch.log(frequencies[counts].to(torch.float64) / counts.numel())


def conditional_snis_weights(
    counts: np.ndarray,
    log_coordinate_weights: torch.Tensor,
    log_count_probabilities: torch.Tensor,
) -> np.ndarray:
    """Normalize SNIS within each count and preserve the learned count law.

    Count-stratified samples estimate each canonical conditional separately.
    Their sector masses are supplied by the thermodynamically structured count
    model instead of noisy independent estimates of grand-canonical partition
    ratios.
    """
    counts = np.asarray(counts, dtype=np.int64)
    log_coordinate_weights = torch.as_tensor(
        log_coordinate_weights, dtype=torch.float64
    )
    log_count_probabilities = torch.as_tensor(
        log_count_probabilities, dtype=torch.float64
    )
    weights = np.zeros(counts.size, dtype=np.float64)
    sector_masses = []
    sectors = []
    for count in np.unique(counts):
        indices = np.flatnonzero(counts == count)
        sectors.append(indices)
        sector_masses.append(float(torch.exp(log_count_probabilities[indices[0]])))
        local = normalized_weights(log_coordinate_weights[indices])
        weights[indices] = local
    sector_masses = np.asarray(sector_masses, dtype=np.float64)
    sector_masses /= sector_masses.sum()
    for mass, indices in zip(sector_masses, sectors, strict=True):
        weights[indices] *= mass
    return weights / weights.sum()


def distribution_summary(
    counts: np.ndarray,
    energies: np.ndarray,
    pair_distances: list[np.ndarray],
    log_weights: torch.Tensor,
    reference_counts: np.ndarray,
    reference_energies: np.ndarray,
    reference_pairs: list[np.ndarray],
    log_count_probabilities: torch.Tensor | None = None,
) -> dict:
    """Summarize raw and reweighted distributions for one nested sample set."""
    n_graphs = len(counts)
    if log_count_probabilities is None:
        raw_weights = np.full(n_graphs, 1.0 / n_graphs)
    else:
        count_tensor = torch.as_tensor(counts, dtype=torch.long)
        log_r = empirical_count_log_probability(count_tensor)
        count_correction = log_count_probabilities - log_r
        raw_weights = normalized_weights(count_correction)
        log_weights = log_weights + count_correction
    snis_weights = normalized_weights(log_weights)
    conditional_weights = (
        None
        if log_count_probabilities is None
        else conditional_snis_weights(
            counts, log_weights, log_count_probabilities
        )
    )
    clean_mask = ~graph_clash_mask(pair_distances) & np.isfinite(energies)
    reference_mask = np.ones(reference_energies.size, dtype=bool)
    raw = {
        **fixed_n_metrics(
            energies,
            pair_distances,
            raw_weights,
            reference_energies,
            reference_pairs,
        ),
        "count_tv": weighted_count_tv(counts, raw_weights, reference_counts),
        "mean_count": float(np.dot(raw_weights, counts)),
        **clash_metrics(pair_distances, energies),
    }
    snis = {
        **fixed_n_metrics(
            energies,
            pair_distances,
            snis_weights,
            reference_energies,
            reference_pairs,
        ),
        "count_tv": weighted_count_tv(counts, snis_weights, reference_counts),
        "mean_count": float(np.dot(snis_weights, counts)),
        **clash_metrics(pair_distances, energies),
    }
    result = {
        "raw": raw,
        "raw_clean": subset_metrics(
            clean_mask,
            energies,
            pair_distances,
            raw_weights,
            reference_mask,
            reference_energies,
            reference_pairs,
        ),
        "snis": snis,
        "ess": softmax_ess(log_weights),
        "ess_fraction": softmax_ess(log_weights) / n_graphs,
        "max_weight": float(snis_weights.max()),
    }
    if conditional_weights is not None:
        result["conditional_snis"] = {
            **fixed_n_metrics(
                energies,
                pair_distances,
                conditional_weights,
                reference_energies,
                reference_pairs,
            ),
            "count_tv": weighted_count_tv(
                counts, conditional_weights, reference_counts
            ),
            "mean_count": float(np.dot(conditional_weights, counts)),
            **clash_metrics(pair_distances, energies),
        }
        conditional_ess = 1.0 / np.square(conditional_weights).sum()
        result["conditional_ess"] = float(conditional_ess)
        result["conditional_ess_fraction"] = float(conditional_ess / n_graphs)
        result["conditional_max_weight"] = float(conditional_weights.max())
    return result


def weighted_count_tv(
    counts: np.ndarray, weights: np.ndarray, reference_counts: np.ndarray
) -> float:
    max_n = int(max(counts.max(initial=0), reference_counts.max(initial=0)))
    generated = np.zeros(max_n + 1, dtype=np.float64)
    for count, weight in zip(counts, weights, strict=True):
        generated[int(count)] += float(weight)
    reference = np.bincount(
        reference_counts.astype(np.int64), minlength=max_n + 1
    ).astype(np.float64)
    generated = generated / generated.sum()
    reference = reference / reference.sum()
    return float(0.5 * np.abs(generated - reference).sum())


def gc_log_weights(
    energies: torch.Tensor,
    counts: torch.Tensor,
    log_q_phys: torch.Tensor,
    log_p_phi: torch.Tensor,
    *,
    beta: float,
    beta_mu: float,
) -> torch.Tensor:
    """Grand-canonical SNIS log weights with labeled CNF coordinates.

    The target uses FEASST reduced units with thermal wavelength 1:

    log w = -beta U + beta_mu N - log(N!) - log p_phi(N) - log q_phys(x | N).
    """
    counts_f = counts.to(dtype=torch.float64)
    return (
        -float(beta) * energies
        + float(beta_mu) * counts_f
        - torch.lgamma(counts_f + 1.0)
        - log_p_phi
        - log_q_phys
    )


def generate_empty_batch(batch_size: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    return (
        torch.zeros(batch_size, dtype=torch.float64),
        torch.zeros(batch_size, dtype=torch.float64),
        0,
    )


def main() -> None:
    args = parse_args()
    if args.batch_size is None:
        args.batch_size = args.snis_batch_size if args.sampling == "snis" else 1024
    if args.n_graphs < 1 or args.batch_size < 1:
        raise ValueError("n-graphs and batch-size must be positive")
    if (
        args.insertion_coordinate_steps is not None
        and args.insertion_coordinate_steps < 1
    ):
        raise ValueError("insertion-coordinate-steps must be positive")
    if args.max_runtime_seconds is not None:
        if args.max_runtime_seconds <= 0.0:
            raise ValueError("max-runtime-seconds must be positive")
        if args.progress_dir is None:
            raise ValueError("max-runtime-seconds requires --progress-dir")
    endpoint_counts = sorted(set(args.endpoint_counts or [args.n_graphs]))
    if endpoint_counts[0] < 1 or endpoint_counts[-1] > args.n_graphs:
        raise ValueError("endpoint-counts must be between 1 and n-graphs")
    if args.sampling != "snis" and args.endpoint_counts is not None:
        raise ValueError("endpoint-counts require --sampling snis")
    if args.exact_vjp_chunk_size < 1:
        raise ValueError("exact-vjp-chunk-size must be positive")
    if args.hutchinson_probes < 1:
        raise ValueError("hutchinson-probes must be positive")
    if not 0.0 <= args.stratified_min_probability < 1.0:
        raise ValueError("stratified-min-probability must lie in [0, 1)")
    if args.adaptive_target_ess <= 0.0:
        raise ValueError("adaptive-target-ess must be positive")
    if not 0.0 < args.adaptive_ess_fraction_floor <= 1.0:
        raise ValueError("adaptive-ess-fraction-floor must lie in (0, 1]")
    if args.count_proposal == "adaptive" and args.adaptive_pilot_archive is None:
        raise ValueError("adaptive count sampling requires --adaptive-pilot-archive")
    if args.log_density_atol <= 0.0:
        raise ValueError("log-density-atol must be positive")
    if args.max_step is not None and args.max_step <= 0.0:
        raise ValueError("max-step must be positive")
    if args.sampling == "snis":
        deterministic_math = args.vjp_backend == "deterministic_math"
        dit_backend.FORCE_MATH_SDP = True
        dit_backend.BATCHED_FLASH_VJP = False
        dit_backend.OPTIMIZED_GRAPH_VJP = deterministic_math
        dit_backend.DETERMINISTIC_GRAPH_REDUCTIONS = deterministic_math
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    (
        reference_counts,
        reference_energies,
        reference_pairs,
        reference_positions,
        reference_beta_mu,
        reference_box,
    ) = load_gc_reference(args.reference_archive, args.max_reference_graphs)
    if args.beta_mu is None:
        args.beta_mu = reference_beta_mu
    elif (
        not args.allow_reference_beta_mu_mismatch
        and not math.isclose(args.beta_mu, reference_beta_mu, rel_tol=0.0, abs_tol=1e-8)
    ):
        raise ValueError(
            f"--beta-mu={args.beta_mu} does not match reference archive "
            f"beta_chemical_potential={reference_beta_mu}; omit --beta-mu "
            "to use the archive value automatically"
        )
    overrides = [
        f"experiment={args.experiment}",
        "system=lj_mu_grid_feasst",
        # OT is a training-time coupling and never enters sampling, so pinning
        # it is safe. The base distribution is not pinned: it selects the source the ODE
        # starts from, so build_sampling_module takes it from the checkpoint.
        # Hardcoding uniform here sampled every screened-source checkpoint off
        # its training distribution.
        "task.optimal_transport=independent",
        *args.override,
    ]
    sampling_overrides = list(args.override)
    module, _vocab, _distributions, _cfg = build_sampling_module(
        overrides,
        checkpoint=args.checkpoint,
        sampling_overrides=sampling_overrides,
    )
    module = module.float().cuda().eval()
    module._get_model().set_inference()
    module._get_model().requires_grad_(False)
    particle_number_model = module._get_model().particle_number_model
    native_counts = require_supported_sampling(particle_number_model, args.sampling)
    if args.insertion_coordinate_steps is not None:
        module.integrator.coordinate_num_steps = args.insertion_coordinate_steps
    if args.disable_insertion_renoising:
        module.integrator.renoise_insertions = False
    particle_number_dtype = (
        None
        if native_counts
        else next(
            particle_number_model.parameters(),
            particle_number_model.particle_numbers,
        ).dtype
    )
    count_stratified = args.count_proposal in {"stratified", "adaptive"}
    if count_stratified and (
        native_counts or args.sampling != "snis"
    ):
        raise ValueError(
            "count-stratified evaluation requires factorized SNIS sampling"
        )
    if args.solver == "heun" and native_counts:
        raise ValueError(
            "Heun supports factorized coordinate flows, not discrete jump sampling"
        )
    if args.solver == "heun" and args.sampling != "regular":
        raise ValueError("Heun currently supports regular sampling only")
    if native_counts and args.solver != "euler":
        args.solver = "euler"
    if args.sampling == "regular" and args.solver in {"euler", "heun"}:
        module.integrator.num_integration_steps = args.steps
    coordinate_std = float(module.distributions.coordinate_std)
    scoring_box = module.distributions.periodic_box_size
    if scoring_box is None:
        scoring_box = module.distributions.prior_box_size
    if scoring_box is None:
        raise ValueError("LJ evaluation requires a periodic or finite source box")
    box = float(scoring_box)
    physical_box = box * coordinate_std
    energy_fn = PeriodicLennardJonesEnergy(
        box_length=physical_box,
        cutoff=3.0,
        tau=1.5,
        min_distance=0.0,
        use_lrc=True,
        compile_forces=False,
    ).cuda()

    omitted_count_probability = 0.0
    adaptive_allocation = None
    if count_stratified:
        support = particle_number_model.particle_numbers.detach().cpu().numpy().astype(np.int64)
        beta_mu_scalar = torch.as_tensor(
            float(args.beta_mu),
            device=particle_number_model.particle_numbers.device,
            dtype=particle_number_dtype,
        )
        count_probabilities = (
            torch.softmax(particle_number_model.logits(beta_mu_scalar), dim=-1)[0]
            .detach()
            .cpu()
            .numpy()
        )
        active = count_probabilities >= args.stratified_min_probability
        if args.stratified_min_count is not None:
            active &= support >= args.stratified_min_count
        if args.stratified_max_count is not None:
            active &= support <= args.stratified_max_count
        omitted_count_probability = float(count_probabilities[~active].sum())
        support = support[active]
        count_probabilities = count_probabilities[active]
        if not support.size:
            raise ValueError("stratified probability cutoff removed every count")
        if args.count_proposal == "adaptive":
            with np.load(args.adaptive_pilot_archive, allow_pickle=False) as pilot:
                adaptive_allocation = adaptive_count_allocation(
                    support,
                    count_probabilities,
                    pilot["generated_counts"],
                    pilot["generated_log_weights"],
                    n_graphs=args.n_graphs,
                    minimum_per_count=args.stratified_min_per_count,
                    target_effective_samples=args.adaptive_target_ess,
                    ess_fraction_floor=args.adaptive_ess_fraction_floor,
                )
            count_schedule = allocated_count_schedule(
                adaptive_allocation.counts,
                adaptive_allocation.allocations,
                args.stratified_min_per_count,
                args.seed,
            )
        else:
            count_schedule = stratified_count_schedule(
                support,
                count_probabilities,
                args.n_graphs,
                args.stratified_min_per_count,
                args.seed,
            )
        sampled_particle_numbers = torch.from_numpy(count_schedule)
        for endpoint in endpoint_counts:
            if torch.unique(sampled_particle_numbers[:endpoint]).numel() != len(support):
                raise ValueError(
                    f"stratified endpoint K={endpoint} does not cover all "
                    f"{len(support)} particle counts; use K >= {len(support)}"
                )
    elif native_counts:
        sampled_particle_numbers = torch.tensor(
            [sample_source_count(module) for _ in range(args.n_graphs)],
            dtype=torch.long,
        )
    else:
        beta_mu_batch = torch.full(
            (args.n_graphs,),
            float(args.beta_mu),
            device=particle_number_model.particle_numbers.device,
            dtype=particle_number_dtype,
        )
        sampled_particle_numbers = (
            particle_number_model.sample(beta_mu_batch).detach().cpu().to(torch.long)
        )

    pair_distances: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    energies = []
    log_q = []
    nfes = []
    generated_counts = []
    generation_order: list[int] = []
    progress_started = time.time()
    progress_manifest = None
    if args.progress_dir is not None:
        progress_manifest = args.progress_dir / "manifest.json"
        signature = {
            "format_version": 1,
            "checkpoint": str(args.checkpoint.resolve()),
            "vjp_backend": (
                args.vjp_backend if args.sampling == "snis" else None
            ),
            "solver": args.solver,
            "rtol": args.rtol if args.solver == "dopri5" else None,
            "atol": args.atol if args.solver == "dopri5" else None,
            "log_density_atol": (
                args.log_density_atol
                if args.solver == "dopri5"
                and args.divergence_estimator == "exact"
                else None
            ),
            "divergence_estimator": (
                args.divergence_estimator if args.solver == "dopri5" else None
            ),
            "hutchinson_probes": (
                args.hutchinson_probes
                if args.solver == "dopri5"
                and args.divergence_estimator == "hutchinson"
                else None
            ),
            "hutchinson_probe_seed": (
                args.hutchinson_probe_seed
                if args.solver == "dopri5"
                and args.divergence_estimator == "hutchinson"
                else None
            ),
            "hutchinson_probe_family": (
                args.hutchinson_probe_family
                if args.solver == "dopri5"
                and args.divergence_estimator == "hutchinson"
                else None
            ),
            "max_step": args.max_step if args.solver == "dopri5" else None,
            "steps": (
                args.steps if args.solver in {"euler", "heun"} else None
            ),
            "insertion_coordinate_steps": int(
                module.integrator.coordinate_num_steps
            ),
            "insertion_renoising": bool(module.integrator.renoise_insertions),
            "beta": args.beta,
            "beta_mu": args.beta_mu,
            "seed": args.seed,
            "n_graphs": args.n_graphs,
            "batch_size": args.batch_size,
            "count_proposal": args.count_proposal,
            "stratified_min_per_count": args.stratified_min_per_count,
            "stratified_min_probability": args.stratified_min_probability,
            "omitted_count_probability": omitted_count_probability,
            "count_schedule": sampled_particle_numbers.tolist(),
        }
        if progress_manifest.exists():
            existing = json.loads(progress_manifest.read_text())
            if existing.get("signature") != signature:
                raise ValueError(
                    f"incompatible partial evaluation in {args.progress_dir}"
                )
        else:
            atomic_write_json(
                progress_manifest,
                {"signature": signature, "status": "running", "completed": []},
            )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    generated = 0
    batch_ordinal = 0
    completed_parts: list[str] = []
    unique_counts = torch.unique(sampled_particle_numbers, sorted=True)
    for fixed_n in unique_counts.tolist():
        count_indices = torch.nonzero(sampled_particle_numbers == fixed_n).flatten()
        n_graphs = int(count_indices.numel())
        produced = 0
        while produced < n_graphs:
            batch_size = min(args.batch_size, n_graphs - produced)
            batch_indices = count_indices[produced : produced + batch_size]
            part_path = (
                None
                if args.progress_dir is None
                else args.progress_dir / f"batch_{batch_ordinal:05d}_n{fixed_n:03d}.npz"
            )
            batch_positions: list[np.ndarray]
            batch_pairs: list[np.ndarray]
            if part_path is not None and part_path.exists():
                with np.load(part_path, allow_pickle=False) as cached:
                    cached_indices = cached["global_indices"].astype(np.int64)
                    if not np.array_equal(cached_indices, batch_indices.numpy()):
                        raise ValueError(f"index mismatch in partial shard {part_path}")
                    batch_positions = unpack_ragged(
                        cached["positions"], cached["position_offsets"]
                    )
                    batch_pairs = unpack_ragged(
                        cached["pair_distances"], cached["pair_offsets"]
                    )
                    batch_energies = torch.from_numpy(cached["energies"])
                    batch_log_q = torch.from_numpy(cached["log_q_model"])
                    batch_counts = torch.from_numpy(cached["counts"])
                    batch_nfe = int(cached["nfe"][0])
                print(f"loaded {part_path.name}", flush=True)
            elif fixed_n == 0 and not native_counts:
                batch_log_q, batch_energies, batch_nfe = generate_empty_batch(
                    batch_size
                )
                batch_pairs = [np.empty(0, dtype=np.float64) for _ in range(batch_size)]
                batch_positions = [
                    np.empty((0, 3), dtype=np.float32) for _ in range(batch_size)
                ]
                batch_counts = torch.zeros(batch_size, dtype=torch.long)
            else:
                batch_seed = (args.seed + 1_000_003 * (batch_ordinal + 1)) % (2**31 - 1)
                torch.manual_seed(batch_seed)
                torch.cuda.manual_seed_all(batch_seed)
                graph = make_batch(
                    module, batch_size, fixed_n, args.beta_mu
                ).to_inplace("cuda")
                node_batch = graph.batch
                if args.sampling == "regular":
                    fixed_counts = torch.full(
                        (batch_size,),
                        fixed_n,
                        device=graph.x.device,
                        dtype=torch.long,
                    )
                    if args.solver == "euler":
                        with torch.inference_mode():
                            generated_graph = module.sample(
                                (graph, graph),
                                0,
                                return_traj=False,
                                sampled_particle_numbers=(
                                    None if native_counts else fixed_counts
                                ),
                            )
                        physical = generated_graph.x
                        physical_batch = generated_graph.batch
                        batch_nfe = len(module.integrator.get_time_steps())
                    else:
                        source = module._sample_factorized_prior(
                            graph,
                            module._get_model(),
                            chemical_potential=graph.chemical_potential,
                            sampled_particle_numbers=fixed_counts,
                        )
                        x0 = source.x.detach()
                        node_batch = source.batch

                        def velocity_fn(coordinates, t, graph=source, box=box):
                            return factorized_euler_velocity(
                                module,
                                graph,
                                wrap_centered(coordinates, box),
                                float(t),
                            )

                        if args.solver == "heun":
                            x1, batch_nfe = integrate_batched_heun_coordinates(
                                x0,
                                node_batch,
                                batch_size,
                                velocity_fn,
                                box,
                                num_steps=args.steps,
                            )
                        else:
                            x1, batch_nfe = integrate_batched_dopri5_coordinates(
                                x0,
                                node_batch,
                                batch_size,
                                velocity_fn,
                                box,
                                rtol=args.rtol,
                                atol=args.atol,
                            )
                        physical = x1 * coordinate_std
                        physical_batch = node_batch
                    batch_energies = (
                        energy_fn.graph_energy(
                            {
                                "positions": physical,
                                "batch": physical_batch,
                                "num_graphs": batch_size,
                            }
                        )
                        .detach()
                        .cpu()
                        .to(torch.float64)
                    )
                    batch_log_q = torch.zeros(batch_size, dtype=torch.float64)
                else:
                    x0 = graph.x.detach()

                    def velocity_fn(coordinates, t, graph=graph, box=box):
                        return factorized_euler_velocity(
                            module, graph, wrap_centered(coordinates, box), float(t)
                        )

                    with torch.autocast(device_type="cuda", enabled=False):
                        if args.solver == "euler":
                            x1, result = integrate_batched_euler_cnf(
                                x0,
                                node_batch,
                                batch_size,
                                velocity_fn,
                                box,
                                num_steps=args.steps,
                                vjp_chunk_size=args.exact_vjp_chunk_size,
                            )
                        elif args.divergence_estimator == "exact":
                            x1, result = integrate_batched_dopri5_exact_cnf(
                                x0,
                                node_batch,
                                batch_size,
                                velocity_fn,
                                box,
                                rtol=args.rtol,
                                atol=args.atol,
                                log_density_atol=args.log_density_atol,
                                vjp_chunk_size=args.exact_vjp_chunk_size,
                                max_step=args.max_step,
                            )
                        else:
                            probe_seed = (
                                args.hutchinson_probe_seed
                                + 1_000_033 * (batch_ordinal + 1)
                            ) % (2**31 - 1)
                            x1, result = integrate_batched_dopri5_cnf(
                                x0,
                                node_batch,
                                batch_size,
                                velocity_fn,
                                box,
                                rtol=args.rtol,
                                atol=args.atol,
                                hutchinson_samples=args.hutchinson_probes,
                                probe_seed=probe_seed,
                                probe_family=args.hutchinson_probe_family,
                                vjp_chunk_size=args.exact_vjp_chunk_size,
                                max_step=args.max_step,
                                log_density_atol=args.log_density_atol,
                            )
                        physical = x1 * coordinate_std
                        batch_energies = (
                            energy_fn.graph_energy(
                                {
                                    "positions": physical,
                                    "batch": node_batch,
                                    "num_graphs": batch_size,
                                }
                            )
                            .detach()
                            .cpu()
                            .to(torch.float64)
                        )
                    batch_log_q = (
                        result.log_q_discrete
                        if args.solver == "euler"
                        else result.log_q
                    )
                    batch_nfe = result.nfe
                if native_counts:
                    batch_counts = (
                        torch.bincount(physical_batch, minlength=batch_size)
                        .detach()
                        .cpu()
                        .to(torch.long)
                    )
                    batch_positions = []
                    batch_pairs = []
                    for graph_index in range(batch_size):
                        graph_positions = (
                            physical[physical_batch == graph_index].detach().cpu()
                        )
                        batch_positions.append(graph_positions.numpy())
                        batch_pairs.append(
                            pair_distances_in_physical_box(graph_positions).numpy()
                        )
                else:
                    batch_counts = torch.full((batch_size,), fixed_n, dtype=torch.long)
                    batch_positions = []
                    batch_pairs = []
                    offset = 0
                    for _ in range(batch_size):
                        stop = offset + fixed_n
                        graph_positions = physical[offset:stop].detach().cpu()
                        batch_positions.append(graph_positions.numpy())
                        batch_pairs.append(
                            pair_distances_in_physical_box(graph_positions).numpy()
                        )
                        offset = stop
            if part_path is not None and not part_path.exists():
                batch_positions_packed, batch_position_offsets = pack_ragged(
                    batch_positions
                )
                batch_pairs_packed, batch_pair_offsets = pack_ragged(batch_pairs)
                atomic_savez(
                    part_path,
                    global_indices=batch_indices.numpy(),
                    counts=batch_counts.numpy(),
                    energies=batch_energies.numpy(),
                    log_q_model=batch_log_q.numpy(),
                    positions=batch_positions_packed,
                    position_offsets=batch_position_offsets,
                    pair_distances=batch_pairs_packed,
                    pair_offsets=batch_pair_offsets,
                    nfe=np.asarray([batch_nfe], dtype=np.int64),
                )
            generation_order.extend(batch_indices.tolist())
            positions.extend(batch_positions)
            pair_distances.extend(batch_pairs)
            energies.append(batch_energies)
            log_q.append(batch_log_q)
            nfes.append(batch_nfe)
            generated_counts.append(
                batch_counts
                if native_counts
                else torch.full((batch_size,), fixed_n, dtype=torch.long)
            )
            produced += batch_size
            generated += batch_size
            print(
                f"generated {generated}/{args.n_graphs} (N={fixed_n})",
                flush=True,
            )
            if part_path is not None:
                completed_parts.append(part_path.name)
                atomic_write_json(
                    progress_manifest,
                    {
                        "signature": signature,
                        "status": "running",
                        "completed": completed_parts,
                        "n_completed": generated,
                        "updated_unix_time": time.time(),
                    },
                )
            batch_ordinal += 1
            if (
                args.max_runtime_seconds is not None
                and time.time() - progress_started >= args.max_runtime_seconds
                and generated < args.n_graphs
            ):
                if progress_manifest is None:
                    raise ValueError("max-runtime-seconds requires --progress-dir")
                atomic_write_json(
                    progress_manifest,
                    {
                        "signature": signature,
                        "status": "partial",
                        "completed": completed_parts,
                        "n_completed": generated,
                        "updated_unix_time": time.time(),
                    },
                )
                print(
                    f"saved partial progress ({generated}/{args.n_graphs}); "
                    "rerun the same command to resume",
                    flush=True,
                )
                return

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    energies_tensor = torch.cat(energies).to(dtype=torch.float64)
    log_q_tensor = torch.cat(log_q).to(dtype=torch.float64)
    counts_tensor = torch.cat(generated_counts).to(dtype=torch.long)
    restore_order = np.argsort(np.asarray(generation_order))
    energies_tensor = energies_tensor[restore_order]
    log_q_tensor = log_q_tensor[restore_order]
    counts_tensor = counts_tensor[restore_order]
    pair_distances = [pair_distances[index] for index in restore_order]
    positions = [positions[index] for index in restore_order]
    if args.sampling == "snis":
        log_p_phi = (
            particle_number_model.log_prob(
                counts_tensor.to(particle_number_model.particle_numbers.device),
                torch.full(
                    (int(counts_tensor.numel()),),
                    float(args.beta_mu),
                    device=particle_number_model.particle_numbers.device,
                    dtype=particle_number_dtype,
                ),
            )
            .detach()
            .cpu()
            .to(dtype=torch.float64)
        )
        scale_log_jacobian = (
            -3.0 * counts_tensor.to(dtype=torch.float64) * math.log(coordinate_std)
        )
        log_q_phys = log_q_tensor + scale_log_jacobian
        model_proposal_log_weights = gc_log_weights(
            energies_tensor,
            counts_tensor,
            log_q_phys,
            log_p_phi,
            beta=args.beta,
            beta_mu=args.beta_mu,
        )
        if count_stratified:
            log_count_proposal = empirical_count_log_probability(counts_tensor)
            count_log_correction = log_p_phi - log_count_proposal
            raw_weights = normalized_weights(count_log_correction)
            log_weights = model_proposal_log_weights + count_log_correction
            conditional_weights = conditional_snis_weights(
                counts_tensor.numpy(), model_proposal_log_weights, log_p_phi
            )
        else:
            log_count_proposal = log_p_phi
            raw_weights = np.full(args.n_graphs, 1.0 / args.n_graphs)
            log_weights = model_proposal_log_weights
            conditional_weights = None
        weights = normalized_weights(log_weights)
    else:
        log_p_phi = torch.full_like(energies_tensor, torch.nan)
        log_count_proposal = torch.full_like(energies_tensor, torch.nan)
        log_q_phys = torch.full_like(energies_tensor, torch.nan)
        log_weights = torch.zeros_like(energies_tensor)
        weights = np.full(args.n_graphs, 1.0 / args.n_graphs)
        raw_weights = np.full(args.n_graphs, 1.0 / args.n_graphs)
        conditional_weights = None
    counts_np = counts_tensor.numpy()
    energies_np = energies_tensor.numpy()

    clash_mask = graph_clash_mask(pair_distances)
    clean_mask = ~clash_mask & np.isfinite(energies_np)
    reference_clean = np.ones(reference_energies.size, dtype=bool)
    stratified: dict[str, dict] = {}
    for name, low, high in COUNT_BINS:
        in_bin = (counts_np >= low) & (counts_np <= high)
        reference_in_bin = (reference_counts >= low) & (reference_counts <= high)
        stratified[name] = {
            "node_count_range": [low, min(high, int(counts_np.max()))],
            "n_generated": int(in_bin.sum()),
            "n_reference": int(reference_in_bin.sum()),
            "raw": subset_metrics(
                in_bin,
                energies_np,
                pair_distances,
                raw_weights,
                reference_in_bin,
                reference_energies,
                reference_pairs,
            ),
            # Clash-excluded, so energy W1 describes the physical population
            # instead of being set by the single worst core overlap.
            "raw_clean": subset_metrics(
                in_bin & clean_mask,
                energies_np,
                pair_distances,
                raw_weights,
                reference_in_bin,
                reference_energies,
                reference_pairs,
            ),
            "snis": (
                None
                if args.sampling == "regular"
                else subset_metrics(
                    in_bin,
                    energies_np,
                    pair_distances,
                    weights,
                    reference_in_bin,
                    reference_energies,
                    reference_pairs,
                )
            ),
        }

    payload = {
        "protocol": {
            "checkpoint": str(args.checkpoint),
            "sampling": args.sampling,
            "vjp_backend": (
                args.vjp_backend if args.sampling == "snis" else None
            ),
            "solver": args.solver,
            "steps": (
                args.steps if args.solver in {"euler", "heun"} else None
            ),
            "insertion_coordinate_steps": int(
                module.integrator.coordinate_num_steps
            ),
            "insertion_renoising": bool(module.integrator.renoise_insertions),
            "rtol": args.rtol if args.solver == "dopri5" else None,
            "atol": args.atol if args.solver == "dopri5" else None,
            "log_density_atol": (
                args.log_density_atol
                if args.solver == "dopri5"
                and args.sampling == "snis"
                else None
            ),
            "divergence_estimator": (
                args.divergence_estimator if args.solver == "dopri5" else None
            ),
            "hutchinson_probes": (
                args.hutchinson_probes
                if args.solver == "dopri5"
                and args.divergence_estimator == "hutchinson"
                else None
            ),
            "hutchinson_probe_seed": (
                args.hutchinson_probe_seed
                if args.solver == "dopri5"
                and args.divergence_estimator == "hutchinson"
                else None
            ),
            "hutchinson_probe_family": (
                args.hutchinson_probe_family
                if args.solver == "dopri5"
                and args.divergence_estimator == "hutchinson"
                else None
            ),
            "max_step": args.max_step if args.solver == "dopri5" else None,
            "n_graphs": args.n_graphs,
            "endpoint_counts": endpoint_counts,
            "batch_size": args.batch_size,
            "exact_vjp_chunk_size": args.exact_vjp_chunk_size,
            "mean_nfe": float(sum(nfes) / max(len(nfes), 1)),
            "beta_mu": args.beta_mu,
            "beta": args.beta,
            "seed": args.seed,
            "count_sampling": (
                "native_transdimensional" if native_counts else args.count_proposal
            ),
            "stratified_min_per_count": (
                args.stratified_min_per_count
                if count_stratified
                else None
            ),
            "stratified_min_probability": (
                args.stratified_min_probability
                if count_stratified
                else None
            ),
            "stratified_min_count": (
                args.stratified_min_count if count_stratified else None
            ),
            "stratified_max_count": (
                args.stratified_max_count if count_stratified else None
            ),
            "omitted_count_probability": (
                omitted_count_probability
                if count_stratified
                else None
            ),
            "adaptive_pilot_archive": (
                str(args.adaptive_pilot_archive)
                if args.count_proposal == "adaptive"
                else None
            ),
            "adaptive_target_ess": (
                args.adaptive_target_ess
                if args.count_proposal == "adaptive"
                else None
            ),
            "adaptive_ess_fraction_floor": (
                args.adaptive_ess_fraction_floor
                if args.count_proposal == "adaptive"
                else None
            ),
            "adaptive_count_allocation": (
                {
                    str(int(count)): {
                        "allocated": int(allocated),
                        "desired": int(desired),
                        "pilot_ess": float(ess),
                        "pilot_ess_fraction": float(fraction),
                    }
                    for count, allocated, desired, ess, fraction in zip(
                        adaptive_allocation.counts,
                        adaptive_allocation.allocations,
                        adaptive_allocation.desired_allocations,
                        adaptive_allocation.pilot_effective_sample_sizes,
                        adaptive_allocation.pilot_ess_fractions,
                        strict=True,
                    )
                }
                if adaptive_allocation is not None
                else None
            ),
            "progress_dir": (
                None if args.progress_dir is None else str(args.progress_dir)
            ),
            "weighting": (
                "uniform_samples" if args.sampling == "regular" else "grand_canonical"
            ),
            "extra_overrides": list(args.override),
            "insertion_schedule_integration": str(
                getattr(module.integrator, "insertion_schedule_integration", None)
            ),
            "graph_insertion_event_model": str(
                getattr(module.integrator, "graph_insertion_event_model", None)
            ),
            "thermal_wavelength": 1.0,
            "reference_archive": str(args.reference_archive),
            "reference_graphs": int(reference_energies.size),
            "elapsed_seconds": elapsed,
            "seconds_per_graph": elapsed / args.n_graphs,
            "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_gpu_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "peak_host_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 2**20,
            "samples_archive": str(
                args.samples_output or args.output.with_suffix(".samples.npz")
            ),
        },
        "summary": {
            "raw": {
                **fixed_n_metrics(
                    energies_np,
                    pair_distances,
                    raw_weights,
                    reference_energies,
                    reference_pairs,
                ),
                "count_tv": weighted_count_tv(counts_np, raw_weights, reference_counts),
                "mean_count": float(np.dot(raw_weights, counts_np)),
                **clash_metrics(pair_distances, energies_np),
            },
            "raw_clean": subset_metrics(
                clean_mask,
                energies_np,
                pair_distances,
                raw_weights,
                reference_clean,
                reference_energies,
                reference_pairs,
            ),
            "snis": (
                None
                if args.sampling == "regular"
                else {
                    **fixed_n_metrics(
                        energies_np,
                        pair_distances,
                        weights,
                        reference_energies,
                        reference_pairs,
                    ),
                    "count_tv": weighted_count_tv(counts_np, weights, reference_counts),
                    "mean_count": float(np.dot(weights, counts_np)),
                    **clash_metrics(pair_distances, energies_np),
                }
            ),
            "ess": softmax_ess(log_weights),
            "ess_fraction": softmax_ess(log_weights) / args.n_graphs,
            "max_weight": float(weights.max()),
            "reference_mean_count": float(reference_counts.mean()),
            "generated_count_histogram": {
                str(count): int(frequency)
                for count, frequency in sorted(Counter(counts_np.tolist()).items())
            },
        },
        "stratified": stratified,
    }
    if conditional_weights is not None:
        conditional_ess = 1.0 / np.square(conditional_weights).sum()
        payload["summary"]["conditional_snis"] = {
            **fixed_n_metrics(
                energies_np,
                pair_distances,
                conditional_weights,
                reference_energies,
                reference_pairs,
            ),
            "count_tv": weighted_count_tv(
                counts_np, conditional_weights, reference_counts
            ),
            "mean_count": float(np.dot(conditional_weights, counts_np)),
            **clash_metrics(pair_distances, energies_np),
        }
        payload["summary"]["conditional_ess"] = float(conditional_ess)
        payload["summary"]["conditional_ess_fraction"] = float(
            conditional_ess / args.n_graphs
        )
        payload["summary"]["conditional_max_weight"] = float(
            conditional_weights.max()
        )
    if args.sampling == "snis":
        payload["endpoint_sweep"] = {
            str(n_endpoints): distribution_summary(
                counts_np[:n_endpoints],
                energies_np[:n_endpoints],
                pair_distances[:n_endpoints],
                (
                    model_proposal_log_weights[:n_endpoints]
                    if count_stratified
                    else log_weights[:n_endpoints]
                ),
                reference_counts,
                reference_energies,
                reference_pairs,
                log_p_phi[:n_endpoints]
                if count_stratified
                else None,
            )
            for n_endpoints in endpoint_counts
        }

    positions_packed, position_offsets = pack_ragged(positions)
    pairs_packed, pair_offsets = pack_ragged(pair_distances)
    reference_positions_packed, reference_position_offsets = pack_ragged(
        reference_positions
    )
    reference_pairs_packed, reference_pair_offsets = pack_ragged(reference_pairs)
    samples_output = args.samples_output or args.output.with_suffix(".samples.npz")
    samples_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        samples_output,
        format_version=np.asarray([1], dtype=np.int64),
        generated_positions=positions_packed,
        generated_position_offsets=position_offsets,
        generated_pair_distances=pairs_packed,
        generated_pair_distance_offsets=pair_offsets,
        generated_counts=counts_np,
        generated_energies=energies_np,
        generated_log_q_model=log_q_tensor.numpy(),
        generated_log_q_physical=log_q_phys.numpy(),
        generated_log_count_probability=log_p_phi.numpy(),
        generated_log_count_proposal=log_count_proposal.numpy(),
        generated_log_weights=log_weights.numpy(),
        generated_raw_normalized_weights=raw_weights,
        generated_normalized_weights=weights,
        **(
            {"generated_conditional_normalized_weights": conditional_weights}
            if conditional_weights is not None
            else {}
        ),
        reference_positions=reference_positions_packed,
        reference_position_offsets=reference_position_offsets,
        reference_pair_distances=reference_pairs_packed,
        reference_pair_distance_offsets=reference_pair_offsets,
        reference_counts=reference_counts,
        reference_energies=reference_energies,
        endpoint_counts=np.asarray(endpoint_counts, dtype=np.int64),
        coordinate_std=np.asarray([coordinate_std], dtype=np.float64),
        generated_box_length=np.asarray([physical_box], dtype=np.float64),
        reference_box_length=np.asarray([reference_box], dtype=np.float64),
        beta=np.asarray([args.beta], dtype=np.float64),
        beta_mu=np.asarray([args.beta_mu], dtype=np.float64),
        count_proposal=np.asarray([args.count_proposal]),
        checkpoint=np.asarray([str(args.checkpoint)]),
        reference_archive=np.asarray([str(args.reference_archive)]),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    if progress_manifest is not None:
        atomic_write_json(
            progress_manifest,
            {
                "signature": signature,
                "status": "complete",
                "completed": completed_parts,
                "n_completed": args.n_graphs,
                "output": str(args.output),
                "samples_output": str(samples_output),
                "updated_unix_time": time.time(),
            },
        )
    # The rdf arrays make the full payload unreadable in a log, so print the
    # decision-relevant scalars and leave the rest to the JSON file.
    print(json.dumps(payload["protocol"], indent=2), flush=True)

    def show(block: dict | None, key: str, spec: str = ".4g") -> str:
        value = (block or {}).get(key)
        return "n/a" if value is None else format(value, spec)

    for scope in ("raw", "raw_clean", "snis", "conditional_snis"):
        block = payload["summary"].get(scope)
        print(
            f"{scope:10s} energy_w1={show(block, 'energy_w1')} "
            f"pair_tv={show(block, 'pair_distance_tv', '.4f')} "
            f"pair_w1={show(block, 'pair_distance_w1', '.4f')} "
            f"pair_w2={show(block, 'pair_distance_w2', '.4f')} "
            f"clashes={show(block, 'n_graphs_with_clash', 'd')}/"
            f"{show(block, 'n_graphs_scored', 'd')}",
            flush=True,
        )
    for name, block in stratified.items():
        print(
            f"{name:8s} N={block['n_generated']:5d} "
            f"clashes={show(block['raw'], 'n_graphs_with_clash', 'd')}/"
            f"{show(block['raw'], 'n_graphs_scored', 'd')} "
            f"pair_tv={show(block['raw'], 'pair_distance_tv', '.4f')} "
            f"pair_w1={show(block['raw'], 'pair_distance_w1', '.4f')} "
            f"pair_w2={show(block['raw'], 'pair_distance_w2', '.4f')} "
            f"clean_energy_w1={show(block['raw_clean'], 'energy_w1')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
