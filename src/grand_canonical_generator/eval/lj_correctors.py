"""Target-only correctors for grand-canonical Lennard-Jones samples."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def logsumexp(values: np.ndarray) -> float:
    """Return a stable scalar log-sum-exp."""
    values = np.asarray(values, dtype=np.float64)
    maximum = float(np.max(values))
    return maximum + math.log(float(np.exp(values - maximum).sum()))


def normalized_log_weights(log_weights: np.ndarray) -> np.ndarray:
    """Normalize finite log weights."""
    log_weights = np.asarray(log_weights, dtype=np.float64)
    finite = np.isfinite(log_weights)
    if not finite.any():
        raise ValueError("all log weights are non-finite")
    shifted = np.where(finite, log_weights - np.max(log_weights[finite]), -np.inf)
    weights = np.exp(shifted)
    return weights / weights.sum()


@dataclass(frozen=True)
class AdaptiveCountAllocation:
    counts: np.ndarray
    allocations: np.ndarray
    pilot_effective_sample_sizes: np.ndarray
    pilot_ess_fractions: np.ndarray
    desired_allocations: np.ndarray


def adaptive_count_allocation(
    counts: np.ndarray,
    probabilities: np.ndarray,
    pilot_counts: np.ndarray,
    pilot_log_weights: np.ndarray,
    *,
    n_graphs: int,
    minimum_per_count: int,
    target_effective_samples: float,
    ess_fraction_floor: float = 0.01,
) -> AdaptiveCountAllocation:
    """Allocate count sectors from pilot within-sector ESS fractions."""
    counts = np.asarray(counts, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    pilot_counts = np.asarray(pilot_counts, dtype=np.int64)
    pilot_log_weights = np.asarray(pilot_log_weights, dtype=np.float64)
    if counts.ndim != 1 or probabilities.shape != counts.shape:
        raise ValueError("counts and probabilities must be equal one-dimensional arrays")
    if pilot_counts.shape != pilot_log_weights.shape:
        raise ValueError("pilot counts and log weights must have equal shapes")
    if minimum_per_count < 1:
        raise ValueError("minimum_per_count must be positive")
    if target_effective_samples <= 0.0:
        raise ValueError("target_effective_samples must be positive")
    if not 0.0 < ess_fraction_floor <= 1.0:
        raise ValueError("ess_fraction_floor must lie in (0, 1]")
    required = minimum_per_count * counts.size
    if required > n_graphs:
        raise ValueError("n_graphs cannot supply the minimum count allocation")

    effective_sizes = np.empty(counts.size, dtype=np.float64)
    fractions = np.empty(counts.size, dtype=np.float64)
    for index, count in enumerate(counts):
        local = pilot_log_weights[pilot_counts == count]
        if local.size == 0:
            raise ValueError(f"pilot archive has no samples for N={int(count)}")
        weights = normalized_log_weights(local)
        effective_sizes[index] = 1.0 / np.square(weights).sum()
        fractions[index] = max(
            effective_sizes[index] / local.size,
            float(ess_fraction_floor),
        )

    desired = np.maximum(
        minimum_per_count,
        np.ceil(float(target_effective_samples) / fractions).astype(np.int64),
    )
    allocations = np.full(counts.size, minimum_per_count, dtype=np.int64)
    remaining = int(n_graphs - allocations.sum())
    deficits = desired - allocations
    deficit_total = int(deficits.sum())
    if deficit_total:
        if deficit_total <= remaining:
            allocations += deficits
            remaining -= deficit_total
        else:
            expected = remaining * deficits / deficit_total
            extra = np.floor(expected).astype(np.int64)
            residual = remaining - int(extra.sum())
            if residual:
                order = np.argsort(-(expected - extra), kind="stable")
                extra[order[:residual]] += 1
            allocations += extra
            remaining = 0
    if remaining:
        probabilities = probabilities / probabilities.sum()
        expected = remaining * probabilities
        extra = np.floor(expected).astype(np.int64)
        residual = remaining - int(extra.sum())
        if residual:
            order = np.argsort(-(expected - extra), kind="stable")
            extra[order[:residual]] += 1
        allocations += extra
    if int(allocations.sum()) != int(n_graphs):
        raise RuntimeError("adaptive count allocation did not preserve K")
    return AdaptiveCountAllocation(
        counts=counts,
        allocations=allocations,
        pilot_effective_sample_sizes=effective_sizes,
        pilot_ess_fractions=fractions,
        desired_allocations=desired,
    )


@dataclass(frozen=True)
class TemperedSectorResult:
    weights: np.ndarray
    sector_log_corrections: dict[int, float]
    sector_effective_sample_sizes: dict[int, float]


def tempered_sector_snis_weights(
    counts: np.ndarray,
    model_log_weights: np.ndarray,
    log_count_probabilities: np.ndarray,
    *,
    strength: float,
) -> TemperedSectorResult:
    """Temper noisy partition corrections while keeping conditional SNIS.

    ``strength=0`` preserves the learned count law. ``strength=1`` gives full
    stratified GC-SNIS. Intermediate values geometrically shrink each estimated
    count-sector mass toward the learned count probability.
    """
    if not 0.0 <= float(strength) <= 1.0:
        raise ValueError("strength must lie in [0, 1]")
    counts = np.asarray(counts, dtype=np.int64)
    model_log_weights = np.asarray(model_log_weights, dtype=np.float64)
    log_count_probabilities = np.asarray(
        log_count_probabilities, dtype=np.float64
    )
    if not (
        counts.shape
        == model_log_weights.shape
        == log_count_probabilities.shape
    ):
        raise ValueError("counts and log-weight arrays must have equal shapes")

    sectors: list[np.ndarray] = []
    sector_log_masses: list[float] = []
    corrections: dict[int, float] = {}
    effective_sizes: dict[int, float] = {}
    local_weights: list[np.ndarray] = []
    for count in np.unique(counts):
        indices = np.flatnonzero(counts == count)
        local_log_weights = model_log_weights[indices]
        correction = logsumexp(local_log_weights) - math.log(indices.size)
        conditional = normalized_log_weights(local_log_weights)
        count_probability = float(log_count_probabilities[indices[0]])
        sectors.append(indices)
        local_weights.append(conditional)
        sector_log_masses.append(
            count_probability + float(strength) * correction
        )
        corrections[int(count)] = correction
        effective_sizes[int(count)] = float(1.0 / np.square(conditional).sum())

    sector_masses = normalized_log_weights(np.asarray(sector_log_masses))
    weights = np.zeros(counts.size, dtype=np.float64)
    for mass, indices, conditional in zip(
        sector_masses, sectors, local_weights, strict=True
    ):
        weights[indices] = mass * conditional
    return TemperedSectorResult(
        weights=weights / weights.sum(),
        sector_log_corrections=corrections,
        sector_effective_sample_sizes=effective_sizes,
    )


def minimum_image(displacements: np.ndarray, box_length: float) -> np.ndarray:
    """Apply the cubic minimum-image convention."""
    return displacements - float(box_length) * np.rint(
        displacements / float(box_length)
    )


def wrap_centered(positions: np.ndarray, box_length: float) -> np.ndarray:
    """Wrap positions into the centered cubic cell."""
    box_length = float(box_length)
    return (positions + 0.5 * box_length) % box_length - 0.5 * box_length


def feasst_lrc(
    count: int,
    *,
    box_length: float = 6.5,
    cutoff: float = 3.0,
) -> float:
    """Return the FEASST long-range correction."""
    volume = float(box_length) ** 3
    density = int(count) / volume
    inverse_cutoff = 1.0 / float(cutoff)
    return (
        (8.0 / 3.0)
        * math.pi
        * int(count)
        * density
        * ((1.0 / 3.0) * inverse_cutoff**9 - inverse_cutoff**3)
    )


def _softcore_pair_energy(
    distances: np.ndarray,
    path_fraction: float,
    *,
    cutoff: float,
    softcore_alpha: float,
) -> np.ndarray:
    """Evaluate the soft-core LJ pair path."""
    path_fraction = float(path_fraction)
    result = np.zeros_like(distances, dtype=np.float64)
    active = distances < float(cutoff)
    if not active.any() or path_fraction == 0.0:
        return result
    r6 = np.power(distances[active], 6)
    denominator = r6 + float(softcore_alpha) * (1.0 - path_fraction)
    inverse = 1.0 / denominator
    result[active] = 4.0 * path_fraction * (np.square(inverse) - inverse)
    return result


def softcore_lj_energies(
    positions: np.ndarray,
    path_fraction: float,
    *,
    box_length: float = 6.5,
    cutoff: float = 3.0,
    softcore_alpha: float = 0.5,
) -> np.ndarray:
    """Return one soft-core path energy for each fixed-count configuration."""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [chains, particles, 3]")
    n_chains, count, _ = positions.shape
    if count < 2:
        pair = np.zeros(n_chains, dtype=np.float64)
    else:
        rows, columns = np.triu_indices(count, k=1)
        displacement = minimum_image(
            positions[:, rows] - positions[:, columns], box_length
        )
        distances = np.linalg.norm(displacement, axis=-1)
        pair = _softcore_pair_energy(
            distances,
            path_fraction,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
        ).sum(axis=1)
    return pair + float(path_fraction) * feasst_lrc(
        count, box_length=box_length, cutoff=cutoff
    )


def _selected_particle_pair_energy(
    positions: np.ndarray,
    particle_indices: np.ndarray,
    path_fraction: float,
    *,
    box_length: float,
    cutoff: float,
    softcore_alpha: float,
) -> np.ndarray:
    n_chains, count, _ = positions.shape
    if count < 2:
        return np.zeros(n_chains, dtype=np.float64)
    chain_indices = np.arange(n_chains)
    selected = positions[chain_indices, particle_indices]
    displacement = minimum_image(
        selected[:, None, :] - positions, box_length
    )
    distances = np.linalg.norm(displacement, axis=-1)
    distances[chain_indices, particle_indices] = np.inf
    return _softcore_pair_energy(
        distances,
        path_fraction,
        cutoff=cutoff,
        softcore_alpha=softcore_alpha,
    ).sum(axis=1)


def softcore_displacement_sweeps(
    positions: np.ndarray,
    path_fraction: float,
    *,
    beta: float,
    sweeps: int,
    max_displacement: float,
    box_length: float,
    cutoff: float,
    softcore_alpha: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int]:
    """Apply fixed-count Metropolis displacement sweeps."""
    positions = np.asarray(positions, dtype=np.float64).copy()
    n_chains, count, _ = positions.shape
    if count == 0 or sweeps == 0:
        return positions, 0, 0
    accepted = 0
    attempted = 0
    chain_indices = np.arange(n_chains)
    for _ in range(int(sweeps) * count):
        selected_indices = rng.integers(0, count, size=n_chains)
        old_pair = _selected_particle_pair_energy(
            positions,
            selected_indices,
            path_fraction,
            box_length=box_length,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
        )
        proposed = wrap_centered(
            positions[chain_indices, selected_indices]
            + rng.uniform(
                -float(max_displacement),
                float(max_displacement),
                size=(n_chains, 3),
            ),
            box_length,
        )
        previous = positions[chain_indices, selected_indices].copy()
        positions[chain_indices, selected_indices] = proposed
        new_pair = _selected_particle_pair_energy(
            positions,
            selected_indices,
            path_fraction,
            box_length=box_length,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
        )
        log_acceptance = -float(beta) * (new_pair - old_pair)
        accept = np.log(rng.random(n_chains)) < np.minimum(log_acceptance, 0.0)
        positions[chain_indices[~accept], selected_indices[~accept]] = previous[
            ~accept
        ]
        accepted += int(accept.sum())
        attempted += n_chains
    return positions, accepted, attempted


@dataclass(frozen=True)
class FixedCountAISResult:
    count: int
    positions: np.ndarray
    log_weights: np.ndarray
    log_partition: float
    effective_sample_size: float
    acceptance_fraction: float


@dataclass(frozen=True)
class FixedCountSMCResult:
    count: int
    positions: np.ndarray
    log_weights: np.ndarray
    log_partition: float
    effective_sample_size: float
    resampling_steps: int
    acceptance_fraction: float
    lineage_fraction: float
    minimum_ess_fraction: float


def systematic_resample(
    weights: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Draw systematic-resampling indices from normalized weights."""
    weights = np.asarray(weights, dtype=np.float64)
    cumulative = np.cumsum(weights)
    points = (rng.random() + np.arange(weights.size)) / weights.size
    return np.searchsorted(cumulative, points, side="right").clip(
        max=weights.size - 1
    )


def fixed_count_softcore_smc(
    count: int,
    *,
    beta: float,
    n_particles: int,
    path_fractions: np.ndarray,
    sweeps_per_level: int,
    ess_threshold: float = 0.5,
    clip_fraction: float = 0.002,
    max_displacement: float = 0.2,
    box_length: float = 6.5,
    cutoff: float = 3.0,
    softcore_alpha: float = 0.5,
    rng: np.random.Generator,
) -> FixedCountSMCResult:
    """Run fixed-count annealed SMC with systematic resampling."""
    count = int(count)
    n_particles = int(n_particles)
    path_fractions = np.asarray(path_fractions, dtype=np.float64)
    if count < 0 or n_particles < 2:
        raise ValueError("count must be non-negative and particles must be >= 2")
    if not 0.0 < ess_threshold <= 1.0:
        raise ValueError("ess_threshold must lie in (0, 1]")
    if not 0.0 <= clip_fraction < 1.0:
        raise ValueError("clip_fraction must lie in [0, 1)")
    if (
        path_fractions.ndim != 1
        or path_fractions.size < 2
        or path_fractions[0] != 0.0
        or path_fractions[-1] != 1.0
        or np.any(np.diff(path_fractions) <= 0.0)
    ):
        raise ValueError("path fractions must increase from 0 to 1")

    positions = rng.uniform(
        -0.5 * float(box_length),
        0.5 * float(box_length),
        size=(n_particles, count, 3),
    )
    log_weights = np.zeros(n_particles, dtype=np.float64)
    log_partition = count * math.log(float(box_length) ** 3)
    resampling_steps = 0
    accepted = 0
    attempted = 0
    lineage = np.arange(n_particles)
    minimum_ess_fraction = 1.0
    previous_energy = softcore_lj_energies(
        positions,
        path_fractions[0],
        box_length=box_length,
        cutoff=cutoff,
        softcore_alpha=softcore_alpha,
    )
    for path_fraction in path_fractions[1:]:
        current_energy = softcore_lj_energies(
            positions,
            path_fraction,
            box_length=box_length,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
        )
        log_weights -= float(beta) * (current_energy - previous_energy)
        maximum = float(np.max(log_weights))
        unnormalized = np.exp(log_weights - maximum)
        normalizer = maximum + math.log(float(unnormalized.mean()))
        log_partition += normalizer
        log_weights -= normalizer
        weights = np.exp(log_weights)
        weights /= weights.sum()
        ess = 1.0 / np.square(weights).sum()
        minimum_ess_fraction = min(
            minimum_ess_fraction, float(ess / n_particles)
        )
        if ess < float(ess_threshold) * n_particles or path_fraction == 1.0:
            indices = systematic_resample(weights, rng)
            positions = positions[indices].copy()
            lineage = lineage[indices]
            log_weights.fill(0.0)
            resampling_steps += 1
        positions, local_accepted, local_attempted = softcore_displacement_sweeps(
            positions,
            path_fraction,
            beta=beta,
            sweeps=sweeps_per_level,
            max_displacement=max_displacement,
            box_length=box_length,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
            rng=rng,
        )
        accepted += local_accepted
        attempted += local_attempted
        previous_energy = softcore_lj_energies(
            positions,
            path_fraction,
            box_length=box_length,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
        )

    return FixedCountSMCResult(
        count=count,
        positions=positions,
        log_weights=np.full(n_particles, 1.0 / n_particles),
        log_partition=log_partition,
        effective_sample_size=float(n_particles),
        resampling_steps=resampling_steps,
        acceptance_fraction=float(accepted / attempted) if attempted else 1.0,
        lineage_fraction=float(np.unique(lineage).size / n_particles),
        minimum_ess_fraction=minimum_ess_fraction,
    )


def fixed_count_softcore_ais(
    count: int,
    *,
    beta: float,
    n_chains: int,
    path_fractions: np.ndarray,
    sweeps_per_level: int,
    max_displacement: float = 0.2,
    box_length: float = 6.5,
    cutoff: float = 3.0,
    softcore_alpha: float = 0.5,
    rng: np.random.Generator,
) -> FixedCountAISResult:
    """Estimate one canonical partition function with target-only AIS."""
    count = int(count)
    n_chains = int(n_chains)
    path_fractions = np.asarray(path_fractions, dtype=np.float64)
    if count < 0 or n_chains < 1:
        raise ValueError("count must be non-negative and n_chains must be positive")
    if (
        path_fractions.ndim != 1
        or path_fractions.size < 2
        or path_fractions[0] != 0.0
        or path_fractions[-1] != 1.0
        or np.any(np.diff(path_fractions) <= 0.0)
    ):
        raise ValueError("path fractions must increase from 0 to 1")

    positions = rng.uniform(
        -0.5 * float(box_length),
        0.5 * float(box_length),
        size=(n_chains, count, 3),
    )
    log_weights = np.zeros(n_chains, dtype=np.float64)
    accepted = 0
    attempted = 0
    previous_energy = softcore_lj_energies(
        positions,
        path_fractions[0],
        box_length=box_length,
        cutoff=cutoff,
        softcore_alpha=softcore_alpha,
    )
    for path_fraction in path_fractions[1:]:
        current_energy = softcore_lj_energies(
            positions,
            path_fraction,
            box_length=box_length,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
        )
        log_weights -= float(beta) * (current_energy - previous_energy)
        positions, local_accepted, local_attempted = softcore_displacement_sweeps(
            positions,
            path_fraction,
            beta=beta,
            sweeps=sweeps_per_level,
            max_displacement=max_displacement,
            box_length=box_length,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
            rng=rng,
        )
        accepted += local_accepted
        attempted += local_attempted
        previous_energy = softcore_lj_energies(
            positions,
            path_fraction,
            box_length=box_length,
            cutoff=cutoff,
            softcore_alpha=softcore_alpha,
        )

    normalized = normalized_log_weights(log_weights)
    log_partition = (
        count * math.log(float(box_length) ** 3)
        + logsumexp(log_weights)
        - math.log(n_chains)
    )
    return FixedCountAISResult(
        count=count,
        positions=positions,
        log_weights=log_weights,
        log_partition=log_partition,
        effective_sample_size=float(1.0 / np.square(normalized).sum()),
        acceptance_fraction=(
            float(accepted / attempted) if attempted else 1.0
        ),
    )


def lj_energy(
    positions: np.ndarray,
    *,
    box_length: float = 6.5,
    cutoff: float = 3.0,
) -> float:
    """Evaluate the FEASST-matched LJ and LRC energy."""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [particles, 3]")
    count = positions.shape[0]
    if count < 2:
        return feasst_lrc(count, box_length=box_length, cutoff=cutoff)
    rows, columns = np.triu_indices(count, k=1)
    displacement = minimum_image(
        positions[rows] - positions[columns], box_length
    )
    distances = np.linalg.norm(displacement, axis=-1)
    active = distances < float(cutoff)
    inverse6 = np.power(distances[active], -6)
    pair = float((4.0 * (np.square(inverse6) - inverse6)).sum())
    return pair + feasst_lrc(count, box_length=box_length, cutoff=cutoff)


def _particle_pair_energy(
    particle: np.ndarray,
    others: np.ndarray,
    *,
    box_length: float,
    cutoff: float,
) -> float:
    if others.size == 0:
        return 0.0
    displacement = minimum_image(particle[None, :] - others, box_length)
    distances = np.linalg.norm(displacement, axis=-1)
    active = distances < float(cutoff)
    inverse6 = np.power(distances[active], -6)
    return float((4.0 * (np.square(inverse6) - inverse6)).sum())


def lj_insertion_energy_changes(
    positions: np.ndarray,
    insertion_positions: np.ndarray,
    *,
    box_length: float = 6.5,
    cutoff: float = 3.0,
) -> np.ndarray:
    """Return U(N+1)-U(N) for uniform trial insertions."""
    positions = np.asarray(positions, dtype=np.float64)
    insertion_positions = np.asarray(insertion_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [particles, 3]")
    if insertion_positions.ndim != 2 or insertion_positions.shape[-1] != 3:
        raise ValueError("insertion_positions must have shape [trials, 3]")
    count = positions.shape[0]
    if count:
        displacement = minimum_image(
            insertion_positions[:, None, :] - positions[None, :, :],
            box_length,
        )
        distances = np.linalg.norm(displacement, axis=-1)
        active = distances < float(cutoff)
        safe = np.where(active, distances, 1.0)
        inverse6 = np.power(safe, -6)
        pair = (
            4.0 * (np.square(inverse6) - inverse6) * active
        ).sum(axis=1)
    else:
        pair = np.zeros(insertion_positions.shape[0], dtype=np.float64)
    lrc_change = feasst_lrc(
        count + 1, box_length=box_length, cutoff=cutoff
    ) - feasst_lrc(count, box_length=box_length, cutoff=cutoff)
    return pair + lrc_change


def lj_deletion_energy_changes(
    positions: np.ndarray,
    *,
    box_length: float = 6.5,
    cutoff: float = 3.0,
) -> np.ndarray:
    """Return insertion-sign energy changes for deleting each particle."""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [particles, 3]")
    count = positions.shape[0]
    if count == 0:
        return np.empty(0, dtype=np.float64)
    if count == 1:
        pair = np.zeros(1, dtype=np.float64)
    else:
        displacement = minimum_image(
            positions[:, None, :] - positions[None, :, :],
            box_length,
        )
        distances = np.linalg.norm(displacement, axis=-1)
        active = (distances < float(cutoff)) & ~np.eye(count, dtype=bool)
        safe = np.where(active, distances, 1.0)
        inverse6 = np.power(safe, -6)
        pair = (
            4.0 * (np.square(inverse6) - inverse6) * active
        ).sum(axis=1)
    lrc_change = feasst_lrc(
        count, box_length=box_length, cutoff=cutoff
    ) - feasst_lrc(count - 1, box_length=box_length, cutoff=cutoff)
    return pair + lrc_change


def weighted_logmeanexp(
    values: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Return log(sum(weights * exp(values))) for normalized weights."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.shape != weights.shape or values.ndim != 1:
        raise ValueError("values and weights must be equal one-dimensional arrays")
    if np.any(weights < 0.0) or not weights.sum() > 0.0:
        raise ValueError("weights must be non-negative with positive mass")
    weights = weights / weights.sum()
    finite = np.isfinite(values) & (weights > 0.0)
    if not finite.any():
        raise ValueError("weighted values have no finite support")
    maximum = float(np.max(values[finite]))
    return maximum + math.log(
        float(np.sum(weights[finite] * np.exp(values[finite] - maximum)))
    )


@dataclass(frozen=True)
class AdjacentBARResult:
    log_ratio: float
    delta_free_energy: float
    overlap: float
    forward_log_ratio: float
    reverse_log_ratio: float


def weighted_bar_log_ratio(
    forward_reduced_energy_changes: np.ndarray,
    forward_weights: np.ndarray,
    reverse_reduced_energy_changes: np.ndarray,
    reverse_weights: np.ndarray,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 200,
) -> AdjacentBARResult:
    """Estimate log[Z(N+1)/(V Z(N))] with equal-mixture weighted BAR."""
    forward = np.asarray(forward_reduced_energy_changes, dtype=np.float64)
    reverse = np.asarray(reverse_reduced_energy_changes, dtype=np.float64)
    forward_weights = np.asarray(forward_weights, dtype=np.float64)
    reverse_weights = np.asarray(reverse_weights, dtype=np.float64)
    if forward.shape != forward_weights.shape or reverse.shape != reverse_weights.shape:
        raise ValueError("each BAR value array must match its weight array")
    if not np.isfinite(forward).all() or not np.isfinite(reverse).all():
        raise ValueError("BAR energy changes must be finite")
    forward_weights = forward_weights / forward_weights.sum()
    reverse_weights = reverse_weights / reverse_weights.sum()

    def logistic(value: np.ndarray) -> np.ndarray:
        positive = value >= 0.0
        result = np.empty_like(value)
        result[positive] = np.exp(-value[positive]) / (
            1.0 + np.exp(-value[positive])
        )
        result[~positive] = 1.0 / (1.0 + np.exp(value[~positive]))
        return result

    def residual(delta_free_energy: float) -> float:
        forward_overlap = np.dot(
            forward_weights,
            logistic(forward - delta_free_energy),
        )
        reverse_overlap = np.dot(
            reverse_weights,
            logistic(-reverse + delta_free_energy),
        )
        return float(forward_overlap - reverse_overlap)

    lower = float(min(forward.min(), reverse.min()) - 100.0)
    upper = float(max(forward.max(), reverse.max()) + 100.0)
    for _ in range(max_iterations):
        midpoint = 0.5 * (lower + upper)
        value = residual(midpoint)
        if abs(value) <= tolerance:
            break
        if value < 0.0:
            lower = midpoint
        else:
            upper = midpoint
    else:
        raise RuntimeError("weighted BAR root solve did not converge")
    delta_free_energy = 0.5 * (lower + upper)
    overlap = float(
        np.dot(
            forward_weights,
            logistic(forward - delta_free_energy),
        )
    )
    return AdjacentBARResult(
        log_ratio=-delta_free_energy,
        delta_free_energy=delta_free_energy,
        overlap=overlap,
        forward_log_ratio=weighted_logmeanexp(-forward, forward_weights),
        reverse_log_ratio=-weighted_logmeanexp(reverse, reverse_weights),
    )


def reconstruct_count_probabilities(
    counts: np.ndarray,
    adjacent_log_ratios: np.ndarray,
    *,
    beta_mu: float,
    volume: float,
) -> np.ndarray:
    """Reconstruct P(N) from log[Z(N+1)/(V Z(N))] estimates."""
    counts = np.asarray(counts, dtype=np.int64)
    adjacent_log_ratios = np.asarray(adjacent_log_ratios, dtype=np.float64)
    if counts.ndim != 1 or np.any(np.diff(counts) != 1):
        raise ValueError("counts must be a contiguous increasing support")
    if adjacent_log_ratios.shape != (max(counts.size - 1, 0),):
        raise ValueError("one adjacent log ratio is required per support edge")
    log_masses = np.zeros(counts.size, dtype=np.float64)
    for index, count in enumerate(counts[:-1]):
        log_masses[index + 1] = (
            log_masses[index]
            + float(beta_mu)
            + math.log(float(volume))
            + adjacent_log_ratios[index]
            - math.log(int(count) + 1)
        )
    return normalized_log_weights(log_masses)


@dataclass(frozen=True)
class GCMCResult:
    positions: list[np.ndarray]
    energies: np.ndarray
    counts: np.ndarray
    acceptance_fractions: dict[str, float]


def run_lj_gcmc(
    initial_positions: np.ndarray,
    *,
    beta: float,
    beta_mu: float,
    burn_in_trials: int,
    n_samples: int,
    trials_per_sample: int,
    max_displacement: float = 0.2,
    box_length: float = 6.5,
    cutoff: float = 3.0,
    rng: np.random.Generator,
    trial_observer: Callable[[int, np.ndarray, float], None] | None = None,
) -> GCMCResult:
    """Run exact displacement, insertion, and deletion Metropolis trials.

    An optional observer sees every post-trial state, including rejected moves
    and burn-in. It must not mutate positions; copy them if retaining a state.
    Recording through the observer does not consume simulation RNG draws.
    """
    positions = wrap_centered(
        np.asarray(initial_positions, dtype=np.float64), box_length
    ).copy()
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("initial positions must have shape [particles, 3]")
    energy = lj_energy(positions, box_length=box_length, cutoff=cutoff)
    volume = float(box_length) ** 3
    attempted = np.zeros(3, dtype=np.int64)
    accepted = np.zeros(3, dtype=np.int64)
    saved_positions: list[np.ndarray] = []
    saved_energies: list[float] = []
    saved_counts: list[int] = []

    total_trials = int(burn_in_trials) + int(n_samples) * int(trials_per_sample)
    if min(burn_in_trials, n_samples, trials_per_sample) < 0:
        raise ValueError("trial and sample counts must be non-negative")
    next_sample = int(burn_in_trials) + int(trials_per_sample)
    for trial in range(1, total_trials + 1):
        move = int(rng.integers(0, 3))
        attempted[move] += 1
        count = positions.shape[0]
        if move == 0 and count:
            index = int(rng.integers(0, count))
            others = np.delete(positions, index, axis=0)
            old_pair = _particle_pair_energy(
                positions[index],
                others,
                box_length=box_length,
                cutoff=cutoff,
            )
            proposal = wrap_centered(
                positions[index]
                + rng.uniform(-max_displacement, max_displacement, size=3),
                box_length,
            )
            new_pair = _particle_pair_energy(
                proposal,
                others,
                box_length=box_length,
                cutoff=cutoff,
            )
            delta = new_pair - old_pair
            if math.log(float(rng.random())) < min(-float(beta) * delta, 0.0):
                positions[index] = proposal
                energy += delta
                accepted[move] += 1
        elif move == 1:
            proposal = rng.uniform(
                -0.5 * box_length, 0.5 * box_length, size=3
            )
            delta = _particle_pair_energy(
                proposal,
                positions,
                box_length=box_length,
                cutoff=cutoff,
            )
            delta += feasst_lrc(
                count + 1, box_length=box_length, cutoff=cutoff
            ) - feasst_lrc(count, box_length=box_length, cutoff=cutoff)
            log_acceptance = (
                -float(beta) * delta
                + float(beta_mu)
                + math.log(volume)
                - math.log(count + 1)
            )
            if math.log(float(rng.random())) < min(log_acceptance, 0.0):
                positions = np.concatenate((positions, proposal[None, :]), axis=0)
                energy += delta
                accepted[move] += 1
        elif move == 2 and count:
            index = int(rng.integers(0, count))
            others = np.delete(positions, index, axis=0)
            delta = -_particle_pair_energy(
                positions[index],
                others,
                box_length=box_length,
                cutoff=cutoff,
            )
            delta += feasst_lrc(
                count - 1, box_length=box_length, cutoff=cutoff
            ) - feasst_lrc(count, box_length=box_length, cutoff=cutoff)
            log_acceptance = (
                -float(beta) * delta
                - float(beta_mu)
                + math.log(count)
                - math.log(volume)
            )
            if math.log(float(rng.random())) < min(log_acceptance, 0.0):
                positions = others
                energy += delta
                accepted[move] += 1

        if trial_observer is not None:
            trial_observer(trial, positions, float(energy))

        if (
            trial == next_sample
            and len(saved_positions) < int(n_samples)
        ):
            saved_positions.append(positions.copy())
            saved_energies.append(float(energy))
            saved_counts.append(positions.shape[0])
            next_sample += int(trials_per_sample)

    names = ("translation", "insertion", "deletion")
    fractions = {
        name: float(accepted[index] / attempted[index])
        if attempted[index]
        else 0.0
        for index, name in enumerate(names)
    }
    return GCMCResult(
        positions=saved_positions,
        energies=np.asarray(saved_energies, dtype=np.float64),
        counts=np.asarray(saved_counts, dtype=np.int64),
        acceptance_fractions=fractions,
    )
