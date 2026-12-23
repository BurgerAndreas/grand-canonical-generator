"""Lennard-Jones paper rows that do not require a trained coordinate model.

The uninformed proposal and the independent-chain floor score the same
observables as grand-canonical SNIS. The count free-energy comparison scores
the discrete factor against GCMC histograms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grand_canonical_generator.energy.lennard_jones_energy import (
    PeriodicLennardJonesEnergy,
)
from grand_canonical_generator.eval.lj_matching import (
    BOX_LENGTH,
    LJ_CUTOFF,
    STATES,
    concat_pairs,
    energy_w1,
    energy_wasserstein,
    gr_mae,
    matching_metrics,
    pair_distance_tv,
    pair_distance_wasserstein,
)

COUNT_BINS: tuple[tuple[str, int, int], ...] = (
    ("n_le_24", 0, 24),
    ("n_25_31", 25, 31),
    ("n_ge_32", 32, 10**9),
)
MIN_HISTOGRAM_COUNT = 5


@dataclass(frozen=True)
class LoadedArchive:
    """One chemical-potential archive, split evenly across independent chains."""

    path: Path
    counts: np.ndarray
    energies: np.ndarray
    pair_distances: list[np.ndarray]
    chain_ids: tuple[int, ...]
    frames_per_chain: int
    box_length: float
    beta_mu: float
    beta: float


def pair_distances_physical(positions: np.ndarray, box_length: float) -> np.ndarray:
    """Minimum-image unordered pair distances in physical sigma units."""
    points = np.asarray(positions, dtype=np.float64)
    n_particles = int(points.shape[0])
    if n_particles < 2:
        return np.empty(0, dtype=np.float64)
    delta = points[:, None, :] - points[None, :, :]
    delta -= box_length * np.rint(delta / box_length)
    distances = np.linalg.norm(delta, axis=-1)
    i, j = np.triu_indices(n_particles, k=1)
    return distances[i, j]


def load_gc_archive(
    path: Path,
    max_graphs: int | None = None,
    max_graphs_per_chain: int | None = None,
) -> LoadedArchive:
    """Load a materialized FEASST archive, converting positions to physical units.

    Chains are concatenated in archive order with equal length. ``max_graphs``
    trims the concatenated stream and is only valid when it keeps whole chains.
    ``max_graphs_per_chain`` keeps the first frames of every chain.
    """
    archive = torch.load(path, map_location="cpu", weights_only=True)
    n_graphs = int(archive["counts"].numel())
    chain_ids = tuple(int(item) for item in archive["chain_ids"])
    if not chain_ids:
        raise ValueError(f"{path} has no chain_ids")
    if n_graphs % len(chain_ids):
        raise ValueError(
            f"{path} has {n_graphs} graphs, which does not split evenly "
            f"across {len(chain_ids)} chains"
        )
    native_per_chain = n_graphs // len(chain_ids)
    if max_graphs_per_chain is not None:
        frames_per_chain = min(native_per_chain, int(max_graphs_per_chain))
        keep = np.concatenate(
            [
                np.arange(
                    chain_index * native_per_chain,
                    chain_index * native_per_chain + frames_per_chain,
                    dtype=np.int64,
                )
                for chain_index in range(len(chain_ids))
            ]
        )
    else:
        if max_graphs is not None:
            n_graphs = min(n_graphs, int(max_graphs))
            if n_graphs % len(chain_ids):
                raise ValueError(
                    f"max_graphs={max_graphs} does not keep whole chains "
                    f"in {path}"
                )
        frames_per_chain = n_graphs // len(chain_ids)
        keep = np.arange(n_graphs, dtype=np.int64)
    counts = archive["counts"].cpu().numpy().astype(np.int64)[keep]
    energies = archive["energies"].cpu().numpy().astype(np.float64)[keep]
    box_length = float(archive.get("box_length", BOX_LENGTH))
    scale = float(archive.get("coordinate_std", box_length / math.sqrt(12.0)))
    pair_distances: list[np.ndarray] = []
    offsets = archive["offsets"]
    positions = archive["positions"]
    for index in keep.tolist():
        start = int(offsets[index])
        stop = int(offsets[index + 1])
        physical = positions[start:stop].cpu().numpy().astype(np.float64) * scale
        pair_distances.append(pair_distances_physical(physical, box_length))
    return LoadedArchive(
        path=path,
        counts=counts,
        energies=energies,
        pair_distances=pair_distances,
        chain_ids=chain_ids,
        frames_per_chain=int(frames_per_chain),
        box_length=box_length,
        beta_mu=float(archive["beta_chemical_potential"]),
        beta=float(archive.get("beta_reduced", 2.0 / 3.0)),
    )


def _subset(archive: LoadedArchive, indices: np.ndarray) -> dict[str, Any]:
    selected = np.asarray(indices, dtype=np.int64)
    return {
        "counts": archive.counts[selected],
        "energies": archive.energies[selected],
        "pair_distances": [archive.pair_distances[int(index)] for index in selected],
        "min_distances": np.array(
            [
                float(archive.pair_distances[int(index)].min())
                if archive.pair_distances[int(index)].size
                else np.inf
                for index in selected
            ],
            dtype=np.float64,
        ),
    }


def chain_index_blocks(archive: LoadedArchive) -> list[np.ndarray]:
    """Return graph indices for each independent chain, in archive order."""
    blocks = []
    for chain_index in range(len(archive.chain_ids)):
        start = chain_index * archive.frames_per_chain
        stop = start + archive.frames_per_chain
        blocks.append(np.arange(start, stop, dtype=np.int64))
    return blocks


def independent_chain_split(
    archive: LoadedArchive,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """Split independent chains into two disjoint groups.

    Temporal halves of one chain are not used. With two chains the split is
    one versus one. With more chains the first half of the chain list is
    scored against the second half.
    """
    n_chains = len(archive.chain_ids)
    if n_chains < 2:
        raise ValueError("independent-chain floor needs at least two chains")
    split_at = n_chains // 2
    proposal_ids = list(archive.chain_ids[:split_at])
    reference_ids = list(archive.chain_ids[split_at:])
    blocks = chain_index_blocks(archive)
    proposal = np.concatenate(blocks[:split_at])
    reference = np.concatenate(blocks[split_at:])
    return proposal, reference, proposal_ids, reference_ids


def score_samples(
    *,
    generated_counts: np.ndarray,
    generated_energies: np.ndarray,
    generated_pairs: list[np.ndarray],
    reference_counts: np.ndarray,
    reference_energies: np.ndarray,
    reference_pairs: list[np.ndarray],
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Raw matching metrics, optional SNIS energy and pair distances, and N bins."""
    minima = np.array(
        [float(pairs.min()) if pairs.size else np.inf for pairs in generated_pairs],
        dtype=np.float64,
    )
    raw = matching_metrics(
        generated_counts=generated_counts,
        generated_energies=generated_energies,
        generated_pair_list=generated_pairs,
        generated_min_distances=minima,
        reference_counts=reference_counts,
        reference_energies=reference_energies,
        reference_pairs=concat_pairs(reference_pairs),
    )
    payload: dict[str, Any] = {
        "raw": raw,
        "count_mean": float(np.mean(generated_counts)) if generated_counts.size else float("nan"),
        "count_variance": (
            float(np.var(generated_counts, ddof=1)) if generated_counts.size > 1 else 0.0
        ),
        "reference_count_mean": float(np.mean(reference_counts)),
        "reference_count_variance": (
            float(np.var(reference_counts, ddof=1)) if reference_counts.size > 1 else 0.0
        ),
    }
    if weights is not None:
        payload["snis"] = _weighted_metrics(
            generated_counts,
            generated_energies,
            generated_pairs,
            weights,
            reference_counts,
            reference_energies,
            reference_pairs,
        )
        payload["ess"] = float(1.0 / np.square(weights).sum())
        payload["ess_fraction"] = float(payload["ess"] / max(weights.size, 1))
        payload["max_weight"] = float(weights.max()) if weights.size else float("nan")
    payload["stratified"] = {}
    for name, low, high in COUNT_BINS:
        generated_bin = (generated_counts >= low) & (generated_counts <= high)
        reference_bin = (reference_counts >= low) & (reference_counts <= high)
        if not generated_bin.any() or not reference_bin.any():
            payload["stratified"][name] = None
            continue
        gen_idx = np.flatnonzero(generated_bin)
        ref_idx = np.flatnonzero(reference_bin)
        gen_pairs = [generated_pairs[int(index)] for index in gen_idx]
        ref_pairs = [reference_pairs[int(index)] for index in ref_idx]
        gen_minima = minima[gen_idx]
        payload["stratified"][name] = {
            "n_generated": int(gen_idx.size),
            "n_reference": int(ref_idx.size),
            "raw": matching_metrics(
                generated_counts=generated_counts[gen_idx],
                generated_energies=generated_energies[gen_idx],
                generated_pair_list=gen_pairs,
                generated_min_distances=gen_minima,
                reference_counts=reference_counts[ref_idx],
                reference_energies=reference_energies[ref_idx],
                reference_pairs=concat_pairs(ref_pairs),
            ),
        }
    return payload


def _weighted_metrics(
    counts: np.ndarray,
    energies: np.ndarray,
    pairs: list[np.ndarray],
    weights: np.ndarray,
    reference_counts: np.ndarray,
    reference_energies: np.ndarray,
    reference_pairs: list[np.ndarray],
) -> dict[str, float]:
    finite = np.isfinite(energies)
    if not finite.any():
        raise ValueError("all generated energies are non-finite")
    sample_weights = np.asarray(weights, dtype=np.float64)[finite]
    sample_weights = sample_weights / sample_weights.sum()
    reference_weights = np.full(reference_energies.size, 1.0 / reference_energies.size)
    pair_w1, pair_w2 = _weighted_pair_wasserstein(
        pairs,
        weights,
        reference_pairs,
    )
    energy_w1_weighted, energy_w2_weighted = energy_wasserstein(
        energies[finite],
        reference_energies,
        generated_weights=sample_weights,
        reference_weights=reference_weights,
    )
    return {
        "energy_w1": energy_w1_weighted,
        "energy_w2": energy_w2_weighted,
        "count_tv": _weighted_count_tv(counts, weights, reference_counts),
        "mean_count": float(np.dot(weights, counts)),
        "pair_distance_tv": _weighted_pair_tv(pairs, weights, reference_pairs),
        "pair_distance_w1": pair_w1,
        "pair_distance_w2": pair_w2,
        "gr_mae": gr_mae(concat_pairs(pairs), concat_pairs(reference_pairs)),
        "energy_w1_unweighted_reference": energy_w1(energies[finite], reference_energies),
        "pair_distance_tv_unweighted": pair_distance_tv(
            concat_pairs(pairs), concat_pairs(reference_pairs)
        ),
    }


def _weighted_count_tv(
    counts: np.ndarray, weights: np.ndarray, reference_counts: np.ndarray
) -> float:
    max_n = int(max(counts.max(initial=0), reference_counts.max(initial=0)))
    generated = np.zeros(max_n + 1, dtype=np.float64)
    for count, weight in zip(counts, weights, strict=True):
        generated[int(count)] += float(weight)
    generated = generated / generated.sum()
    reference = np.bincount(reference_counts.astype(np.int64), minlength=max_n + 1)
    reference = reference.astype(np.float64)
    reference = reference / reference.sum()
    return float(0.5 * np.abs(generated - reference).sum())


def _weighted_pair_tv(
    pairs: list[np.ndarray],
    weights: np.ndarray,
    reference_pairs: list[np.ndarray],
) -> float:
    from grand_canonical_generator.eval.lj_matching import PAIR_R_MAX, pair_distance_edges

    edges = pair_distance_edges()
    generated = np.zeros(edges.size - 1, dtype=np.float64)
    reference = np.zeros(edges.size - 1, dtype=np.float64)
    for sample, weight in zip(pairs, weights, strict=True):
        clipped = sample[(sample >= 0.0) & (sample <= PAIR_R_MAX)]
        generated += float(weight) * np.histogram(clipped, bins=edges)[0]
    reference_weight = 1.0 / max(len(reference_pairs), 1)
    for sample in reference_pairs:
        clipped = sample[(sample >= 0.0) & (sample <= PAIR_R_MAX)]
        reference += reference_weight * np.histogram(clipped, bins=edges)[0]
    if generated.sum() <= 0.0 or reference.sum() <= 0.0:
        return float("nan")
    generated = generated / generated.sum()
    reference = reference / reference.sum()
    return float(0.5 * np.abs(generated - reference).sum())


def _weighted_pair_wasserstein(
    pairs: list[np.ndarray],
    weights: np.ndarray,
    reference_pairs: list[np.ndarray],
) -> tuple[float, float]:
    generated_values = [
        np.asarray(sample, dtype=np.float64) for sample in pairs if sample.size
    ]
    generated_weights = [
        np.full(sample.size, float(weight), dtype=np.float64)
        for sample, weight in zip(pairs, weights, strict=True)
        if sample.size
    ]
    reference_values = [
        np.asarray(sample, dtype=np.float64)
        for sample in reference_pairs
        if sample.size
    ]
    reference_weight = 1.0 / max(len(reference_pairs), 1)
    reference_weights = [
        np.full(sample.size, reference_weight, dtype=np.float64)
        for sample in reference_pairs
        if sample.size
    ]
    if not generated_values or not reference_values:
        return float("nan"), float("nan")
    return pair_distance_wasserstein(
        np.concatenate(generated_values),
        np.concatenate(reference_values),
        np.concatenate(generated_weights),
        np.concatenate(reference_weights),
    )


def normalized_log_weights(log_weights: np.ndarray) -> np.ndarray:
    finite = np.isfinite(log_weights)
    if not finite.any():
        raise ValueError("all SNIS log weights are non-finite")
    shifted = log_weights - np.max(log_weights[finite])
    weights = np.where(finite, np.exp(shifted), 0.0)
    return weights / weights.sum()


def uninformed_proposal(
    reference: LoadedArchive,
    n_graphs: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray | list[np.ndarray]]:
    """Oracle P(N) with uniform placement in the cubic cell."""
    counts = rng.choice(reference.counts, size=n_graphs, replace=True).astype(np.int64)
    positions: list[np.ndarray] = []
    pairs: list[np.ndarray] = []
    for count in counts.tolist():
        if count == 0:
            points = np.zeros((0, 3), dtype=np.float64)
        else:
            points = rng.random((count, 3)) * reference.box_length
        positions.append(points)
        pairs.append(pair_distances_physical(points, reference.box_length))
    energies = graph_energies(positions, box_length=reference.box_length)
    volume = float(reference.box_length) ** 3
    log_p_n = _empirical_log_pmf(reference.counts, counts)
    log_q_phys = -counts.astype(np.float64) * math.log(volume)
    log_weights = (
        -reference.beta * energies
        + reference.beta_mu * counts.astype(np.float64)
        - np.array([math.lgamma(float(count) + 1.0) for count in counts])
        - log_p_n
        - log_q_phys
    )
    return {
        "counts": counts,
        "energies": energies,
        "pair_distances": pairs,
        "weights": normalized_log_weights(log_weights),
        "log_weights": log_weights,
    }


def graph_energies(
    positions: list[np.ndarray],
    *,
    box_length: float,
    cutoff: float = LJ_CUTOFF,
) -> np.ndarray:
    """FEASST-matched truncated LJ+LRC energies for a list of physical graphs."""
    n_graphs = len(positions)
    energies = np.zeros(n_graphs, dtype=np.float64)
    packed = []
    batch = []
    kept: list[int] = []
    for graph_id, points in enumerate(positions):
        if points.size == 0:
            continue
        packed.append(torch.as_tensor(points, dtype=torch.float64))
        batch.append(
            torch.full((int(points.shape[0]),), len(kept), dtype=torch.long)
        )
        kept.append(graph_id)
    if not packed:
        return energies
    energy_fn = PeriodicLennardJonesEnergy(
        box_length=box_length,
        cutoff=cutoff,
        tau=1.5,
        min_distance=0.0,
        use_lrc=True,
        compile_forces=False,
    )
    energy_fn.eval()
    with torch.no_grad():
        values = energy_fn.graph_energy(
            {
                "positions": torch.cat(packed, dim=0),
                "batch": torch.cat(batch, dim=0),
                "num_graphs": len(kept),
            }
        )
    energies[np.asarray(kept, dtype=np.int64)] = (
        values.cpu().numpy().astype(np.float64)
    )
    return energies


def _empirical_log_pmf(support_counts: np.ndarray, query: np.ndarray) -> np.ndarray:
    max_n = int(max(support_counts.max(initial=0), query.max(initial=0)))
    histogram = np.bincount(support_counts.astype(np.int64), minlength=max_n + 1)
    probabilities = histogram.astype(np.float64) / histogram.sum()
    queried = probabilities[query.astype(np.int64)]
    if np.any(queried <= 0.0):
        raise ValueError("query count is absent from the reference histogram")
    return np.log(queried)


def score_uninformed(
    archive: LoadedArchive,
    n_graphs: int,
    seed: int,
) -> dict[str, Any]:
    proposal = uninformed_proposal(
        archive, n_graphs, np.random.default_rng(seed)
    )
    scored = score_samples(
        generated_counts=proposal["counts"],
        generated_energies=proposal["energies"],
        generated_pairs=proposal["pair_distances"],
        reference_counts=archive.counts,
        reference_energies=archive.energies,
        reference_pairs=archive.pair_distances,
        weights=proposal["weights"],
    )
    scored["proposal"] = "uninformed_uniform"
    scored["n_graphs"] = int(n_graphs)
    scored["seed"] = int(seed)
    return scored


def score_chain_floor(archive: LoadedArchive) -> dict[str, Any]:
    proposal_idx, reference_idx, proposal_ids, reference_ids = independent_chain_split(
        archive
    )
    n_keep = min(proposal_idx.size, reference_idx.size)
    proposal = _subset(archive, proposal_idx[:n_keep])
    reference = _subset(archive, reference_idx[:n_keep])
    scored = score_samples(
        generated_counts=proposal["counts"],
        generated_energies=proposal["energies"],
        generated_pairs=proposal["pair_distances"],
        reference_counts=reference["counts"],
        reference_energies=reference["energies"],
        reference_pairs=reference["pair_distances"],
    )
    reverse = score_samples(
        generated_counts=reference["counts"],
        generated_energies=reference["energies"],
        generated_pairs=reference["pair_distances"],
        reference_counts=proposal["counts"],
        reference_energies=proposal["energies"],
        reference_pairs=proposal["pair_distances"],
    )
    scored["proposal"] = "independent_chain_floor"
    scored["proposal_chain_ids"] = proposal_ids
    scored["reference_chain_ids"] = reference_ids
    scored["n_graphs"] = int(n_keep)
    scored["reverse_energy_w1"] = reverse["raw"]["energy_w1"]
    scored["reverse_count_tv"] = reverse["raw"]["count_tv"]
    return scored


def count_histogram(counts: np.ndarray, max_count: int) -> np.ndarray:
    histogram = np.bincount(counts.astype(np.int64), minlength=max_count + 1)
    if histogram.size > max_count + 1:
        raise ValueError(f"observed count exceeds max_count={max_count}")
    return histogram.astype(np.float64)


def reference_count_free_energy(
    counts: np.ndarray,
    beta_mu: float,
    max_count: int,
    min_count: int = MIN_HISTOGRAM_COUNT,
) -> dict[str, np.ndarray]:
    """Return a_ref(N) = log P(N) - beta_mu N, defined on well-sampled N."""
    histogram = count_histogram(counts, max_count)
    support = histogram >= min_count
    log_p = np.full(max_count + 1, np.nan, dtype=np.float64)
    log_p[support] = np.log(histogram[support] / histogram.sum())
    particle_number = np.arange(max_count + 1, dtype=np.float64)
    free_energy = log_p - float(beta_mu) * particle_number
    return {
        "histogram": histogram,
        "support": support,
        "log_p": log_p,
        "free_energy": free_energy,
    }


def shift_to_anchor(
    values: np.ndarray, support: np.ndarray, anchor: int | None = None
) -> tuple[np.ndarray, int]:
    """Subtract values[anchor] so an additive constant does not affect the error."""
    usable = np.isfinite(values) & support
    if not usable.any():
        raise ValueError("no overlapping support for a free-energy shift")
    if anchor is None:
        finite = np.where(usable)[0]
        anchor = int(finite[len(finite) // 2])
    if not usable[anchor]:
        raise ValueError(f"anchor N={anchor} is not in the comparison support")
    shifted = np.full_like(values, np.nan)
    shifted[usable] = values[usable] - values[anchor]
    return shifted, int(anchor)


def compare_count_free_energies(
    learned: np.ndarray,
    reference: np.ndarray,
    support: np.ndarray,
) -> dict[str, Any]:
    n_support = int(support.size)
    learned_pad = np.full(n_support, np.nan, dtype=np.float64)
    learned_pad[: min(n_support, learned.size)] = np.asarray(
        learned, dtype=np.float64
    )[:n_support]
    comparison_support = (
        support
        & np.isfinite(learned_pad)
        & np.isfinite(np.asarray(reference, dtype=np.float64)[:n_support])
    )
    shifted_reference, anchor = shift_to_anchor(
        np.asarray(reference, dtype=np.float64)[:n_support], comparison_support
    )
    shifted_learned, _ = shift_to_anchor(
        learned_pad, comparison_support, anchor=anchor
    )
    mask = np.isfinite(shifted_learned) & np.isfinite(shifted_reference)
    residual = shifted_learned[mask] - shifted_reference[mask]
    return {
        "anchor_n": anchor,
        "n_compared": int(mask.sum()),
        "rmse": float(np.sqrt(np.mean(residual**2))) if residual.size else float("nan"),
        "max_abs_error": float(np.max(np.abs(residual))) if residual.size else float("nan"),
        "mean_abs_error": float(np.mean(np.abs(residual))) if residual.size else float("nan"),
        "shifted_learned": shifted_learned,
        "shifted_reference": shifted_reference,
    }


def canonical_logits_from_checkpoint(path: Path) -> np.ndarray:
    """Read enumerated canonical logits from a Lightning checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    matches = [
        tensor
        for key, tensor in state.items()
        if str(key).endswith("raw_canonical_logits")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{path} has {len(matches)} raw_canonical_logits tensors; "
            "expected an enumerated particle-number model"
        )
    logits = matches[0].detach().cpu().to(dtype=torch.float64).numpy()
    return logits - logits[0]


def cross_chain_free_energy_agreement(
    archive: LoadedArchive,
    max_count: int,
    min_count: int = MIN_HISTOGRAM_COUNT,
) -> dict[str, Any]:
    """Compare a_ref from two independent chain groups after an additive shift."""
    proposal_idx, reference_idx, proposal_ids, reference_ids = independent_chain_split(
        archive
    )
    left = reference_count_free_energy(
        archive.counts[proposal_idx], archive.beta_mu, max_count, min_count
    )
    right = reference_count_free_energy(
        archive.counts[reference_idx], archive.beta_mu, max_count, min_count
    )
    support = left["support"] & right["support"]
    compared = compare_count_free_energies(
        left["free_energy"], right["free_energy"], support
    )
    compared["proposal_chain_ids"] = proposal_ids
    compared["reference_chain_ids"] = reference_ids
    compared["support_n"] = np.flatnonzero(support).tolist()
    return compared


def default_state_archive(archive_root: Path, tag: str, split: str = "val") -> Path:
    return archive_root / f"state_{tag}" / f"{split}.pt"


def iter_protocol_states() -> tuple[tuple[str, float], ...]:
    return STATES
