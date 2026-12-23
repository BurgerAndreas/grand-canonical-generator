"""Evaluate Euler-map or adaptive CNF likelihoods from a factorized checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from _lj_single_mu import (  # noqa: E402
    BOX_LENGTH,
    HARD_OVERLAP,
    configure,
    pair_distance_edges,
    pair_distances_in_physical_box,
    pair_distances_physical,
    periodic_lj_energies_physical,
    register_resolvers,
)
from grand_canonical_generator.eval.lj_matching import (  # noqa: E402
    energy_wasserstein,
    pair_distance_wasserstein,
)
from grand_canonical_generator.flow_matching.cnf_likelihood import (  # noqa: E402
    sample_one_graph_factorized_cnf,
    sample_one_graph_factorized_dopri5,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--experiment",
        default="lj_factorized",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-graphs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--solver", choices=("euler", "dopri5"), default="euler")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument(
        "--fixed-n",
        type=int,
        default=None,
        help="Force a canonical slice. Required for pooled fixed-N SNIS metrics.",
    )
    parser.add_argument(
        "--reference-archive",
        type=Path,
        action="append",
        default=[],
        help="FEASST archive to condition on --fixed-n; may be repeated.",
    )
    parser.add_argument("--max-reference-graphs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta-mu", type=float, default=-2.75)
    parser.add_argument(
        "--beta",
        type=float,
        default=2.0 / 3.0,
        help="1/T* for SNIS weights; LJ reduced temperature is 1.5.",
    )
    parser.add_argument("--hutchinson-samples", type=int, default=1)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra override; may be repeated.",
    )
    return parser.parse_args()


def softmax_ess(log_weights: torch.Tensor) -> float:
    if log_weights.numel() == 0:
        return float("nan")
    centered = log_weights - log_weights.max()
    weights = torch.exp(centered)
    return float((weights.sum() ** 2) / weights.square().sum())


def normalized_weights(log_weights: torch.Tensor) -> np.ndarray:
    """Normalize finite log weights without changing their relative scale."""
    finite = torch.isfinite(log_weights)
    if not bool(finite.any()):
        raise ValueError("all SNIS log weights are non-finite")
    shifted = log_weights - log_weights[finite].max()
    weights = torch.where(finite, shifted.exp(), torch.zeros_like(shifted))
    return (weights / weights.sum()).cpu().numpy()


def load_fixed_n_reference(
    archive_paths: list[Path],
    fixed_n: int,
    max_graphs: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load FEASST configurations conditioned on one particle count."""
    energies: list[float] = []
    pair_distances: list[np.ndarray] = []
    for path in archive_paths:
        archive = torch.load(path, map_location="cpu", weights_only=True)
        indices = torch.nonzero(archive["counts"] == fixed_n).flatten().tolist()
        for index in indices:
            start = int(archive["offsets"][index])
            stop = int(archive["offsets"][index + 1])
            pairs = pair_distances_physical(
                archive["positions"][start:stop],
                float(archive["periodic_box_size"]),
            )
            energies.append(float(archive["energies"][index]))
            pair_distances.append(pairs.numpy())
            if len(energies) >= max_graphs:
                return np.asarray(energies), pair_distances
    if not energies:
        raise ValueError(
            f"reference archives contain no configurations with N={fixed_n}"
        )
    return np.asarray(energies), pair_distances


def weighted_rdf(
    pair_distances: list[np.ndarray],
    graph_weights: np.ndarray,
) -> np.ndarray:
    """Compute fixed-N RDF with one importance weight per configuration."""
    edges = pair_distance_edges()
    histogram = np.zeros(edges.size - 1, dtype=np.float64)
    weighted_pairs = 0.0
    for pairs, weight in zip(pair_distances, graph_weights, strict=True):
        histogram += float(weight) * np.histogram(pairs, bins=edges)[0]
        weighted_pairs += float(weight) * pairs.size
    shell_volumes = (4.0 * np.pi / 3.0) * (edges[1:] ** 3 - edges[:-1] ** 3)
    if weighted_pairs == 0:
        return np.zeros_like(histogram)
    return histogram / weighted_pairs * (BOX_LENGTH**3) / shell_volumes


def fixed_n_metrics(
    energies: np.ndarray,
    pair_distances: list[np.ndarray],
    graph_weights: np.ndarray,
    reference_energies: np.ndarray,
    reference_pairs: list[np.ndarray],
) -> dict:
    """Energy, pair, overlap, and RDF metrics for one canonical slice."""
    reference_weights = np.full(
        reference_energies.size,
        1.0 / reference_energies.size,
    )
    finite = np.isfinite(energies)
    finite_weights = graph_weights[finite]
    finite_weights = finite_weights / finite_weights.sum()
    energy_w1, energy_w2 = energy_wasserstein(
        energies[finite],
        reference_energies,
        generated_weights=finite_weights,
        reference_weights=reference_weights,
    )

    edges = pair_distance_edges()
    pair_histogram = np.zeros(edges.size - 1, dtype=np.float64)
    reference_histogram = np.zeros(edges.size - 1, dtype=np.float64)
    overlap = 0.0
    reference_overlap = 0.0
    pair_mass = 0.0
    reference_pair_mass = 0.0
    pair_values = []
    pair_weights = []
    reference_pair_values = []
    reference_pair_weights = []
    for pairs, weight in zip(pair_distances, graph_weights, strict=True):
        pair_histogram += float(weight) * np.histogram(pairs, bins=edges)[0]
        overlap += float(weight) * float((pairs < HARD_OVERLAP).sum())
        pair_mass += float(weight) * pairs.size
        pair_values.append(np.asarray(pairs, dtype=np.float64))
        pair_weights.append(np.full(pairs.size, float(weight), dtype=np.float64))
    for pairs, weight in zip(reference_pairs, reference_weights, strict=True):
        reference_histogram += float(weight) * np.histogram(pairs, bins=edges)[0]
        reference_overlap += float(weight) * float((pairs < HARD_OVERLAP).sum())
        reference_pair_mass += float(weight) * pairs.size
        reference_pair_values.append(np.asarray(pairs, dtype=np.float64))
        reference_pair_weights.append(
            np.full(pairs.size, float(weight), dtype=np.float64)
        )
    pair_pmf = pair_histogram / pair_histogram.sum()
    reference_pair_pmf = reference_histogram / reference_histogram.sum()
    pair_w1, pair_w2 = pair_distance_wasserstein(
        np.concatenate(pair_values),
        np.concatenate(reference_pair_values),
        np.concatenate(pair_weights),
        np.concatenate(reference_pair_weights),
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    return {
        "mean_energy": float(np.dot(finite_weights, energies[finite])),
        "reference_mean_energy": float(reference_energies.mean()),
        "energy_w1": float(energy_w1),
        "energy_w2": float(energy_w2),
        "pair_distance_tv": float(
            0.5 * np.abs(pair_pmf - reference_pair_pmf).sum()
        ),
        "pair_distance_w1": pair_w1,
        "pair_distance_w2": pair_w2,
        "hard_overlap_fraction": float(overlap / pair_mass),
        "reference_hard_overlap_fraction": float(
            reference_overlap / reference_pair_mass
        ),
        "rdf": {
            "r": centers.tolist(),
            "proposal": weighted_rdf(pair_distances, graph_weights).tolist(),
            "reference": weighted_rdf(
                reference_pairs,
                reference_weights,
            ).tolist(),
        },
    }


def main() -> None:
    args = parse_args()
    if args.fixed_n is not None and args.fixed_n < 0:
        raise ValueError("--fixed-n must be non-negative")
    if args.reference_archive and args.fixed_n is None:
        raise ValueError("--reference-archive requires --fixed-n")
    register_resolvers()
    torch.set_float32_matmul_precision("high")
    overrides = [
        "system=lj_mu_grid_feasst",
        "data.datamodule.num_workers.test=8",
        "data.datamodule.batch_size.test=1",
        # OT is a training-time coupling and never enters sampling. The prior
        # does: build_sampling_module takes it from the checkpoint so a
        # screened-source run is not sampled as if it were uniform.
        "task.optimal_transport=independent",
    ]
    overrides.extend(args.override)
    module, loader, _box_model = configure(
        coupling="independent",
        seed=args.seed,
        checkpoint=args.checkpoint,
        steps=args.steps,
        defaults=args.experiment,
        extra_overrides=overrides,
    )
    module.float()
    module.eval()
    pl.seed_everything(args.seed, workers=True)

    beta = float(args.beta)
    coordinate_std = float(module.distributions.coordinate_std)
    records = []
    generated_pair_distances: list[np.ndarray] = []
    seen = 0
    for _batch_idx, batch in enumerate(loader):
        if seen >= args.n_graphs:
            break
        mol_t, _mol_1 = batch
        mol_t = mol_t.cuda(non_blocking=True)
        mol_t.chemical_potential.fill_(float(args.beta_mu))
        with torch.autocast(device_type="cuda", enabled=False):
            if args.solver == "euler":
                x1, result, prior = sample_one_graph_factorized_cnf(
                    module,
                    mol_t,
                    fixed_n=args.fixed_n,
                    hutchinson_samples=args.hutchinson_samples,
                )
                log_q_model = result.log_q_discrete
                likelihood_record = {
                    "log_q_continuous": result.log_q_continuous,
                    "log_q_discrete": result.log_q_discrete,
                    "sum_div_dt": result.sum_div_dt,
                    "sum_logabsdet": result.sum_logabsdet,
                }
            else:
                x1, result, prior = sample_one_graph_factorized_dopri5(
                    module,
                    mol_t,
                    fixed_n=args.fixed_n,
                    rtol=args.rtol,
                    atol=args.atol,
                    hutchinson_samples=args.hutchinson_samples,
                )
                log_q_model = result.log_q
                likelihood_record = {
                    "log_q_dopri5": result.log_q,
                    "nfe": result.nfe,
                    "reverse_nfe": result.reverse_nfe,
                }
        n_particles = result.n_particles
        scale_jacobian = 0.0
        if n_particles > 0:
            scale_jacobian = -3.0 * n_particles * math.log(coordinate_std)
        x_physical = x1.detach().cpu() * coordinate_std
        n_pos = int(x_physical.shape[0])
        energy = float(
            periodic_lj_energies_physical(
                x_physical,
                torch.zeros(n_pos, dtype=torch.long),
                1,
            )[0]
        )
        generated_pair_distances.append(
            pair_distances_in_physical_box(x_physical).numpy()
        )
        particle_number_model = module._get_model().particle_number_model
        log_p_phi = float(
            particle_number_model.log_prob(
                torch.tensor([n_particles], device=mol_t.x.device),
                mol_t.chemical_potential.reshape(-1)[:1],
            )[0]
        )
        log_q_phys = log_q_model + scale_jacobian
        log_w_fixed_n = -beta * energy - log_q_phys
        records.append(
            {
                "graph_index": seen,
                "n_particles": n_particles,
                "beta_mu": float(args.beta_mu),
                "energy": energy,
                "log_p_phi": log_p_phi,
                "log_q0": result.log_q0,
                "log_q_model": log_q_model,
                "log_q_phys": log_q_phys,
                "coordinate_scale_log_jacobian": scale_jacobian,
                "log_w_fixed_n": log_w_fixed_n,
                "reverse_rms": result.reverse_rms,
                "last_exact_div": result.last_exact_div,
                "last_hutchinson_div": result.last_hutchinson_div,
                "prior_count": int(prior.x.shape[0]),
                **likelihood_record,
            }
        )
        seen += 1
        print(
            f"graph {seen}/{args.n_graphs} N={n_particles} "
            f"log_q={log_q_model:.3f} "
            f"reverse_rms={result.reverse_rms:.3e} energy={energy:.3f}",
            flush=True,
        )

    log_w = torch.tensor(
        [row["log_w_fixed_n"] for row in records], dtype=torch.float64
    )
    summary = {
        "n_graphs": len(records),
        "fixed_n": args.fixed_n,
        "mean_n": float(
            sum(row["n_particles"] for row in records) / max(len(records), 1)
        ),
        "mean_energy": float(
            sum(row["energy"] for row in records) / max(len(records), 1)
        ),
        "mean_reverse_rms": float(
            sum(row["reverse_rms"] for row in records) / max(len(records), 1)
        ),
        "mean_abs_div_hutchinson_error": float(
            sum(
                abs(row["last_exact_div"] - row["last_hutchinson_div"])
                for row in records
            )
            / max(len(records), 1)
        ),
    }
    if args.fixed_n is not None and records:
        snis_weights = normalized_weights(log_w)
        raw_weights = np.full(len(records), 1.0 / len(records))
        summary.update(
            {
                "fixed_n_snis_ess": softmax_ess(log_w),
                "fixed_n_snis_ess_fraction": softmax_ess(log_w) / len(records),
                "fixed_n_snis_max_weight": float(snis_weights.max()),
            }
        )
        if args.reference_archive:
            reference_energies, reference_pairs = load_fixed_n_reference(
                args.reference_archive,
                args.fixed_n,
                args.max_reference_graphs,
            )
            energies = np.asarray([row["energy"] for row in records])
            summary["n_reference_graphs"] = int(reference_energies.size)
            summary["raw_euler"] = fixed_n_metrics(
                energies,
                generated_pair_distances,
                raw_weights,
                reference_energies,
                reference_pairs,
            )
            summary["snis_euler"] = fixed_n_metrics(
                energies,
                generated_pair_distances,
                snis_weights,
                reference_energies,
                reference_pairs,
            )
    elif records:
        by_count: dict[str, dict[str, float]] = {}
        for n_particles in sorted({row["n_particles"] for row in records}):
            indices = [
                index
                for index, row in enumerate(records)
                if row["n_particles"] == n_particles
            ]
            count_log_w = log_w[indices]
            by_count[str(n_particles)] = {
                "n_graphs": len(indices),
                "ess": softmax_ess(count_log_w),
                "ess_fraction": softmax_ess(count_log_w) / len(indices),
            }
        summary["fixed_n_snis_by_count"] = by_count

    payload = {
        "protocol": {
            "checkpoint": str(args.checkpoint),
            "defaults": args.experiment,
            "steps": args.steps,
            "solver": args.solver,
            "rtol": args.rtol if args.solver == "dopri5" else None,
            "atol": args.atol if args.solver == "dopri5" else None,
            "n_graphs": args.n_graphs,
            "fixed_n": args.fixed_n,
            "reference_archives": [str(path) for path in args.reference_archive],
            "beta_mu": args.beta_mu,
            "seed": args.seed,
            "self_conditioning": False,
            "position_parameterization": "velocity",
            "time_strategy": module.integrator.time_strategy,
            "beta": beta,
            "coordinate_std": coordinate_std,
            "note": (
                f"Likelihood and samples use {args.solver} with prev_outs=None. "
                "DiT ignores self-conditioning because it would make the "
                "flow map non-Markov in x."
            ),
        },
        "graphs": records,
        "summary": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
