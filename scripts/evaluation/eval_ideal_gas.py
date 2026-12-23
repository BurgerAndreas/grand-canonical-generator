"""Evaluate the ideal-gas benchmark against its analytic grand-canonical law.

The ideal gas is the one system in GC-Bench whose target is known in closed
form.  With unit thermal wavelength, unit volume and ``U = 0`` the target is

    pi(N, x) = exp(beta_mu * N) / N! * Uniform(x)^N / Xi,

so ``p(N) = Poisson(exp(beta_mu))`` and the conditional coordinate law is
uniform on the torus.  Every quantity below is therefore measured against an
analytic reference rather than against a finite Monte Carlo chain, and the
grand-canonical SNIS weight

    log w = beta_mu * N - log(N!) - log p_phi(N) - log q_theta(x | N)

is constant whenever the proposal is exact.  The effective sample size is thus
a direct test of the factorized trans-dimensional construction: it can only
fall below one if the particle-number model, the coordinate flow, or its reported
log-density is wrong.

Three algorithms are scored on identical metrics:

``analytic``
    Frames from the materialized archive, i.e. an exact draw from the target.
    This row carries the finite-sample floor of every metric.
``uninformed``
    Analytic count law with particles placed uniformly and independently.  On a
    noninteracting target this proposal is exact, which is the point: the ideal
    gas is a correctness check and not a measure of sampler quality.
``model``
    The trained generator. Factorized checkpoints draw counts from the
    particle-number model; transdimensional checkpoints generate terminal
    counts through their insertion/deletion process.
"""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from _batched_euler_snis import make_batch
from _factorized_cnf_likelihood import normalized_weights, softmax_ess
from _transdimensional_sampling import make_source_batch, require_supported_sampling

from grand_canonical_generator.dataset.unconditional.ideal_gas import poisson_pmf
from grand_canonical_generator.flow_matching.cnf_likelihood import (
    factorized_euler_velocity,
    integrate_batched_dopri5_exact_cnf,
    integrate_batched_euler_cnf,
)
from grand_canonical_generator.sampling import build_sampling_module
from grand_canonical_generator.utils.periodic import wrap_centered

# Materialized states of the training mixture. Each entry is the Poisson
# activity and the support ceiling used when the archive was written.
STATES: tuple[tuple[float, int], ...] = ((1.0, 16), (4.0, 16), (8.0, 24))

# Marginal-coordinate histogram resolution. 32 bins matches the resolution the
# dataset validation report uses, so the numbers are directly comparable.
COORDINATE_BINS = 32
# Radial resolution for g(r) on r in (0, L/2].
PAIR_BINS = 25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experiment", default="ideal_gas_factorized"
    )
    parser.add_argument("--n-graphs", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--snis-batch-size", type=int, default=128)
    parser.add_argument(
        "--sampling",
        choices=("regular", "snis"),
        default="regular",
        help="Use direct model samples by default, or likelihood-weighted SNIS.",
    )
    parser.add_argument(
        "--solver",
        choices=("euler", "dopri5"),
        default="euler",
        help=(
            "euler gives the fixed-step map the sampler actually uses, whose "
            "discrete log-det is an exact change of variables for that map. "
            "dopri5 gives the continuous-time flow under error control."
        ),
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--exact-vjp-chunk-size", type=int, default=16)
    parser.add_argument("--max-reference-graphs", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Device used for model sampling and likelihood evaluation.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Extra Hydra override, applied last so it wins. Required for any "
            "checkpoint whose backbone differs from the named defaults: the "
            "architecture is composed from the config before the state dict "
            "is loaded, so a mismatch loads silently."
        ),
    )
    return parser.parse_args()


# ----------------------------------------------------------------------------
# Analytic reference
# ----------------------------------------------------------------------------


def analytic_count_pmf(activity: float, support: torch.Tensor) -> np.ndarray:
    """Poisson law restricted and renormalized to the model support.

    The particle-number model enumerates a finite support, so the comparison must use
    the same truncation on both sides; otherwise the tail the model cannot
    represent would be charged to it as an error.
    """
    ceiling = int(support[-1].item())
    pmf = poisson_pmf(activity, ceiling).to(torch.float64)
    floor = int(support[0].item())
    restricted = pmf[floor : ceiling + 1]
    return (restricted / restricted.sum()).numpy()


def count_tv(weights: np.ndarray, counts: np.ndarray, reference: np.ndarray) -> float:
    """Total variation between a weighted count sample and a reference pmf."""
    size = max(reference.size, int(counts.max(initial=0)) + 1)
    empirical = np.zeros(size, dtype=np.float64)
    np.add.at(empirical, counts, weights)
    empirical = empirical / empirical.sum()
    padded_reference = np.zeros(size, dtype=np.float64)
    padded_reference[: reference.size] = reference
    return float(0.5 * np.abs(empirical - padded_reference).sum())


def count_wasserstein(
    weights: np.ndarray, counts: np.ndarray, reference: np.ndarray
) -> float:
    """One-dimensional W1 distance from the empirical count law to reference."""
    size = max(reference.size, int(counts.max(initial=0)) + 1)
    empirical = np.zeros(size, dtype=np.float64)
    np.add.at(empirical, counts, weights)
    empirical = empirical / empirical.sum()
    padded_reference = np.zeros(size, dtype=np.float64)
    padded_reference[: reference.size] = reference
    return float(
        np.abs(np.cumsum(empirical) - np.cumsum(padded_reference)).sum()
    )


# ----------------------------------------------------------------------------
# Coordinate diagnostics
# ----------------------------------------------------------------------------


def marginal_coordinate_histograms(
    positions: list[np.ndarray], weights: np.ndarray, box: float
) -> list[list[float]]:
    """Return normalized coordinate histograms for the three cell axes.

    Each frame contributes its own weight to every particle it contains, so a
    frame that the reweighting suppresses does not contribute structure.
    """
    edges = np.linspace(-0.5 * box, 0.5 * box, COORDINATE_BINS + 1)
    histograms: list[list[float]] = []
    for axis in range(3):
        histogram = np.zeros(COORDINATE_BINS, dtype=np.float64)
        for frame, weight in zip(positions, weights, strict=True):
            if frame.shape[0] == 0:
                continue
            counts, _ = np.histogram(frame[:, axis], bins=edges)
            histogram += weight * counts
        if histogram.sum() <= 0.0:
            histograms.append([float("nan")] * COORDINATE_BINS)
            continue
        histogram /= histogram.sum()
        histograms.append(histogram.tolist())
    return histograms


def coordinate_tv_from_histograms(histograms: list[list[float]]) -> float:
    """Return mean per-axis total variation from the uniform distribution."""
    values = np.asarray(histograms, dtype=np.float64)
    if not np.isfinite(values).all():
        return float("nan")
    return float(
        0.5 * np.abs(values - 1.0 / COORDINATE_BINS).sum(axis=1).mean()
    )


def minimum_image_pair_distances(frame: np.ndarray, box: float) -> np.ndarray:
    if frame.shape[0] < 2:
        return np.empty(0, dtype=np.float64)
    delta = frame[:, None, :] - frame[None, :, :]
    delta -= box * np.round(delta / box)
    distance = np.linalg.norm(delta, axis=-1)
    upper = np.triu_indices(frame.shape[0], k=1)
    return distance[upper].astype(np.float64)


def radial_distribution_mae(
    positions: list[np.ndarray], weights: np.ndarray, box: float
) -> tuple[float, list[float]]:
    """Mean absolute deviation of g(r) from the analytic ideal-gas value of 1.

    The shell normalization is accumulated per frame because it depends on the
    particle number, which fluctuates. Frames with fewer than two particles
    contribute neither pairs nor normalization.
    """
    edges = np.linspace(0.0, 0.5 * box, PAIR_BINS + 1)
    volume = box**3
    shell = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    observed = np.zeros(PAIR_BINS, dtype=np.float64)
    expected = np.zeros(PAIR_BINS, dtype=np.float64)
    for frame, weight in zip(positions, weights, strict=True):
        n = frame.shape[0]
        if n < 2:
            continue
        distances = minimum_image_pair_distances(frame, box)
        counts, _ = np.histogram(distances, bins=edges)
        observed += weight * counts
        expected += weight * (0.5 * n * (n - 1)) * shell / volume
    valid = expected > 0.0
    if not valid.any():
        return float("nan"), []
    g = np.full(PAIR_BINS, np.nan)
    g[valid] = observed[valid] / expected[valid]
    return float(np.abs(g[valid] - 1.0).mean()), g.tolist()


def metric_bundle(
    counts: np.ndarray,
    positions: list[np.ndarray],
    weights: np.ndarray,
    reference_pmf: np.ndarray,
    box: float,
) -> dict:
    support = np.arange(reference_pmf.size, dtype=np.float64)
    gr_mae, gr = radial_distribution_mae(positions, weights, box)
    coordinate_histograms = marginal_coordinate_histograms(positions, weights, box)
    return {
        "n_graphs": int(counts.size),
        "count_tv": count_tv(weights, counts, reference_pmf),
        "count_w1": count_wasserstein(weights, counts, reference_pmf),
        "count_mean": float(np.average(counts, weights=weights)),
        "analytic_count_mean": float((support * reference_pmf).sum()),
        "coordinate_tv": coordinate_tv_from_histograms(coordinate_histograms),
        "coordinate_histograms": coordinate_histograms,
        "gr_mae": gr_mae,
        "gr": gr,
    }


# ----------------------------------------------------------------------------
# Samplers
# ----------------------------------------------------------------------------


def load_archive_reference(
    archive_path: Path, max_graphs: int, coordinate_std: float
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Exact target draws written by the dataset materializer."""
    archive = torch.load(archive_path, map_location="cpu", weights_only=True)
    n_graphs = min(int(archive["counts"].numel()), max_graphs)
    counts = archive["counts"][:n_graphs].to(torch.int64).numpy()
    offsets = archive["offsets"]
    stored = archive["positions"]
    # The archive stores model coordinates, which carry unit variance.
    scale = coordinate_std
    positions = [
        (stored[int(offsets[index]) : int(offsets[index + 1])] * scale)
        .numpy()
        .astype(np.float64)
        for index in range(n_graphs)
    ]
    return counts, positions


def sample_uninformed(
    reference_pmf: np.ndarray,
    n_graphs: int,
    box: float,
    generator: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Analytic count law with independent uniform coordinates."""
    counts = generator.choice(reference_pmf.size, size=n_graphs, p=reference_pmf)
    positions = [
        (generator.random((int(count), 3)) - 0.5) * box for count in counts
    ]
    return counts.astype(np.int64), positions


def sample_model(
    module,
    particle_number_model,
    beta_mu: float,
    args: argparse.Namespace,
    model_box: float,
    coordinate_std: float,
) -> tuple[np.ndarray, list[np.ndarray], torch.Tensor, int, float]:
    """Draw counts from the particle-number model and coordinates from the flow.

    Returns physical positions, the available log-density values, the number
    of velocity evaluations, and the wall time.
    """
    if particle_number_model is None:
        positions: list[np.ndarray] = []
        generated_counts: list[torch.Tensor] = []
        log_q: list[torch.Tensor] = []
        nfe = 0
        produced = 0
        physical_box = model_box * coordinate_std
        started = time.perf_counter()
        while produced < args.n_graphs:
            batch_size = min(args.batch_size, args.n_graphs - produced)
            source = make_source_batch(
                module, batch_size, beta_mu
            ).to_inplace(args.device)
            with torch.inference_mode():
                generated = module.sample(
                    (source, source), 0, return_traj=False
                )
            physical = (
                wrap_centered(generated.x, physical_box)
                .detach()
                .cpu()
                .to(torch.float64)
            )
            node_batch = generated.batch.detach().cpu()
            counts = torch.bincount(node_batch, minlength=batch_size).to(torch.long)
            generated_counts.append(counts)
            log_q.append(torch.zeros(batch_size, dtype=torch.float64))
            positions.extend(
                physical[node_batch == graph_index].numpy()
                for graph_index in range(batch_size)
            )
            nfe += len(module.integrator.get_time_steps())
            produced += batch_size
            print(
                f"beta_mu={beta_mu:.3f}: generated {produced}/{args.n_graphs}",
                flush=True,
            )
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        counts = torch.cat(generated_counts)
        return counts.numpy(), positions, torch.cat(log_q), nfe, elapsed

    beta_mu_batch = torch.full(
        (args.n_graphs,),
        float(beta_mu),
        device=particle_number_model.particle_numbers.device,
        dtype=particle_number_model.canonical_logits.dtype,
    )
    sampled_particle_numbers = (
        particle_number_model.sample(beta_mu_batch).detach().cpu().to(torch.long)
    )

    positions: list[np.ndarray] = []
    generated_counts: list[torch.Tensor] = []
    log_q: list[torch.Tensor] = []
    nfe = 0
    produced = 0
    started = time.perf_counter()
    for fixed_n in torch.unique(sampled_particle_numbers, sorted=True).tolist():
        remaining = int((sampled_particle_numbers == fixed_n).sum())
        while remaining > 0:
            batch_size = min(args.batch_size, remaining)
            if fixed_n == 0:
                batch_log_q = torch.zeros(batch_size, dtype=torch.float64)
                positions.extend(
                    np.empty((0, 3), dtype=np.float64) for _ in range(batch_size)
                )
            else:
                graph = make_batch(
                    module, batch_size, fixed_n, beta_mu
                ).to_inplace(args.device)
                if args.sampling == "regular":
                    with torch.inference_mode():
                        generated_graph = module.sample(
                            (graph, graph),
                            0,
                            return_traj=False,
                            sampled_particle_numbers=torch.full(
                                (batch_size,),
                                fixed_n,
                                device=graph.x.device,
                                dtype=torch.long,
                            ),
                        )
                    physical = (
                        wrap_centered(
                            generated_graph.x, model_box * coordinate_std
                        )
                        .detach()
                        .cpu()
                        .to(torch.float64)
                    )
                    batch_log_q = torch.zeros(batch_size, dtype=torch.float64)
                    nfe += len(module.integrator.get_time_steps())
                else:
                    x0 = graph.x.detach()
                    node_batch = graph.batch

                    def velocity_fn(coordinates, t, graph=graph, box=model_box):
                        return factorized_euler_velocity(
                            module, graph, wrap_centered(coordinates, box), float(t)
                        )

                    # The exact log-det takes a vjp through attention under vmap,
                    # which the memory-efficient kernel does not support.
                    with sdpa_kernel(SDPBackend.MATH), torch.autocast(
                        device_type=args.device, enabled=False
                    ):
                        if args.solver == "euler":
                            x1, result = integrate_batched_euler_cnf(
                                x0,
                                node_batch,
                                batch_size,
                                velocity_fn,
                                model_box,
                                num_steps=args.steps,
                                vjp_chunk_size=args.exact_vjp_chunk_size,
                            )
                        else:
                            x1, result = integrate_batched_dopri5_exact_cnf(
                                x0,
                                node_batch,
                                batch_size,
                                velocity_fn,
                                model_box,
                                rtol=args.rtol,
                                atol=args.atol,
                                vjp_chunk_size=args.exact_vjp_chunk_size,
                            )
                    # Wrap into the centered cell before any spatial diagnostic:
                    # the flow may leave the box, and the marginal histogram would
                    # silently drop whatever falls outside it.
                    physical = (
                        (wrap_centered(x1, model_box) * coordinate_std)
                        .detach()
                        .cpu()
                        .to(torch.float64)
                    )
                    batch_log_q = (
                        result.log_q_discrete
                        if args.solver == "euler"
                        else result.log_q
                    ).to(torch.float64)
                    nfe += int(result.nfe)
                offset = 0
                for _ in range(batch_size):
                    positions.append(physical[offset : offset + fixed_n].numpy())
                    offset += fixed_n
            log_q.append(batch_log_q)
            generated_counts.append(
                torch.full((batch_size,), fixed_n, dtype=torch.long)
            )
            remaining -= batch_size
            produced += batch_size
            print(
                f"beta_mu={beta_mu:.3f}: generated {produced}/{args.n_graphs} "
                f"(N={fixed_n})",
                flush=True,
            )
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    counts = torch.cat(generated_counts)
    # Model coordinates carry unit standard deviation; the target lives in the
    # physical cell, so the density needs the scale Jacobian.
    log_q_physical = torch.cat(log_q) - 3.0 * counts.to(
        torch.float64
    ) * math.log(coordinate_std)
    return counts.numpy(), positions, log_q_physical, nfe, elapsed


def gc_log_weights(
    counts: torch.Tensor, log_q_physical: torch.Tensor, log_p_phi: torch.Tensor,
    beta_mu: float,
) -> torch.Tensor:
    """Ideal-gas grand-canonical log weights: the energy term vanishes."""
    counts_f = counts.to(torch.float64)
    return (
        float(beta_mu) * counts_f
        - torch.lgamma(counts_f + 1.0)
        - log_p_phi
        - log_q_physical
    )


def main() -> None:
    args = parse_args()
    if args.batch_size is None:
        args.batch_size = (
            args.snis_batch_size if args.sampling == "snis" else 1024
        )
    if args.n_graphs < 1 or args.batch_size < 1:
        raise ValueError("n-graphs and batch-size must be positive")
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    overrides = [
        f"experiment={args.experiment}",
        # Optimal transport is a training-time coupling and never enters
        # sampling. The base distribution is left to the checkpoint because it
        # selects the source the flow starts from.
        "task.optimal_transport=independent",
        *args.override,
    ]
    sampling_overrides = list(args.override)
    module, _vocab, _distributions, _cfg = build_sampling_module(
        overrides,
        checkpoint=args.checkpoint,
        sampling_overrides=sampling_overrides,
    )
    module = module.float().to(args.device).eval()
    module._get_model().set_inference()
    module._get_model().requires_grad_(False)
    particle_number_model = module._get_model().particle_number_model
    native_counts = require_supported_sampling(particle_number_model, args.sampling)
    if args.sampling == "regular":
        args.solver = "euler"
        module.integrator.num_integration_steps = args.steps

    coordinate_std = float(module.distributions.coordinate_std)
    configured_box = module.distributions.periodic_box_size
    # The nonperiodic Morph control still targets the unit cube. Its training
    # config has no periodic model box, so recover the normalized cube width.
    model_box = (
        1.0 / coordinate_std
        if configured_box is None
        else float(configured_box)
    )
    box = model_box * coordinate_std
    support = (
        torch.arange(module.distributions.n_atoms_distribution.numel())
        if native_counts
        else particle_number_model.particle_numbers.detach().cpu()
    )
    if int(support[0].item()) != 0:
        raise RuntimeError("the ideal-gas support must start at zero")

    generator = np.random.default_rng(args.seed)
    report = {
        "checkpoint": str(args.checkpoint),
        "defaults": args.experiment,
        "sampling": args.sampling,
        "device": args.device,
        "overrides": list(args.override),
        "solver": args.solver,
        "steps": args.steps if args.solver == "euler" else None,
        "count_sampling": (
            "native_transdimensional"
            if native_counts
            else "particle_number_model"
        ),
        "n_graphs": args.n_graphs,
        "physical_box_size": box,
        "coordinate_std": coordinate_std,
        "count_support": [int(support[0].item()), int(support[-1].item())],
        "coordinate_bins": COORDINATE_BINS,
        "pair_bins": PAIR_BINS,
        "states": {},
    }

    # The particle-number model is chemical-potential independent, so its canonical log
    # weights can be compared with the analytic value once for all states. For
    # a unit volume the exact weight is a(N) = -log N!, fixed to a(0) = 0 as
    # the model fixes its own offset. A large residual here localizes a
    # particle-number error in the particle-number model rather than in the flow.
    if native_counts:
        report["canonical_logits"] = None
    else:
        learned = (
            particle_number_model.canonical_logits.detach()
            .cpu()
            .to(torch.float64)
            .numpy()
        )
        analytic = -torch.lgamma(support.to(torch.float64) + 1.0).numpy()
        report["canonical_logits"] = {
            "learned": learned.tolist(),
            "analytic": analytic.tolist(),
            "max_abs_error": float(np.abs(learned - analytic).max()),
        }

    for activity, archive_ceiling in STATES:
        beta_mu = math.log(activity)
        reference_pmf = analytic_count_pmf(activity, support)
        state: dict = {
            "activity": activity,
            "beta_mu": beta_mu,
            "analytic": {},
            "uninformed": {},
            "model": {},
        }

        archive = (
            ROOT
            / "data/grand_canonical_ideal_gas/materialized"
            / f"lambda_{activity:g}"
            / f"max_{archive_ceiling}"
            / "test.pt"
        )
        reference_counts, reference_positions = load_archive_reference(
            archive, args.max_reference_graphs, coordinate_std
        )
        state["analytic"] = {
            "archive": str(archive.relative_to(ROOT)),
            **metric_bundle(
                reference_counts,
                reference_positions,
                np.full(reference_counts.size, 1.0 / reference_counts.size),
                reference_pmf,
                box,
            ),
        }

        uninformed_counts, uninformed_positions = sample_uninformed(
            reference_pmf, args.n_graphs, box, generator
        )
        state["uninformed"] = {
            # The uninformed proposal is exact on a noninteracting target, so
            # its weights are constant and its ESS is one by construction.
            "ess_fraction": 1.0,
            **metric_bundle(
                uninformed_counts,
                uninformed_positions,
                np.full(args.n_graphs, 1.0 / args.n_graphs),
                reference_pmf,
                box,
            ),
        }

        counts, positions, log_q_physical, nfe, elapsed = sample_model(
            module,
            particle_number_model,
            beta_mu,
            args,
            model_box,
            coordinate_std,
        )
        counts_tensor = torch.as_tensor(counts, dtype=torch.long)
        if args.sampling == "snis":
            log_p_phi = (
                particle_number_model.log_prob(
                    counts_tensor.to(particle_number_model.particle_numbers.device),
                    torch.full(
                        (counts_tensor.numel(),),
                        beta_mu,
                        device=particle_number_model.particle_numbers.device,
                        dtype=particle_number_model.canonical_logits.dtype,
                    ),
                )
                .detach()
                .cpu()
                .to(torch.float64)
            )
            log_weights = gc_log_weights(
                counts_tensor, log_q_physical, log_p_phi, beta_mu
            )
            weights = normalized_weights(log_weights)
        else:
            log_weights = torch.zeros_like(counts_tensor, dtype=torch.float64)
            weights = np.full(counts.size, 1.0 / counts.size)
        raw = np.full(counts.size, 1.0 / counts.size)
        model_pmf = None
        if particle_number_model is not None:
            model_pmf = (
                particle_number_model.probabilities(
                    torch.tensor(
                        [beta_mu],
                        device=particle_number_model.particle_numbers.device,
                        dtype=particle_number_model.canonical_logits.dtype,
                    )
                )[0]
                .detach()
                .cpu()
                .to(torch.float64)
                .numpy()
            )
        state["model"] = {
            "raw": metric_bundle(counts, positions, raw, reference_pmf, box),
            "snis": (
                None
                if args.sampling == "regular"
                else metric_bundle(counts, positions, weights, reference_pmf, box)
            ),
            "count_tv_exact": (
                None
                if model_pmf is None
                else float(0.5 * np.abs(model_pmf - reference_pmf).sum())
            ),
            "count_mean_exact": (
                None
                if model_pmf is None
                else float((np.arange(model_pmf.size) * model_pmf).sum())
            ),
            "ess_fraction": (
                softmax_ess(log_weights) / float(counts.size)
                if args.sampling == "snis"
                else 1.0
            ),
            "log_weight_std": float(log_weights.std().item()),
            "log_weight_range": [
                float(log_weights.min().item()),
                float(log_weights.max().item()),
            ],
            "nfe": nfe,
            "seconds": elapsed,
        }
        report["states"][f"lambda_{activity:g}"] = state
        # Written after every state: a wall-clock kill must not discard the
        # states that already finished.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        count_metric = state["model"]["count_tv_exact"]
        count_label = (
            f"count_tv_exact={count_metric:.5f}"
            if count_metric is not None
            else f"count_tv={state['model']['raw']['count_tv']:.5f}"
        )
        print(
            f"lambda={activity:g}: {count_label} "
            f"ess={state['model']['ess_fraction']:.4f} "
            f"gr_mae={state['model']['raw']['gr_mae']:.5f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
