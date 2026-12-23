"""Evaluate fixed-N Euler SNIS with batched exact VJPs."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import pytorch_lightning as pl
import torch

from grand_canonical_generator.dataset.core.atomic_data import chembatch_from_lean
from grand_canonical_generator.energy.lennard_jones_energy import PeriodicLennardJonesEnergy
from grand_canonical_generator.flow_matching.cnf_likelihood import (
    factorized_euler_velocity,
    integrate_batched_euler_cnf,
    integrate_batched_dopri5_exact_cnf,
)
from grand_canonical_generator.flow_matching.sampling_atomic import (
    prior_coordinate_log_prob,
    sample_prior_graph,
)
from grand_canonical_generator.sampling import build_sampling_module
from grand_canonical_generator.utils.periodic import wrap_centered

from _factorized_cnf_likelihood import (
    fixed_n_metrics,
    load_fixed_n_reference,
    normalized_weights,
    softmax_ess,
)
from _lj_single_mu import pair_distances_in_physical_box


def make_batch(module, n_graphs: int, fixed_n: int, beta_mu: float):
    priors = []
    for _ in range(n_graphs):
        prior = sample_prior_graph(module.distributions, module.vocab, n_atoms=fixed_n)
        prior.extra["chemical_potential"] = torch.tensor(
            [[beta_mu]], dtype=torch.float32
        )
        priors.append(prior)
    system_extra_keys = ["chemical_potential"]
    if any("prior_global_shift" in prior.extra for prior in priors):
        system_extra_keys.append("prior_global_shift")
    return chembatch_from_lean(
        priors, system_extra_keys=tuple(system_extra_keys)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", default="lj_factorized")
    parser.add_argument("--fixed-n", type=int, required=True)
    parser.add_argument("--n-graphs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--time-strategy",
        choices=("linear", "log"),
        default="linear",
        help="Euler time grid. Ignored for dopri5. log matches RateIntegrator.",
    )
    parser.add_argument("--solver", choices=("euler", "dopri5"), default="euler")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument(
        "--max-step",
        type=float,
        default=None,
        help="Dopri5 maximum step. Ignored for Euler.",
    )
    parser.add_argument("--exact-vjp-chunk-size", type=int, default=16)
    parser.add_argument("--beta-mu", type=float, default=-2.75)
    parser.add_argument("--beta", type=float, default=2.0 / 3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference-archive", type=Path, action="append", required=True)
    parser.add_argument("--max-reference-graphs", type=int, default=4096)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra override; may be repeated. Wins over the "
        "built-in source defaults, so the evaluated source can be matched "
        "to the trained one.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_graphs < 1 or args.batch_size < 1 or args.steps < 1:
        raise ValueError("n-graphs, batch-size, and steps must be positive")
    if args.exact_vjp_chunk_size < 1:
        raise ValueError("exact-vjp-chunk-size must be positive")
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    # Keys supplied through --override win outright: a repeated Hydra override
    # of the same key would leave precedence implicit.
    override_keys = {token.split("=", 1)[0] for token in args.override}
    overrides = [
        token
        for token in (
            f"experiment={args.experiment}",
            "system=lj_mu_grid_feasst",
            # OT is a training-time coupling and never enters sampling. The
            # prior does: build_sampling_module takes it from the checkpoint so
            # a screened-source run is not sampled as if it were uniform.
            "task.optimal_transport=independent",
        )
        if token.split("=", 1)[0] not in override_keys
    ]
    overrides.extend(args.override)
    module, _vocab, _distributions, _cfg = build_sampling_module(
        overrides,
        checkpoint=args.checkpoint,
        sampling_overrides=args.override,
    )
    module = module.float().cuda().eval()
    module._get_model().set_inference()
    module._get_model().requires_grad_(False)
    coordinate_std = float(module.distributions.coordinate_std)
    box = float(module.distributions.periodic_box_size)
    physical_box = box * coordinate_std
    energy_fn = PeriodicLennardJonesEnergy(
        box_length=physical_box,
        cutoff=3.0,
        tau=1.5,
        min_distance=0.0,
        use_lrc=True,
        compile_forces=False,
    ).cuda()

    # The source is not always the plain uniform torus, so take its exact
    # log-density from the configured family rather than assuming -3N log L.
    source_log_prob = prior_coordinate_log_prob(
        module.distributions,
        args.fixed_n,
        include_auxiliary_shift=True,
    )

    euler_step_sizes = None
    if args.solver == "euler":
        module.integrator.num_integration_steps = args.steps
        module.integrator.time_strategy = args.time_strategy
        euler_step_sizes = [float(step) for step in module.integrator.get_time_steps()]

    positions = []
    energies = []
    pair_distances = []
    log_q = []
    reverse_rms = []
    nfes = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    generated = 0
    while generated < args.n_graphs:
        batch_size = min(args.batch_size, args.n_graphs - generated)
        graph = make_batch(module, batch_size, args.fixed_n, args.beta_mu).to_inplace("cuda")
        x0 = graph.x.detach()
        node_batch = graph.batch

        def velocity_fn(coordinates, t):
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
                    step_sizes=euler_step_sizes,
                    vjp_chunk_size=args.exact_vjp_chunk_size,
                    source_log_prob=source_log_prob,
                )
                batch_log_q = result.log_q_discrete
                batch_reverse_rms = result.reverse_rms
                batch_nfe = result.nfe
            else:
                x1, result = integrate_batched_dopri5_exact_cnf(
                    x0,
                    node_batch,
                    batch_size,
                    velocity_fn,
                    box,
                    rtol=args.rtol,
                    atol=args.atol,
                    vjp_chunk_size=args.exact_vjp_chunk_size,
                    max_step=args.max_step,
                    source_log_prob=source_log_prob,
                )
                batch_log_q = result.log_q
                batch_reverse_rms = None
                batch_nfe = result.nfe
            physical = x1 * coordinate_std
            batch_energies = energy_fn.graph_energy(
                {
                    "positions": physical,
                    "batch": node_batch,
                    "num_graphs": batch_size,
                }
            ).detach().cpu().to(torch.float64)
        positions.append(x1.detach().cpu())
        energies.append(batch_energies)
        log_q.append(batch_log_q)
        nfes.append(batch_nfe)
        if batch_reverse_rms is not None:
            reverse_rms.append(batch_reverse_rms)
        offset = 0
        for graph_index in range(batch_size):
            stop = offset + args.fixed_n
            pair_distances.append(
                pair_distances_in_physical_box(
                    physical[offset:stop].detach().cpu()
                ).numpy()
            )
            offset = stop
        generated += batch_size
        print(f"generated {generated}/{args.n_graphs}", flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    energies_tensor = torch.cat(energies).numpy()
    log_weights = -args.beta * energies_tensor - torch.cat(log_q).numpy()
    weights = normalized_weights(torch.tensor(log_weights))
    reference_energies, reference_pairs = load_fixed_n_reference(
        args.reference_archive, args.fixed_n, args.max_reference_graphs
    )
    raw_weights = torch.full((args.n_graphs,), 1.0 / args.n_graphs).numpy()
    payload = {
        "protocol": {
            "checkpoint": str(args.checkpoint),
            "solver": args.solver,
            "steps": args.steps,
            "time_strategy": args.time_strategy if args.solver == "euler" else None,
            "n_euler_steps": None if euler_step_sizes is None else len(euler_step_sizes),
            "euler_time_end": (
                None if euler_step_sizes is None else float(sum(euler_step_sizes))
            ),
            "rtol": args.rtol if args.solver == "dopri5" else None,
            "atol": args.atol if args.solver == "dopri5" else None,
            "max_step": args.max_step if args.solver == "dopri5" else None,
            "dopri5_error_norm": (
                "per_graph_rms_max" if args.solver == "dopri5" else None
            ),
            "fixed_n": args.fixed_n,
            "source_family": str(module.distributions.prior_coordinate_family),
            "source_log_prob": source_log_prob,
            "overrides": list(args.override),
            "n_graphs": args.n_graphs,
            "batch_size": args.batch_size,
            "exact_vjp_chunk_size": args.exact_vjp_chunk_size,
            "mean_nfe": float(sum(nfes) / len(nfes)),
            "beta_mu": args.beta_mu,
            "beta": args.beta,
            "seed": args.seed,
            "reference_graphs": int(reference_energies.size),
            "elapsed_seconds": elapsed,
            "seconds_per_graph": elapsed / args.n_graphs,
            "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_gpu_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "peak_host_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        },
        "summary": {
            "raw": fixed_n_metrics(
                energies_tensor, pair_distances, raw_weights,
                reference_energies, reference_pairs,
            ),
            "snis": fixed_n_metrics(
                energies_tensor, pair_distances, weights,
                reference_energies, reference_pairs,
            ),
            "ess": softmax_ess(torch.tensor(log_weights)),
            "ess_fraction": softmax_ess(torch.tensor(log_weights)) / args.n_graphs,
            "max_weight": float(weights.max()),
            "max_energy": float(energies_tensor.max()),
            "n_energies_above_100": int((energies_tensor > 100.0).sum()),
        },
    }
    if reverse_rms:
        payload["summary"]["mean_reverse_rms"] = float(torch.cat(reverse_rms).mean())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
