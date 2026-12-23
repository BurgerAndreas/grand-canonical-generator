"""Per-state validation audit for an amortized multi-mu LJ checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from grand_canonical_generator.eval.lj_matching import (
    BOOTSTRAP_REPLICATES,
    BOX_LENGTH,
    INTEGRATION_STEPS,
    N_GRAPHS_PER_STATE,
    ATOL,
    RTOL,
    SOLVER,
    STATES,
    bootstrap_matching_metrics,
    matching_metrics,
    protocol_record,
)

from _lj_single_mu import (
    archive_pair_distances,
    configure,
    periodic_lj_energies_physical,
    pair_distances_in_physical_box,
    register_resolvers,
    verify_energy_formula,
)
from grand_canonical_generator.flow_matching.cnf_likelihood import (
    factorized_euler_velocity,
    integrate_batched_dopri5_coordinates,
)
from grand_canonical_generator.utils.periodic import wrap_centered


def draw_at_mu(
    module,
    loader,
    beta_mu: float,
    n_graphs: int,
    seed: int,
    *,
    solver: str = "dopri5",
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> dict:
    pl.seed_everything(seed, workers=True)
    counts = []
    energies = []
    pair_distances = []
    graph_min_distances = []
    nfes = []
    sampling_seconds = 0.0
    generated_metric_seconds = 0.0
    seen = 0
    for batch_idx, batch in enumerate(loader):
        batch = tuple(value.cuda(non_blocking=True) for value in batch)
        for value in batch:
            value.chemical_potential.fill_(float(beta_mu))
        torch.cuda.synchronize()
        sample_start = time.perf_counter()
        if solver == "dopri5":
            mol_t, _mol_1 = batch
            mol_t = mol_t.cuda(non_blocking=True)
            mol_t.chemical_potential.fill_(float(beta_mu))
            model = module._get_model()
            model.set_inference()
            model.requires_grad_(False)
            mol_t = module._sample_factorized_prior(
                mol_t,
                model,
                chemical_potential=mol_t.chemical_potential,
            )
            box = float(module.distributions.periodic_box_size)

            def velocity_fn(coordinates, t):
                return factorized_euler_velocity(
                    module,
                    mol_t,
                    wrap_centered(coordinates, box),
                    float(t),
                )

            generated_x, nfe = integrate_batched_dopri5_coordinates(
                mol_t.x.detach(),
                mol_t.batch,
                mol_t.num_graphs,
                velocity_fn,
                box,
                rtol=rtol,
                atol=atol,
            )
            generated_x = generated_x * module.distributions.coordinate_std
            nfes.append(nfe)
            generated_batch = mol_t.batch
        elif solver == "euler":
            generated = module.sample(batch, batch_idx, return_traj=False)
            generated_x = generated.x
            generated_batch = generated.batch
        else:
            raise ValueError(f"unsupported solver: {solver}")
        torch.cuda.synchronize()
        sampling_seconds += time.perf_counter() - sample_start

        metric_start = time.perf_counter()
        batch_size = min(int(batch[0].batch_size), n_graphs - seen)
        keep = generated_batch < batch_size
        positions = generated_x[keep].detach()
        graph_index = generated_batch[keep]
        graph_energy = periodic_lj_energies_physical(
            positions, graph_index, batch_size
        )
        counts.extend(torch.bincount(graph_index, minlength=batch_size).cpu().tolist())
        energies.extend(graph_energy.detach().cpu().tolist())
        for graph_idx in range(batch_size):
            x = positions[graph_index == graph_idx].detach().cpu()
            pairs = pair_distances_in_physical_box(x)
            pair_np = pairs.detach().cpu().numpy().astype(np.float64)
            pair_distances.append(pair_np)
            if pair_np.size:
                graph_min_distances.append(float(pair_np.min()))
            else:
                graph_min_distances.append(float("inf"))
        torch.cuda.synchronize()
        generated_metric_seconds += time.perf_counter() - metric_start
        seen += batch_size
        if seen >= n_graphs:
            break
    return {
        "counts": np.asarray(counts, dtype=np.int32),
        "energies": np.asarray(energies, dtype=np.float64),
        "pair_list": pair_distances,
        "graph_min_distances": np.asarray(graph_min_distances, dtype=np.float64),
        "mean_nfe": float(np.mean(nfes)) if nfes else None,
        "timing_seconds": {
            "sampling": sampling_seconds,
            "generated_metrics": generated_metric_seconds,
        },
    }


def main() -> None:
    evaluation_start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-graphs", type=int, default=N_GRAPHS_PER_STATE)
    parser.add_argument("--steps", type=int, default=INTEGRATION_STEPS)
    parser.add_argument(
        "--solver", choices=("dopri5", "euler"), default=SOLVER
    )
    parser.add_argument("--rtol", type=float, default=RTOL)
    parser.add_argument("--atol", type=float, default=ATOL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=BOOTSTRAP_REPLICATES,
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument(
        "--prior-coordinate-family",
        choices=("uniform", "gaussian", "mog"),
        default=None,
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra override; may be repeated.",
    )
    args = parser.parse_args()

    register_resolvers()
    torch.set_float32_matmul_precision("medium")
    # Keys supplied through --override win outright: emitting the flag default
    # as a second override of the same key would leave precedence implicit.
    override_keys = {token.split("=", 1)[0] for token in args.override}
    overrides = [
        f"model.module.use_ema_for_eval={'true' if args.use_ema else 'false'}",
    ]
    if (
        args.prior_coordinate_family is not None
        and "data.prior_coordinate_family" not in override_keys
    ):
        overrides.append(
            f"data.prior_coordinate_family={args.prior_coordinate_family}"
        )
    if args.temperature is not None:
        overrides.append(
            "model.insertion_params.candidate_scoring_temperature="
            f"{args.temperature}"
        )
    overrides.extend(args.override)
    setup_start = time.perf_counter()
    module, loader, box_model = configure(
        coupling="independent",
        seed=args.seed,
        checkpoint=args.checkpoint,
        steps=args.steps,
        defaults=args.experiment,
        extra_overrides=overrides,
    )
    setup_seconds = time.perf_counter() - setup_start

    # Report the source the sampler actually used, not the flag defaults. A
    # repeated Hydra override cannot then silently decouple the evaluated
    # source from the trained one.
    effective_prior_family = str(
        getattr(module.distributions, "prior_coordinate_family", "uniform")
    )

    results = {}
    aggregate = []
    for state_idx, (tag, beta_mu) in enumerate(STATES):
        archive = torch.load(
            args.archive_root / f"state_{tag}" / "val.pt",
            map_location="cpu",
            weights_only=True,
        )
        energy_check = verify_energy_formula(archive)
        if energy_check["max_abs_total_error"] > 1e-2:
            raise RuntimeError(f"energy formula mismatch for {tag}: {energy_check}")
        reference_counts = archive["counts"].numpy().astype(np.int32)
        reference_energies = archive["energies"].numpy().astype(np.float32)
        reference_pairs = archive_pair_distances(archive, max_graphs=4096)
        generated = draw_at_mu(
            module,
            loader,
            beta_mu=beta_mu,
            n_graphs=args.n_graphs,
            seed=args.seed + state_idx,
            solver=args.solver,
            rtol=args.rtol,
            atol=args.atol,
        )
        comparison_start = time.perf_counter()
        metrics = matching_metrics(
            generated_counts=generated["counts"],
            generated_energies=generated["energies"],
            generated_pair_list=generated["pair_list"],
            generated_min_distances=generated["graph_min_distances"],
            reference_counts=reference_counts,
            reference_energies=reference_energies,
            reference_pairs=reference_pairs,
        )
        metrics["energy_max"] = float(np.max(generated["energies"]))
        metrics["mean_nfe"] = generated["mean_nfe"]
        intervals = {}
        if args.bootstrap_replicates > 0:
            intervals = bootstrap_matching_metrics(
                generated_counts=generated["counts"],
                generated_energies=generated["energies"],
                generated_pair_list=generated["pair_list"],
                generated_min_distances=generated["graph_min_distances"],
                reference_counts=reference_counts,
                reference_energies=reference_energies,
                reference_pairs=reference_pairs,
                replicates=args.bootstrap_replicates,
                seed=args.seed + 17 * (state_idx + 1),
            )
        comparison_seconds = time.perf_counter() - comparison_start
        results[tag] = {
            "beta_mu": beta_mu,
            "metrics": metrics,
            "intervals": intervals,
            "timing_seconds": {
                **generated["timing_seconds"],
                "comparison": comparison_seconds,
            },
        }
        aggregate.append(metrics)

    summary_keys = (
        "count_tv",
        "energy_w1_clean",
        "energy_w1",
        "pair_distance_tv_clean",
        "n_graphs_with_clash",
        "n_energies_above_100",
        "energy_median_abs_error",
        "gr_mae_clean",
    )
    summary = {
        f"mean_{key}": float(np.mean([cell[key] for cell in aggregate]))
        for key in summary_keys
    }
    timing_summary = {
        "setup": setup_seconds,
        "sampling": sum(
            cell["timing_seconds"]["sampling"] for cell in results.values()
        ),
        "generated_metrics": sum(
            cell["timing_seconds"]["generated_metrics"] for cell in results.values()
        ),
        "comparison": sum(
            cell["timing_seconds"]["comparison"] for cell in results.values()
        ),
    }
    timing_summary["total"] = time.perf_counter() - evaluation_start
    payload = {
        "protocol": protocol_record(),
        "checkpoint": str(args.checkpoint),
        "defaults": args.experiment,
        "reference_split": "val",
        "n_graphs_per_state": args.n_graphs,
        "integration_steps": args.steps,
        "solver": args.solver,
        "rtol": args.rtol,
        "atol": args.atol,
        "bootstrap_replicates": args.bootstrap_replicates,
        "use_ema_for_eval": args.use_ema,
        "prior_coordinate_family": effective_prior_family,
        "prior_coordinate_family_requested": args.prior_coordinate_family,
        "candidate_scoring_temperature": (
            float(module.integrator.candidate_scoring_temperature)
        ),
        "overrides": list(args.override),
        "states": results,
        "summary": summary,
        "timing_seconds": timing_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
