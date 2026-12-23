"""Compare learned a(N) with the GCMC count free energy at each state.

The reference is log P_GCMC(N) - beta_mu N from independent validation chains.
A checkpoint is optional: without it the script still reports the chain-versus-chain
floor of that reference.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from grand_canonical_generator.eval.lj_paper_eval import (
    MIN_HISTOGRAM_COUNT,
    canonical_logits_from_checkpoint,
    compare_count_free_energies,
    cross_chain_free_energy_agreement,
    default_state_archive,
    iter_protocol_states,
    load_gc_archive,
    reference_count_free_energy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--max-count", type=int, default=80)
    parser.add_argument("--min-histogram-count", type=int, default=MIN_HISTOGRAM_COUNT)
    parser.add_argument(
        "--state-tag",
        action="append",
        default=[],
        help="Restrict to these state tags. Default: the four matching states.",
    )
    return parser.parse_args()


def _to_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_json(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def main() -> None:
    args = parse_args()
    tags = tuple(args.state_tag) if args.state_tag else None
    states = [
        (tag, beta_mu)
        for tag, beta_mu in iter_protocol_states()
        if tags is None or tag in tags
    ]
    learned = None
    if args.checkpoint is not None:
        learned = canonical_logits_from_checkpoint(args.checkpoint)
    payload: dict[str, Any] = {
        "protocol": {
            "archive_root": str(args.archive_root),
            "split": args.split,
            "checkpoint": None if args.checkpoint is None else str(args.checkpoint),
            "max_count": args.max_count,
            "min_histogram_count": args.min_histogram_count,
        },
        "states": {},
    }
    for tag, beta_mu in states:
        path = default_state_archive(args.archive_root, tag, args.split)
        archive = load_gc_archive(path)
        if len(archive.chain_ids) < 2:
            path = default_state_archive(args.archive_root, tag, "train")
            archive = load_gc_archive(path)
        if abs(archive.beta_mu - beta_mu) > 1e-8:
            raise ValueError(
                f"{path} has beta_mu={archive.beta_mu}, protocol expects {beta_mu}"
            )
        reference = reference_count_free_energy(
            archive.counts,
            archive.beta_mu,
            args.max_count,
            args.min_histogram_count,
        )
        chain_floor = cross_chain_free_energy_agreement(
            archive, args.max_count, args.min_histogram_count
        )
        learned_block = None
        if learned is not None:
            learned_block = compare_count_free_energies(
                learned, reference["free_energy"], reference["support"]
            )
        payload["states"][tag] = {
            "beta_mu": archive.beta_mu,
            "reference_graphs": int(archive.counts.size),
            "support_n": np.flatnonzero(reference["support"]).tolist(),
            "histogram": reference["histogram"].tolist(),
            "chain_floor": {
                "rmse": chain_floor["rmse"],
                "max_abs_error": chain_floor["max_abs_error"],
                "n_compared": chain_floor["n_compared"],
                "anchor_n": chain_floor["anchor_n"],
                "proposal_chain_ids": chain_floor["proposal_chain_ids"],
                "reference_chain_ids": chain_floor["reference_chain_ids"],
            },
            "learned": None
            if learned_block is None
            else {
                "rmse": learned_block["rmse"],
                "max_abs_error": learned_block["max_abs_error"],
                "mean_abs_error": learned_block["mean_abs_error"],
                "n_compared": learned_block["n_compared"],
                "anchor_n": learned_block["anchor_n"],
            },
        }
        learned_rmse = "n/a"
        if learned_block is not None:
            learned_rmse = f"{learned_block['rmse']:.4g}"
        print(
            f"{tag} chain_floor_rmse={chain_floor['rmse']:.4g} "
            f"learned_rmse={learned_rmse}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_to_json(payload), indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
