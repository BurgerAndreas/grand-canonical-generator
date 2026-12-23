"""Score LJ uninformed and independent-chain baselines for one or all states.

These rows need reference archives only. Run them before a generator checkpoint
exists, then keep the JSON next to later GC-SNIS reports.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from grand_canonical_generator.eval.lj_paper_eval import (
    default_state_archive,
    iter_protocol_states,
    load_gc_archive,
    score_chain_floor,
    score_uninformed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive-root",
        type=Path,
        required=True,
        help="Materialized root with state_<tag>/<split>.pt archives",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--n-graphs", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--state-tag",
        action="append",
        default=[],
        help="Restrict to these state tags. Default: the four matching states.",
    )
    parser.add_argument("--max-reference-graphs", type=int, default=None)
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
    if not states:
        raise ValueError("no protocol states selected")
    payload: dict[str, Any] = {
        "protocol": {
            "archive_root": str(args.archive_root),
            "split": args.split,
            "n_graphs_uninformed": args.n_graphs,
            "seed": args.seed,
            "max_reference_graphs": args.max_reference_graphs,
        },
        "states": {},
    }
    for tag, beta_mu in states:
        path = default_state_archive(args.archive_root, tag, args.split)
        archive = load_gc_archive(path, max_graphs=args.max_reference_graphs)
        if abs(archive.beta_mu - beta_mu) > 1e-8:
            raise ValueError(
                f"{path} has beta_mu={archive.beta_mu}, protocol expects {beta_mu}"
            )
        print(f"scoring {tag} beta_mu={beta_mu} n={archive.counts.size}", flush=True)
        chain_archive = archive
        if len(archive.chain_ids) < 2:
            chain_path = default_state_archive(args.archive_root, tag, "train")
            chain_archive = load_gc_archive(
                chain_path,
                max_graphs_per_chain=args.n_graphs,
            )
            print(
                f"  chain floor uses {chain_path} "
                f"chains={list(chain_archive.chain_ids)} "
                f"n={chain_archive.counts.size}",
                flush=True,
            )
        payload["states"][tag] = {
            "beta_mu": archive.beta_mu,
            "reference_graphs": int(archive.counts.size),
            "chain_ids": list(archive.chain_ids),
            "uninformed": score_uninformed(archive, args.n_graphs, args.seed),
            "chain_floor": score_chain_floor(chain_archive),
            "chain_floor_archive": str(chain_archive.path),
        }
        uninformed = payload["states"][tag]["uninformed"]["raw"]
        floor = payload["states"][tag]["chain_floor"]["raw"]
        print(
            f"  uninformed count_tv={uninformed['count_tv']:.4f} "
            f"energy_w1={uninformed['energy_w1']:.4g} "
            f"clashes={int(uninformed['n_graphs_with_clash'])}",
            flush=True,
        )
        print(
            f"  chain_floor count_tv={floor['count_tv']:.4f} "
            f"energy_w1={floor['energy_w1']:.4g}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_to_json(payload), indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
