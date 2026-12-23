"""Materialize multi-μ FEASST LJ chains into per-state Grand-Canonical Generator archives."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(
    os.environ.get("GRAND_CANONICAL_GENERATOR_REPO_ROOT")
    or os.environ.get("SLURM_SUBMIT_DIR")
    or Path(__file__).resolve().parents[3]
).resolve()
_LJ_DATAGEN = Path(__file__).resolve().parent
if str(_LJ_DATAGEN) not in sys.path:
    sys.path.insert(0, str(_LJ_DATAGEN))
from materialize_lj_feasst_dataset import load_aligned_chain  # noqa: E402
DATASET_ID = "feasst_small_mu_grid_v1"
RAW_ROOT = ROOT / "data/grand_canonical_lj" / DATASET_ID
ARCHIVE_ROOT = ROOT / "data/grand_canonical_lj/materialized" / DATASET_ID
PROTOCOL_PATH = RAW_ROOT / "protocol.json"

BOX_LENGTH = 6.5
COORDINATE_STD = BOX_LENGTH / math.sqrt(12.0)
NORMALIZED_BOX = BOX_LENGTH / COORDINATE_STD


def load_protocol() -> dict:
    if not PROTOCOL_PATH.is_file():
        raise FileNotFoundError(f"missing protocol: {PROTOCOL_PATH}")
    return json.loads(PROTOCOL_PATH.read_text())


def materialize_state_split(
    state: dict,
    split: str,
    chains: list[int],
) -> dict:
    tag = state["tag"]
    loaded = []
    for chain in chains:
        chain_dir = RAW_ROOT / f"state_{tag}" / f"{split}_chain_{chain}"
        if not chain_dir.is_dir():
            raise FileNotFoundError(f"missing chain directory: {chain_dir}")
        loaded.append(load_aligned_chain(chain_dir))

    counts = torch.cat([item["counts"] for item in loaded])
    energies = torch.cat([item["energies"] for item in loaded])
    lj_pair = torch.cat([item["lj_pair_energies"] for item in loaded])
    positions = torch.cat([item["positions"] for item in loaded], dim=0)
    offsets = torch.zeros(int(counts.numel()) + 1, dtype=torch.int64)
    offsets[1:] = counts.to(torch.int64).cumsum(0)

    out_dir = ARCHIVE_ROOT / f"state_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{split}.pt"
    archive = {
        "format_version": 1,
        "dataset": DATASET_ID,
        "state_tag": tag,
        "split": split,
        "box_length": BOX_LENGTH,
        "coordinate_std": COORDINATE_STD,
        "periodic_box_size": NORMALIZED_BOX,
        "lj_sigma": 1.0,
        "lj_epsilon": 1.0,
        "lj_cutoff": 3.0,
        "long_range_corrections": True,
        "lj_shifted": False,
        "temperature_reduced": 1.5,
        "beta_reduced": 2.0 / 3.0,
        "chemical_potential_reduced": float(state["chemical_potential_reduced"]),
        "beta_chemical_potential": float(state["beta_chemical_potential"]),
        "chain_ids": list(chains),
        "chain_dirs": [item["chain_dir"] for item in loaded],
        "counts": counts,
        "energies": energies,
        "lj_pair_energies": lj_pair,
        "offsets": offsets,
        "positions": positions,
    }
    torch.save(archive, output)

    count_float = counts.float()
    return {
        "path": str(output.relative_to(ROOT)),
        "num_graphs": int(counts.numel()),
        "num_particles": int(positions.shape[0]),
        "count_mean": float(count_float.mean()),
        "count_variance": float(count_float.var(unbiased=True)),
        "count_min": int(counts.min()),
        "count_max": int(counts.max()),
        "energy_mean": float(energies.mean()),
        "energy_std": float(energies.std(unbiased=True)),
        "empty_probability": float((counts == 0).float().mean()),
        "chains": [item["chain_dir"] for item in loaded],
    }


def empirical_count_pmf(state_dir: Path, max_particles: int) -> torch.Tensor:
    train = torch.load(state_dir / "train.pt", map_location="cpu", weights_only=True)
    counts = train["counts"].long()
    if int(counts.max()) > max_particles:
        raise ValueError(
            f"train max N={int(counts.max())} exceeds max_particles={max_particles}"
        )
    hist = torch.bincount(counts, minlength=max_particles + 1).float()
    return hist / hist.sum()


def main() -> None:
    global DATASET_ID, RAW_ROOT, ARCHIVE_ROOT, PROTOCOL_PATH

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val", "test"],
    )
    parser.add_argument("--max-particles", type=int, default=80)
    parser.add_argument(
        "--states",
        nargs="+",
        default=None,
        help="Optional subset of state tags (default: all in protocol)",
    )
    args = parser.parse_args()

    DATASET_ID = str(args.dataset_id)
    RAW_ROOT = ROOT / "data/grand_canonical_lj" / DATASET_ID
    ARCHIVE_ROOT = ROOT / "data/grand_canonical_lj/materialized" / DATASET_ID
    PROTOCOL_PATH = RAW_ROOT / "protocol.json"

    protocol = load_protocol()
    states = protocol["states"]
    if args.states is not None:
        wanted = set(args.states)
        states = [state for state in states if state["tag"] in wanted]
        if len(states) != len(wanted):
            raise ValueError(f"unknown state tags in {args.states}")

    report_path = ARCHIVE_ROOT / "statistics.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        report["protocol_version"] = protocol.get("protocol_version")
        report["max_particles"] = int(args.max_particles)
        report.setdefault("states", {})
    else:
        report = {
            "format_version": 1,
            "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)),
            "protocol_version": protocol.get("protocol_version"),
            "box_length": BOX_LENGTH,
            "coordinate_std": COORDINATE_STD,
            "periodic_box_size": NORMALIZED_BOX,
            "max_particles": int(args.max_particles),
            "states": {},
        }

    for state in states:
        tag = state["tag"]
        state_report = report["states"].get(
            tag,
            {
                "chemical_potential_reduced": state["chemical_potential_reduced"],
                "beta_chemical_potential": state["beta_chemical_potential"],
                "splits": {},
            },
        )
        state_report["chemical_potential_reduced"] = state[
            "chemical_potential_reduced"
        ]
        state_report["beta_chemical_potential"] = state[
            "beta_chemical_potential"
        ]
        state_report.setdefault("splits", {})
        for split in args.splits:
            chains = list(protocol["splits"][split]["chain_ids"])
            state_report["splits"][split] = materialize_state_split(
                state, split, chains
            )
        if "train" in args.splits:
            state_dir = ARCHIVE_ROOT / f"state_{tag}"
            pmf = empirical_count_pmf(state_dir, args.max_particles)
            pmf_path = state_dir / "train_count_pmf.pt"
            torch.save(
                {"max_particles": int(args.max_particles), "count_pmf": pmf},
                pmf_path,
            )
            state_report["train_count_pmf"] = str(pmf_path.relative_to(ROOT))
        report["states"][tag] = state_report

    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"statistics": str(report_path.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
