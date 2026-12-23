"""Materialize FEASST LJ GCMC chains into Grand-Canonical Generator training archives.

FEASST ``Movie`` writes one configuration when the analyzer is created and then
every ``trials_per_write`` during production. ``Log`` writes only on the
production stride. Archives therefore drop the leading Movie frame and align
the remaining frames 1:1 with ``observables.csv`` rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import torch


ROOT = Path(
    os.environ.get("GRAND_CANONICAL_GENERATOR_REPO_ROOT")
    or os.environ.get("SLURM_SUBMIT_DIR")
    or Path(__file__).resolve().parents[3]
).resolve()
RAW_ROOT = ROOT / "data/grand_canonical_lj/feasst_small_v1"
ARCHIVE_ROOT = ROOT / "data/grand_canonical_lj/materialized/feasst_small_v1"
PROTOCOL_PATH = RAW_ROOT / "protocol.json"

BOX_LENGTH = 6.5
COORDINATE_STD = BOX_LENGTH / math.sqrt(12.0)
NORMALIZED_BOX = BOX_LENGTH / COORDINATE_STD
SPLIT_CHAINS = {
    "train": (0, 1, 2, 3),
    "val": (0, 1),
    "test": (0, 1),
}


def load_protocol() -> dict:
    if not PROTOCOL_PATH.is_file():
        raise FileNotFoundError(
            f"missing frozen protocol manifest: {PROTOCOL_PATH}"
        )
    return json.loads(PROTOCOL_PATH.read_text())


def read_observables(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"empty observables file: {path}")
    header = rows[0]
    count_idx = header.index("num_particles_lj")
    energy_idx = header.index("energy")
    lj_idx = header.index("LennardJones")
    lrc_idx = header.index("LongRangeCorrections")
    counts: list[int] = []
    energies: list[float] = []
    lj_energies: list[float] = []
    for row in rows[1:]:
        if not row or not row[count_idx]:
            continue
        count = int(float(row[count_idx]))
        energy = float(row[energy_idx])
        lj = float(row[lj_idx])
        lrc = float(row[lrc_idx])
        if abs((lj + lrc) - energy) > 1e-3 * max(1.0, abs(energy)):
            raise ValueError(
                f"energy components disagree in {path}: "
                f"LJ={lj}, LRC={lrc}, total={energy}"
            )
        counts.append(count)
        energies.append(energy)
        lj_energies.append(lj)
    return (
        torch.tensor(counts, dtype=torch.int16),
        torch.tensor(energies, dtype=torch.float32),
        torch.tensor(lj_energies, dtype=torch.float32),
    )


def iter_xyz_frames(path: Path):
    with path.open() as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            n_particles = int(header.strip())
            comment = handle.readline()
            if not comment:
                raise ValueError(f"truncated XYZ frame in {path}")
            positions = torch.empty((n_particles, 3), dtype=torch.float32)
            for index in range(n_particles):
                line = handle.readline()
                if not line:
                    raise ValueError(f"truncated XYZ coordinates in {path}")
                parts = line.split()
                positions[index, 0] = float(parts[1])
                positions[index, 1] = float(parts[2])
                positions[index, 2] = float(parts[3])
            yield n_particles, positions


def load_aligned_chain(chain_dir: Path) -> dict:
    chain_dir = Path(chain_dir).resolve()
    counts, energies, lj_pair = read_observables(chain_dir / "observables.csv")
    frames = list(iter_xyz_frames(chain_dir / "trajectory.xyz"))
    if len(frames) != int(counts.numel()) + 1:
        raise ValueError(
            f"{chain_dir}: expected {int(counts.numel()) + 1} XYZ frames "
            f"(Movie bootstrap + production), found {len(frames)}"
        )
    frames = frames[1:]
    for index, ((n_xyz, _), n_obs) in enumerate(
        zip(frames, counts.tolist(), strict=True)
    ):
        if n_xyz != n_obs:
            raise ValueError(
                f"{chain_dir}: frame {index} XYZ N={n_xyz} vs observables N={n_obs}"
            )

    physical = torch.cat([positions for _, positions in frames], dim=0)
    # FEASST cubic cells are centered on the origin in [-L/2, L/2].
    half = 0.5 * BOX_LENGTH
    if torch.any(physical < -half - 1e-5) or torch.any(physical > half + 1e-5):
        raise ValueError(f"{chain_dir}: coordinates outside expected cubic cell")
    normalized = physical / COORDINATE_STD
    half_norm = 0.5 * NORMALIZED_BOX
    normalized = normalized - NORMALIZED_BOX * torch.floor(
        (normalized + half_norm) / NORMALIZED_BOX
    )
    offsets = torch.zeros(int(counts.numel()) + 1, dtype=torch.int64)
    offsets[1:] = counts.to(torch.int64).cumsum(0)
    metadata = json.loads((chain_dir / "metadata.json").read_text())
    return {
        "counts": counts,
        "energies": energies,
        "lj_pair_energies": lj_pair,
        "offsets": offsets,
        "positions": normalized,
        "metadata": metadata,
        "chain_dir": str(chain_dir.relative_to(ROOT.resolve())),
    }


def materialize_split(split: str, chains: tuple[int, ...]) -> dict:
    loaded = []
    for chain in chains:
        chain_dir = RAW_ROOT / f"{split}_chain_{chain}"
        if not chain_dir.is_dir():
            raise FileNotFoundError(f"missing {split} chain directory: {chain_dir}")
        loaded.append(load_aligned_chain(chain_dir))

    counts = torch.cat([item["counts"] for item in loaded])
    energies = torch.cat([item["energies"] for item in loaded])
    lj_pair = torch.cat([item["lj_pair_energies"] for item in loaded])
    positions = torch.cat([item["positions"] for item in loaded], dim=0)
    offsets = torch.zeros(int(counts.numel()) + 1, dtype=torch.int64)
    offsets[1:] = counts.to(torch.int64).cumsum(0)

    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    output = ARCHIVE_ROOT / f"{split}.pt"
    archive = {
        "format_version": 1,
        "dataset": "feasst_small_v1",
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
        "chemical_potential_reduced": -4.125,
        "beta_chemical_potential": -2.75,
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


def empirical_count_pmf(max_particles: int) -> torch.Tensor:
    train = torch.load(ARCHIVE_ROOT / "train.pt", map_location="cpu", weights_only=True)
    counts = train["counts"].long()
    if int(counts.max()) > max_particles:
        raise ValueError(
            f"train max N={int(counts.max())} exceeds max_particles={max_particles}"
        )
    hist = torch.bincount(counts, minlength=max_particles + 1).float()
    hist = hist / hist.sum()
    return hist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=sorted(SPLIT_CHAINS),
    )
    parser.add_argument("--max-particles", type=int, default=80)
    args = parser.parse_args()

    protocol = load_protocol()
    report = {
        "format_version": 1,
        "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_version": protocol.get("protocol_version"),
        "box_length": BOX_LENGTH,
        "coordinate_std": COORDINATE_STD,
        "periodic_box_size": NORMALIZED_BOX,
        "max_particles": int(args.max_particles),
        "splits": {},
    }
    for split in args.splits:
        expected = tuple(protocol["splits"][split]["chain_ids"])
        configured = SPLIT_CHAINS[split]
        if expected != configured:
            raise ValueError(
                f"protocol chain IDs for {split}={expected} disagree with "
                f"materializer {configured}"
            )
        report["splits"][split] = materialize_split(split, configured)

    if "train" in report["splits"]:
        pmf = empirical_count_pmf(args.max_particles)
        pmf_path = ARCHIVE_ROOT / "train_count_pmf.pt"
        torch.save(
            {
                "max_particles": int(args.max_particles),
                "count_pmf": pmf,
            },
            pmf_path,
        )
        report["train_count_pmf"] = str(pmf_path.relative_to(ROOT))

    report_path = ARCHIVE_ROOT / "statistics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"statistics": str(report_path.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
