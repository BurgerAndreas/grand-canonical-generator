#!/usr/bin/env python3
"""Materialize the higher-temperature LJ reference chains for evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

BOX_LENGTH = 6.5
COORDINATE_STD = BOX_LENGTH / math.sqrt(12.0)
NORMALIZED_BOX = BOX_LENGTH / COORDINATE_STD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_observables(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts = torch.tensor(
        [int(float(row["num_particles_lj"])) for row in rows],
        dtype=torch.int16,
    )
    energies = torch.tensor([float(row["energy"]) for row in rows])
    pair_energies = torch.tensor([float(row["LennardJones"]) for row in rows])
    return counts, energies, pair_energies


def iter_xyz_frames(path: Path):
    with path.open() as handle:
        while header := handle.readline():
            count = int(header)
            if not handle.readline():
                raise ValueError(f"truncated XYZ comment in {path}")
            positions = torch.empty((count, 3), dtype=torch.float32)
            for index in range(count):
                fields = handle.readline().split()
                if len(fields) < 4:
                    raise ValueError(f"truncated XYZ coordinates in {path}")
                positions[index] = torch.tensor(
                    [float(value) for value in fields[1:4]],
                    dtype=torch.float32,
                )
            yield count, positions


def load_chain(chain_dir: Path) -> dict:
    counts, energies, pair_energies = read_observables(
        chain_dir / "observables.csv"
    )
    frames = iter_xyz_frames(chain_dir / "trajectory.xyz")
    next(frames)  # FEASST Movie bootstrap frame.
    aligned = list(frames)
    if len(aligned) != counts.numel():
        raise ValueError(
            f"{chain_dir}: found {len(aligned)} frames for {counts.numel()} rows"
        )
    for index, ((count, _positions), expected) in enumerate(
        zip(aligned, counts.tolist(), strict=True)
    ):
        if count != expected:
            raise ValueError(
                f"{chain_dir}: frame {index} has N={count}, expected N={expected}"
            )
    metadata = json.loads((chain_dir / "metadata.json").read_text())
    return {
        "counts": counts,
        "energies": energies,
        "lj_pair_energies": pair_energies,
        "positions": torch.cat([positions for _count, positions in aligned]) / COORDINATE_STD,
        "metadata": metadata,
    }


def main() -> None:
    args = parse_args()
    chains = [load_chain(args.raw_root / f"reference_chain_{chain}") for chain in range(4)]
    temperatures = {float(chain["metadata"]["temperature_reduced"]) for chain in chains}
    beta_values = {float(chain["metadata"]["beta_reduced"]) for chain in chains}
    beta_mu_values = {
        float(chain["metadata"]["beta_chemical_potential"]) for chain in chains
    }
    if len(temperatures) != 1 or len(beta_values) != 1 or len(beta_mu_values) != 1:
        raise ValueError("reference chains do not share one thermodynamic state")

    counts = torch.cat([chain["counts"] for chain in chains])
    positions = torch.cat([chain["positions"] for chain in chains])
    offsets = torch.zeros(counts.numel() + 1, dtype=torch.int64)
    offsets[1:] = counts.to(torch.int64).cumsum(0)
    archive = {
        "format_version": 1,
        "dataset": args.raw_root.name,
        "split": "reference",
        "box_length": BOX_LENGTH,
        "coordinate_std": COORDINATE_STD,
        "periodic_box_size": NORMALIZED_BOX,
        "lj_sigma": 1.0,
        "lj_epsilon": 1.0,
        "lj_cutoff": 3.0,
        "long_range_corrections": True,
        "lj_shifted": False,
        "temperature_reduced": temperatures.pop(),
        "beta_reduced": beta_values.pop(),
        "beta_chemical_potential": beta_mu_values.pop(),
        "chain_ids": list(range(4)),
        "counts": counts,
        "energies": torch.cat([chain["energies"] for chain in chains]),
        "lj_pair_energies": torch.cat(
            [chain["lj_pair_energies"] for chain in chains]
        ),
        "offsets": offsets,
        "positions": positions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(archive, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "num_graphs": counts.numel(),
                "mean_count": float(counts.float().mean()),
                "temperature_reduced": archive["temperature_reduced"],
                "beta_reduced": archive["beta_reduced"],
                "beta_chemical_potential": archive["beta_chemical_potential"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
