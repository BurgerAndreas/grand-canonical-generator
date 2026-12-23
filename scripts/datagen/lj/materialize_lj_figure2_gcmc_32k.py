#!/usr/bin/env python3
"""Materialize the pooled 32k Figure 2 GCMC reference."""

from __future__ import annotations

import sys
import math
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/datagen/lj"))
sys.path.insert(0, str(ROOT / "src"))

from materialize_lj_feasst_dataset import (  # noqa: E402
    BOX_LENGTH,
    COORDINATE_STD,
    NORMALIZED_BOX,
    load_aligned_chain,
)
from grand_canonical_generator.eval.lj_matching import pair_distance_edges  # noqa: E402


DATASET_ID = os.environ.get(
    "GCMC_DATASET_ID", "feasst_figure2_gcmc_32k_v1"
)
STATE_TAG = os.environ.get("GCMC_STATE_TAG", "m5p25")
CHEMICAL_POTENTIAL = float(
    os.environ.get("GCMC_CHEMICAL_POTENTIAL", "-5.25")
)
BETA_MU = float(os.environ.get("GCMC_BETA_MU", "-3.5"))
RAW = ROOT / f"data/grand_canonical_lj/{DATASET_ID}/state_{STATE_TAG}"
OUT = (
    ROOT
    / f"data/grand_canonical_lj/materialized/{DATASET_ID}/state_{STATE_TAG}"
)


def main() -> None:
    loaded = [
        load_aligned_chain(RAW / f"reference_chain_{chain}")
        for chain in range(4)
    ]
    counts = torch.cat([item["counts"] for item in loaded])
    energies = torch.cat([item["energies"] for item in loaded])
    lj_pair_energies = torch.cat(
        [item["lj_pair_energies"] for item in loaded]
    )
    positions = torch.cat([item["positions"] for item in loaded])
    offsets = torch.zeros(counts.numel() + 1, dtype=torch.int64)
    offsets[1:] = counts.to(torch.int64).cumsum(0)

    archive = {
        "format_version": 1,
        "dataset": DATASET_ID,
        "state_tag": STATE_TAG,
        "split": "reference",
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
        "chemical_potential_reduced": CHEMICAL_POTENTIAL,
        "beta_chemical_potential": BETA_MU,
        "chain_ids": list(range(4)),
        "counts": counts,
        "energies": energies,
        "lj_pair_energies": lj_pair_energies,
        "offsets": offsets,
        "positions": positions,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(archive, OUT / "reference.pt")

    physical = positions.numpy() * COORDINATE_STD
    pair_distances = []
    for start, stop in zip(offsets[:-1].tolist(), offsets[1:].tolist()):
        graph = physical[start:stop]
        if len(graph) < 2:
            continue
        delta = graph[:, None, :] - graph[None, :, :]
        delta -= BOX_LENGTH * np.round(delta / BOX_LENGTH)
        row, column = np.triu_indices(len(graph), k=1)
        pair_distances.append(np.linalg.norm(delta[row, column], axis=1))
    distances = np.concatenate(pair_distances)
    edges = pair_distance_edges()
    pair_counts, _ = np.histogram(distances, bins=edges)
    shell_volumes = (4.0 * math.pi / 3.0) * (
        edges[1:] ** 3 - edges[:-1] ** 3
    )
    rdf_r = 0.5 * (edges[:-1] + edges[1:])
    rdf = (
        pair_counts.astype(np.float64)
        * BOX_LENGTH**3
        / (len(distances) * shell_volumes)
    )
    np.savez_compressed(
        OUT / "reference_plot_data.npz",
        counts=counts.numpy(),
        energies=energies.numpy(),
        pair_distances=distances,
        rdf_r=rdf_r,
        rdf=rdf,
    )
    print(
        f"Materialized {counts.numel()} graphs from four chains at {OUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
