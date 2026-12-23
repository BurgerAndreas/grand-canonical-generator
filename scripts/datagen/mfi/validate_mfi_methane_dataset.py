#!/usr/bin/env python3
"""Validate the materialized MFI methane dataset and its RASPA reference."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(
    os.environ.get("GRAND_CANONICAL_GENERATOR_REPO_ROOT")
    or os.environ.get("SLURM_SUBMIT_DIR")
    or Path(__file__).resolve().parents[3]
).resolve()
DEFAULT_DATA = ROOT / "data/grand_canonical_mfi_methane"
PRESSURES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 50.0, 70.0, 100.0)
SPLITS = ("train", "val", "test")
V1_CHAINS = {
    "train": (0, 1),
    "val": (0, 1),
    "test": (0, 1),
}
REFERENCE = (
    ROOT
    / "data/software/RASPA2/examples/Basic/7_Adsorption_of_Methane_in_MFI"
    / "Output/System_0/output_MFI_SI_2.2.2_300.000000_100000.data"
)


def reference_mean_loading() -> float:
    text = REFERENCE.read_text()
    match = re.search(r"Average loading absolute\s+([0-9.]+)\s+\+/-", text)
    if not match:
        raise ValueError(f"could not find reference loading in {REFERENCE}")
    return float(match.group(1))


def split_chain_ids(protocol: dict) -> dict[str, tuple[int, ...]]:
    raw = protocol.get("split_chain_ids")
    if not raw:
        return {split: tuple(V1_CHAINS[split]) for split in SPLITS}
    return {split: tuple(raw[split]) for split in SPLITS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    data = args.data_root
    protocol = json.loads((data / "protocol.json").read_text())
    chains_by_split = split_chain_ids(protocol)
    pressures = tuple(float(p) for p in protocol.get("pressures_bar", PRESSURES))
    expected_cycles = int(protocol.get("production_cycles", 25000))
    target_frames = int(protocol.get("target_production_frames", 50))
    min_frames = max(1, int(0.8 * target_frames))

    with (data / "frames.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    expected = {
        (split, pressure, chain)
        for split, chains in chains_by_split.items()
        for pressure in pressures
        for chain in chains
    }
    observed = {(r["split"], float(r["pressure_bar"]), int(r["chain"])) for r in rows}
    assert observed == expected, (
        f"state-point mismatch: missing={expected - observed}, extra={observed - expected}"
    )

    with np.load(data / "mfi_methane_gcmc.npz") as archive:
        counts = np.asarray(archive["counts"])
        offsets = np.asarray(archive["offsets"])
        positions = np.asarray(archive["positions"])
        box = np.asarray(archive["box_lengths_A"])
    assert offsets[-1] == positions.shape[0]
    assert np.all(offsets[1:] >= offsets[:-1])
    assert np.all(counts >= 0)
    assert np.all(np.isfinite(positions))
    wrapped = np.mod(positions, box)
    if np.any(positions < 0.0) or np.any(positions >= box):
        np.savez_compressed(
            data / "mfi_methane_gcmc.npz",
            positions=wrapped.astype(positions.dtype, copy=False),
            counts=counts,
            offsets=offsets,
            box_lengths_A=box,
        )
        positions = wrapped
    assert np.all(positions >= 0.0)
    assert np.all(positions < box[None, :] + 1.0e-5), (
        "coordinates lie outside the periodic cell after wrapping"
    )

    means: dict[tuple[str, float, int], float] = {}
    frame_counts: dict[tuple[str, float, int], int] = {}
    count_traces: dict[tuple[str, float, int], np.ndarray] = {}
    seeds: set[int] = set()
    for row in rows:
        key = row["split"], float(row["pressure_bar"]), int(row["chain"])
        start, stop = int(row["frame_start"]), int(row["frame_stop"])
        assert stop > start and stop - start == int(row["frames"])
        assert stop - start >= min_frames, (
            f"{key} has {stop - start} frames, expected at least {min_frames}"
        )
        means[key] = float(np.mean(counts[start:stop]))
        frame_counts[key] = stop - start
        count_traces[key] = counts[start:stop]
        run = ROOT / row["run_dir"]
        assert (run / "COMPLETE").is_file(), f"incomplete run: {run}"
        assert (run / "metadata.json").is_file()
        movies = list((run / "Movies/System_0").glob("*component_methane_0.pdb"))
        assert len(movies) == 1, f"bad movie set: {run}"
        meta = json.loads((run / "metadata.json").read_text())
        assert int(meta["cycles"]) == expected_cycles
        assert float(meta["temperature_K"]) == 298.0
        seed = int(meta["seed_hint"])
        assert seed not in seeds, f"duplicate configured random seed: {seed}"
        seeds.add(seed)
        output_path = next((run / "Output/System_0").glob("output_*.data"))
        match = re.search(r"Random number seed:\s+(\d+)", output_path.read_text())
        assert match and int(match.group(1)) == seed, f"RASPA seed mismatch: {run}"

    for pressure in pressures:
        traces = [count_traces[key] for key in count_traces if key[1] == pressure]
        for left_index, left in enumerate(traces):
            for right in traces[left_index + 1 :]:
                if left.shape == right.shape:
                    assert not np.array_equal(left, right), (
                        f"duplicate chain trajectories at {pressure:g} bar"
                    )

    all_keys = list(means)
    for pressure in pressures:
        chain_means = [means[key] for key in all_keys if key[1] == pressure]
        assert max(chain_means) - min(chain_means) < max(
            3.0, 0.35 * np.mean(chain_means)
        ), f"chains disagree at {pressure} bar: {chain_means}"
    pressure_means = np.array(
        [
            np.mean([means[key] for key in all_keys if key[1] == p])
            for p in pressures
        ]
    )
    assert np.all(np.diff(pressure_means) >= -1e-6), (
        f"non-monotone isotherm: {pressure_means}"
    )

    ref = reference_mean_loading()
    one_bar = float(np.mean([means[key] for key in all_keys if key[1] == 1.0]))
    assert abs(one_bar - ref) / ref < 0.35, (
        f"1-bar loading {one_bar:.3f} differs from RASPA reference {ref:.3f}"
    )

    max_by_split: dict[str, int] = {}
    max_by_pressure: dict[float, int] = {}
    for row in rows:
        start, stop = int(row["frame_start"]), int(row["frame_stop"])
        slice_max = int(counts[start:stop].max()) if stop > start else 0
        split = row["split"]
        pressure = float(row["pressure_bar"])
        max_by_split[split] = max(max_by_split.get(split, 0), slice_max)
        max_by_pressure[pressure] = max(max_by_pressure.get(pressure, 0), slice_max)
    global_max = int(counts.max()) if counts.size else 0
    assert global_max <= 160, (
        f"archive max N={global_max} exceeds occupancy support 160; "
        "merged RASPA movie frames were not fully dropped"
    )

    report = {
        "state_points": len(rows),
        "frames": int(counts.size),
        "frames_per_state": {
            "min": min(frame_counts.values()),
            "max": max(frame_counts.values()),
        },
        "max_count": global_max,
        "max_count_by_split": max_by_split,
        "max_count_by_pressure": {
            str(pressure): value for pressure, value in sorted(max_by_pressure.items())
        },
        "mean_loading_by_pressure": {
            str(p): float(m) for p, m in zip(pressures, pressure_means)
        },
        "independent_chain_max_spread": max(
            max(means[key] for key in all_keys if key[1] == p)
            - min(means[key] for key in all_keys if key[1] == p)
            for p in pressures
        ),
        "reference_1_bar_mean_loading": ref,
        "observed_1_bar_mean_loading": one_bar,
        "status": "pass",
    }
    (data / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
