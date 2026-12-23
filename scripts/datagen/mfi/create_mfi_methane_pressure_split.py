#!/usr/bin/env python3
"""Create a pressure-held-out manifest from the materialized archive."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from grand_canonical_generator.dataset.conditional.mfi_methane import (
    PRESSURE_HELDOUT_SCHEMES,
    pressure_heldout_manifest,
)

ROOT = Path(
    os.environ.get("GRAND_CANONICAL_GENERATOR_REPO_ROOT")
    or os.environ.get("SLURM_SUBMIT_DIR")
    or Path(__file__).resolve().parents[3]
).resolve()
DEFAULT_DATA = ROOT / "data/grand_canonical_mfi_methane"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--scheme",
        choices=sorted(PRESSURE_HELDOUT_SCHEMES),
        default="pressure_heldout_v2",
    )
    args = parser.parse_args()
    data = args.data_root
    heldout = PRESSURE_HELDOUT_SCHEMES[args.scheme]
    with (data / "frames.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = pressure_heldout_manifest(rows, args.scheme)
    output = data / f"{args.scheme}_frames.csv"
    fields = [
        "split",
        "source_split",
        "pressure_bar",
        "chain",
        "frames",
        "frame_start",
        "frame_stop",
    ]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    summary = {
        "scheme": args.scheme,
        "pressure_bar_by_split": {
            key: list(value) for key, value in heldout.items()
        },
        "state_points_by_split": {
            key: sum(row["split"] == key for row in selected) for key in heldout
        },
        "frames_by_split": {
            key: sum(int(row["frames"]) for row in selected if row["split"] == key)
            for key in heldout
        },
        "n_chains_by_split": {
            key: len({int(row["chain"]) for row in selected if row["split"] == key})
            for key in heldout
        },
        "manifest": output.name,
    }
    (data / f"{args.scheme}_metadata.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
