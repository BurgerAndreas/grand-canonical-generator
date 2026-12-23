#!/usr/bin/env python3
"""Recover RASPA2 energies aligned with the stored methane configurations.

The original runs printed the full RASPA2 energy at the same interval as the
movie, but the compact materializer did not retain those values.  This script
aligns the production energy records with the production movie frames and
writes one energy in kelvin for every archive frame.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np

ENERGY_RE = re.compile(
    r"^Current total potential energy:\s+([-+0-9.eE]+)\s+\[K\]"
)
INIT_CYCLE_RE = re.compile(r"^\[Init\] Current cycle:\s+(\d+)")
PROD_CYCLE_RE = re.compile(r"^Current cycle:\s+(\d+) out of")
REPO_ROOT = Path(
    os.environ.get("GRAND_CANONICAL_GENERATOR_REPO_ROOT")
    or os.environ.get("SLURM_SUBMIT_DIR")
    or Path(__file__).resolve().parents[3]
).resolve()


def movie_frame_validity(path: Path) -> list[bool]:
    validity: list[bool] = []
    valid = False
    invalid = False
    last_serial = 0
    in_model = False
    with path.open() as handle:
        for line in handle:
            if line.startswith("MODEL"):
                in_model = True
                valid = True
                invalid = False
                last_serial = 0
            elif line.startswith("ATOM") and in_model:
                fields = line.split()
                if len(fields) == 1:
                    continue
                token = line[6:11].strip() if len(line) >= 11 else ""
                serial = int(token) if token.isdigit() else None
                if serial is None or serial <= last_serial:
                    invalid = True
                last_serial = serial or last_serial
            elif line.startswith("ENDMDL") and in_model:
                validity.append(valid and not invalid)
                in_model = False
    return validity


def output_energies(path: Path) -> tuple[list[float], list[float]]:
    init: list[float] = []
    production: list[float] = []
    phase: str | None = None
    with path.open() as handle:
        for line in handle:
            if INIT_CYCLE_RE.match(line):
                phase = "init"
            elif PROD_CYCLE_RE.match(line):
                phase = "production"
            match = ENERGY_RE.match(line)
            if match and phase is not None:
                (init if phase == "init" else production).append(float(match.group(1)))
    return init, production


def output_path(run_path: Path) -> Path:
    files = sorted((run_path / "Output" / "System_0").glob("*.data"))
    if len(files) != 1:
        raise RuntimeError(f"expected one RASPA output in {run_path}, found {files}")
    return files[0]


def movie_path(run_path: Path) -> Path:
    files = sorted((run_path / "Movies" / "System_0").glob(
        "*component_methane_0.pdb"
    ))
    if len(files) != 1:
        raise RuntimeError(f"expected one methane movie in {run_path}, found {files}")
    return files[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root

    with (root / "frames.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    energies: list[float] = []
    diagnostics: list[dict[str, object]] = []
    for record in records:
        run_path = Path(record["run_dir"])
        if not run_path.is_absolute():
            run_path = REPO_ROOT / run_path
        metadata = json.loads((run_path / "metadata.json").read_text())
        validity = movie_frame_validity(movie_path(run_path))
        init, production = output_energies(output_path(run_path))
        start = int(metadata["production_movie_start"])
        production_validity = validity[start:]
        production_energy_count = len(production)
        expected = int(record["frame_stop"]) - int(record["frame_start"])
        if len(production) < expected:
            raise RuntimeError(
                f"{run_path}: only {len(production)} production energies for "
                f"{expected} stored archive frames"
            )
        aligned = production[:expected]
        energies.extend(aligned)
        diagnostics.append(
            {
                "run_dir": record["run_dir"],
                "initialization_energy_records": len(init),
                "production_energy_records": production_energy_count,
                "selected_production_energy_records": len(aligned),
                "discarded_trailing_energy_records": (
                    production_energy_count - len(aligned)
                ),
                "raw_movie_frames": len(validity),
                "valid_production_movie_frames": sum(production_validity),
                "archive_frames": expected,
            }
        )

    output = root / "raspa2_energies_K.npy"
    np.save(output, np.asarray(energies, dtype=np.float64))
    archive_path = root / "mfi_methane_gcmc.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        archive_payload = {key: archive[key] for key in archive.files}
    archive_payload["energies"] = np.asarray(energies, dtype=np.float64)
    temporary_archive = archive_path.with_suffix(".npz.tmp")
    with temporary_archive.open("wb") as handle:
        np.savez_compressed(handle, **archive_payload)
    os.replace(temporary_archive, archive_path)
    metadata = {
        "schema_version": 1,
        "archive": "mfi_methane_gcmc.npz",
        "archive_energy_key": "energies",
        "energy_units": "kelvin",
        "energy_definition": "RASPA2 Current total potential energy",
        "cutoff_A": 12.0,
        "cutoff_source": "RASPA2 src/input.c default CutOffVDW=12.0",
        "raspa_source_revision": json.loads(
            (root / "protocol.json").read_text()
        ).get("raspa_source_revision"),
        "total_frames": len(energies),
        "records": diagnostics,
    }
    (root / "raspa2_energies_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps({"archive": str(output), "frames": len(energies)}))


if __name__ == "__main__":
    main()
