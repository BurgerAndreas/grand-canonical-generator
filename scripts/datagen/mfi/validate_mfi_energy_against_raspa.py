#!/usr/bin/env python3
"""Validate the Torch MFI methane energy against fresh RASPA2 energies.

The script runs short RASPA2 GCMC chains that write one movie frame and one
energy print per production cycle. RASPA2 samples both before the moves of a
cycle, so frame ``k`` and print ``k`` describe the same configuration. The
Torch energies of the movie frames are then compared with the printed
host--adsorbate and adsorbate--adsorbate energies.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_mfi_methane_raspa import RASPA_INSTALL, ROOT, input_text  # noqa: E402

from grand_canonical_generator.energy.mfi_methane_energy import (  # noqa: E402
    MfiMethaneEnergy,
)

CYCLE_RE = re.compile(r"^Current cycle:\s+(\d+) out of")
TOTAL_RE = re.compile(r"^\s*Current total potential energy:\s+([-+0-9.eE]+)")
HOST_RE = re.compile(r"^\s*Current Host-Adsorbate energy:\s+([-+0-9.eE]+)")
ADSORBATE_RE = re.compile(r"^\s*Current Adsorbate-Adsorbate energy:\s+([-+0-9.eE]+)")
COUNT_RE = re.compile(r"current number of integer/fractional/reaction molecules:\s*(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pressures", type=float, nargs="+", default=[10.0, 100.0])
    parser.add_argument("--initialization-cycles", type=int, default=2000)
    parser.add_argument("--cycles", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("GRAND_CANONICAL_GENERATOR_SCRATCH", "/tmp"))
        / "raspa_energy_validation",
    )
    parser.add_argument(
        "--framework",
        type=Path,
        default=ROOT / "data/grand_canonical_mfi_methane/framework.pdb",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "outputs/results/mfi_methane/evaluation/configuration_diagnostics"
        / "raspa_energy_validation.json",
    )
    return parser.parse_args()


def run_raspa(work_dir: Path, pressure: float, args: argparse.Namespace) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    text = input_text(pressure, args.seed, args.cycles, args.initialization_cycles, 1)
    text = re.sub(r"^PrintEvery\s+\d+", "PrintEvery                    1", text, flags=re.M)
    (work_dir / "simulation.input").write_text(text)
    env = os.environ.copy()
    env["RASPA_DIR"] = str(RASPA_INSTALL)
    env["LD_LIBRARY_PATH"] = f"{RASPA_INSTALL / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    subprocess.run(
        [str(RASPA_INSTALL / "bin/simulate"), "simulation.input"],
        cwd=work_dir,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return work_dir


def movie_models(path: Path) -> list[tuple[bool, np.ndarray]]:
    """Every movie model with a validity flag, in file order."""
    models: list[tuple[bool, np.ndarray]] = []
    coordinates: list[list[float]] | None = None
    valid, last_serial = True, 0
    for line in path.read_text().splitlines():
        if line.startswith("MODEL"):
            coordinates, valid, last_serial = [], True, 0
        elif line.startswith("ATOM") and coordinates is not None:
            if len(line.split()) == 1:
                continue
            token = line[6:11].strip()
            serial = int(token) if token.isdigit() else None
            if serial is None or serial <= last_serial:
                valid = False
                continue
            last_serial = serial
            try:
                coordinates.append(
                    [float(line[start:stop]) for start, stop in ((30, 38), (38, 46), (46, 54))]
                )
            except ValueError:
                valid = False
        elif line.startswith("ENDMDL") and coordinates is not None:
            models.append((valid, np.asarray(coordinates, dtype=np.float64).reshape(-1, 3)))
            coordinates = None
    return models


def production_prints(path: Path) -> list[dict[str, float]]:
    prints: list[dict[str, float]] = []
    current: dict[str, float] | None = None
    for line in path.read_text().splitlines():
        if CYCLE_RE.match(line):
            current = {}
            prints.append(current)
            continue
        if current is None:
            continue
        for key, pattern in (
            ("total_K", TOTAL_RE),
            ("host_adsorbate_K", HOST_RE),
            ("adsorbate_adsorbate_K", ADSORBATE_RE),
        ):
            match = pattern.match(line)
            if match and key not in current:
                current[key] = float(match.group(1))
        match = COUNT_RE.search(line)
        if match and "count" not in current:
            current["count"] = int(match.group(1))
    return [record for record in prints if "total_K" in record]


def align(models: list[tuple[bool, np.ndarray]], prints: list[dict]) -> int:
    """Offset of the first print into the movie that best matches molecule counts."""
    counts = np.asarray([len(model[1]) for model in models])
    printed = np.asarray([record.get("count", -1) for record in prints])
    best, best_score = 0, -1.0
    for offset in range(0, max(1, len(models) - len(printed) + 1)):
        overlap = min(len(printed), len(counts) - offset)
        score = float(np.mean(counts[offset : offset + overlap] == printed[:overlap]))
        if score > best_score:
            best, best_score = offset, score
    return best


@torch.no_grad()
def compare(energy_fn: MfiMethaneEnergy, work_dir: Path) -> dict:
    movie = next((work_dir / "Movies/System_0").glob("*component_methane_0.pdb"))
    output = next((work_dir / "Output/System_0").glob("*.data"))
    models = movie_models(movie)
    prints = production_prints(output)
    offset = align(models, prints)
    rows = []
    for index, record in enumerate(prints):
        if offset + index >= len(models):
            break
        valid, positions = models[offset + index]
        if not valid or len(positions) != record.get("count", len(positions)):
            continue
        framework, methane = energy_fn.per_methane_energies(torch.from_numpy(positions))
        rows.append(
            (
                len(positions),
                float(framework.sum()),
                float(0.5 * methane.sum()),
                record["host_adsorbate_K"],
                record["adsorbate_adsorbate_K"],
                record["total_K"],
            )
        )
    table = np.asarray(rows)
    count, host, adsorbate, raspa_host, raspa_adsorbate, raspa_total = table.T
    total = host + adsorbate
    error = total - raspa_total
    return {
        "movie_models": len(models),
        "production_prints": len(prints),
        "offset": offset,
        "compared_frames": len(rows),
        "mean_count": float(count.mean()),
        "mean_raspa_total_K": float(raspa_total.mean()),
        "host_mean_absolute_error_K": float(np.abs(host - raspa_host).mean()),
        "adsorbate_mean_absolute_error_K": float(np.abs(adsorbate - raspa_adsorbate).mean()),
        "total_mean_absolute_error_K": float(np.abs(error).mean()),
        "total_max_absolute_error_K": float(np.abs(error).max()),
        "total_max_relative_error": float(np.max(np.abs(error) / np.abs(raspa_total))),
        "total_mean_absolute_error_per_methane_K": float(
            np.mean(np.abs(error) / np.maximum(count, 1))
        ),
        "raspa_total_minus_components_max_K": float(
            np.abs(raspa_total - raspa_host - raspa_adsorbate).max()
        ),
    }


def main() -> None:
    args = parse_args()
    energy_fn = MfiMethaneEnergy.from_pdb(args.framework).double()
    report = {
        "initialization_cycles": args.initialization_cycles,
        "production_cycles": args.cycles,
        "movie_and_print_every": 1,
        "pdb_coordinate_decimals": 3,
        "pressures": {},
    }
    for pressure in args.pressures:
        work_dir = run_raspa(args.work_dir / f"p_{pressure:g}_bar", pressure, args)
        report["pressures"][f"{pressure:g}_bar"] = compare(energy_fn, work_dir)
        print(json.dumps(report["pressures"][f"{pressure:g}_bar"], indent=2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
