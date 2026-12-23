#!/usr/bin/env python3
"""Generate and materialize the rigid silicalite-1 methane GCMC dataset.

The reference engine is RASPA2's bundled ``MFI_SI`` example:

* rigid all-silica MFI, 2 x 2 x 2 unit cells;
* single-site methane with the RASPA ExampleZeolitesForceField;
* 298 K and pressure-controlled GCMC.

``run`` creates one independent RASPA run for one pressure/chain.  The Slurm
launcher maps array indices to these independent runs.  ``materialize`` reads
RASPA's methane PDB movie files and writes a compact NumPy archive containing
variable-size configurations, counts, offsets, and state-point metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(
    os.environ.get("GRAND_CANONICAL_GENERATOR_REPO_ROOT")
    or os.environ.get("SLURM_SUBMIT_DIR")
    or Path(__file__).resolve().parents[3]
).resolve()
DATA = ROOT / "data/grand_canonical_mfi_methane_small"
RASPA_INSTALL = Path(
    os.environ.get("RASPA2_INSTALL", ROOT / "data/software/raspa2-install")
)
RASPA_SOURCE = Path(
    os.environ.get("RASPA2_SOURCE", ROOT / "data/software/RASPA2")
)
PRESSURES_BAR = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 50.0, 70.0, 100.0)
PRESSURE_DIR_RE = re.compile(r"^p_(.+)_bar$")
TEMPERATURE_K = 298.0
BOX_ANGSTROM = np.array([40.044, 39.798, 26.766], dtype=np.float32)
COLLECTIONS = {
    "v1": {
        "collection": "v1",
        "production_cycles": 25000,
        "initialization_cycles": 5000,
        "movie_every": 500,
        "target_production_frames": 50,
        "chains_per_pressure": 6,
        "split_chain_ids": {"train": [0, 1], "val": [0, 1], "test": [0, 1]},
    },
    "ml_v2": {
        "collection": "ml_v2",
        "production_cycles": 250000,
        "initialization_cycles": 5000,
        "movie_every": 500,
        "target_production_frames": 500,
        "chains_per_pressure": 16,
        "split_chain_ids": {
            "train": list(range(12)),
            "val": [12, 13],
            "test": [14, 15],
        },
    },
}


def protocol(collection: dict | None = None) -> dict:
    revision = "unknown"
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(RASPA_SOURCE), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    payload = {
        "schema_version": 1,
        "system": "rigid_silicalite_1_methane_gcmc",
        "framework": "MFI_SI",
        "framework_source": "RASPA2 bundled structures/zeolites/cif/MFI_SI.cif",
        "unit_cells": [2, 2, 2],
        "adsorbate": "methane",
        "molecule_definition": "RASPA2 ExampleDefinitions/methane.def",
        "forcefield": "ExampleZeolitesForceField",
        "temperature_K": TEMPERATURE_K,
        "pressures_bar": list(PRESSURES_BAR),
        "box_lengths_A": BOX_ANGSTROM.tolist(),
        "coordinate_units": "angstrom",
        "gcmc_engine": "RASPA2",
        "raspa_source_revision": revision,
        "raspa_install": "local RASPA2 build (not distributed)",
    }
    if collection:
        payload.update(collection)
    return payload


def write_protocol(data_root: Path, collection: dict | None = None) -> None:
    data_root.mkdir(parents=True, exist_ok=True)
    (data_root / "protocol.json").write_text(
        json.dumps(protocol(collection), indent=2) + "\n"
    )


def run_dir(data_root: Path, split: str, pressure_bar: float, chain: int) -> Path:
    pressure = f"{pressure_bar:g}".replace(".", "p")
    return data_root / "runs" / split / f"p_{pressure}_bar" / f"chain_{chain}"


def pressure_from_run_dir_name(name: str) -> float | None:
    match = PRESSURE_DIR_RE.fullmatch(name)
    if match is None:
        return None
    return float(match.group(1).replace("p", "."))


def _pressures_match(left: float, right: float) -> bool:
    return abs(left - right) <= 1e-9 * max(1.0, abs(left), abs(right))


def iter_completed_run_dirs(
    data_root: Path,
    splits: list[str],
    chain_ids: set[int] | None,
) -> list[tuple[str, float, int, Path]]:
    found: list[tuple[str, float, int, Path]] = []
    for split in splits:
        split_dir = data_root / "runs" / split
        if not split_dir.is_dir():
            continue
        for pressure_dir in sorted(split_dir.iterdir()):
            if not pressure_dir.is_dir():
                continue
            pressure = pressure_from_run_dir_name(pressure_dir.name)
            if pressure is None:
                continue
            for chain_dir in sorted(pressure_dir.iterdir()):
                if not chain_dir.is_dir() or not chain_dir.name.startswith("chain_"):
                    continue
                try:
                    chain = int(chain_dir.name.removeprefix("chain_"))
                except ValueError:
                    continue
                if chain_ids is not None and chain not in chain_ids:
                    continue
                if not (chain_dir / "metadata.json").is_file():
                    continue
                if not (chain_dir / "COMPLETE").is_file():
                    continue
                found.append((split, pressure, chain, chain_dir))
    return found


def portable_run_dir(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def input_text(
    pressure_bar: float,
    seed_hint: int,
    cycles: int,
    init_cycles: int,
    movie_every: int,
    *,
    continue_after_crash: bool = False,
    write_binary_restart_every: int = 0,
) -> str:
    if continue_after_crash:
        return "ContinueAfterCrash yes\n"
    pressure_pa = pressure_bar * 100000.0
    restart_line = (
        f"WriteBinaryRestartFileEvery  {write_binary_restart_every}\n"
        if write_binary_restart_every > 0
        else ""
    )
    return f"""SimulationType                MonteCarlo
RandomSeed                   {seed_hint}
NumberOfCycles                {cycles}
NumberOfInitializationCycles  {init_cycles}
PrintEvery                    {max(movie_every, 100)}
{restart_line}

Forcefield                    ExampleZeolitesForceField
CutOffVDW                     12.0
RemoveAtomNumberCodeFromLabel yes

Framework 0
FrameworkName MFI_SI
UnitCells 2 2 2
HeliumVoidFraction 0.29
ExternalTemperature {TEMPERATURE_K:.1f}
ExternalPressure {pressure_pa:.3f} {pressure_pa:.3f}

Movies yes
WriteMoviesEvery {movie_every}
ComputeNumberOfMoleculesHistogram yes
WriteNumberOfMoleculesHistogramEvery {movie_every}
NumberOfMoleculesHistogramSize 600
NumberOfMoleculesRange 300

ComputeEnergyHistogram yes
WriteEnergyHistogramEvery {movie_every}
EnergyHistogramSize 400
EnergyHistogramLowerLimit -110000
EnergyHistogramUpperLimit -20000

Component 0 MoleculeName             methane
            MoleculeDefinition       ExampleDefinitions
            TranslationProbability   0.5
            ReinsertionProbability   0.5
            SwapProbability          1.0
            CreateNumberOfMolecules  0

"""


def write_run_input(args: argparse.Namespace) -> Path:
    data_root = Path(args.data_root)
    write_protocol(data_root, COLLECTIONS.get(args.collection))
    out = run_dir(data_root, args.split, args.pressure_bar, args.chain)
    out.mkdir(parents=True, exist_ok=True)
    continue_after_crash = (
        args.write_binary_restart_every > 0
        and (out / "CrashRestart/binary_restart.dat").is_file()
    )
    input_path = out / "simulation.input"
    input_path.write_text(
        input_text(
            args.pressure_bar,
            args.seed,
            args.cycles,
            args.initialization_cycles,
            args.movie_every,
            continue_after_crash=continue_after_crash,
            write_binary_restart_every=args.write_binary_restart_every,
        )
    )
    metadata = {
        "schema_version": 1,
        "split": args.split,
        "pressure_bar": args.pressure_bar,
        "temperature_K": TEMPERATURE_K,
        "chain": args.chain,
        "seed_hint": args.seed,
        "cycles": args.cycles,
        "initialization_cycles": args.initialization_cycles,
        "movie_every": args.movie_every,
        "write_binary_restart_every": args.write_binary_restart_every,
        "continued_after_crash": continue_after_crash,
        # RASPA writes movie snapshots only during production cycles.
        "production_movie_start": 0,
        "protocol": "protocol.json",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return input_path


def run(args: argparse.Namespace) -> None:
    input_path = write_run_input(args)
    if not args.execute:
        print(input_path)
        return
    simulate = RASPA_INSTALL / "bin/simulate"
    if not simulate.is_file():
        raise SystemExit(
            f"RASPA binary not found: {simulate}; run the bootstrap instructions"
        )
    env = os.environ.copy()
    env["RASPA_DIR"] = str(RASPA_INSTALL)
    env["LD_LIBRARY_PATH"] = f"{RASPA_INSTALL / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    stderr_path = input_path.parent / "raspa.stderr.log"
    stderr_mode = "a" if "ContinueAfterCrash yes" in input_path.read_text() else "w"
    with input_path.open() as handle, stderr_path.open(stderr_mode) as stderr:
        completed = subprocess.run(
            [str(simulate), "simulation.input"],
            cwd=input_path.parent,
            stdin=handle,
            stderr=stderr,
            env=env,
            check=False,
        )
    if completed.returncode:
        sys.stderr.write(stderr_path.read_text(errors="replace"))
        completed.check_returncode()
    (input_path.parent / "COMPLETE").write_text("\n")
    print(input_path.parent)


def _pdb_atom_serial(line: str) -> int | None:
    token = line[6:11].strip() if len(line) >= 11 else ""
    if not token.isdigit():
        return None
    return int(token)


def iter_pdb_models(path: Path):
    model: list[list[float]] | None = None
    invalid = False
    last_serial = 0
    with path.open() as handle:
        for line in handle:
            if line.startswith("MODEL"):
                model = []
                invalid = False
                last_serial = 0
            elif line.startswith("ATOM") and model is not None:
                fields = line.split()
                # RASPA emits a bare ``ATOM`` line for an empty configuration.
                # Keep the model as a valid zero-molecule frame.
                if len(fields) == 1:
                    continue
                serial = _pdb_atom_serial(line)
                # A decreasing serial means RASPA glued the next snapshot onto
                # this MODEL without ENDMDL. The merged geometry is not a GCMC
                # sample; drop the whole model.
                if serial is None or serial <= last_serial:
                    invalid = True
                    continue
                last_serial = serial
                # RASPA writes standard PDB columns 31--54. Splitting on
                # whitespace is unsafe: a small number of legacy RASPA movie
                # lines are truncated/corrupted and can concatenate y/z or
                # expose the 90-degree CRYST1 values as apparent coordinates.
                try:
                    coordinate = [
                        float(line[start:stop])
                        for start, stop in ((30, 38), (38, 46), (46, 54))
                    ]
                except ValueError:
                    invalid = True
                    continue
                model.append(coordinate)
            elif line.startswith("ENDMDL") and model is not None:
                # One malformed atom makes the count and geometry of the whole
                # frame unknowable. Drop that frame rather than silently
                # training on a partial configuration.
                if not invalid:
                    yield np.asarray(model, dtype=np.float32).reshape(-1, 3)
                model = None


def find_movie(run_path: Path) -> Path:
    movies = sorted((run_path / "Movies" / "System_0").glob("*component_methane_0.pdb"))
    if len(movies) != 1:
        raise FileNotFoundError(
            f"expected one methane movie in {run_path}, found {movies}"
        )
    return movies[0]


def materialize(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root)
    collection = COLLECTIONS.get(args.collection)
    write_protocol(data_root, collection)
    records: list[dict] = []
    all_positions: list[np.ndarray] = []
    all_counts: list[int] = []
    all_offsets = [0]
    frames_by_pressure: Counter[float] = Counter()
    chain_ids: set[int] | None = None
    if collection is not None:
        chain_ids = {
            chain
            for chains in collection["split_chain_ids"].values()
            for chain in chains
        }
    elif args.chains is not None:
        chain_ids = set(range(args.chains))
    runs = iter_completed_run_dirs(data_root, args.splits, chain_ids)
    if args.pressures is not None:
        requested = [float(pressure) for pressure in args.pressures]
        present = {pressure for _, pressure, _, _ in runs}
        missing = [
            pressure
            for pressure in requested
            if not any(_pressures_match(pressure, found) for found in present)
        ]
        if missing:
            raise SystemExit(f"no completed runs for pressures {missing}")
        extra = sorted(
            pressure
            for pressure in present
            if not any(_pressures_match(pressure, found) for found in requested)
        )
        if extra:
            print(
                json.dumps({"including_additional_completed_pressures_bar": extra})
            )
    for split, pressure, chain, path in runs:
        meta = json.loads((path / "metadata.json").read_text())
        models = list(iter_pdb_models(find_movie(path)))
        start = int(meta["production_movie_start"])
        models = models[start:]
        first_frame = len(all_counts)
        for model in models:
            all_positions.append(model)
            count = int(model.shape[0])
            all_counts.append(count)
            all_offsets.append(all_offsets[-1] + count)
        frames_by_pressure[pressure] += len(models)
        records.append(
            {
                "split": split,
                "pressure_bar": pressure,
                "chain": chain,
                "frames": len(models),
                "frame_start": first_frame,
                "frame_stop": len(all_counts),
                # Portable repository-relative provenance. Never place
                # a cluster mount, account, or user path in the archive.
                "run_dir": portable_run_dir(path),
            }
        )
    if not records:
        raise SystemExit("no completed runs found; run the Slurm array first")
    actual_pressures = sorted(frames_by_pressure)
    protocol_payload = protocol(collection)
    protocol_payload["pressures_bar"] = actual_pressures
    (data_root / "protocol.json").write_text(
        json.dumps(protocol_payload, indent=2) + "\n"
    )
    positions = (
        np.concatenate(all_positions, axis=0)
        if all_positions
        else np.zeros((0, 3), dtype=np.float32)
    )
    # RASPA movie PDB frames are periodic and can land slightly outside
    # [0, L] because of wrapping, truncation, or exact-boundary hits.
    positions = np.mod(positions, BOX_ANGSTROM)
    np.savez_compressed(
        data_root / "mfi_methane_gcmc.npz",
        positions=positions,
        counts=np.asarray(all_counts, dtype=np.int32),
        offsets=np.asarray(all_offsets, dtype=np.int64),
        box_lengths_A=BOX_ANGSTROM,
    )
    (data_root / "framework.pdb").write_bytes(
        (
            run_dir(
                data_root,
                records[0]["split"],
                records[0]["pressure_bar"],
                records[0]["chain"],
            )
            / "Movies/System_0/Framework_final.pdb"
        ).read_bytes()
    )
    with (data_root / "frames.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    frames_by_pressure_bar = {
        f"{pressure:g}": int(count)
        for pressure, count in sorted(frames_by_pressure.items())
    }
    chains_by_pressure_bar = {
        f"{pressure:g}": int(
            sum(
                1
                for record in records
                if _pressures_match(record["pressure_bar"], pressure)
            )
        )
        for pressure in actual_pressures
    }
    (data_root / "dataset_metadata.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol": protocol_payload,
                "splits": args.splits,
                "chains_requested": args.chains,
                "completed_state_points": len(records),
                "total_frames": len(all_counts),
                "frames_by_pressure_bar": frames_by_pressure_bar,
                "chains_by_pressure_bar": chains_by_pressure_bar,
                "archive": "mfi_methane_gcmc.npz",
                "positions_layout": (
                    "concatenate positions[offsets[i]:offsets[i+1]] per frame"
                ),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "state_points": len(records),
                "frames": len(all_counts),
                "frames_by_pressure_bar": frames_by_pressure_bar,
                "chains_by_pressure_bar": chains_by_pressure_bar,
                "archive": str(data_root / "mfi_methane_gcmc.npz"),
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    run_parser.add_argument("--pressure-bar", type=float, required=True)
    run_parser.add_argument("--chain", type=int, required=True)
    run_parser.add_argument("--seed", type=int, required=True)
    run_parser.add_argument("--cycles", type=int, default=25000)
    run_parser.add_argument("--initialization-cycles", type=int, default=5000)
    run_parser.add_argument("--movie-every", type=int, default=500)
    run_parser.add_argument("--write-binary-restart-every", type=int, default=0)
    run_parser.add_argument("--data-root", type=Path, default=DATA)
    run_parser.add_argument("--collection", choices=sorted(COLLECTIONS), default="v1")
    run_parser.add_argument("--execute", action="store_true")
    run_parser.set_defaults(func=run)
    collect_parser = sub.add_parser("materialize")
    collect_parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    collect_parser.add_argument("--chains", type=int, default=2)
    collect_parser.add_argument(
        "--pressures",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Require these pressures to be complete. Every completed run at "
            "data-root is still included, so a later probe cannot overwrite "
            "an earlier archive."
        ),
    )
    collect_parser.add_argument("--data-root", type=Path, default=DATA)
    collect_parser.add_argument(
        "--collection", choices=sorted(COLLECTIONS), default="v1"
    )
    collect_parser.set_defaults(func=materialize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
