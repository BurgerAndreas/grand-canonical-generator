#!/usr/bin/env python3
"""Evaluate an MFI factorized checkpoint against held-out GCMC frames."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from grand_canonical_generator.checkpointing import config_for_checkpoint_inference

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from _sampling_utils import (  # noqa: E402
    build,
    load_checkpoint,
    register_resolvers,
)

from grand_canonical_generator.dataset.conditional.mfi_methane import (  # noqa: E402
    PRESSURE_HELDOUT_V2,
    MfiMethaneGCMCDataset,
    methane_beta_mu,
)

BOX = np.asarray([40.044, 39.798, 26.766], dtype=np.float64)
BOX_VOLUME = float(np.prod(BOX))
HELIUM_VOID_FRACTION = 0.29
ACCESSIBLE_VOLUME = HELIUM_VOID_FRACTION * BOX_VOLUME
CH4_CH4_OVERLAP_A = 3.0
CH4_O_OVERLAP_A = 2.7
PAIR_R_MAX_A = 10.0
RDF_BINS = 100
TRAIN_PRESSURES = set(PRESSURE_HELDOUT_V2["train"])
DEFAULT_REFERENCE_SPLIT_SCHEME = "pressure_heldout_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "data/grand_canonical_mfi_methane"
    )
    parser.add_argument("--reference-data-root", type=Path, default=None)
    parser.add_argument(
        "--source", choices=("uniform", "gaussian", "mog"), default="uniform"
    )
    parser.add_argument("--pressures", type=float, nargs="+", default=[50.0, 100.0])
    parser.add_argument("--n-graphs", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--density-bins", type=int, default=16)
    parser.add_argument("--occupancy-bins", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split-scheme",
        choices=("chain_v1", "pressure_heldout_v1", "pressure_heldout_v2"),
        default=None,
        help="Reference split scheme. The default uses all chains at held-out pressures.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Evaluation device. 'auto' uses CUDA when available.",
    )
    parser.add_argument("--override", action="append", default=[])
    return parser.parse_args()


def _move_batch(batch, device: torch.device):
    moved = []
    for item in batch:
        item = (
            item.to_inplace(device) if hasattr(item, "to_inplace") else item.to(device)
        )
        framework = getattr(item, "framework", None)
        if framework is not None:
            item.framework = (
                framework.to_inplace(device)
                if hasattr(framework, "to_inplace")
                else framework.to(device)
            )
        moved.append(item)
    return tuple(moved)


def _set_state(batch, pressure_bar: float) -> None:
    beta_mu = methane_beta_mu(pressure_bar)
    for graph in batch:
        if hasattr(graph, "chemical_potential"):
            graph.chemical_potential.fill_(beta_mu)
        if hasattr(graph, "state_condition"):
            graph.state_condition[:, 0].fill_(math.log(pressure_bar))
            graph.state_condition[:, 1].zero_()
        if hasattr(graph, "pressure_bar"):
            graph.pressure_bar.fill_(pressure_bar)
        if hasattr(graph, "temperature_K"):
            graph.temperature_K.fill_(298.0)


def _reference_split(pressure_bar: float) -> str | None:
    if pressure_bar in TRAIN_PRESSURES:
        return "train"
    if pressure_bar == 50.0:
        return "val"
    if pressure_bar == 100.0:
        return "test"
    return None


def reference_frames(
    root: Path,
    pressure_bar: float,
    split_scheme: str = DEFAULT_REFERENCE_SPLIT_SCHEME,
) -> list[np.ndarray]:
    """Read the selected reference frames for one pressure in bar."""
    split = _reference_split(pressure_bar)
    if split is None:
        with np.load(root / "mfi_methane_gcmc.npz") as archive:
            positions = archive["positions"]
            offsets = archive["offsets"]
        frames = []
        with (root / "frames.csv").open(newline="") as handle:
            import csv

            for row in csv.DictReader(handle):
                if float(row["pressure_bar"]) != pressure_bar:
                    continue
                for index in range(int(row["frame_start"]), int(row["frame_stop"])):
                    frames.append(
                        np.asarray(
                            positions[offsets[index] : offsets[index + 1]],
                            dtype=np.float64,
                        )
                    )
        return frames
    dataset = MfiMethaneGCMCDataset(
        root,
        split=split,
        split_scheme=split_scheme,
    )
    frames = []
    for index in range(len(dataset)):
        frame = dataset[index]
        if float(frame["pressure_bar"]) == pressure_bar:
            frames.append(np.asarray(frame["positions"], dtype=np.float64))
    return frames


@torch.inference_mode()
def generate_frames(
    module,
    loader,
    pressure_bar: float,
    n_graphs: int,
    seed: int,
) -> list[np.ndarray]:
    pl.seed_everything(seed, workers=True)
    generated_frames: list[np.ndarray] = []
    device = next(module.parameters()).device
    while len(generated_frames) < n_graphs:
        for batch_idx, batch in enumerate(loader):
            batch = _move_batch(batch, device)
            _set_state(batch, pressure_bar)
            generated = module.sample(batch, batch_idx, return_traj=False)
            for graph_index in range(generated.num_graphs):
                positions = generated.x[generated.batch == graph_index]
                # The public sampler returns physical, centered coordinates.
                positions = torch.remainder(
                    positions + positions.new_tensor(BOX) / 2,
                    positions.new_tensor(BOX),
                )
                generated_frames.append(positions.detach().cpu().numpy())
                if len(generated_frames) >= n_graphs:
                    break
            if len(generated_frames) >= n_graphs:
                break
    return generated_frames


def minimum_image(delta: np.ndarray) -> np.ndarray:
    return delta - BOX * np.rint(delta / BOX)


def count_tv(generated: np.ndarray, reference: np.ndarray) -> float:
    max_count = int(max(generated.max(initial=0), reference.max(initial=0)))
    generated_hist = np.bincount(generated, minlength=max_count + 1)
    reference_hist = np.bincount(reference, minlength=max_count + 1)
    return float(
        0.5
        * np.abs(
            generated_hist / generated_hist.sum()
            - reference_hist / reference_hist.sum()
        ).sum()
    )


def read_framework(root: Path) -> tuple[np.ndarray, np.ndarray]:
    coordinates, atom_types = [], []
    for line in (root / "framework.pdb").read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        fields = line.split()
        coordinates.append([float(value) for value in fields[4:7]])
        atom_types.append(fields[2])
    return np.asarray(coordinates, dtype=np.float64), np.asarray(atom_types)


def pair_distances(positions: np.ndarray) -> np.ndarray:
    n = len(positions)
    if n < 2:
        return np.empty(0, dtype=np.float64)
    delta = minimum_image(positions[:, None, :] - positions[None, :, :])
    return np.linalg.norm(delta, axis=-1)[np.triu_indices(n, k=1)]


def methane_host_min_distances(
    positions: np.ndarray, host: np.ndarray, chunk: int = 256
) -> np.ndarray:
    if len(positions) == 0 or len(host) == 0:
        return np.empty(0, dtype=np.float64)
    minima = np.full(len(positions), np.inf, dtype=np.float64)
    for start in range(0, len(host), chunk):
        delta = minimum_image(
            positions[:, None, :] - host[None, start : start + chunk, :]
        )
        minima = np.minimum(minima, np.linalg.norm(delta, axis=-1).min(axis=1))
    return minima


def rdf_from_pair_counts(
    pair_hist: np.ndarray, pair_norm: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    return np.divide(
        pair_hist,
        pair_norm,
        out=np.zeros_like(pair_hist),
        where=pair_norm > 0,
    )


def accumulate_pair_geometry(
    frames: list[np.ndarray],
    edges: np.ndarray,
    volume: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pair_hist = np.zeros(len(edges) - 1, dtype=np.float64)
    rmin = np.full(len(frames), np.inf, dtype=np.float64)
    overlap_pairs = 0.0
    total_pairs = 0.0
    overlap_molecules = 0.0
    total_molecules = 0.0
    overlap_pair_counts = np.zeros(len(frames), dtype=np.float64)
    overlap_molecule_counts = np.zeros(len(frames), dtype=np.float64)
    shell_volume = (4.0 * np.pi / 3.0) * (edges[1:] ** 3 - edges[:-1] ** 3)
    pair_norm = np.zeros_like(pair_hist)
    for index, positions in enumerate(frames):
        distances = pair_distances(positions)
        n = len(positions)
        total_molecules += n
        if n < 2:
            continue
        pair_hist += np.histogram(distances, bins=edges)[0]
        pair_norm += (n * (n - 1) / 2.0) * shell_volume / volume
        rmin[index] = float(distances.min())
        overlap = distances < CH4_CH4_OVERLAP_A
        overlap_pairs += float(overlap.sum())
        total_pairs += float(distances.size)
        overlap_pair_counts[index] = float(overlap.sum())
        neighbor_hit = np.zeros(n, dtype=bool)
        row, col = np.triu_indices(n, k=1)
        neighbor_hit[row[overlap]] = True
        neighbor_hit[col[overlap]] = True
        overlap_molecules += float(neighbor_hit.sum())
        overlap_molecule_counts[index] = float(neighbor_hit.sum())
    return (
        pair_hist,
        pair_norm,
        rmin,
        np.asarray([overlap_pairs, total_pairs, overlap_molecules, total_molecules]),
        overlap_pair_counts,
        overlap_molecule_counts,
    )


def host_min_distance_stats(
    frames: list[np.ndarray], host: np.ndarray, cutoff: float
) -> tuple[np.ndarray, float, float, np.ndarray]:
    rmin = np.full(len(frames), np.inf, dtype=np.float64)
    overlap_molecules = 0.0
    total_molecules = 0.0
    overlap_counts = np.zeros(len(frames), dtype=np.float64)
    for index, positions in enumerate(frames):
        minima = methane_host_min_distances(positions, host)
        total_molecules += len(minima)
        if len(minima) == 0:
            continue
        rmin[index] = float(minima.min())
        overlap_count = int((minima < cutoff).sum())
        overlap_counts[index] = overlap_count
        overlap_molecules += float(overlap_count)
    overlap_rate = (
        overlap_molecules / total_molecules if total_molecules else float("nan")
    )
    frame_rate = float(np.mean(np.isfinite(rmin) & (rmin < cutoff))) if len(rmin) else float("nan")
    return rmin, frame_rate, overlap_rate, overlap_counts


def histogram_tv(generated: np.ndarray, reference: np.ndarray) -> float:
    total_g = generated.sum()
    total_r = reference.sum()
    if total_g <= 0 or total_r <= 0:
        return float("nan")
    return float(0.5 * np.abs(generated / total_g - reference / total_r).sum())


def per_frame_summary(values: np.ndarray) -> dict[str, float]:
    """Summarize overlap counts across all generated or reference frames."""
    return {
        "mean": float(values.mean()) if values.size else float("nan"),
        "median": float(np.median(values)) if values.size else float("nan"),
    }


def wasserstein_1(generated: np.ndarray, reference: np.ndarray) -> float:
    quantiles = np.linspace(0.0, 1.0, min(len(generated), len(reference), 2048))
    return float(
        np.mean(
            np.abs(
                np.quantile(generated, quantiles) - np.quantile(reference, quantiles)
            )
        )
    )


def density(frames: list[np.ndarray], bins: int) -> np.ndarray:
    result = np.zeros((bins, bins, bins), dtype=np.float64)
    for positions in frames:
        indices = np.floor(np.remainder(positions, BOX) / BOX * bins).astype(int)
        if len(indices):
            np.add.at(result, tuple(np.minimum(indices, bins - 1).T), 1)
    return result / max(result.sum(), 1.0)


def pack_frames(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(frames) + 1, dtype=np.int64)
    if frames:
        offsets[1:] = np.cumsum([len(frame) for frame in frames])
    positions = (
        np.concatenate(frames, axis=0)
        if offsets[-1]
        else np.empty((0, 3), dtype=np.float64)
    )
    return positions, offsets


def score_state(
    generated: list[np.ndarray],
    reference: list[np.ndarray],
    bins: int,
    occupancy_bins: int,
    oxygen_positions: np.ndarray,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    generated_counts = np.asarray([len(frame) for frame in generated], dtype=np.int64)
    reference_counts = np.asarray([len(frame) for frame in reference], dtype=np.int64)
    generated_density = density(generated, bins)
    reference_density = density(reference, bins)
    generated_occupancy = density(generated, occupancy_bins)
    reference_occupancy = density(reference, occupancy_bins)
    generated_positions, generated_offsets = pack_frames(generated)
    reference_positions, reference_offsets = pack_frames(reference)
    has_reference = len(reference) > 0
    edges = np.linspace(0.0, PAIR_R_MAX_A, RDF_BINS + 1)
    radius = 0.5 * (edges[1:] + edges[:-1])
    (
        gen_hist,
        gen_norm,
        gen_rmin,
        gen_overlap,
        gen_overlap_pairs_per_frame,
        gen_overlap_molecules_per_frame,
    ) = accumulate_pair_geometry(
        generated, edges, BOX_VOLUME
    )
    (
        ref_hist,
        ref_norm,
        ref_rmin,
        ref_overlap,
        ref_overlap_pairs_per_frame,
        ref_overlap_molecules_per_frame,
    ) = accumulate_pair_geometry(
        reference, edges, BOX_VOLUME
    )
    gen_rdf = rdf_from_pair_counts(gen_hist, gen_norm, edges)
    ref_rdf = rdf_from_pair_counts(ref_hist, ref_norm, edges)
    gen_rdf_acc = gen_rdf / HELIUM_VOID_FRACTION
    ref_rdf_acc = ref_rdf / HELIUM_VOID_FRACTION
    (
        gen_host_rmin,
        gen_host_frame,
        gen_host_mol,
        gen_host_overlap_molecules_per_frame,
    ) = host_min_distance_stats(
        generated, oxygen_positions, CH4_O_OVERLAP_A
    )
    (
        ref_host_rmin,
        ref_host_frame,
        ref_host_mol,
        ref_host_overlap_molecules_per_frame,
    ) = host_min_distance_stats(
        reference, oxygen_positions, CH4_O_OVERLAP_A
    )
    pore_support = reference_occupancy > 0
    generated_pore_occupancy = (
        float(generated_occupancy[pore_support].sum()) if has_reference else float("nan")
    )
    metrics = {
        "generated_frames": len(generated),
        "reference_frames": len(reference),
        "generated_mean_count": float(generated_counts.mean()),
        "reference_mean_count": (
            float(reference_counts.mean()) if has_reference else float("nan")
        ),
        "loading_absolute_error": (
            float(abs(generated_counts.mean() - reference_counts.mean()))
            if has_reference
            else float("nan")
        ),
        "count_tv": (
            count_tv(generated_counts, reference_counts)
            if has_reference
            else float("nan")
        ),
        "spatial_density_tv": (
            float(0.5 * np.abs(generated_density - reference_density).sum())
            if has_reference
            else float("nan")
        ),
        "occupancy_tv": (
            float(0.5 * np.abs(generated_occupancy - reference_occupancy).sum())
            if has_reference
            else float("nan")
        ),
        "occupancy_bins": occupancy_bins,
        "generated_pore_occupancy": generated_pore_occupancy,
        "generated_wall_leakage": (
            1.0 - generated_pore_occupancy
            if has_reference and np.isfinite(generated_pore_occupancy)
            else float("nan")
        ),
        "pair_distance_tv": (
            histogram_tv(gen_hist, ref_hist) if has_reference else float("nan")
        ),
        "mean_absolute_rdf_error": (
            float(np.mean(np.abs(gen_rdf - ref_rdf))) if has_reference else float("nan")
        ),
        "mean_absolute_accessible_rdf_error": (
            float(np.mean(np.abs(gen_rdf_acc - ref_rdf_acc)))
            if has_reference
            else float("nan")
        ),
        "ch4_ch4_overlap_A": CH4_CH4_OVERLAP_A,
        "ch4_o_overlap_A": CH4_O_OVERLAP_A,
        "generated_ch4_ch4_frame_overlap_rate": float(
            np.mean(np.isfinite(gen_rmin) & (gen_rmin < CH4_CH4_OVERLAP_A))
        ),
        "generated_ch4_ch4_pair_overlap_rate": (
            float(gen_overlap[0] / gen_overlap[1]) if gen_overlap[1] else float("nan")
        ),
        "generated_ch4_ch4_molecule_overlap_rate": (
            float(gen_overlap[2] / gen_overlap[3]) if gen_overlap[3] else float("nan")
        ),
        "generated_ch4_ch4_overlapping_pairs_per_frame": per_frame_summary(
            gen_overlap_pairs_per_frame
        ),
        "generated_ch4_ch4_overlapping_molecules_per_frame": per_frame_summary(
            gen_overlap_molecules_per_frame
        ),
        "reference_ch4_ch4_frame_overlap_rate": (
            float(np.mean(np.isfinite(ref_rmin) & (ref_rmin < CH4_CH4_OVERLAP_A)))
            if has_reference
            else float("nan")
        ),
        "reference_ch4_ch4_pair_overlap_rate": (
            float(ref_overlap[0] / ref_overlap[1])
            if has_reference and ref_overlap[1]
            else float("nan")
        ),
        "reference_ch4_ch4_overlapping_pairs_per_frame": per_frame_summary(
            ref_overlap_pairs_per_frame
        ),
        "reference_ch4_ch4_overlapping_molecules_per_frame": per_frame_summary(
            ref_overlap_molecules_per_frame
        ),
        "generated_ch4_o_frame_overlap_rate": gen_host_frame,
        "generated_ch4_o_molecule_overlap_rate": gen_host_mol,
        "generated_ch4_framework_overlapping_molecules_per_frame": per_frame_summary(
            gen_host_overlap_molecules_per_frame
        ),
        "reference_ch4_o_frame_overlap_rate": ref_host_frame if has_reference else float("nan"),
        "reference_ch4_o_molecule_overlap_rate": (
            ref_host_mol if has_reference else float("nan")
        ),
        "reference_ch4_framework_overlapping_molecules_per_frame": per_frame_summary(
            ref_host_overlap_molecules_per_frame
        ),
        "generated_median_ch4_ch4_rmin_A": (
            float(np.median(gen_rmin[np.isfinite(gen_rmin)]))
            if np.isfinite(gen_rmin).any()
            else float("nan")
        ),
        "reference_median_ch4_ch4_rmin_A": (
            float(np.median(ref_rmin[np.isfinite(ref_rmin)]))
            if has_reference and np.isfinite(ref_rmin).any()
            else float("nan")
        ),
    }
    arrays = {
        "generated_counts": generated_counts,
        "reference_counts": reference_counts,
        "generated_density": generated_density,
        "reference_density": reference_density,
        "generated_occupancy": generated_occupancy,
        "reference_occupancy": reference_occupancy,
        "generated_positions_A": generated_positions,
        "generated_offsets": generated_offsets,
        "reference_positions_A": reference_positions,
        "reference_offsets": reference_offsets,
        "rdf_radius_A": radius,
        "rdf_generated": gen_rdf,
        "rdf_reference": ref_rdf,
        "rdf_accessible_generated": gen_rdf_acc,
        "rdf_accessible_reference": ref_rdf_acc,
        "pair_hist_edges_A": edges,
        "pair_hist_generated": gen_hist,
        "pair_hist_reference": ref_hist,
        "rmin_ch4_ch4_generated_A": gen_rmin,
        "rmin_ch4_ch4_reference_A": ref_rmin,
        "rmin_ch4_o_generated_A": gen_host_rmin,
        "rmin_ch4_o_reference_A": ref_host_rmin,
    }
    return metrics, arrays


def main() -> None:
    args = parse_args()
    register_resolvers()
    sampling_overrides = [
        f"seed={args.seed}",
        f"data.root_path={args.data_root.resolve().as_posix()}",
        f"data.prior_coordinate_family={args.source}",
        "model.module.use_ema_for_eval=false",
        *args.override,
    ]
    cfg, config_source = config_for_checkpoint_inference(
        args.checkpoint,
        sampling_overrides=sampling_overrides,
    )
    if args.split_scheme is not None:
        cfg.data.split_scheme = args.split_scheme
    print(f"Using {config_source} checkpoint configuration")
    module, original_loader, _ = build(cfg)
    load_checkpoint(module, args.checkpoint)
    module.integrator.num_integration_steps = args.steps
    module.integrator.use_minimum_image_position_update = True
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    module.eval().to(device)
    loader = DataLoader(
        original_loader.dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=original_loader.collate_fn,
        drop_last=True,
    )

    reference_split_scheme = args.split_scheme or DEFAULT_REFERENCE_SPLIT_SCHEME
    report = {
        "reference_split_scheme": reference_split_scheme,
        "checkpoint": args.checkpoint.name,
        "source": args.source,
        "integration_steps": args.steps,
        "device": str(device),
        "temperature_K": 298.0,
        "states": {},
        "energy_note": "Disabled for MFI: the available estimate is not RASPA-compatible.",
        "helium_void_fraction": HELIUM_VOID_FRACTION,
        "ch4_ch4_overlap_A": CH4_CH4_OVERLAP_A,
        "ch4_o_overlap_A": CH4_O_OVERLAP_A,
        "occupancy_bins": args.occupancy_bins,
        "samples_archive": str(args.output.with_suffix(".npz")),
    }
    arrays = {}
    reference_root = args.reference_data_root or args.data_root
    framework_positions, framework_types = read_framework(reference_root)
    oxygen_positions = framework_positions[framework_types == "O"]
    for state_index, pressure in enumerate(args.pressures):
        reference = reference_frames(reference_root, pressure, reference_split_scheme)
        generated = generate_frames(
            module,
            loader,
            pressure,
            args.n_graphs,
            args.seed + state_index,
        )
        metrics, state_arrays = score_state(
            generated,
            reference,
            args.density_bins,
            args.occupancy_bins,
            oxygen_positions,
        )
        key = f"{pressure:g}_bar"
        report["states"][key] = metrics
        arrays.update({f"{key}_{name}": value for name, value in state_arrays.items()})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
