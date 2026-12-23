"""Materialize and validate the standard periodic ideal-gas datasets."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch

from grand_canonical_generator.dataset.unconditional.ideal_gas import poisson_pmf


ROOT = Path(
    os.environ.get("GRAND_CANONICAL_GENERATOR_REPO_ROOT")
    or os.environ.get("SLURM_SUBMIT_DIR")
    or Path(__file__).resolve().parents[3]
).resolve()
ARCHIVE_ROOT = ROOT / "data/grand_canonical_ideal_gas/materialized"
SPLIT_SIZES = {"train": 65_536, "val": 4_096, "test": 131_072}
SPLIT_OFFSETS = {"train": 0, "val": 10_000_000, "test": 20_000_000}
STATES = ((1.0, 16), (4.0, 16), (8.0, 24))
BASE_SEED = 20260720
BOX = math.sqrt(12.0)


def materialize(
    activity: float, max_particles: int, split: str, num_samples: int
) -> tuple[Path, dict]:
    output_dir = (
        ARCHIVE_ROOT / f"lambda_{activity:g}" / f"max_{max_particles}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{split}.pt"
    generator = torch.Generator().manual_seed(BASE_SEED + SPLIT_OFFSETS[split])
    exact = poisson_pmf(activity, max_particles)
    counts = torch.multinomial(
        exact, num_samples, replacement=True, generator=generator
    ).to(torch.int16)
    offsets = torch.zeros(num_samples + 1, dtype=torch.int64)
    offsets[1:] = counts.to(torch.int64).cumsum(0)
    positions = (
        torch.rand(int(offsets[-1]), 3, generator=generator) - 0.5
    ) * BOX
    archive = {
        "format_version": 1,
        "activity": float(activity),
        "max_particles": int(max_particles),
        "split": split,
        "seed": BASE_SEED + SPLIT_OFFSETS[split],
        "count_pmf": exact,
        "counts": counts,
        "offsets": offsets,
        "positions": positions,
    }
    torch.save(archive, output)
    return output, statistics(counts, positions, exact)


def uniform_tv(values: torch.Tensor, bins: int = 32) -> float:
    hist = torch.histc(values.float(), bins=bins, min=-BOX / 2, max=BOX / 2)
    hist /= hist.sum()
    return float(0.5 * (hist - 1.0 / bins).abs().sum())


def statistics(
    counts: torch.Tensor, positions: torch.Tensor, exact: torch.Tensor
) -> dict:
    counts_long = counts.long()
    empirical = torch.bincount(
        counts_long, minlength=exact.numel()
    ).float()
    empirical /= empirical.sum()
    count_float = counts.float()
    lag_one = float(
        torch.corrcoef(torch.stack([count_float[:-1], count_float[1:]]))[0, 1]
    )
    coordinate_tv = float(
        sum(uniform_tv(positions[:, axis]) for axis in range(3)) / 3.0
    )
    return {
        "num_graphs": int(counts.numel()),
        "num_particles": int(positions.shape[0]),
        "count_tv": float(0.5 * (empirical - exact).abs().sum()),
        "count_mean": float(count_float.mean()),
        "exact_count_mean": float(
            (torch.arange(exact.numel()) * exact).sum()
        ),
        "count_variance": float(count_float.var(unbiased=True)),
        "exact_count_variance": float(
            (
                (
                    torch.arange(exact.numel())
                    - (torch.arange(exact.numel()) * exact).sum()
                ).square()
                * exact
            ).sum()
        ),
        "empty_probability": float((counts_long == 0).float().mean()),
        "exact_empty_probability": float(exact[0]),
        "coordinate_tv_32bin": coordinate_tv,
        "coordinate_mean": positions.mean(0).tolist(),
        "coordinate_variance": positions.var(0, unbiased=True).tolist(),
        "exact_coordinate_variance": BOX**2 / 12.0,
        "count_lag_one_correlation": lag_one,
    }


def main() -> None:
    report = {
        "format_version": 1,
        "base_seed": BASE_SEED,
        "normalized_box_size": BOX,
        "states": {},
    }
    for activity, max_particles in STATES:
        state_key = f"lambda_{activity:g}_max_{max_particles}"
        report["states"][state_key] = {}
        for split, size in SPLIT_SIZES.items():
            path, stats = materialize(activity, max_particles, split, size)
            report["states"][state_key][split] = {
                "path": str(path.relative_to(ROOT)),
                **stats,
            }
    report_path = ARCHIVE_ROOT / "statistics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"statistics": str(report_path.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
