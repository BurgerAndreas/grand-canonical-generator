"""Add pair-correlation diagnostics to the materialized ideal-gas report."""

from __future__ import annotations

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
ARCHIVE_ROOT = ROOT / "data/grand_canonical_ideal_gas/materialized"
REPORT_PATH = ARCHIVE_ROOT / "statistics.json"
BOX = math.sqrt(12.0)
CLOSE_CUTOFF = 0.02 * BOX
EXACT_CLOSE = 4.0 * math.pi / 3.0 * 0.02**3


def pair_statistics(archive: dict, bins: int = 32) -> dict:
    counts = archive["counts"].long()
    offsets = archive["offsets"].long()
    positions = archive["positions"].float()
    max_count = int(counts.max())
    num_graphs = counts.numel()
    batch = torch.repeat_interleave(torch.arange(num_graphs), counts)
    local = torch.arange(positions.shape[0]) - offsets[batch]
    padded = torch.zeros(num_graphs, max_count, 3)
    padded[batch, local] = positions
    tri = torch.triu_indices(max_count, max_count, offset=1)

    component_hist = torch.zeros(3, bins, dtype=torch.float64)
    close_count = 0
    pair_count = 0
    displacement_sum = torch.zeros(3, dtype=torch.float64)
    for start in range(0, num_graphs, 4096):
        stop = min(start + 4096, num_graphs)
        count_chunk = counts[start:stop]
        valid = (
            (tri[0].view(1, -1) < count_chunk.view(-1, 1))
            & (tri[1].view(1, -1) < count_chunk.view(-1, 1))
        )
        delta = (
            padded[start:stop, tri[0]] - padded[start:stop, tri[1]]
        )
        delta = delta - BOX * torch.round(delta / BOX)
        delta = delta[valid]
        if delta.numel() == 0:
            continue
        pair_count += delta.shape[0]
        displacement_sum += delta.double().sum(0)
        close_count += int(
            (torch.linalg.vector_norm(delta, dim=-1) < CLOSE_CUTOFF).sum()
        )
        for axis in range(3):
            component_hist[axis] += torch.histc(
                delta[:, axis], bins=bins, min=-BOX / 2, max=BOX / 2
            ).double()

    component_hist /= component_hist.sum(dim=1, keepdim=True)
    pair_tv = 0.5 * (component_hist - 1.0 / bins).abs().sum(dim=1)
    return {
        "num_pairs": pair_count,
        "pair_displacement_tv_32bin": float(pair_tv.mean()),
        "pair_displacement_tv_by_axis": pair_tv.tolist(),
        "pair_displacement_mean": (displacement_sum / pair_count).tolist(),
        "close_pair_fraction_r_over_L_lt_0.02": close_count / pair_count,
        "exact_close_pair_fraction_r_over_L_lt_0.02": EXACT_CLOSE,
        "close_pair_count": close_count,
    }


def main() -> None:
    report = json.loads(REPORT_PATH.read_text())
    for state in report["states"].values():
        for split in state.values():
            archive = torch.load(
                ROOT / split["path"], map_location="cpu", weights_only=True
            )
            split.update(pair_statistics(archive))
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"statistics": str(REPORT_PATH.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
