"""Materialize only the new lambda=6 and lambda=10 interpolation states."""

from __future__ import annotations

import json

from materialize_ideal_gas_dataset import (
    ARCHIVE_ROOT,
    ROOT,
    SPLIT_SIZES,
    materialize,
)

STATES = ((6.0, 24), (10.0, 32))


def main() -> None:
    report = {"states": {}}
    for activity, max_particles in STATES:
        state = f"lambda_{activity:g}_max_{max_particles}"
        report["states"][state] = {}
        for split, size in SPLIT_SIZES.items():
            path, stats = materialize(activity, max_particles, split, size)
            report["states"][state][split] = {
                "path": str(path.relative_to(ROOT)),
                **stats,
            }
    report_path = ARCHIVE_ROOT / "statistics_mu_interpolation.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"statistics": str(report_path.relative_to(ROOT))}))


if __name__ == "__main__":
    main()
