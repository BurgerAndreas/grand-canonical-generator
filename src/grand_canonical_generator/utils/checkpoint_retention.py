"""Keep one newest checkpoint in each training run."""

from __future__ import annotations

import re
from pathlib import Path

CHECKPOINT_DIRECTORY_PREFERENCE = {
    "best_checkpoint": 0,
    "step_checkpoints": 1,
    "every_n_epochs": 2,
}
DEFAULT_CHECKPOINT_DIRECTORIES = tuple(CHECKPOINT_DIRECTORY_PREFERENCE)
_STEP_PATTERN = re.compile(r"step=(\d+)\.ckpt$")


def checkpoint_step(path: Path) -> int | None:
    """Return the training step encoded in a checkpoint filename."""
    match = _STEP_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


def _checkpoint_sort_key(path: Path) -> tuple[int, int, int, int, str]:
    step = checkpoint_step(path)
    return (
        step is not None,
        step if step is not None else -1,
        CHECKPOINT_DIRECTORY_PREFERENCE.get(path.parent.name, -1),
        path.stat().st_mtime_ns,
        path.name,
    )


def find_run_checkpoints(
    run_dir: Path,
    directory_names: tuple[str, ...] = DEFAULT_CHECKPOINT_DIRECTORIES,
) -> list[Path]:
    """Find direct checkpoint children in known checkpoint directories."""
    checkpoints: list[Path] = []
    for directory_name in directory_names:
        checkpoint_dir = run_dir / directory_name
        if checkpoint_dir.is_dir():
            checkpoints.extend(checkpoint_dir.glob("*.ckpt"))
    return checkpoints


def prune_run_checkpoints(
    run_dir: Path,
    *,
    dry_run: bool = False,
    directory_names: tuple[str, ...] = DEFAULT_CHECKPOINT_DIRECTORIES,
) -> tuple[Path | None, list[Path]]:
    """Keep the highest-step checkpoint and remove all other checkpoints."""
    checkpoints = find_run_checkpoints(run_dir, directory_names)
    if not checkpoints:
        return None, []

    retained = max(checkpoints, key=_checkpoint_sort_key)
    removed = [path for path in checkpoints if path != retained]
    if not dry_run:
        for path in removed:
            path.unlink()
        checkpoint_pointer = run_dir / "checkpoint.txt"
        if checkpoint_pointer.is_file():
            temporary_pointer = run_dir / ".checkpoint.txt.tmp"
            temporary_pointer.write_text(f"{retained.resolve()}\n")
            temporary_pointer.replace(checkpoint_pointer)
    return retained, removed
