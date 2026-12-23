import os
import subprocess
from pathlib import Path

import pytest
import torch
from pytorch_lightning.plugins.io import TorchCheckpointIO

from grand_canonical_generator.utils.atomic_checkpoint_io import AtomicTorchCheckpointIO


def test_complete_checkpoint_roundtrip(tmp_path):
    path = tmp_path / "step=1.ckpt"
    plugin = AtomicTorchCheckpointIO()
    plugin.save_checkpoint({"global_step": 1, "weights": torch.arange(4)}, path)
    restored = plugin.load_checkpoint(path)
    assert restored["global_step"] == 1
    assert torch.equal(restored["weights"], torch.arange(4))
    assert not list(tmp_path.glob("*.partial"))


def test_failed_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "step=1.ckpt"
    torch.save({"global_step": 1}, path)
    previous = path.read_bytes()

    def interrupted(self, checkpoint, temporary, storage_options=None):
        Path(temporary).write_bytes(b"incomplete checkpoint")
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(TorchCheckpointIO, "save_checkpoint", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        AtomicTorchCheckpointIO().save_checkpoint({"global_step": 2}, path)
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob("*.partial"))


def test_resume_skips_incomplete_latest_checkpoint(tmp_path):
    root = Path(__file__).resolve().parents[2]
    checkpoints = tmp_path / "results/system/training/test_run/step_checkpoints"
    checkpoints.mkdir(parents=True)
    complete = checkpoints / "step=10.ckpt"
    torch.save({"global_step": 10}, complete)
    (checkpoints / "step=20.ckpt").write_bytes(b"interrupted save")
    result = subprocess.run(
        [
            "bash",
            "-c",
            """
repo_root="$TASK_SNAPSHOT_ROOT"
source "$repo_root/scripts/slurm/grand_canonical_generator_resume.sh"
grand_canonical_generator_resume_latest_checkpoint "$TASK_RESULTS_ROOT" test_run step_checkpoints
""",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "TASK_SNAPSHOT_ROOT": str(root),
            "TASK_RESULTS_ROOT": str(tmp_path / "results"),
        },
    )
    assert result.stdout.strip() == str(complete)
    assert "Skipping incomplete checkpoint" in result.stderr
