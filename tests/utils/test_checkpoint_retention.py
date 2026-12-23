from pathlib import Path

from pytorch_lightning.callbacks import ModelCheckpoint

from grand_canonical_generator.utils.checkpoint_retention import (
    prune_run_checkpoints,
)
from grand_canonical_generator.utils.run_config import MorphModelCheckpoint


def _checkpoint(run_dir, directory, name):
    path = run_dir / directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"checkpoint")
    return path


def test_prune_run_checkpoints_keeps_latest_step_and_updates_pointer(tmp_path):
    old = _checkpoint(
        tmp_path,
        "step_checkpoints",
        "epoch=1-step=100.ckpt",
    )
    duplicate = _checkpoint(
        tmp_path,
        "step_checkpoints",
        "epoch=2-step=200.ckpt",
    )
    retained = _checkpoint(
        tmp_path,
        "every_n_epochs",
        "epoch=2-step=200.ckpt",
    )
    pointer = tmp_path / "checkpoint.txt"
    pointer.write_text(f"{old}\n")

    selected, removed = prune_run_checkpoints(tmp_path)

    assert selected == retained
    assert set(removed) == {old, duplicate}
    assert retained.is_file()
    assert not old.exists()
    assert not duplicate.exists()
    assert pointer.read_text().strip() == str(retained.resolve())


def test_checkpoint_callback_prunes_only_after_successful_save(tmp_path, monkeypatch):
    old = _checkpoint(
        tmp_path,
        "step_checkpoints",
        "epoch=1-step=100.ckpt",
    )
    current = tmp_path / "step_checkpoints" / "epoch=2-step=200.ckpt"

    def _save_checkpoint(_callback, _trainer, filepath):
        Path(filepath).write_bytes(b"checkpoint")

    monkeypatch.setattr(ModelCheckpoint, "_save_checkpoint", _save_checkpoint)
    callback = MorphModelCheckpoint(
        dirpath=current.parent,
        every_n_train_steps=100,
        keep_latest_checkpoint_only=True,
    )

    class _Trainer:
        is_global_zero = True

    callback._save_checkpoint(_Trainer(), str(current))

    assert current.is_file()
    assert not old.exists()
