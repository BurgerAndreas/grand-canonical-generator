"""Publish complete local checkpoints with an atomic rename."""
import os
from pathlib import Path
from uuid import uuid4

from pytorch_lightning.plugins.io import TorchCheckpointIO


class AtomicTorchCheckpointIO(TorchCheckpointIO):
    def save_checkpoint(self, checkpoint, path, storage_options=None):
        destination = Path(path)
        temporary = destination.with_name(f'.{destination.name}.{uuid4().hex}.partial')
        try:
            super().save_checkpoint(checkpoint, str(temporary), storage_options=storage_options)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
