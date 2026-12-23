"""Sticky device-side flag for a non-finite train loss.

Recording is a boolean OR on the training device and does not synchronize.
Inspection (``Tensor.item``) is deferred to existing epoch / N-step / fit-end
barriers so a run cannot continue after the first non-finite loss.
"""

from __future__ import annotations

import torch

NONFINITE_TRAIN_LOSS_MESSAGE = (
    "Non-finite train loss detected. Stopping at the next barrier so the "
    "run cannot continue with poisoned weights or a sanitized no-op."
)


def record_nonfinite_loss(
    flag: torch.Tensor | None, loss: torch.Tensor
) -> torch.Tensor:
    """OR ``~isfinite(loss)`` into a 0-dim bool flag on ``loss``'s device."""
    marker = (~torch.isfinite(loss)).reshape(())
    if flag is None or flag.device != marker.device or flag.dtype != torch.bool:
        flag = torch.zeros((), dtype=torch.bool, device=marker.device)
    flag.logical_or_(marker)
    return flag


def raise_if_nonfinite_loss(flag: torch.Tensor | None) -> None:
    """Host-side check. Call only at an existing sync point, not every step."""
    if flag is None or not bool(flag.item()):
        return
    raise RuntimeError(NONFINITE_TRAIN_LOSS_MESSAGE)
