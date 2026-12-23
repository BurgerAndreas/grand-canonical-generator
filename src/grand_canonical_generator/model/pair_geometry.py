"""Model-owned pair indices and their shared geometric features."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PairGeometry:
    """Sparse directed pairs with geometry computed once per model forward."""

    rows: torch.Tensor
    cols: torch.Tensor
    displacement: torch.Tensor
    distance: torch.Tensor
    rbf: torch.Tensor

    @property
    def pair_indices(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return directed row and column indices."""
        return self.rows, self.cols

    def select(self, mask: torch.Tensor) -> PairGeometry:
        """Return the pair subset selected by ``mask``."""
        return PairGeometry(
            rows=self.rows[mask],
            cols=self.cols[mask],
            displacement=self.displacement[mask],
            distance=self.distance[mask],
            rbf=self.rbf[mask],
        )
