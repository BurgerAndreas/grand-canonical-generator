"""Empty pair geometry must remain valid for node-only coordinate readouts."""

import torch

from grand_canonical_generator.model.backbones.dit import DiTBackbone


class _BackboneStub:
    periodic_box_size = None
    rbf_out_dim = 64

    def rbf_embedding(self, distances):  # pragma: no cover - must not execute
        raise AssertionError("the RBF embedding must be skipped for empty pairs")


def test_empty_pair_geometry_returns_shaped_empty_rbf():
    x = torch.empty((0, 3))
    empty_indices = (
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.long),
    )

    geometry = DiTBackbone._prepare_pair_geometry(_BackboneStub(), x, empty_indices)

    assert geometry.rows.shape == (0,)
    assert geometry.cols.shape == (0,)
    assert geometry.displacement.shape == (0, 3)
    assert geometry.distance.shape == (0,)
    assert geometry.rbf.shape == (0, 64)
