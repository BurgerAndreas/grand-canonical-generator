"""ChemBatch point-cloud accessors over the nvalchemi Batch.

The model reads node fields and graph membership only.
"""

import torch

from grand_canonical_generator.dataset.core.atomic_data import (
    ChemBatch,
    make_chem_atomic,
)


def _make_atomic(n: int, seed: int):
    torch.manual_seed(seed)
    return make_chem_atomic(
        x=torch.randn(n, 3),
        a=torch.randint(0, 5, (n,), dtype=torch.long),
        c=torch.ones(n, dtype=torch.long),
    )


def _batch():
    data = [_make_atomic(3, 0), _make_atomic(4, 1)]
    return data, ChemBatch.from_data_list(data)


def test_clone_and_to_preserve_subclass():
    _, cb = _batch()
    cl = cb.clone()
    assert isinstance(cl, ChemBatch)
    assert torch.equal(cl.x, cb.x)
    # mutating the clone does not touch the original
    cl.x = torch.ones_like(cl.x)
    assert not torch.equal(cl.positions, cb.positions)

    moved = cb.to("cpu")
    assert isinstance(moved, ChemBatch)


def test_remove_com_centers_each_graph():
    _, cb = _batch()
    cb.remove_com()
    for g in range(cb.num_graphs):
        com = cb.positions[cb.batch == g].mean(0)
        assert torch.allclose(com, torch.zeros(3), atol=1e-5)
