import torch

from grand_canonical_generator.dataset.core.atomic_data import (
    chembatch_from_lean,
    make_lean_atomic,
    prefix_graphs,
)


def _graph(n_nodes: int, mu: float, seed: int):
    torch.manual_seed(seed)
    positions = torch.randn(n_nodes, 3)
    atom_types = torch.zeros(n_nodes, dtype=torch.long)
    return make_lean_atomic(
        x=positions,
        a=atom_types,
        chemical_potential=torch.tensor([[mu]]),
    )


def test_prefix_graphs_keeps_chemical_potential_and_first_graphs():
    batch = chembatch_from_lean(
        [_graph(3, -3.75, 0), _graph(2, -2.75, 1), _graph(4, -3.00, 2)],
        system_extra_keys=("chemical_potential",),
    )
    prefix = prefix_graphs(batch, 2)

    assert int(prefix.num_graphs) == 2
    assert prefix.x.shape[0] == 5
    torch.testing.assert_close(
        prefix.chemical_potential,
        torch.tensor([[-3.75], [-2.75]]),
    )
    torch.testing.assert_close(prefix.x, batch.x[:5])
    assert torch.equal(prefix.batch, torch.tensor([0, 0, 0, 1, 1]))
