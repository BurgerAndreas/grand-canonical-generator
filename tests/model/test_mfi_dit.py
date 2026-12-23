import torch

from grand_canonical_generator.dataset.core.atomic_data import (
    ChemBatch,
    make_chem_atomic,
)
from grand_canonical_generator.model.backbones.mfi_dit import _geometry_state_features
from grand_canonical_generator.model.layers.framework_context import SparseFrameworkContext
from grand_canonical_generator.utils.periodic import (
    minimum_image,
    periodic_radius_bipartite,
    periodic_radius_graph,
)


def test_pressure_free_geometry_drops_only_log_pressure():
    state = torch.tensor([[1.0, 0.25], [5.0, -0.5]])
    selected = _geometry_state_features(state, 2, False)
    torch.testing.assert_close(selected, torch.tensor([[0.25], [-0.5]]))
    torch.testing.assert_close(_geometry_state_features(state, 2, True), state)


def _point_graph(positions, atom_types):
    n = positions.shape[0]
    return make_chem_atomic(
        x=positions,
        a=atom_types,
        c=torch.zeros(n, dtype=torch.long),
    )


def test_shared_host_matches_replicated_framework_edges():
    torch.manual_seed(0)
    mobiles = [
        _point_graph(
            torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]]),
            torch.zeros(2, dtype=torch.long),
        ),
        _point_graph(
            torch.tensor([[0.1, 0.2, 0.0]]),
            torch.zeros(1, dtype=torch.long),
        ),
    ]
    host = _point_graph(
        torch.tensor([[0.05, 0.0, 0.0], [1.5, 0.0, 0.0], [0.35, 0.05, 0.0]]),
        torch.tensor([1, 2, 1], dtype=torch.long),
    )
    mobile = ChemBatch.from_data_list(mobiles)
    shared = ChemBatch.from_data_list([host])
    replicated = ChemBatch.from_data_list([host, host])
    context = SparseFrameworkContext(d_model=8, cutoff=0.5)
    shared_out = context(mobile, shared, 4.0)
    replicated_out = context(mobile, replicated, 4.0)
    assert shared_out.geometry.rows.numel() > 0
    host_size = int(shared.num_nodes)
    mapped = (
        replicated_out.geometry.cols
        - replicated.batch[replicated_out.geometry.cols] * host_size
    )
    shared_key = shared_out.geometry.rows * host_size + shared_out.geometry.cols
    replicated_key = replicated_out.geometry.rows * host_size + mapped
    shared_order = torch.argsort(shared_key)
    replicated_order = torch.argsort(replicated_key)
    torch.testing.assert_close(
        shared_key[shared_order].float(), replicated_key[replicated_order].float()
    )
    torch.testing.assert_close(
        shared_out.geometry.displacement[shared_order],
        replicated_out.geometry.displacement[replicated_order],
    )
    torch.testing.assert_close(shared_out.node_features, replicated_out.node_features)


def test_periodic_cell_list_matches_dense_radius_reference():
    mobile = torch.tensor([[-1.9, 0.0, 0.0], [0.3, 0.2, 1.2], [1.0, -1.1, -0.8]])
    framework = torch.tensor([[1.8, 0.0, 0.0], [0.4, 0.4, -1.2], [-0.8, -1.0, -0.7]])
    box = torch.tensor([4.0, 4.0, 2.6])
    cutoff = 0.75

    mobile_index, framework_index, displacement = periodic_radius_bipartite(
        mobile, framework, box, cutoff
    )
    dense_displacement = minimum_image(mobile[:, None, :] - framework[None, :, :], box)
    dense_keep = torch.linalg.vector_norm(dense_displacement, dim=-1) <= cutoff
    expected_mobile, expected_framework = torch.nonzero(dense_keep, as_tuple=True)

    key = mobile_index * framework.shape[0] + framework_index
    expected_key = expected_mobile * framework.shape[0] + expected_framework
    order = torch.argsort(key)
    expected_order = torch.argsort(expected_key)
    torch.testing.assert_close(key[order], expected_key[expected_order])
    torch.testing.assert_close(
        displacement[order],
        dense_displacement[expected_mobile, expected_framework][expected_order],
    )
    assert torch.unique(key).numel() == key.numel()


def test_batched_periodic_radius_graph_matches_dense_reference():
    positions = torch.tensor(
        [
            [-1.9, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [-1.9, 0.0, 0.0],
            [1.8, 0.0, 0.0],
        ]
    )
    batch = torch.tensor([0, 0, 0, 1, 1])
    box = torch.tensor([4.0, 4.0, 2.6])
    cutoff = 0.5

    rows, cols, displacement = periodic_radius_graph(
        positions, batch, box, cutoff, batch_size=2
    )
    dense_displacement = minimum_image(
        positions[:, None, :] - positions[None, :, :], box
    )
    dense_distance = torch.linalg.vector_norm(dense_displacement, dim=-1)
    expected = (
        (dense_distance <= cutoff)
        & (batch[:, None] == batch[None, :])
        & ~torch.eye(positions.shape[0], dtype=torch.bool)
    )
    expected_rows, expected_cols = torch.nonzero(expected, as_tuple=True)

    key = rows * positions.shape[0] + cols
    expected_key = expected_rows * positions.shape[0] + expected_cols
    order = torch.argsort(key)
    expected_order = torch.argsort(expected_key)
    torch.testing.assert_close(key[order], expected_key[expected_order])
    torch.testing.assert_close(
        displacement[order],
        dense_displacement[expected_rows, expected_cols][expected_order],
    )
