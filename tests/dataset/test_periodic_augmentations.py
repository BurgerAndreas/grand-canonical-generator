from types import SimpleNamespace

import torch

from grand_canonical_generator.dataset.core.flow_matching_wrapper import (
    FlowMatchingDatasetWrapper,
    sample_cubic_rotation,
)


def _minimum_image(delta: torch.Tensor, box: float) -> torch.Tensor:
    return delta - box * torch.round(delta / box)


def test_cubic_rotation_is_orientation_preserving_cube_symmetry():
    for _ in range(64):
        rotation = sample_cubic_rotation(dtype=torch.float64)
        torch.testing.assert_close(
            rotation.T @ rotation, torch.eye(3, dtype=torch.float64)
        )
        torch.testing.assert_close(
            torch.linalg.det(rotation), torch.tensor(1.0, dtype=torch.float64)
        )
        assert torch.all((rotation == 0) | (rotation.abs() == 1))


def test_periodic_translation_preserves_minimum_image_displacements():
    box = 3.5
    positions = torch.tensor(
        [[-1.70, 0.20, 1.65], [1.60, -1.72, -1.60]], dtype=torch.float32
    )
    before = _minimum_image(positions[0] - positions[1], box)
    graph = SimpleNamespace(x=positions.clone())

    FlowMatchingDatasetWrapper._apply_periodic_translation_inplace(
        graph, torch.tensor([1.2, -0.8, 1.4]), box
    )

    after = _minimum_image(graph.x[0] - graph.x[1], box)
    torch.testing.assert_close(after, before)
    assert torch.all(graph.x >= -0.5 * box)
    assert torch.all(graph.x < 0.5 * box)
