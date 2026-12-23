"""Shared periodic geometry helpers for scalar and orthorhombic boxes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

BoxLike = float | Sequence[float] | np.ndarray | torch.Tensor

_CELL_NEIGHBOR_OFFSETS = torch.tensor(
    [
        [dx, dy, dz]
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    ],
    dtype=torch.long,
)


def torch_box(box: BoxLike, reference: torch.Tensor) -> torch.Tensor:
    """Return ``box`` on ``reference``'s device/dtype with a broadcastable shape."""
    value = torch.as_tensor(box, device=reference.device, dtype=reference.dtype)
    if value.ndim == 0:
        return value
    if value.numel() != reference.shape[-1]:
        raise ValueError(
            f"box must be scalar or have {reference.shape[-1]} entries, "
            f"got shape {tuple(value.shape)}"
        )
    return value.reshape(reference.shape[-1])


def numpy_box(
    box: BoxLike,
    dimension: int = 3,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray | float:
    """Return a scalar or length-``dimension`` NumPy box."""
    value = np.asarray(box, dtype=dtype)
    if value.ndim == 0:
        return float(value)
    if value.size != dimension:
        raise ValueError(
            f"box must be scalar or have {dimension} entries, got {value.shape}"
        )
    return value.reshape(dimension)


def minimum_image(displacement: torch.Tensor, box: BoxLike) -> torch.Tensor:
    """Apply the orthorhombic minimum-image convention."""
    box_tensor = torch_box(box, displacement)
    return displacement - box_tensor * torch.round(displacement / box_tensor)


def periodic_radius_bipartite(
    query_positions: torch.Tensor,
    reference_positions: torch.Tensor,
    box: BoxLike,
    cutoff: float,
    *,
    query_batch: torch.Tensor | None = None,
    reference_batch: torch.Tensor | None = None,
    batch_size: int | None = None,
    exclude_self: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a sparse periodic bipartite radius graph with a cell list."""
    device = query_positions.device
    empty = torch.zeros(0, dtype=torch.long, device=device)
    if query_positions.shape[0] == 0 or reference_positions.shape[0] == 0:
        return empty, empty, query_positions.new_zeros((0, 3))
    if reference_positions.device != device:
        raise ValueError("query and reference positions must use the same device")
    if (query_batch is None) != (reference_batch is None):
        raise ValueError(
            "query_batch and reference_batch must be both set or both omitted"
        )
    if cutoff <= 0:
        raise ValueError("radius-graph cutoff must be positive")

    box_tensor = torch_box(box, query_positions).flatten()
    if box_tensor.numel() == 1:
        box_tensor = box_tensor.expand(3)
    if box_tensor.numel() != 3 or bool(torch.any(box_tensor <= 0)):
        raise ValueError("periodic box must contain three positive lengths")

    if query_batch is None:
        query_batch = torch.zeros(
            query_positions.shape[0], dtype=torch.long, device=device
        )
        reference_batch = torch.zeros(
            reference_positions.shape[0], dtype=torch.long, device=device
        )
        batch_size = 1
    else:
        query_batch = query_batch.to(device=device, dtype=torch.long)
        reference_batch = reference_batch.to(device=device, dtype=torch.long)
        if batch_size is None:
            batch_size = int(
                torch.maximum(query_batch.max(), reference_batch.max()).item()
            ) + 1
    if batch_size is None or batch_size < 1:
        raise ValueError("batch_size must be positive")

    # A cell is at least as wide as the cutoff. Radius neighbors must therefore
    # lie in the query cell or one of its 26 periodic neighboring cells.
    num_cells = torch.floor(box_tensor / cutoff).to(torch.long).clamp_min(1)
    cell_width = box_tensor / num_cells
    cells_per_graph = int(torch.prod(num_cells).item())

    def cell_coordinates(positions: torch.Tensor) -> torch.Tensor:
        wrapped = torch.remainder(positions + box_tensor / 2, box_tensor)
        coordinates = torch.floor(wrapped / cell_width).to(torch.long)
        return torch.minimum(coordinates, num_cells - 1)

    def linear_cell_id(coordinates: torch.Tensor) -> torch.Tensor:
        return (
            coordinates[..., 0]
            + num_cells[0]
            * (
                coordinates[..., 1]
                + num_cells[1] * coordinates[..., 2]
            )
        )

    reference_cell_id = (
        linear_cell_id(cell_coordinates(reference_positions))
        + reference_batch * cells_per_graph
    )
    total_cells = int(batch_size) * cells_per_graph
    reference_order = torch.argsort(reference_cell_id)
    reference_counts = torch.bincount(
        reference_cell_id, minlength=total_cells
    )
    reference_starts = reference_counts.cumsum(0) - reference_counts

    query_cells = cell_coordinates(query_positions)
    offsets = _CELL_NEIGHBOR_OFFSETS.to(device=device)
    neighbor_coordinates = torch.remainder(
        query_cells[:, None, :] + offsets[None, :, :],
        num_cells[None, None, :],
    )
    neighbor_cell_id = (
        linear_cell_id(neighbor_coordinates)
        + query_batch[:, None] * cells_per_graph
    )
    # Periodic grids with fewer than three cells map several offsets to one
    # cell. Remove duplicates before expanding cells into candidate pairs.
    neighbor_cell_id = torch.sort(neighbor_cell_id, dim=1).values
    unique_neighbor = torch.ones_like(neighbor_cell_id, dtype=torch.bool)
    unique_neighbor[:, 1:] = (
        neighbor_cell_id[:, 1:] != neighbor_cell_id[:, :-1]
    )
    query_index = (
        torch.arange(query_positions.shape[0], device=device)[:, None]
        .expand_as(neighbor_cell_id)[unique_neighbor]
    )
    query_cell = neighbor_cell_id[unique_neighbor]
    query_counts = reference_counts[query_cell]
    nonempty = query_counts > 0
    query_index = query_index[nonempty]
    query_cell = query_cell[nonempty]
    query_counts = query_counts[nonempty]
    if query_cell.numel() == 0:
        return empty, empty, query_positions.new_zeros((0, 3))

    cell_query_index = torch.repeat_interleave(
        torch.arange(query_cell.shape[0], device=device), query_counts
    )
    candidate_query = query_index[cell_query_index]
    candidate_offsets = (
        torch.arange(cell_query_index.shape[0], device=device)
        - torch.repeat_interleave(
            query_counts.cumsum(0) - query_counts, query_counts
        )
    )
    sorted_reference_index = (
        reference_starts[query_cell[cell_query_index]] + candidate_offsets
    )
    candidate_reference = reference_order[sorted_reference_index]
    displacement = minimum_image(
        query_positions[candidate_query]
        - reference_positions[candidate_reference],
        box_tensor,
    )
    keep = torch.linalg.vector_norm(displacement, dim=-1) <= cutoff
    if exclude_self:
        if query_positions.shape[0] != reference_positions.shape[0]:
            raise ValueError("exclude_self requires aligned query and reference sets")
        keep = keep & (candidate_query != candidate_reference)
    return (
        candidate_query[keep],
        candidate_reference[keep],
        displacement[keep],
    )


def periodic_radius_graph(
    positions: torch.Tensor,
    batch: torch.Tensor,
    box: BoxLike,
    cutoff: float,
    *,
    batch_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a directed periodic radius graph without self-edges."""
    return periodic_radius_bipartite(
        positions,
        positions,
        box,
        cutoff,
        query_batch=batch,
        reference_batch=batch,
        batch_size=batch_size,
        exclude_self=True,
    )


def wrap_centered(coordinates: torch.Tensor, box: BoxLike) -> torch.Tensor:
    """Wrap coordinates into ``[-L/2, L/2)`` along each periodic axis."""
    box_tensor = torch_box(box, coordinates)
    return (
        torch.remainder(coordinates + 0.5 * box_tensor, box_tensor) - 0.5 * box_tensor
    )


def uniform_centered(
    shape: int | tuple[int, ...],
    box: BoxLike,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample independent uniform coordinates from a centered periodic box."""
    if isinstance(shape, int):
        shape = (shape, 3)
    if not shape or shape[-1] != 3:
        raise ValueError(f"coordinate shape must end in 3, got {shape}")
    coordinates = (
        torch.rand(shape, device=device, dtype=dtype, generator=generator) - 0.5
    )
    return coordinates * torch.as_tensor(
        box, device=coordinates.device, dtype=coordinates.dtype
    )
