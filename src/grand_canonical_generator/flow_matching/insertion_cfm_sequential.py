"""Sequential sibling conditioning for parent-free insertion CFM.

When ``insertion_params.sequential_sibling_conditioning`` is enabled, later
insertion locations in the same graph and integration interval see earlier sibling
positions as extra particles with zero latent features. This serializes spatial
proposals only: it does not split within-interval event times or re-run the
backbone on provisional siblings.
"""

from __future__ import annotations

import torch


def graph_has_multi_insert(location_batch: torch.Tensor) -> bool:
    """True when any graph receives more than one insertion location."""
    if location_batch.numel() <= 1:
        return False
    counts = torch.bincount(location_batch)
    return bool((counts > 1).any())


def random_within_graph_ranks(
    coordinate_batch: torch.Tensor,
    num_graphs: int | None = None,
) -> torch.Tensor:
    """Assign a unique random rank in ``[0, K_g)`` to each pending target.

    Vectorized: sort by ``(graph, randperm)`` and subtract per-graph starts.
    ``num_graphs`` is unused and kept for call-site compatibility.
    """
    del num_graphs
    n = coordinate_batch.shape[0]
    device = coordinate_batch.device
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    order = torch.argsort(
        coordinate_batch.to(torch.int64) * n + torch.randperm(n, device=device)
    )
    sorted_batch = coordinate_batch[order]
    pos = torch.arange(n, device=device)
    is_start = torch.ones(n, dtype=torch.bool, device=device)
    is_start[1:] = sorted_batch[1:] != sorted_batch[:-1]
    start_idx = torch.where(is_start, pos, torch.zeros_like(pos)).cummax(0).values
    ranks = torch.empty(n, dtype=torch.long, device=device)
    ranks[order] = pos - start_idx
    return ranks


def random_within_graph_order(
    coordinate_batch: torch.Tensor,
    num_graphs: int | None = None,
) -> torch.Tensor:
    """Permutation that randomizes pending-target order independently per graph."""
    n = coordinate_batch.shape[0]
    device = coordinate_batch.device
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    idx = torch.arange(n, device=device)
    ranks = random_within_graph_ranks(coordinate_batch, num_graphs)
    slot = torch.argsort(coordinate_batch.to(torch.int64) * n + idx)
    dest = torch.argsort(coordinate_batch.to(torch.int64) * n + ranks)
    order = torch.empty(n, dtype=torch.long, device=device)
    order[slot] = dest
    return order


def sample_sequential_location_sources(
    location_batch: torch.Tensor,
    location_ranks: torch.Tensor,
    *,
    box: float,
    min_dist: float,
    occupied_x: torch.Tensor,
    occupied_batch: torch.Tensor,
    sibling_x: torch.Tensor,
    sample_excluded_volume,
) -> torch.Tensor:
    """Sample location sources, excluding earlier siblings only when ``min_dist > 0``.

    Uniform bases are fully batched. Excluded-volume bases loop over ranks
    (typically a few Poisson events), not over individual targets.
    """
    num_targets = location_batch.shape[0]
    if num_targets == 0:
        return sibling_x.new_empty((0, 3))
    if min_dist <= 0.0:
        return (
            torch.rand(
                num_targets,
                3,
                device=sibling_x.device,
                dtype=sibling_x.dtype,
            )
            - 0.5
        ) * box
    base_x = sibling_x.new_empty((num_targets, 3))
    for rank in range(num_targets):
        at_rank = location_ranks == rank
        rank_batch = location_batch[at_rank]
        if rank_batch.shape[0] == 0:
            break
        earlier = location_ranks < rank
        context_x = torch.cat([occupied_x, sibling_x[earlier]], dim=0)
        context_batch = torch.cat([occupied_batch, location_batch[earlier]], dim=0)
        base_x[at_rank] = sample_excluded_volume(
            rank_batch,
            context_x,
            context_batch,
            box,
            min_dist,
            exclude_among_locations=True,
        )
    return base_x


def causal_sibling_pair_mask(
    particle_sibling_rank: torch.Tensor,
    location_sibling_rank: torch.Tensor,
    location_idx: torch.Tensor,
    particle_idx: torch.Tensor,
) -> torch.Tensor:
    """Mask location--particle pairs for causal sequential sibling conditioning.

    Original particles carry rank ``-1`` and remain visible to every insertion location.
    Appended sibling particles are visible only when ``sibling_rank < location_rank``.
    """
    particle_rank = particle_sibling_rank[particle_idx]
    location_rank = location_sibling_rank[location_idx]
    return (particle_rank < 0) | (particle_rank < location_rank)


def extend_with_zero_feature_siblings(
    particle_h: torch.Tensor,
    particle_x: torch.Tensor,
    particle_batch: torch.Tensor,
    sibling_x: torch.Tensor,
    sibling_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Append sibling positions with zero particle features for insertion CFM MIC."""
    if sibling_x.numel() == 0:
        return particle_h, particle_x, particle_batch
    sibling_h = torch.zeros(
        sibling_x.shape[0],
        particle_h.shape[-1],
        device=particle_h.device,
        dtype=particle_h.dtype,
    )
    return (
        torch.cat([particle_h, sibling_h], dim=0),
        torch.cat([particle_x, sibling_x], dim=0),
        torch.cat([particle_batch, sibling_batch], dim=0),
    )
