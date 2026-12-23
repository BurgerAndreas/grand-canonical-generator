"""Small scatter helpers used by model and dataset code."""

from __future__ import annotations

import torch


def unsorted_segment_sum(
    data: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    result_shape = (num_segments, data.size(1))
    result = data.new_zeros(result_shape)
    expanded_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, expanded_ids, data)
    return result


def unsorted_segment_mean(
    data: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    result_shape = (num_segments, data.size(1))
    expanded_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result = data.new_zeros(result_shape)
    count = data.new_zeros(result_shape)
    result.scatter_add_(0, expanded_ids, data)
    count.scatter_add_(0, expanded_ids, torch.ones_like(data))
    return result / count.clamp(min=1)
