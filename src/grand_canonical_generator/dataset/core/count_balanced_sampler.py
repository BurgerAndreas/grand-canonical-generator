"""Count-stratified batching for variable-size particle configurations.

Frames are assigned to equal-occupancy count quantiles. Each epoch the
buckets are shuffled independently and a fixed mix is drawn from every
bucket, so batch *sums* stay near ``batch_size * mean(count)`` instead of
collapsing onto the high-loading tail. Assignment is ``O(N log N)`` once;
each epoch is ``O(N)``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Sampler


def quantile_bucket_indices(counts: np.ndarray, num_buckets: int) -> list[np.ndarray]:
    """Split index order by count into ``num_buckets`` equal-occupancy groups."""
    if num_buckets < 1:
        raise ValueError(f"num_buckets must be >= 1, got {num_buckets}")
    counts = np.asarray(counts)
    if counts.ndim != 1:
        raise ValueError(f"counts must be 1-D, got shape {counts.shape}")
    n = int(counts.size)
    if n == 0:
        return [np.empty(0, dtype=np.int64) for _ in range(num_buckets)]
    order = np.argsort(counts, kind="mergesort")
    return [np.asarray(chunk, dtype=np.int64) for chunk in np.array_split(order, num_buckets)]


def bucket_quotas(batch_size: int, num_buckets: int) -> tuple[int, ...]:
    """Per-bucket draw sizes. Remainder goes to the lowest-count buckets."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_buckets < 1:
        raise ValueError(f"num_buckets must be >= 1, got {num_buckets}")
    if num_buckets > batch_size:
        raise ValueError(
            f"num_buckets ({num_buckets}) cannot exceed batch_size ({batch_size})"
        )
    base, remainder = divmod(batch_size, num_buckets)
    return tuple(base + int(i < remainder) for i in range(num_buckets))


class StratifiedCountBatchSampler(Sampler[list[int]]):
    """Fixed-size batches that mix low-, mid-, and high-count frames.

    Args:
        counts: Per-example particle counts, length ``N``.
        batch_size: Graphs per batch.
        num_buckets: Count quantiles. Clamped to ``min(requested, batch_size, N)``.
        drop_last: Drop a trailing incomplete mix. Required for a stable
            methane budget.
        generator: Optional ``torch.Generator`` for epoch shuffles.
    """

    def __init__(
        self,
        counts,
        batch_size: int,
        num_buckets: int = 8,
        drop_last: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        counts = np.asarray(counts)
        if counts.ndim != 1:
            raise ValueError(f"counts must be 1-D, got shape {counts.shape}")
        if not drop_last:
            raise ValueError("StratifiedCountBatchSampler requires drop_last=True")
        n = int(counts.size)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        buckets = max(1, min(int(num_buckets), int(batch_size), max(n, 1)))
        self.counts = counts
        self.batch_size = int(batch_size)
        self.num_buckets = buckets
        self.drop_last = True
        self.generator = generator
        self._buckets = quantile_bucket_indices(counts, buckets)
        self._quotas = bucket_quotas(self.batch_size, buckets)
        usable = [
            len(bucket) // quota
            for bucket, quota in zip(self._buckets, self._quotas)
            if quota > 0
        ]
        self._num_batches = min(usable) if usable else 0

    def _randperm(self, n: int) -> np.ndarray:
        if n <= 1:
            return np.arange(n, dtype=np.int64)
        if self.generator is None:
            perm = torch.randperm(n)
        else:
            perm = torch.randperm(n, generator=self.generator)
        return perm.numpy()

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self):
        shuffled = [bucket[self._randperm(len(bucket))] for bucket in self._buckets]
        cursors = [0] * self.num_buckets
        for _ in range(self._num_batches):
            batch = []
            for k, quota in enumerate(self._quotas):
                start = cursors[k]
                stop = start + quota
                batch.extend(int(index) for index in shuffled[k][start:stop])
                cursors[k] = stop
            order = self._randperm(len(batch))
            yield [batch[i] for i in order]
