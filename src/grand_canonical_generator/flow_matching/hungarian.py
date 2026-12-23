"""Batched square linear assignment on CUDA."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # Triton is not installed with CPU-only PyTorch.
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _hungarian_square_kernel(
        cost_ptr,
        assignment_ptr,
        n: tl.constexpr,
        block_size: tl.constexpr,
        use_fp64: tl.constexpr,
    ):
        """Solve one square assignment problem in each Triton program."""
        batch_index = tl.program_id(axis=0)
        indices = tl.arange(0, block_size)
        valid = indices < n
        matrix_offset = batch_index * n * n
        output_offset = batch_index * n
        accumulator_dtype = tl.float64 if use_fp64 else tl.float32

        # Potentials and the current primal assignment. ``column_rows[j]`` is
        # the row currently assigned to column j. The inverse is maintained so
        # that no quadratic inversion is needed after the augmenting path.
        row_potential = tl.zeros((block_size,), dtype=accumulator_dtype)
        column_potential = tl.zeros((block_size,), dtype=accumulator_dtype)
        column_rows = tl.full((block_size,), -1, dtype=tl.int32)
        row_columns = tl.full((block_size,), -1, dtype=tl.int32)

        for root_row in tl.range(0, n):
            min_value = tl.full((block_size,), float("inf"), accumulator_dtype)
            predecessor = tl.full((block_size,), -1, dtype=tl.int32)
            used_columns = tl.zeros((block_size,), dtype=tl.int1)
            tree_rows = indices == root_row
            current_row = root_row
            current_column = -1
            terminal_column = -1
            searching = True

            # At most n columns can enter an alternating tree. The device-side
            # condition stops completed searches without synchronizing the host.
            search_steps = 0
            while searching & (search_steps < n):
                current_row_potential = tl.sum(
                    tl.where(indices == current_row, row_potential, 0.0)
                )
                current_cost = tl.load(
                    cost_ptr + matrix_offset + current_row * n + indices,
                    mask=valid,
                    other=float("inf"),
                ).to(accumulator_dtype)
                reduced_cost = (
                    current_cost - current_row_potential - column_potential
                )
                improve = (
                    searching
                    & valid
                    & ~used_columns
                    & (reduced_cost < min_value)
                )
                min_value = tl.where(improve, reduced_cost, min_value)
                predecessor = tl.where(improve, current_column, predecessor)

                candidates = tl.where(
                    searching & valid & ~used_columns,
                    min_value,
                    float("inf"),
                )
                delta = tl.where(searching, tl.min(candidates, axis=0), 0.0)
                next_column = tl.argmin(candidates, axis=0)

                row_potential += tl.where(tree_rows, delta, 0.0)
                column_potential -= tl.where(used_columns, delta, 0.0)
                min_value -= tl.where(
                    searching & valid & ~used_columns, delta, 0.0
                )

                matched_row = tl.sum(
                    tl.where(indices == next_column, column_rows, 0)
                )
                found_free_column = searching & (matched_row < 0)
                terminal_column = tl.where(
                    found_free_column, next_column, terminal_column
                )
                used_columns |= searching & (indices == next_column)
                current_column = tl.where(
                    searching, next_column, current_column
                )
                searching &= ~found_free_column
                tree_rows |= searching & (indices == matched_row)
                current_row = tl.where(searching, matched_row, current_row)
                search_steps += 1

            # Reverse only the columns in the alternating path.
            augment_column = terminal_column
            augmenting = augment_column >= 0
            augment_steps = 0
            while augmenting & (augment_steps < n):
                previous_column = tl.sum(
                    tl.where(indices == augment_column, predecessor, 0)
                )
                previous_row = tl.sum(
                    tl.where(indices == previous_column, column_rows, 0)
                )
                assigned_row = tl.where(
                    previous_column < 0, root_row, previous_row
                )
                update_column = augmenting & (indices == augment_column)
                update_row = augmenting & (indices == assigned_row)
                column_rows = tl.where(
                    update_column, assigned_row, column_rows
                )
                row_columns = tl.where(
                    update_row, augment_column, row_columns
                )
                augmenting &= previous_column >= 0
                augment_column = tl.where(
                    augmenting, previous_column, augment_column
                )
                augment_steps += 1

        tl.store(
            assignment_ptr + output_offset + indices,
            row_columns,
            mask=valid,
        )


def batched_hungarian(cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve a batch of square linear-sum assignment problems on CUDA.

    Args:
        cost: Finite cost matrices with shape ``(batch, n, n)``. Supported
            dtypes are float16, bfloat16, float32, and float64.

    Returns:
        Row and column indices, each with shape ``(batch, n)``. Row indices are
        ordered from zero to ``n - 1``. Column indices give the minimum-cost
        permutation for each matrix.

    The implementation runs one Triton program per matrix. It does not perform
    host synchronization in the augmenting-path loop.
    """
    if triton is None:
        raise RuntimeError("batched_hungarian requires Triton")
    if not isinstance(cost, torch.Tensor):
        raise TypeError("cost must be a torch.Tensor")
    if not cost.is_cuda:
        raise ValueError("cost must be a CUDA tensor")
    if cost.ndim != 3 or cost.shape[1] != cost.shape[2]:
        raise ValueError("cost must have shape (batch, n, n)")
    if cost.dtype not in {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    }:
        raise TypeError("cost must have a floating-point dtype")

    batch_size, num_nodes, _ = cost.shape
    if not 1 <= num_nodes <= 256:
        raise ValueError("batched_hungarian supports 1 to 256 nodes")
    if batch_size == 0:
        empty = torch.empty(
            (0, num_nodes), dtype=torch.long, device=cost.device
        )
        return empty, empty.clone()

    packed_cost = cost.contiguous()
    columns = torch.empty(
        (batch_size, num_nodes), dtype=torch.int64, device=cost.device
    )
    block_size = triton.next_power_of_2(num_nodes)
    num_warps = min(8, max(1, block_size // 32))
    _hungarian_square_kernel[(batch_size,)](
        packed_cost,
        columns,
        n=num_nodes,
        block_size=block_size,
        use_fp64=cost.dtype == torch.float64,
        num_warps=num_warps,
    )
    rows = torch.arange(
        num_nodes, dtype=torch.int64, device=cost.device
    ).expand(batch_size, -1)
    return rows, columns
