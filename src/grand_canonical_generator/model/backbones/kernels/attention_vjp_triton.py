"""Probe-aware Triton backward for short packed attention sequences."""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - Triton ships with the CUDA runtime
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _deterministic_segmented_index_sum_kernel(
        values,
        order,
        segment_ptr,
        output,
        edge_count,
        node_count,
        feature_count: tl.constexpr,
        block_f: tl.constexpr,
    ):
        """Sum one sorted index segment per program without atomics."""
        node_feature_block = tl.program_id(0)
        group = tl.program_id(1)
        feature_blocks = tl.cdiv(feature_count, block_f)
        node = node_feature_block // feature_blocks
        features = (
            node_feature_block % feature_blocks
        ) * block_f + tl.arange(0, block_f)
        feature_mask = features < feature_count
        start = tl.load(segment_ptr + node)
        stop = tl.load(segment_ptr + node + 1)
        accumulator = tl.zeros((block_f,), dtype=tl.float32)
        position = start
        while position < stop:
            edge = tl.load(order + position)
            offsets = (
                (group * edge_count + edge) * feature_count + features
            )
            accumulator += tl.load(
                values + offsets, mask=feature_mask, other=0.0
            ).to(tl.float32)
            position += 1
        output_offsets = (
            (group * node_count + node) * feature_count + features
        )
        tl.store(output + output_offsets, accumulator, mask=feature_mask)

    @triton.jit
    def _indexed_scatter_rows_kernel(
        x,
        row_index,
        output,
        element_count,
        input_rows: tl.constexpr,
        output_rows: tl.constexpr,
        feature_count: tl.constexpr,
        block_size: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < element_count
        features = offsets % feature_count
        rows = (offsets // feature_count) % input_rows
        groups = offsets // (feature_count * input_rows)
        destination_rows = tl.load(row_index + rows, mask=mask, other=0)
        destination = (
            (groups * output_rows + destination_rows) * feature_count
            + features
        )
        values = tl.load(x + offsets, mask=mask, other=0.0)
        tl.store(output + destination, values, mask=mask)

    @triton.jit
    def _indexed_gather_rows_kernel(
        x,
        row_index,
        output,
        element_count,
        input_rows: tl.constexpr,
        output_rows: tl.constexpr,
        feature_count: tl.constexpr,
        block_size: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < element_count
        features = offsets % feature_count
        rows = (offsets // feature_count) % output_rows
        groups = offsets // (feature_count * output_rows)
        source_rows = tl.load(row_index + rows, mask=mask, other=0)
        source = (
            (groups * input_rows + source_rows) * feature_count + features
        )
        values = tl.load(x + source, mask=mask, other=0.0)
        tl.store(output + offsets, values, mask=mask)

    @triton.jit
    def _indexed_difference_backward_kernel(
        grad_edges,
        rows,
        cols,
        grad_nodes,
        element_count,
        edge_count: tl.constexpr,
        node_count: tl.constexpr,
        feature_count: tl.constexpr,
        block_size: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < element_count
        features = offsets % feature_count
        edges = (offsets // feature_count) % edge_count
        groups = offsets // (feature_count * edge_count)
        row = tl.load(rows + edges, mask=mask, other=0)
        col = tl.load(cols + edges, mask=mask, other=0)
        values = tl.load(grad_edges + offsets, mask=mask, other=0.0)
        row_output = (groups * node_count + row) * feature_count + features
        col_output = (groups * node_count + col) * feature_count + features
        tl.atomic_add(grad_nodes + row_output, values, mask=mask)
        tl.atomic_add(grad_nodes + col_output, -values, mask=mask)

    @triton.jit
    def _indexed_gather_backward_kernel(
        grad_values,
        indices,
        grad_input,
        element_count,
        index_count: tl.constexpr,
        input_rows: tl.constexpr,
        feature_count: tl.constexpr,
        block_size: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < element_count
        features = offsets % feature_count
        index_offsets = (offsets // feature_count) % index_count
        groups = offsets // (feature_count * index_count)
        input_row = tl.load(indices + index_offsets, mask=mask, other=0)
        output = (
            (groups * input_rows + input_row) * feature_count + features
        )
        values = tl.load(grad_values + offsets, mask=mask, other=0.0)
        tl.atomic_add(grad_input + output, values, mask=mask)

    @triton.jit
    def _probe_indexed_scale_backward_kernel(
        grad_out,
        scale,
        batch_idx,
        grad_x,
        element_count,
        row_count: tl.constexpr,
        feature_dim: tl.constexpr,
        add_one: tl.constexpr,
        block_size: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < element_count
        within_probe = offsets % (row_count * feature_dim)
        rows = within_probe // feature_dim
        dims = within_probe % feature_dim
        batches = tl.load(batch_idx + rows, mask=mask, other=0)
        scale_values = tl.load(
            scale + batches * feature_dim + dims, mask=mask, other=0.0
        )
        if add_one:
            scale_values += 1.0
        gradients = tl.load(grad_out + offsets, mask=mask, other=0.0)
        tl.store(grad_x + offsets, gradients * scale_values, mask=mask)

    @triton.jit
    def _probe_silu_backward_kernel(
        grad_out,
        x,
        grad_x,
        element_count,
        x_element_count,
        block_size: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < element_count
        x_values = tl.load(
            x + offsets % x_element_count, mask=mask, other=0.0
        )
        grad_values = tl.load(grad_out + offsets, mask=mask, other=0.0)
        sigmoid = tl.sigmoid(x_values.to(tl.float32))
        result = grad_values * sigmoid * (1.0 + x_values * (1.0 - sigmoid))
        tl.store(grad_x + offsets, result, mask=mask)

    @triton.jit
    def _probe_swiglu_backward_kernel(
        grad_out,
        gate,
        value,
        grad_gate,
        grad_value,
        element_count,
        input_element_count,
        block_size: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < element_count
        input_offsets = offsets % input_element_count
        gate_values = tl.load(gate + input_offsets, mask=mask, other=0.0)
        values = tl.load(value + input_offsets, mask=mask, other=0.0)
        grad_values = tl.load(grad_out + offsets, mask=mask, other=0.0)
        sigmoid = tl.sigmoid(gate_values.to(tl.float32))
        silu = gate_values * sigmoid
        silu_grad = sigmoid * (1.0 + gate_values * (1.0 - sigmoid))
        tl.store(grad_gate + offsets, grad_values * values * silu_grad, mask=mask)
        tl.store(grad_value + offsets, grad_values * silu, mask=mask)

    @triton.jit
    def _probe_layer_norm_backward_kernel(
        grad_out,
        x,
        mean,
        rstd,
        grad_x,
        stride_gp,
        stride_gt,
        stride_gd,
        stride_xt,
        stride_xd,
        stride_op,
        stride_ot,
        stride_od,
        feature_dim: tl.constexpr,
        block_d: tl.constexpr,
    ):
        program = tl.program_id(0)
        probe = tl.program_id(1)
        token = program
        dims = tl.arange(0, block_d)
        mask = dims < feature_dim
        dy = tl.load(
            grad_out
            + probe * stride_gp
            + token * stride_gt
            + dims * stride_gd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        x_values = tl.load(
            x + token * stride_xt + dims * stride_xd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        row_mean = tl.load(mean + token)
        row_rstd = tl.load(rstd + token)
        normalized = (x_values - row_mean) * row_rstd
        mean_dy = tl.sum(dy, axis=0) / feature_dim
        mean_dy_normalized = tl.sum(dy * normalized, axis=0) / feature_dim
        dx = row_rstd * (dy - mean_dy - normalized * mean_dy_normalized)
        tl.store(
            grad_x
            + probe * stride_op
            + token * stride_ot
            + dims * stride_od,
            dx,
            mask=mask,
        )

    @triton.jit
    def _probe_rms_norm_backward_kernel(
        grad_out,
        x,
        weight,
        grad_x,
        row_count,
        block_m: tl.constexpr,
        feature_dim: tl.constexpr,
        block_d: tl.constexpr,
        eps: tl.constexpr,
    ):
        rows = tl.program_id(0) * block_m + tl.arange(0, block_m)
        probe = tl.program_id(1)
        dims = tl.arange(0, block_d)
        mask = (rows[:, None] < row_count) & (dims[None, :] < feature_dim)
        row_offsets = rows[:, None] * feature_dim + dims[None, :]
        x_values = tl.load(x + row_offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        grad_values = tl.load(
            grad_out
            + (probe * row_count + rows[:, None]) * feature_dim
            + dims[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        weight_values = tl.load(
            weight + dims[None, :],
            mask=dims[None, :] < feature_dim,
            other=0.0,
        ).to(tl.float32)
        mean_square = tl.sum(x_values * x_values, axis=1) / feature_dim
        rstd = tl.rsqrt(mean_square + eps)
        weighted_grad = grad_values * weight_values
        projection = (
            tl.sum(weighted_grad * x_values, axis=1)
            * rstd
            * rstd
            / feature_dim
        )
        dx = rstd[:, None] * (
            weighted_grad - x_values * projection[:, None]
        )
        tl.store(
            grad_x
            + (probe * row_count + rows[:, None]) * feature_dim
            + dims[None, :],
            dx,
            mask=mask,
        )

    @triton.jit
    def _probe_qkv_rms_norm_backward_kernel(
        grad_out,
        qkv,
        q_weight,
        k_weight,
        grad_qkv,
        row_count,
        head_count: tl.constexpr,
        head_dim: tl.constexpr,
        block_m: tl.constexpr,
        block_d: tl.constexpr,
        eps: tl.constexpr,
    ):
        rows = tl.program_id(0) * block_m + tl.arange(0, block_m)
        probe = tl.program_id(1)
        dims = tl.arange(0, block_d)
        mask = (rows[:, None] < row_count) & (dims[None, :] < head_dim)
        tokens = rows[:, None] // head_count
        heads = rows[:, None] % head_count
        base = (tokens * 3 * head_count + heads) * head_dim + dims[None, :]
        probe_offset = probe * row_count * 3 * head_dim

        q = tl.load(qkv + base, mask=mask, other=0.0).to(tl.float32)
        k = tl.load(
            qkv + base + head_count * head_dim, mask=mask, other=0.0
        ).to(tl.float32)
        dq = tl.load(grad_out + probe_offset + base, mask=mask, other=0.0).to(
            tl.float32
        )
        dk = tl.load(
            grad_out + probe_offset + base + head_count * head_dim,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        weight_mask = dims[None, :] < head_dim
        q_w = tl.load(
            q_weight + dims[None, :], mask=weight_mask, other=0.0
        ).to(tl.float32)
        k_w = tl.load(
            k_weight + dims[None, :], mask=weight_mask, other=0.0
        ).to(tl.float32)

        q_rstd = tl.rsqrt(tl.sum(q * q, axis=1) / head_dim + eps)
        k_rstd = tl.rsqrt(tl.sum(k * k, axis=1) / head_dim + eps)
        weighted_dq = dq * q_w
        weighted_dk = dk * k_w
        q_projection = (
            tl.sum(weighted_dq * q, axis=1) * q_rstd * q_rstd / head_dim
        )
        k_projection = (
            tl.sum(weighted_dk * k, axis=1) * k_rstd * k_rstd / head_dim
        )
        dq_input = q_rstd[:, None] * (
            weighted_dq - q * q_projection[:, None]
        )
        dk_input = k_rstd[:, None] * (
            weighted_dk - k * k_projection[:, None]
        )
        tl.store(grad_qkv + probe_offset + base, dq_input, mask=mask)
        tl.store(
            grad_qkv + probe_offset + base + head_count * head_dim,
            dk_input,
            mask=mask,
        )
        dv = tl.load(
            grad_out + probe_offset + base + 2 * head_count * head_dim,
            mask=mask,
            other=0.0,
        )
        tl.store(
            grad_qkv + probe_offset + base + 2 * head_count * head_dim,
            dv,
            mask=mask,
        )

    @triton.jit
    def _probe_attention_backward_kernel(
        grad_out,
        q,
        k,
        v,
        bias,
        cu_seqlens,
        dq,
        dk,
        dv,
        dbias,
        stride_gop,
        stride_got,
        stride_goh,
        stride_god,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_bt,
        stride_bh,
        stride_bq,
        stride_bk,
        stride_dqp,
        stride_dqt,
        stride_dqh,
        stride_dqd,
        stride_dbp,
        stride_dbb,
        stride_dbh,
        stride_dbq,
        stride_dbk,
        batch_count: tl.constexpr,
        head_count: tl.constexpr,
        head_dim: tl.constexpr,
        block_n: tl.constexpr,
        sm_scale: tl.constexpr,
        has_bias: tl.constexpr,
    ):
        program = tl.program_id(0)
        head = program % head_count
        sequence_probe = program // head_count
        sequence = sequence_probe % batch_count
        probe = sequence_probe // batch_count

        start = tl.load(cu_seqlens + sequence)
        stop = tl.load(cu_seqlens + sequence + 1)
        length = stop - start
        rows = tl.arange(0, block_n)
        dims = tl.arange(0, head_dim)
        valid_rows = rows < length
        matrix_mask = valid_rows[:, None] & valid_rows[None, :]

        token_offsets = start + rows
        q_ptrs = (
            q
            + token_offsets[:, None] * stride_qt
            + head * stride_qh
            + dims[None, :] * stride_qd
        )
        q_values = tl.load(
            q_ptrs, mask=valid_rows[:, None], other=0.0
        )
        k_values = tl.load(
            k
            + token_offsets[:, None] * stride_qt
            + head * stride_qh
            + dims[None, :] * stride_qd,
            mask=valid_rows[:, None],
            other=0.0,
        )
        v_values = tl.load(
            v
            + token_offsets[:, None] * stride_qt
            + head * stride_qh
            + dims[None, :] * stride_qd,
            mask=valid_rows[:, None],
            other=0.0,
        )
        grad_values = tl.load(
            grad_out
            + probe * stride_gop
            + token_offsets[:, None] * stride_got
            + head * stride_goh
            + dims[None, :] * stride_god,
            mask=valid_rows[:, None],
            other=0.0,
        )

        scores = tl.dot(q_values, tl.trans(k_values)) * sm_scale
        if has_bias:
            bias_ptrs = (
                bias
                + sequence * stride_bt
                + head * stride_bh
                + rows[:, None] * stride_bq
                + rows[None, :] * stride_bk
            )
            scores += tl.load(bias_ptrs, mask=matrix_mask, other=-float("inf"))
        scores = tl.where(matrix_mask, scores, -float("inf"))
        row_max = tl.max(scores, axis=1)
        row_max = tl.where(valid_rows, row_max, 0.0)
        probabilities = tl.exp(scores - row_max[:, None])
        denominator = tl.sum(probabilities, axis=1)
        denominator = tl.where(valid_rows, denominator, 1.0)
        probabilities /= denominator[:, None]

        dprobabilities = tl.dot(grad_values, tl.trans(v_values))
        correction = tl.sum(dprobabilities * probabilities, axis=1)
        dscores = probabilities * (dprobabilities - correction[:, None])
        dscores_dot = dscores.to(q_values.dtype)
        probabilities_dot = probabilities.to(grad_values.dtype)
        dq_values = tl.dot(dscores_dot, k_values) * sm_scale
        dk_values = tl.dot(tl.trans(dscores_dot), q_values) * sm_scale
        dv_values = tl.dot(tl.trans(probabilities_dot), grad_values)

        output_offsets = (
            probe * stride_dqp
            + token_offsets[:, None] * stride_dqt
            + head * stride_dqh
            + dims[None, :] * stride_dqd
        )
        output_mask = valid_rows[:, None]
        tl.store(dq + output_offsets, dq_values, mask=output_mask)
        tl.store(dk + output_offsets, dk_values, mask=output_mask)
        tl.store(dv + output_offsets, dv_values, mask=output_mask)
        if has_bias:
            dbias_ptrs = (
                dbias
                + probe * stride_dbp
                + sequence * stride_dbb
                + head * stride_dbh
                + rows[:, None] * stride_dbq
                + rows[None, :] * stride_dbk
            )
            tl.store(dbias_ptrs, dscores, mask=matrix_mask)


def supports_probe_attention_backward(
    q: torch.Tensor,
    max_seqlen: int,
) -> bool:
    """Return whether the specialized short-sequence kernel supports ``q``."""
    return (
        HAS_TRITON
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.ndim == 3
        and q.shape[-1] == 32
        and 0 < max_seqlen <= 32
    )


def indexed_scatter_rows(
    x: torch.Tensor,
    row_index: torch.Tensor,
    output_rows: int,
    *,
    row_dim: int = 0,
) -> torch.Tensor:
    """Scatter unique packed rows into a zero-filled dense row dimension."""
    if not HAS_TRITON or not x.is_cuda:
        raise RuntimeError("indexed row scatter requires CUDA Triton")
    x = x.movedim(row_dim, -2).contiguous()
    input_rows = x.shape[-2]
    feature_count = x.shape[-1]
    groups = x.numel() // (input_rows * feature_count)
    output = x.new_zeros((*x.shape[:-2], output_rows, feature_count))
    element_count = x.numel()
    block_size = 256
    _indexed_scatter_rows_kernel[(triton.cdiv(element_count, block_size),)](
        x,
        row_index,
        output,
        element_count,
        input_rows=input_rows,
        output_rows=output_rows,
        feature_count=feature_count,
        block_size=block_size,
    )
    return output.movedim(-2, row_dim)


def indexed_gather_rows(
    x: torch.Tensor,
    row_index: torch.Tensor,
    *,
    row_dim: int = 0,
) -> torch.Tensor:
    """Gather dense rows into the corresponding packed row dimension."""
    if not HAS_TRITON or not x.is_cuda:
        raise RuntimeError("indexed row gather requires CUDA Triton")
    x = x.movedim(row_dim, -2).contiguous()
    input_rows = x.shape[-2]
    output_rows = row_index.numel()
    feature_count = x.shape[-1]
    output = torch.empty(
        (*x.shape[:-2], output_rows, feature_count),
        device=x.device,
        dtype=x.dtype,
    )
    element_count = output.numel()
    block_size = 256
    _indexed_gather_rows_kernel[(triton.cdiv(element_count, block_size),)](
        x,
        row_index,
        output,
        element_count,
        input_rows=input_rows,
        output_rows=output_rows,
        feature_count=feature_count,
        block_size=block_size,
    )
    return output.movedim(-2, row_dim)


def indexed_difference_backward(
    grad_edges: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    node_count: int,
) -> torch.Tensor:
    """Accumulate probe-batched edge-difference gradients into nodes."""
    if not HAS_TRITON or not grad_edges.is_cuda:
        raise RuntimeError("indexed difference backward requires CUDA Triton")
    if grad_edges.ndim not in (2, 3):
        raise RuntimeError(
            "edge gradients must have shape (edges, dim) or "
            "(probes, edges, dim)"
        )
    grad_edges = grad_edges.contiguous()
    edge_count, feature_count = grad_edges.shape[-2:]
    output = grad_edges.new_zeros((*grad_edges.shape[:-2], node_count, feature_count))
    element_count = grad_edges.numel()
    block_size = 256
    _indexed_difference_backward_kernel[
        (triton.cdiv(element_count, block_size),)
    ](
        grad_edges,
        rows,
        cols,
        output,
        element_count,
        edge_count=edge_count,
        node_count=node_count,
        feature_count=feature_count,
        block_size=block_size,
    )
    return output


def indexed_gather_backward(
    grad_values: torch.Tensor,
    indices: torch.Tensor,
    input_rows: int,
) -> torch.Tensor:
    """Scatter-add repeated gather gradients, including a probe dimension."""
    if not HAS_TRITON or not grad_values.is_cuda:
        raise RuntimeError("indexed gather backward requires CUDA Triton")
    if grad_values.ndim not in (2, 3):
        raise RuntimeError(
            "gather gradients must have shape (indices, features) or "
            "(probes, indices, features)"
        )
    grad_values = grad_values.contiguous()
    index_count, feature_count = grad_values.shape[-2:]
    output = grad_values.new_zeros(
        (*grad_values.shape[:-2], input_rows, feature_count)
    )
    element_count = grad_values.numel()
    block_size = 256
    _indexed_gather_backward_kernel[
        (triton.cdiv(element_count, block_size),)
    ](
        grad_values,
        indices,
        output,
        element_count,
        index_count=index_count,
        input_rows=input_rows,
        feature_count=feature_count,
        block_size=block_size,
    )
    return output


def deterministic_segmented_index_sum(
    values: torch.Tensor,
    order: torch.Tensor,
    segment_ptr: torch.Tensor,
) -> torch.Tensor:
    """Sum indexed edge rows into CSR segments in a fixed order.

    ``order[segment_ptr[i]:segment_ptr[i + 1]]`` contains the input rows for
    output row ``i``. A program owns the complete reduction for one output row
    and feature tile, so no atomic update or scheduler-dependent sum order is
    involved. The optional leading dimension is used for probe-batched VJPs.
    """
    if not HAS_TRITON or not values.is_cuda:
        raise RuntimeError("deterministic segmented sum requires CUDA Triton")
    if values.ndim not in (2, 3):
        raise RuntimeError(
            "segmented values must have shape (edges, features) or "
            "(groups, edges, features)"
        )
    if order.ndim != 1 or segment_ptr.ndim != 1:
        raise RuntimeError("order and segment_ptr must be one-dimensional")
    values = values.contiguous()
    order = order.contiguous()
    segment_ptr = segment_ptr.contiguous()
    edge_count, feature_count = values.shape[-2:]
    node_count = segment_ptr.numel() - 1
    output = values.new_empty(
        (*values.shape[:-2], node_count, feature_count)
    )
    if edge_count == 0:
        return output.zero_()
    groups = values.numel() // (edge_count * feature_count)
    if node_count == 0 or feature_count == 0:
        return output
    block_f = min(256, triton.next_power_of_2(feature_count))
    grid = (node_count * triton.cdiv(feature_count, block_f), groups)
    _deterministic_segmented_index_sum_kernel[grid](
        values,
        order,
        segment_ptr,
        output,
        edge_count=edge_count,
        node_count=node_count,
        feature_count=feature_count,
        block_f=block_f,
        num_warps=4,
    )
    return output


def probe_attention_backward(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    bias: torch.Tensor | None = None,
    *,
    packed_output: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor]
):
    """Compute all probe VJPs without replicating saved attention tensors."""
    if not HAS_TRITON:
        raise RuntimeError("probe-aware attention backward requires Triton")
    if grad_out.ndim != 4:
        raise RuntimeError(
            "expected grad_out shape (probes, tokens, heads, dim), got "
            f"{grad_out.shape}"
        )
    probe_count, total_tokens, head_count, head_dim = grad_out.shape
    batch_count = cu_seqlens.numel() - 1
    if not supports_probe_attention_backward(q, max_seqlen):
        raise RuntimeError(
            "probe-aware attention backward requires CUDA BF16/FP16, "
            "head dimension 32, and sequence length at most 32"
        )
    expected = (total_tokens, head_count, head_dim)
    if q.shape != expected or k.shape != expected or v.shape != expected:
        raise RuntimeError("q, k, v, and grad_out layouts do not agree")
    if bias is not None and bias.shape != (
        batch_count,
        head_count,
        max_seqlen,
        max_seqlen,
    ):
        raise RuntimeError(f"unexpected pair-bias shape {bias.shape}")

    grad_out = grad_out.contiguous()
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if packed_output:
        grad_qkv = torch.empty(
            (probe_count, total_tokens, 3, head_count, head_dim),
            device=grad_out.device,
            dtype=grad_out.dtype,
        )
        dq, dk, dv = grad_qkv[:, :, 0], grad_qkv[:, :, 1], grad_qkv[:, :, 2]
    else:
        grad_qkv = None
        dq = torch.empty_like(grad_out)
        dk = torch.empty_like(grad_out)
        dv = torch.empty_like(grad_out)
    if bias is None:
        bias_argument = q.new_empty(0)
        dbias = q.new_empty(0)
        bias_strides = (0, 0, 0, 0)
        dbias_strides = (0, 0, 0, 0, 0)
    else:
        bias_argument = bias.contiguous()
        dbias = torch.zeros(
            (probe_count, *bias.shape), device=bias.device, dtype=bias.dtype
        )
        bias_strides = bias_argument.stride()
        dbias_strides = dbias.stride()

    grid = (probe_count * batch_count * head_count,)
    _probe_attention_backward_kernel[grid](
        grad_out,
        q,
        k,
        v,
        bias_argument,
        cu_seqlens,
        dq,
        dk,
        dv,
        dbias,
        *grad_out.stride(),
        *q.stride(),
        *bias_strides,
        *dq.stride(),
        *dbias_strides,
        batch_count=batch_count,
        head_count=head_count,
        head_dim=head_dim,
        block_n=32,
        sm_scale=1.0 / math.sqrt(head_dim),
        has_bias=bias is not None,
        num_warps=4,
    )
    if grad_qkv is not None:
        return grad_qkv, dbias
    return dq, dk, dv, dbias


def probe_layer_norm_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor:
    """Vectorize an affine-free LayerNorm VJP over Hutchinson probes."""
    if not HAS_TRITON or not x.is_cuda:
        raise RuntimeError("probe-aware LayerNorm backward requires Triton CUDA")
    if grad_out.ndim != x.ndim + 1 or grad_out.shape[1:] != x.shape:
        raise RuntimeError(
            f"expected grad_out shape (probes, {tuple(x.shape)}), got "
            f"{tuple(grad_out.shape)}"
        )
    if x.ndim != 2 or x.shape[-1] <= 0 or x.shape[-1] > 4096:
        raise RuntimeError("probe-aware LayerNorm expects a 2D tensor up to width 4096")
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    mean = mean.reshape(-1).contiguous()
    rstd = rstd.reshape(-1).contiguous()
    grad_x = torch.empty_like(grad_out)
    probe_count, token_count, feature_dim = grad_out.shape
    _probe_layer_norm_backward_kernel[(token_count, probe_count)](
        grad_out,
        x,
        mean,
        rstd,
        grad_x,
        *grad_out.stride(),
        *x.stride(),
        *grad_x.stride(),
        feature_dim=feature_dim,
        block_d=triton.next_power_of_2(feature_dim),
        num_warps=(
            1 if feature_dim <= 64 else 4 if feature_dim < 512 else 8
        ),
    )
    return grad_x


def probe_silu_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Apply a SiLU VJP for all probes in one pointwise kernel."""
    if not HAS_TRITON or not x.is_cuda:
        raise RuntimeError("probe-aware SiLU backward requires Triton CUDA")
    if grad_out.ndim != x.ndim + 1 or grad_out.shape[1:] != x.shape:
        raise RuntimeError(
            f"expected grad_out shape (probes, {tuple(x.shape)}), got "
            f"{tuple(grad_out.shape)}"
        )
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    grad_x = torch.empty_like(grad_out)
    element_count = grad_out.numel()
    block_size = 256
    _probe_silu_backward_kernel[(triton.cdiv(element_count, block_size),)](
        grad_out,
        x,
        grad_x,
        element_count,
        x.numel(),
        block_size=block_size,
    )
    return grad_x


def probe_rms_norm_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Vectorize an affine RMSNorm input VJP over Hutchinson probes."""
    if not HAS_TRITON or not x.is_cuda:
        raise RuntimeError("probe-aware RMSNorm backward requires Triton CUDA")
    if grad_out.ndim != x.ndim + 1 or grad_out.shape[1:] != x.shape:
        raise RuntimeError(
            f"expected grad_out shape (probes, {tuple(x.shape)}), got "
            f"{tuple(grad_out.shape)}"
        )
    feature_dim = x.shape[-1]
    if feature_dim <= 0 or feature_dim > 4096 or weight.shape != (feature_dim,):
        raise RuntimeError("unsupported RMSNorm feature or weight shape")
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    weight = weight.contiguous()
    grad_x = torch.empty_like(grad_out)
    probe_count = grad_out.shape[0]
    row_count = x.numel() // feature_dim
    block_m = 8 if feature_dim <= 64 else 1
    _probe_rms_norm_backward_kernel[(triton.cdiv(row_count, block_m), probe_count)](
        grad_out,
        x,
        weight,
        grad_x,
        row_count,
        block_m=block_m,
        feature_dim=feature_dim,
        block_d=triton.next_power_of_2(feature_dim),
        eps=eps,
        num_warps=(
            1 if feature_dim <= 64 else 4 if feature_dim < 512 else 8
        ),
    )
    return grad_x


def probe_swiglu_backward(
    grad_out: torch.Tensor,
    gate: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the gated SiLU product VJP for every probe in one kernel."""
    if not HAS_TRITON or not gate.is_cuda:
        raise RuntimeError("probe-aware SwiGLU backward requires Triton CUDA")
    if gate.shape != value.shape or grad_out.shape[1:] != gate.shape:
        raise RuntimeError("SwiGLU gate, value, and batched gradient shapes disagree")
    grad_out = grad_out.contiguous()
    gate = gate.contiguous()
    value = value.contiguous()
    grad_gate = torch.empty_like(grad_out)
    grad_value = torch.empty_like(grad_out)
    element_count = grad_out.numel()
    block_size = 256
    _probe_swiglu_backward_kernel[(triton.cdiv(element_count, block_size),)](
        grad_out,
        gate,
        value,
        grad_gate,
        grad_value,
        element_count,
        gate.numel(),
        block_size=block_size,
    )
    return grad_gate, grad_value


def probe_indexed_scale_backward(
    grad_out: torch.Tensor,
    scale: torch.Tensor,
    batch_idx: torch.Tensor,
    *,
    add_one: bool,
) -> torch.Tensor:
    """Multiply probe gradients by graph-level scales in packed layout."""
    if not HAS_TRITON or not scale.is_cuda:
        raise RuntimeError("probe-aware indexed scaling requires Triton CUDA")
    if (
        grad_out.ndim != 3
        or scale.ndim != 2
        or batch_idx.ndim != 1
        or grad_out.shape[1] != batch_idx.numel()
        or grad_out.shape[2] != scale.shape[1]
    ):
        raise RuntimeError("indexed scale and batched gradient shapes disagree")
    grad_out = grad_out.contiguous()
    scale = scale.contiguous()
    batch_idx = batch_idx.contiguous()
    grad_x = torch.empty_like(grad_out)
    element_count = grad_out.numel()
    block_size = 256
    _probe_indexed_scale_backward_kernel[
        (triton.cdiv(element_count, block_size),)
    ](
        grad_out,
        scale,
        batch_idx,
        grad_x,
        element_count,
        row_count=grad_out.shape[1],
        feature_dim=grad_out.shape[2],
        add_one=add_one,
        block_size=block_size,
    )
    return grad_x


def probe_qkv_rms_norm_backward(
    grad_out: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse probe-batched Q/K RMSNorm VJPs with QKV gradient packing."""
    if not HAS_TRITON or not qkv.is_cuda:
        raise RuntimeError("probe-aware packed QK normalization requires Triton CUDA")
    if (
        qkv.ndim != 4
        or qkv.shape[1] != 3
        or qkv.shape[-1] != 32
        or grad_out.shape[1:] != qkv.shape
        or q_weight.shape != (32,)
        or k_weight.shape != (32,)
    ):
        raise RuntimeError("packed QKV normalization shapes are unsupported")
    grad_out = grad_out.contiguous()
    qkv = qkv.contiguous()
    q_weight = q_weight.contiguous()
    k_weight = k_weight.contiguous()
    grad_qkv = torch.empty_like(grad_out)
    probe_count = grad_out.shape[0]
    head_count = qkv.shape[2]
    row_count = qkv.shape[0] * head_count
    block_m = 8
    _probe_qkv_rms_norm_backward_kernel[
        (triton.cdiv(row_count, block_m), probe_count)
    ](
        grad_out,
        qkv,
        q_weight,
        k_weight,
        grad_qkv,
        row_count,
        head_count=head_count,
        head_dim=32,
        block_m=block_m,
        block_d=32,
        eps=eps,
        num_warps=1,
    )
    return grad_qkv
