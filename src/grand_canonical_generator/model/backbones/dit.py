"""
DiT (Diffusion Transformer) backbone for molecular generation.

Adapted from: https://github.com/facebookresearch/DiT
and https://github.com/facebookresearch/all-atom-diffusion-transformer

Uses adaptive Layer Normalization (adaLN-Zero) for conditioning instead of
concatenating conditioning embeddings to node features as in the standard
Transformer backbone. The conditioning signal (time, node count, optional
molecular properties) is injected via scale/shift/gate parameters in each
transformer block.

Nodewise operations use packed ``(total_N, d)`` layout. Pair-biased attention
uses dense padding; bias-free attention uses packed variable-length
FlashAttention on CUDA. CPU and unsupported-dtype fallbacks use dense SDPA
with a padding mask.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Any

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.nn.attention import SDPBackend, sdpa_kernel
from omegaconf import DictConfig
from torch_geometric.utils import scatter, to_dense_batch

from grand_canonical_generator.dataset.core.atomic_data import ChemBatch
from grand_canonical_generator.model.backbones.kernels.attention_vjp_triton import (
    deterministic_segmented_index_sum,
    indexed_gather_rows,
    indexed_difference_backward,
    indexed_gather_backward,
    indexed_scatter_rows,
    probe_attention_backward,
    probe_indexed_scale_backward,
    probe_layer_norm_backward,
    probe_qkv_rms_norm_backward,
    probe_rms_norm_backward,
    probe_silu_backward,
    probe_swiglu_backward,
    supports_probe_attention_backward,
)
from grand_canonical_generator.model.assembly import apply_optional_heads, instantiate_optional_module
from grand_canonical_generator.model.pair_geometry import PairGeometry
from grand_canonical_generator.utils.periodic import minimum_image, periodic_radius_graph

try:
    from flash_attn import flash_attn_varlen_qkvpacked_func  # type: ignore

    _HAS_FLASH_ATTN = True
except ImportError:  # pragma: no cover - exercised when flash-attn is absent
    flash_attn_varlen_qkvpacked_func = None
    _HAS_FLASH_ATTN = False


def _native_flash_attention_backward(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rng_state: torch.Tensor,
    max_seqlen: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call PyTorch's packed FlashAttention backward without functorch."""
    unused = torch.empty(0, device=q.device)
    return torch.ops.aten._flash_attention_backward(
        grad_out.contiguous(), q, k, v, out, lse,
        cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
        0.0, False, rng_state, unused,
    )


def _aligned_repeated_flash_lse(
    lse: torch.Tensor,
    probe_count: int,
    total_tokens: int,
    alignment: int = 8,
) -> torch.Tensor:
    """Repeat packed CUDA LSE values and append aligned dummy-token slots."""
    if lse.ndim != 2 or lse.shape[-1] != total_tokens:
        raise RuntimeError(
            "expected packed FlashAttention LSE with shape "
            f"(heads, {total_tokens}), got {tuple(lse.shape)}"
        )
    repeated = (
        lse[:, None, :]
        .expand(-1, probe_count, -1)
        .reshape(lse.shape[0], probe_count * total_tokens)
    )
    width = repeated.shape[-1]
    aligned_width = ((width + alignment - 1) // alignment) * alignment
    if width == aligned_width:
        return repeated
    return torch.nn.functional.pad(repeated, (0, aligned_width - width))


def _probe_batched_native_flash_attention_backward(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rng_state: torch.Tensor,
    max_seqlen: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a probe-aware kernel, falling back to replicated packed sequences."""
    probe_count, total_tokens = grad_out.shape[:2]
    if supports_probe_attention_backward(q, max_seqlen):
        dq, dk, dv, _ = probe_attention_backward(
            grad_out, q, k, v, cu_seqlens, max_seqlen
        )
        return dq, dk, dv

    repeated_tokens = probe_count * total_tokens
    padded_tokens = ((repeated_tokens + 7) // 8) * 8
    dummy_tokens = padded_tokens - repeated_tokens

    def _repeat_tokens(tensor: torch.Tensor) -> torch.Tensor:
        repeated = (
            tensor.unsqueeze(0)
            .expand(probe_count, *tensor.shape)
            .reshape(repeated_tokens, *tensor.shape[1:])
            .contiguous()
        )
        return torch.nn.functional.pad(
            repeated, (0, 0, 0, 0, 0, dummy_tokens)
        )

    lengths = cu_seqlens.diff().repeat(probe_count)
    if dummy_tokens:
        lengths = torch.cat(
            [lengths, lengths.new_ones(dummy_tokens)], dim=0
        )
    repeated_cu_seqlens = torch.nn.functional.pad(
        lengths.cumsum(0), (1, 0)
    ).to(dtype=torch.int32)
    repeated_lse = _aligned_repeated_flash_lse(
        lse, probe_count, total_tokens
    )
    dq, dk, dv = _native_flash_attention_backward(
        torch.nn.functional.pad(
            grad_out.reshape(repeated_tokens, *grad_out.shape[2:]),
            (0, 0, 0, 0, 0, dummy_tokens),
        ),
        _repeat_tokens(q),
        _repeat_tokens(k),
        _repeat_tokens(v),
        _repeat_tokens(out),
        repeated_lse,
        repeated_cu_seqlens,
        rng_state,
        max_seqlen,
    )
    result_shape = (probe_count, total_tokens, *q.shape[1:])
    return (
        dq[:repeated_tokens].reshape(result_shape),
        dk[:repeated_tokens].reshape(result_shape),
        dv[:repeated_tokens].reshape(result_shape),
    )


# PyTorch 2.8's packed FlashAttention backward has no correct batching rule.
# Put it behind a private operator so only this model's opt-in path changes.
if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_native_flash_attention_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _native_flash_attention_backward_op(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rng_state: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _native_flash_attention_backward(
            grad_out, q, k, v, out, lse, cu_seqlens, rng_state, max_seqlen
        )

    @_native_flash_attention_backward_op.register_fake
    def _native_flash_attention_backward_fake(
        grad_out,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        rng_state,
        max_seqlen,
    ):
        del grad_out, out, lse, cu_seqlens, rng_state, max_seqlen
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    @_native_flash_attention_backward_op.register_vmap
    def _native_flash_attention_backward_vmap(
        _info,
        in_dims,
        grad_out,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        rng_state,
        max_seqlen,
    ):
        grad_out_dim, *saved_dims = in_dims
        if grad_out_dim is None or any(dim is not None for dim in saved_dims):
            raise RuntimeError(
                "batched FlashAttention VJP expects only grad_out to carry "
                "the probe dimension"
            )
        grad_out = grad_out.movedim(grad_out_dim, 0)
        gradients = _probe_batched_native_flash_attention_backward(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens,
            rng_state,
            max_seqlen,
        )
        return gradients, (0, 0, 0)

    # ``torch.autograd.grad(is_grads_batched=True)`` still uses PyTorch's
    # legacy BatchedTensor transform in 2.8, rather than torch.vmap's
    # FuncTorchBatched key. Register the equivalent rule for that dispatcher.
    _LEGACY_BATCHED_FLASH_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _native_flash_attention_backward_legacy_vmap(
        grad_out,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        rng_state,
        max_seqlen,
    ):
        # is_grads_batched creates one, non-nested legacy vmap level. The
        # batch-size argument is ignored when the requested level is present.
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        gradients = _probe_batched_native_flash_attention_backward(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens,
            rng_state,
            max_seqlen,
        )
        return tuple(torch._add_batch_dim(gradient, 0, 1) for gradient in gradients)

    _LEGACY_BATCHED_FLASH_VJP_LIBRARY.impl(
        "_native_flash_attention_backward",
        _native_flash_attention_backward_legacy_vmap,
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _native_flash_attention_backward_op = None


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_biased_attention_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _biased_attention_backward_op(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bias: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dq, dk, dv, dbias = probe_attention_backward(
            grad_out.unsqueeze(0),
            q,
            k,
            v,
            cu_seqlens,
            max_seqlen,
            bias,
        )
        return dq[0], dk[0], dv[0], dbias[0]

    @_biased_attention_backward_op.register_fake
    def _biased_attention_backward_fake(
        grad_out,
        q,
        k,
        v,
        bias,
        cu_seqlens,
        max_seqlen,
    ):
        del grad_out, cu_seqlens, max_seqlen
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty_like(v),
            torch.empty_like(bias),
        )

    @_biased_attention_backward_op.register_vmap
    def _biased_attention_backward_vmap(
        _info,
        in_dims,
        grad_out,
        q,
        k,
        v,
        bias,
        cu_seqlens,
        max_seqlen,
    ):
        grad_out_dim, *saved_dims = in_dims
        if grad_out_dim is None or any(dim is not None for dim in saved_dims):
            raise RuntimeError(
                "batched biased-attention VJP expects only grad_out to carry "
                "the probe dimension"
            )
        gradients = probe_attention_backward(
            grad_out.movedim(grad_out_dim, 0),
            q,
            k,
            v,
            cu_seqlens,
            max_seqlen,
            bias,
        )
        return gradients, (0, 0, 0, 0)

    _LEGACY_BATCHED_BIASED_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _biased_attention_backward_legacy_vmap(
        grad_out,
        q,
        k,
        v,
        bias,
        cu_seqlens,
        max_seqlen,
    ):
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        gradients = probe_attention_backward(
            grad_out,
            q,
            k,
            v,
            cu_seqlens,
            max_seqlen,
            bias,
        )
        return tuple(
            torch._add_batch_dim(gradient, 0, 1) for gradient in gradients
        )

    _LEGACY_BATCHED_BIASED_VJP_LIBRARY.impl(
        "_biased_attention_backward",
        _biased_attention_backward_legacy_vmap,
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _biased_attention_backward_op = None


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_packed_flash_attention_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _packed_flash_attention_backward_op(
        grad_out: torch.Tensor,
        qkv: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rng_state: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        q, k, v = qkv.unbind(dim=1)
        return torch.stack(
            _native_flash_attention_backward(
                grad_out, q, k, v, out, lse, cu_seqlens, rng_state, max_seqlen
            ),
            dim=1,
        )

    @_packed_flash_attention_backward_op.register_fake
    def _packed_flash_attention_backward_fake(
        grad_out, qkv, out, lse, cu_seqlens, rng_state, max_seqlen
    ):
        del grad_out, out, lse, cu_seqlens, rng_state, max_seqlen
        return torch.empty_like(qkv)

    @_packed_flash_attention_backward_op.register_vmap
    def _packed_flash_attention_backward_vmap(
        _info, in_dims, grad_out, qkv, out, lse, cu_seqlens, rng_state,
        max_seqlen
    ):
        grad_dim, *saved_dims = in_dims
        if grad_dim is None or any(dim is not None for dim in saved_dims):
            raise RuntimeError(
                "packed FlashAttention VJP expects only grad_out batched"
            )
        q, k, v = qkv.unbind(dim=1)
        grad_qkv, _ = probe_attention_backward(
            grad_out.movedim(grad_dim, 0), q, k, v, cu_seqlens,
            max_seqlen, packed_output=True,
        )
        return grad_qkv, 0

    _LEGACY_BATCHED_PACKED_FLASH_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _packed_flash_attention_backward_legacy_vmap(
        grad_out, qkv, out, lse, cu_seqlens, rng_state, max_seqlen
    ):
        del out, lse, rng_state
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        q, k, v = qkv.unbind(dim=1)
        grad_qkv, _ = probe_attention_backward(
            grad_out, q, k, v, cu_seqlens, max_seqlen, packed_output=True
        )
        return torch._add_batch_dim(grad_qkv, 0, 1)

    _LEGACY_BATCHED_PACKED_FLASH_VJP_LIBRARY.impl(
        "_packed_flash_attention_backward",
        _packed_flash_attention_backward_legacy_vmap,
    )

    @torch.library.custom_op(
        "grand_canonical_generator::_packed_biased_attention_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _packed_biased_attention_backward_op(
        grad_out: torch.Tensor,
        qkv: torch.Tensor,
        bias: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v = qkv.unbind(dim=1)
        grad_qkv, dbias = probe_attention_backward(
            grad_out.unsqueeze(0), q, k, v, cu_seqlens, max_seqlen, bias,
            packed_output=True,
        )
        return grad_qkv[0], dbias[0]

    @_packed_biased_attention_backward_op.register_fake
    def _packed_biased_attention_backward_fake(
        grad_out, qkv, bias, cu_seqlens, max_seqlen
    ):
        del grad_out, cu_seqlens, max_seqlen
        return torch.empty_like(qkv), torch.empty_like(bias)

    @_packed_biased_attention_backward_op.register_vmap
    def _packed_biased_attention_backward_vmap(
        _info, in_dims, grad_out, qkv, bias, cu_seqlens, max_seqlen
    ):
        grad_dim, *saved_dims = in_dims
        if grad_dim is None or any(dim is not None for dim in saved_dims):
            raise RuntimeError(
                "packed biased-attention VJP expects only grad_out batched"
            )
        q, k, v = qkv.unbind(dim=1)
        gradients = probe_attention_backward(
            grad_out.movedim(grad_dim, 0), q, k, v, cu_seqlens,
            max_seqlen, bias, packed_output=True,
        )
        return gradients, (0, 0)

    _LEGACY_BATCHED_PACKED_BIASED_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _packed_biased_attention_backward_legacy_vmap(
        grad_out, qkv, bias, cu_seqlens, max_seqlen
    ):
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        q, k, v = qkv.unbind(dim=1)
        gradients = probe_attention_backward(
            grad_out, q, k, v, cu_seqlens, max_seqlen, bias,
            packed_output=True,
        )
        return tuple(
            torch._add_batch_dim(gradient, 0, 1) for gradient in gradients
        )

    _LEGACY_BATCHED_PACKED_BIASED_VJP_LIBRARY.impl(
        "_packed_biased_attention_backward",
        _packed_biased_attention_backward_legacy_vmap,
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _packed_flash_attention_backward_op = None
    _packed_biased_attention_backward_op = None


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_indexed_gather_rows",
        mutates_args=(),
        device_types="cuda",
    )
    def _indexed_gather_rows_op(
        x: torch.Tensor, row_index: torch.Tensor, row_dim: int
    ) -> torch.Tensor:
        return indexed_gather_rows(x, row_index, row_dim=row_dim)

    @_indexed_gather_rows_op.register_fake
    def _indexed_gather_rows_fake(x, row_index, row_dim):
        shape = list(x.shape)
        shape[row_dim] = row_index.numel()
        return x.new_empty(shape)

    @_indexed_gather_rows_op.register_vmap
    def _indexed_gather_rows_vmap(_info, in_dims, x, row_index, row_dim):
        x_dim, index_dim, row_dim_dim = in_dims
        if x_dim is None or index_dim is not None or row_dim_dim is not None:
            raise RuntimeError("indexed gather expects only its values batched")
        x = x.movedim(x_dim, 0)
        return indexed_gather_rows(x, row_index, row_dim=row_dim + 1), 0

    _LEGACY_BATCHED_INDEXED_GATHER_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _indexed_gather_rows_legacy_vmap(x, row_index, row_dim):
        x = torch._remove_batch_dim(x, 1, 0, 0)
        result = indexed_gather_rows(x, row_index, row_dim=row_dim + 1)
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_INDEXED_GATHER_LIBRARY.impl(
        "_indexed_gather_rows", _indexed_gather_rows_legacy_vmap
    )

    @torch.library.custom_op(
        "grand_canonical_generator::_indexed_scatter_rows",
        mutates_args=(),
        device_types="cuda",
    )
    def _indexed_scatter_rows_op(
        x: torch.Tensor,
        row_index: torch.Tensor,
        output_rows: int,
        row_dim: int,
    ) -> torch.Tensor:
        return indexed_scatter_rows(
            x, row_index, output_rows, row_dim=row_dim
        )

    @_indexed_scatter_rows_op.register_fake
    def _indexed_scatter_rows_fake(x, row_index, output_rows, row_dim):
        del row_index
        shape = list(x.shape)
        shape[row_dim] = output_rows
        return x.new_empty(shape)

    @_indexed_scatter_rows_op.register_vmap
    def _indexed_scatter_rows_vmap(
        _info, in_dims, x, row_index, output_rows, row_dim
    ):
        x_dim, index_dim, output_rows_dim, row_dim_dim = in_dims
        if (
            x_dim is None
            or index_dim is not None
            or output_rows_dim is not None
            or row_dim_dim is not None
        ):
            raise RuntimeError("indexed scatter expects only its values batched")
        x = x.movedim(x_dim, 0)
        return (
            indexed_scatter_rows(
                x, row_index, output_rows, row_dim=row_dim + 1
            ),
            0,
        )

    _LEGACY_BATCHED_INDEXED_SCATTER_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _indexed_scatter_rows_legacy_vmap(
        x, row_index, output_rows, row_dim
    ):
        x = torch._remove_batch_dim(x, 1, 0, 0)
        result = indexed_scatter_rows(
            x, row_index, output_rows, row_dim=row_dim + 1
        )
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_INDEXED_SCATTER_LIBRARY.impl(
        "_indexed_scatter_rows", _indexed_scatter_rows_legacy_vmap
    )

else:  # pragma: no cover
    _indexed_gather_rows_op = None
    _indexed_scatter_rows_op = None


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_indexed_difference_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _indexed_difference_backward_op(
        grad_edges: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
        node_count: int,
    ) -> torch.Tensor:
        return indexed_difference_backward(
            grad_edges, rows, cols, node_count
        )

    @_indexed_difference_backward_op.register_fake
    def _indexed_difference_backward_fake(
        grad_edges, rows, cols, node_count
    ):
        del rows, cols
        return grad_edges.new_empty(
            (*grad_edges.shape[:-2], node_count, grad_edges.shape[-1])
        )

    @_indexed_difference_backward_op.register_vmap
    def _indexed_difference_backward_vmap(
        _info, in_dims, grad_edges, rows, cols, node_count
    ):
        grad_dim, rows_dim, cols_dim, count_dim = in_dims
        if (
            grad_dim is None
            or rows_dim is not None
            or cols_dim is not None
            or count_dim is not None
        ):
            raise RuntimeError(
                "indexed difference expects only edge gradients batched"
            )
        result = indexed_difference_backward(
            grad_edges.movedim(grad_dim, 0), rows, cols, node_count
        )
        return result, 0

    _LEGACY_BATCHED_INDEXED_DIFFERENCE_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _indexed_difference_backward_legacy_vmap(
        grad_edges, rows, cols, node_count
    ):
        grad_edges = torch._remove_batch_dim(grad_edges, 1, 0, 0)
        result = indexed_difference_backward(
            grad_edges, rows, cols, node_count
        )
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_INDEXED_DIFFERENCE_LIBRARY.impl(
        "_indexed_difference_backward",
        _indexed_difference_backward_legacy_vmap,
    )

else:  # pragma: no cover
    _indexed_difference_backward_op = None


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_indexed_gather_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _indexed_gather_backward_op(
        grad_values: torch.Tensor,
        indices: torch.Tensor,
        input_rows: int,
    ) -> torch.Tensor:
        return indexed_gather_backward(grad_values, indices, input_rows)

    @_indexed_gather_backward_op.register_fake
    def _indexed_gather_backward_fake(grad_values, indices, input_rows):
        del indices
        return grad_values.new_empty(
            (*grad_values.shape[:-2], input_rows, grad_values.shape[-1])
        )

    @_indexed_gather_backward_op.register_vmap
    def _indexed_gather_backward_vmap(
        _info, in_dims, grad_values, indices, input_rows
    ):
        grad_dim, indices_dim, input_rows_dim = in_dims
        if (
            grad_dim is None
            or indices_dim is not None
            or input_rows_dim is not None
        ):
            raise RuntimeError(
                "indexed gather backward expects only gradients batched"
            )
        result = indexed_gather_backward(
            grad_values.movedim(grad_dim, 0), indices, input_rows
        )
        return result, 0

    _LEGACY_BATCHED_GATHER_BACKWARD_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _indexed_gather_backward_legacy_vmap(
        grad_values, indices, input_rows
    ):
        grad_values = torch._remove_batch_dim(grad_values, 1, 0, 0)
        result = indexed_gather_backward(grad_values, indices, input_rows)
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_GATHER_BACKWARD_LIBRARY.impl(
        "_indexed_gather_backward", _indexed_gather_backward_legacy_vmap
    )

else:  # pragma: no cover
    _indexed_gather_backward_op = None


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_deterministic_segmented_index_sum",
        mutates_args=(),
        device_types="cuda",
    )
    def _deterministic_segmented_index_sum_op(
        values: torch.Tensor,
        order: torch.Tensor,
        segment_ptr: torch.Tensor,
    ) -> torch.Tensor:
        return deterministic_segmented_index_sum(values, order, segment_ptr)

    @_deterministic_segmented_index_sum_op.register_fake
    def _deterministic_segmented_index_sum_fake(values, order, segment_ptr):
        del order
        return values.new_empty(
            (*values.shape[:-2], segment_ptr.numel() - 1, values.shape[-1])
        )

    @_deterministic_segmented_index_sum_op.register_vmap
    def _deterministic_segmented_index_sum_vmap(
        _info, in_dims, values, order, segment_ptr
    ):
        values_dim, order_dim, ptr_dim = in_dims
        if values_dim is None or order_dim is not None or ptr_dim is not None:
            raise RuntimeError(
                "segmented index sum expects only its values batched"
            )
        result = deterministic_segmented_index_sum(
            values.movedim(values_dim, 0), order, segment_ptr
        )
        return result, 0

    _LEGACY_BATCHED_SEGMENTED_SUM_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _deterministic_segmented_index_sum_legacy_vmap(
        values, order, segment_ptr
    ):
        values = torch._remove_batch_dim(values, 1, 0, 0)
        result = deterministic_segmented_index_sum(values, order, segment_ptr)
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_SEGMENTED_SUM_LIBRARY.impl(
        "_deterministic_segmented_index_sum",
        _deterministic_segmented_index_sum_legacy_vmap,
    )

else:  # pragma: no cover
    _deterministic_segmented_index_sum_op = None


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_probe_layer_norm_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _probe_layer_norm_backward_op(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
    ) -> torch.Tensor:
        feature_dim = x.shape[-1]
        return torch.ops.aten.native_layer_norm_backward(
            grad_out,
            x,
            [feature_dim],
            mean,
            rstd,
            None,
            None,
            (True, False, False),
        )[0]

    @_probe_layer_norm_backward_op.register_fake
    def _probe_layer_norm_backward_fake(grad_out, x, mean, rstd):
        del x, mean, rstd
        return torch.empty_like(grad_out)

    @_probe_layer_norm_backward_op.register_vmap
    def _probe_layer_norm_backward_vmap(
        _info, in_dims, grad_out, x, mean, rstd
    ):
        grad_out_dim, x_dim, mean_dim, rstd_dim = in_dims
        if (
            grad_out_dim is None
            or x_dim is not None
            or mean_dim is not None
            or rstd_dim is not None
        ):
            raise RuntimeError(
                "probe-aware LayerNorm expects only grad_out to be batched"
            )
        result = probe_layer_norm_backward(
            grad_out.movedim(grad_out_dim, 0), x, mean, rstd
        )
        return result, 0

    _LEGACY_BATCHED_LAYER_NORM_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _probe_layer_norm_backward_legacy_vmap(grad_out, x, mean, rstd):
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        result = probe_layer_norm_backward(grad_out, x, mean, rstd)
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_LAYER_NORM_VJP_LIBRARY.impl(
        "_probe_layer_norm_backward",
        _probe_layer_norm_backward_legacy_vmap,
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _probe_layer_norm_backward_op = None


class _TorchProbeLayerNorm(torch.autograd.Function):
    """Affine-free LayerNorm with a probe-aware reverse-mode rule."""

    @staticmethod
    def forward(x: torch.Tensor, eps: float):
        return torch.ops.aten.native_layer_norm(
            x, [x.shape[-1]], None, None, eps
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, _eps = inputs
        _normalized, mean, rstd = output
        ctx.save_for_backward(x, mean, rstd)
        ctx.mark_non_differentiable(mean, rstd)

    @staticmethod
    def backward(ctx, grad_out, _grad_mean, _grad_rstd):
        x, mean, rstd = ctx.saved_tensors
        if _probe_layer_norm_backward_op is None:
            raise RuntimeError("probe-aware LayerNorm VJP requires PyTorch 2.8")
        return _probe_layer_norm_backward_op(grad_out, x, mean, rstd), None


class _ProbeAwareLayerNorm(nn.LayerNorm):
    """Use the specialized VJP only under the explicit Flash VJP opt-in."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            BATCHED_FLASH_VJP
            and x.is_cuda
            and x.ndim == 2
            and not self.elementwise_affine
        ):
            return _TorchProbeLayerNorm.apply(x, self.eps)[0]
        return super().forward(x)


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_probe_silu_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _probe_silu_backward_op(
        grad_out: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        return torch.ops.aten.silu_backward(grad_out, x)

    @_probe_silu_backward_op.register_fake
    def _probe_silu_backward_fake(grad_out, x):
        del x
        return torch.empty_like(grad_out)

    @_probe_silu_backward_op.register_vmap
    def _probe_silu_backward_vmap(_info, in_dims, grad_out, x):
        grad_out_dim, x_dim = in_dims
        if grad_out_dim is None or x_dim is not None:
            raise RuntimeError("probe-aware SiLU expects only grad_out to be batched")
        result = probe_silu_backward(grad_out.movedim(grad_out_dim, 0), x)
        return result, 0

    _LEGACY_BATCHED_SILU_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _probe_silu_backward_legacy_vmap(grad_out, x):
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        result = probe_silu_backward(grad_out, x)
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_SILU_VJP_LIBRARY.impl(
        "_probe_silu_backward", _probe_silu_backward_legacy_vmap
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _probe_silu_backward_op = None


class _TorchProbeSiLU(torch.autograd.Function):
    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)

    @staticmethod
    def setup_context(ctx, inputs, _output):
        ctx.save_for_backward(inputs[0])

    @staticmethod
    def backward(ctx, grad_out):
        if _probe_silu_backward_op is None:
            raise RuntimeError("probe-aware SiLU VJP requires PyTorch 2.8")
        return _probe_silu_backward_op(grad_out, ctx.saved_tensors[0])


def probe_silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU with an opt-in probe-aware reverse-mode implementation."""
    if BATCHED_FLASH_VJP and x.is_cuda:
        return _TorchProbeSiLU.apply(x)
    return F.silu(x)


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_probe_rms_norm_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _probe_rms_norm_backward_op(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        rstd = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        weighted_grad = grad_out.float() * weight.float()
        projection = (
            (weighted_grad * x.float()).mean(dim=-1, keepdim=True)
            * rstd.square()
        )
        return (rstd * (weighted_grad - x.float() * projection)).to(x.dtype)

    @_probe_rms_norm_backward_op.register_fake
    def _probe_rms_norm_backward_fake(grad_out, x, weight, eps):
        del x, weight, eps
        return torch.empty_like(grad_out)

    @_probe_rms_norm_backward_op.register_vmap
    def _probe_rms_norm_backward_vmap(
        _info, in_dims, grad_out, x, weight, eps
    ):
        grad_out_dim, x_dim, weight_dim, eps_dim = in_dims
        if (
            grad_out_dim is None
            or x_dim is not None
            or weight_dim is not None
            or eps_dim is not None
        ):
            raise RuntimeError(
                "probe-aware RMSNorm expects only grad_out to be batched"
            )
        result = probe_rms_norm_backward(
            grad_out.movedim(grad_out_dim, 0), x, weight, eps
        )
        return result, 0

    _LEGACY_BATCHED_RMS_NORM_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _probe_rms_norm_backward_legacy_vmap(grad_out, x, weight, eps):
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        result = probe_rms_norm_backward(grad_out, x, weight, eps)
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_RMS_NORM_VJP_LIBRARY.impl(
        "_probe_rms_norm_backward", _probe_rms_norm_backward_legacy_vmap
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _probe_rms_norm_backward_op = None


class _TorchProbeRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        x: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), weight, eps)

    @staticmethod
    def setup_context(ctx, inputs, _output):
        x, weight, eps = inputs
        ctx.save_for_backward(x, weight)
        ctx.eps = eps

    @staticmethod
    def backward(ctx, grad_out):
        if _probe_rms_norm_backward_op is None:
            raise RuntimeError("probe-aware RMSNorm VJP requires PyTorch 2.8")
        x, weight = ctx.saved_tensors
        grad_x = _probe_rms_norm_backward_op(
            grad_out, x, weight, ctx.eps
        )
        return grad_x, None, None


def probe_rms_norm(x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
    """RMSNorm with an opt-in probe-aware input VJP for frozen models."""
    if (
        BATCHED_FLASH_VJP
        and x.is_cuda
        and isinstance(norm, nn.RMSNorm)
        and norm.weight is not None
        and not norm.weight.requires_grad
    ):
        return _TorchProbeRMSNorm.apply(x, norm.weight, norm.eps)
    return norm(x)


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_probe_qkv_rms_norm_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _probe_qkv_rms_norm_backward_op(
        grad_out: torch.Tensor,
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        gradients = []
        for grad, value, weight in (
            (grad_out[:, 0], qkv[:, 0], q_weight),
            (grad_out[:, 1], qkv[:, 1], k_weight),
        ):
            rstd = torch.rsqrt(
                value.float().square().mean(dim=-1, keepdim=True) + eps
            )
            weighted = grad.float() * weight.float()
            projection = (
                (weighted * value.float()).mean(dim=-1, keepdim=True)
                * rstd.square()
            )
            gradients.append(
                (rstd * (weighted - value.float() * projection)).to(value.dtype)
            )
        return torch.stack((gradients[0], gradients[1], grad_out[:, 2]), dim=1)

    @_probe_qkv_rms_norm_backward_op.register_fake
    def _probe_qkv_rms_norm_backward_fake(
        grad_out, qkv, q_weight, k_weight, eps
    ):
        del qkv, q_weight, k_weight, eps
        return torch.empty_like(grad_out)

    @_probe_qkv_rms_norm_backward_op.register_vmap
    def _probe_qkv_rms_norm_backward_vmap(
        _info, in_dims, grad_out, qkv, q_weight, k_weight, eps
    ):
        grad_dim, qkv_dim, qw_dim, kw_dim, eps_dim = in_dims
        if (
            grad_dim is None
            or qkv_dim is not None
            or qw_dim is not None
            or kw_dim is not None
            or eps_dim is not None
        ):
            raise RuntimeError(
                "probe-aware packed QK normalization expects only grad_out batched"
            )
        result = probe_qkv_rms_norm_backward(
            grad_out.movedim(grad_dim, 0), qkv, q_weight, k_weight, eps
        )
        return result, 0

    _LEGACY_BATCHED_QKV_RMS_NORM_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _probe_qkv_rms_norm_backward_legacy_vmap(
        grad_out, qkv, q_weight, k_weight, eps
    ):
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        result = probe_qkv_rms_norm_backward(
            grad_out, qkv, q_weight, k_weight, eps
        )
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_QKV_RMS_NORM_VJP_LIBRARY.impl(
        "_probe_qkv_rms_norm_backward",
        _probe_qkv_rms_norm_backward_legacy_vmap,
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _probe_qkv_rms_norm_backward_op = None


class _TorchProbeQKVRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(qkv, q_weight, k_weight, eps):
        q = F.rms_norm(qkv[:, 0], (qkv.shape[-1],), q_weight, eps)
        k = F.rms_norm(qkv[:, 1], (qkv.shape[-1],), k_weight, eps)
        return torch.stack((q, k, qkv[:, 2]), dim=1)

    @staticmethod
    def setup_context(ctx, inputs, _output):
        qkv, q_weight, k_weight, eps = inputs
        ctx.save_for_backward(qkv, q_weight, k_weight)
        ctx.eps = eps

    @staticmethod
    def backward(ctx, grad_out):
        if _probe_qkv_rms_norm_backward_op is None:
            raise RuntimeError("probe-aware packed QK norm VJP requires PyTorch 2.8")
        grad_qkv = _probe_qkv_rms_norm_backward_op(
            grad_out, *ctx.saved_tensors, ctx.eps
        )
        return grad_qkv, None, None, None


def probe_qkv_rms_norm(
    qkv: torch.Tensor, q_norm: nn.Module, k_norm: nn.Module
) -> torch.Tensor:
    """Normalize packed Q/K and fuse their probe-batched input gradient."""
    if (
        BATCHED_FLASH_VJP
        and qkv.is_cuda
        and qkv.shape[-1] == 32
        and isinstance(q_norm, nn.RMSNorm)
        and isinstance(k_norm, nn.RMSNorm)
        and q_norm.weight is not None
        and k_norm.weight is not None
        and not q_norm.weight.requires_grad
        and not k_norm.weight.requires_grad
        and q_norm.eps == k_norm.eps
    ):
        return _TorchProbeQKVRMSNorm.apply(
            qkv, q_norm.weight, k_norm.weight, q_norm.eps
        )
    q, k, v = qkv.unbind(dim=1)
    return torch.stack(
        (
            probe_rms_norm(q, q_norm).to(dtype=q.dtype),
            probe_rms_norm(k, k_norm).to(dtype=k.dtype),
            v,
        ),
        dim=1,
    )


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_probe_swiglu_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _probe_swiglu_backward_op(
        grad_out: torch.Tensor,
        gate: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.ops.aten.silu_backward(grad_out * value, gate),
            grad_out * F.silu(gate),
        )

    @_probe_swiglu_backward_op.register_fake
    def _probe_swiglu_backward_fake(grad_out, gate, value):
        del gate, value
        return torch.empty_like(grad_out), torch.empty_like(grad_out)

    @_probe_swiglu_backward_op.register_vmap
    def _probe_swiglu_backward_vmap(
        _info, in_dims, grad_out, gate, value
    ):
        grad_out_dim, gate_dim, value_dim = in_dims
        if grad_out_dim is None or gate_dim is not None or value_dim is not None:
            raise RuntimeError(
                "probe-aware SwiGLU expects only grad_out to be batched"
            )
        gradients = probe_swiglu_backward(
            grad_out.movedim(grad_out_dim, 0), gate, value
        )
        return gradients, (0, 0)

    _LEGACY_BATCHED_SWIGLU_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _probe_swiglu_backward_legacy_vmap(grad_out, gate, value):
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        gradients = probe_swiglu_backward(grad_out, gate, value)
        return tuple(
            torch._add_batch_dim(gradient, 0, 1) for gradient in gradients
        )

    _LEGACY_BATCHED_SWIGLU_VJP_LIBRARY.impl(
        "_probe_swiglu_backward", _probe_swiglu_backward_legacy_vmap
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _probe_swiglu_backward_op = None


class _TorchProbeSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return F.silu(gate) * value

    @staticmethod
    def setup_context(ctx, inputs, _output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, grad_out):
        if _probe_swiglu_backward_op is None:
            raise RuntimeError("probe-aware SwiGLU VJP requires PyTorch 2.8")
        return _probe_swiglu_backward_op(grad_out, *ctx.saved_tensors)


def probe_swiglu(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """SwiGLU product with an opt-in probe-aware reverse-mode rule."""
    if BATCHED_FLASH_VJP and gate.is_cuda:
        return _TorchProbeSwiGLU.apply(gate, value)
    return F.silu(gate) * value


if hasattr(torch.library, "custom_op") and hasattr(torch.library, "register_vmap"):

    @torch.library.custom_op(
        "grand_canonical_generator::_probe_indexed_scale_backward",
        mutates_args=(),
        device_types="cuda",
    )
    def _probe_indexed_scale_backward_op(
        grad_out: torch.Tensor,
        scale: torch.Tensor,
        batch_idx: torch.Tensor,
        add_one: bool,
    ) -> torch.Tensor:
        gathered = scale[batch_idx]
        return grad_out * (1 + gathered if add_one else gathered)

    @_probe_indexed_scale_backward_op.register_fake
    def _probe_indexed_scale_backward_fake(
        grad_out, scale, batch_idx, add_one
    ):
        del scale, batch_idx, add_one
        return torch.empty_like(grad_out)

    @_probe_indexed_scale_backward_op.register_vmap
    def _probe_indexed_scale_backward_vmap(
        _info, in_dims, grad_out, scale, batch_idx, add_one
    ):
        grad_dim, scale_dim, batch_dim, add_one_dim = in_dims
        if (
            grad_dim is None
            or scale_dim is not None
            or batch_dim is not None
            or add_one_dim is not None
        ):
            raise RuntimeError(
                "probe-aware indexed scaling expects only grad_out to be batched"
            )
        result = probe_indexed_scale_backward(
            grad_out.movedim(grad_dim, 0),
            scale,
            batch_idx,
            add_one=add_one,
        )
        return result, 0

    _LEGACY_BATCHED_INDEXED_SCALE_VJP_LIBRARY = torch.library.Library(
        "grand_canonical_generator", "IMPL", "Batched"
    )

    def _probe_indexed_scale_backward_legacy_vmap(
        grad_out, scale, batch_idx, add_one
    ):
        grad_out = torch._remove_batch_dim(grad_out, 1, 0, 0)
        result = probe_indexed_scale_backward(
            grad_out, scale, batch_idx, add_one=add_one
        )
        return torch._add_batch_dim(result, 0, 1)

    _LEGACY_BATCHED_INDEXED_SCALE_VJP_LIBRARY.impl(
        "_probe_indexed_scale_backward",
        _probe_indexed_scale_backward_legacy_vmap,
    )

else:  # pragma: no cover - the project runtime pins PyTorch 2.8
    _probe_indexed_scale_backward_op = None


class _TorchProbeModulate(torch.autograd.Function):
    @staticmethod
    def forward(x, shift, scale, batch_idx):
        return x * (1 + scale[batch_idx]) + shift[batch_idx]

    @staticmethod
    def setup_context(ctx, inputs, _output):
        _x, _shift, scale, batch_idx = inputs
        ctx.save_for_backward(scale, batch_idx)

    @staticmethod
    def backward(ctx, grad_out):
        if _probe_indexed_scale_backward_op is None:
            raise RuntimeError("probe-aware modulation VJP requires PyTorch 2.8")
        scale, batch_idx = ctx.saved_tensors
        grad_x = _probe_indexed_scale_backward_op(
            grad_out, scale, batch_idx, True
        )
        return grad_x, None, None, None


class _TorchProbeGatedResidual(torch.autograd.Function):
    @staticmethod
    def forward(base, update, gate, batch_idx):
        return base + gate[batch_idx] * update

    @staticmethod
    def setup_context(ctx, inputs, _output):
        _base, _update, gate, batch_idx = inputs
        ctx.save_for_backward(gate, batch_idx)

    @staticmethod
    def backward(ctx, grad_out):
        if _probe_indexed_scale_backward_op is None:
            raise RuntimeError("probe-aware gated residual VJP requires PyTorch 2.8")
        gate, batch_idx = ctx.saved_tensors
        grad_update = _probe_indexed_scale_backward_op(
            grad_out, gate, batch_idx, False
        )
        return grad_out, grad_update, None, None


def gated_residual(base, update, gate, batch_idx):
    """Apply a packed gated residual with a probe-aware frozen-model VJP."""
    if (
        optimized_graph_vjp_enabled()
        and base.is_cuda
        and not gate.requires_grad
    ):
        return _TorchProbeGatedResidual.apply(base, update, gate, batch_idx)
    return base + gate[batch_idx] * update


class _TorchVarlenFlashAttention(torch.autograd.Function):
    """Autograd wrapper for PyTorch's packed FlashAttention ATen operators.

    PyTorch 2.8 ships the CUDA operators but not yet the public
    ``torch.nn.attention.varlen`` wrapper added in later releases. Keeping the
    wrapper here avoids a separate flash-attn package while using the same
    packed ``(total_tokens, heads, head_dim)`` representation.
    """

    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen):
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, False, False,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, rng_state)
        ctx.max_seqlen = max_seqlen
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        if BATCHED_FLASH_VJP:
            if _native_flash_attention_backward_op is None:
                raise RuntimeError(
                    "batched FlashAttention VJP requires PyTorch 2.8 or newer"
                )
            dq, dk, dv = _native_flash_attention_backward_op(
                grad_out, q, k, v, out, lse, cu_seqlens, rng_state,
                ctx.max_seqlen,
            )
        else:
            dq, dk, dv = _native_flash_attention_backward(
                grad_out, q, k, v, out, lse, cu_seqlens, rng_state,
                ctx.max_seqlen,
            )
        return dq, dk, dv, None, None


class _TorchPackedVarlenFlashAttention(torch.autograd.Function):
    """Packed-QKV variant that writes one combined probe gradient."""

    @staticmethod
    def forward(ctx, qkv, cu_seqlens, max_seqlen):
        q, k, v = qkv.unbind(dim=1)
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, False, False,
        )
        ctx.save_for_backward(qkv, out, lse, cu_seqlens, rng_state)
        ctx.max_seqlen = max_seqlen
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if _packed_flash_attention_backward_op is None:
            raise RuntimeError("packed FlashAttention VJP requires PyTorch 2.8")
        qkv, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        grad_qkv = _packed_flash_attention_backward_op(
            grad_out, qkv, out, lse, cu_seqlens, rng_state, ctx.max_seqlen
        )
        return grad_qkv, None, None


class _TorchBiasedAttention(torch.autograd.Function):
    """Dense biased SDPA forward with a probe-aware packed backward."""

    @staticmethod
    def forward(
        q,
        k,
        v,
        bias,
        cu_seqlens,
        max_seqlen,
        dense_slot,
        batch_size,
    ):
        q_dense = pad_dense(q, dense_slot, batch_size, max_seqlen).transpose(1, 2)
        k_dense = pad_dense(k, dense_slot, batch_size, max_seqlen).transpose(1, 2)
        v_dense = pad_dense(v, dense_slot, batch_size, max_seqlen).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q_dense, k_dense, v_dense, attn_mask=bias
        )
        out = unpad_dense(out.transpose(1, 2), dense_slot)
        return out

    @staticmethod
    def setup_context(ctx, inputs, _output):
        q, k, v, bias, cu_seqlens, max_seqlen, _dense_slot, _batch_size = inputs
        ctx.save_for_backward(q, k, v, bias, cu_seqlens)
        ctx.max_seqlen = max_seqlen

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, bias, cu_seqlens = ctx.saved_tensors
        if _biased_attention_backward_op is None:
            raise RuntimeError("batched biased-attention VJP requires PyTorch 2.8")
        dq, dk, dv, dbias = _biased_attention_backward_op(
            grad_out,
            q,
            k,
            v,
            bias,
            cu_seqlens,
            ctx.max_seqlen,
        )
        return dq, dk, dv, dbias, None, None, None, None


class _TorchPackedBiasedAttention(torch.autograd.Function):
    """Pair-biased attention with one combined packed QKV gradient."""

    @staticmethod
    def forward(
        qkv, bias, cu_seqlens, max_seqlen, dense_slot, batch_size
    ):
        q, k, v = qkv.unbind(dim=1)
        q_dense = pad_dense(q, dense_slot, batch_size, max_seqlen).transpose(1, 2)
        k_dense = pad_dense(k, dense_slot, batch_size, max_seqlen).transpose(1, 2)
        v_dense = pad_dense(v, dense_slot, batch_size, max_seqlen).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q_dense, k_dense, v_dense, attn_mask=bias
        )
        return unpad_dense(out.transpose(1, 2), dense_slot)

    @staticmethod
    def setup_context(ctx, inputs, _output):
        qkv, bias, cu_seqlens, max_seqlen, _dense_slot, _batch_size = inputs
        ctx.save_for_backward(qkv, bias, cu_seqlens)
        ctx.max_seqlen = max_seqlen

    @staticmethod
    def backward(ctx, grad_out):
        if _packed_biased_attention_backward_op is None:
            raise RuntimeError("packed biased-attention VJP requires PyTorch 2.8")
        qkv, bias, cu_seqlens = ctx.saved_tensors
        grad_qkv, grad_bias = _packed_biased_attention_backward_op(
            grad_out, qkv, bias, cu_seqlens, ctx.max_seqlen
        )
        return grad_qkv, grad_bias, None, None, None, None


# ---------------------------------------------------------------------------
#  Cached dense padding
# ---------------------------------------------------------------------------
# The attention's pair bias forces the dense SDPA path, so the packed
# ``(total_N, ...)`` tensors are padded to ``(B, max_seqlen, ...)`` every layer.
# ``to_dense_batch`` recomputes the scatter index on each call, but that index
# depends only on ``(batch_idx, max_seqlen)`` -- constant within a forward -- so
# we compute it once and reuse it across all attention layers (self + cross).
# Math-identical to the ``to_dense_batch`` path (verified). Disable with
# ``GRAND_CANONICAL_GENERATOR_DENSE_INDEX=0`` to fall back / A-B.
USE_DENSE_INDEX = os.environ.get("GRAND_CANONICAL_GENERATOR_DENSE_INDEX", "1") == "1"
# Opt-in activation/gradient checkpointing of the DiT blocks (recompute each
# block's forward during backward instead of storing its activations). Trades
# ~30% extra compute for lower activation memory -> larger batch / model. Off by
# default. See bench_outputs/ for the activation-memory analysis.
GRAD_CKPT = os.environ.get("GRAND_CANONICAL_GENERATOR_GRAD_CKPT", "0") == "1"
FUSE_RADIUS_GRAPH_UPDATES = (
    os.environ.get("GRAND_CANONICAL_GENERATOR_FUSE_RADIUS_GRAPH_UPDATES", "0")
    == "1"
)
FORCE_MATH_SDP = os.environ.get("GRAND_CANONICAL_GENERATOR_FORCE_MATH_SDP", "0") == "1"
BATCHED_FLASH_VJP = (
    os.environ.get("GRAND_CANONICAL_GENERATOR_BATCHED_FLASH_VJP", "0") == "1"
)
OPTIMIZED_GRAPH_VJP = (
    os.environ.get("GRAND_CANONICAL_GENERATOR_OPTIMIZED_GRAPH_VJP", "0") == "1"
)
DETERMINISTIC_GRAPH_REDUCTIONS = (
    # Opt-in because this changes floating-point addition order. It uses one
    # fixed-order program per CSR segment and removes atomic graph reductions
    # from forward execution and probe-batched reverse mode.
    os.environ.get(
        "GRAND_CANONICAL_GENERATOR_DETERMINISTIC_GRAPH_REDUCTIONS", "0"
    )
    == "1"
)


def optimized_graph_vjp_enabled() -> bool:
    """Return whether mathematically equivalent graph VJP rules are enabled."""
    return (
        BATCHED_FLASH_VJP
        or OPTIMIZED_GRAPH_VJP
        or DETERMINISTIC_GRAPH_REDUCTIONS
    )


def deterministic_graph_reductions_enabled() -> bool:
    """Return whether graph reductions use fixed-order segmented kernels."""
    return DETERMINISTIC_GRAPH_REDUCTIONS


def _segment_metadata(
    indices: torch.Tensor,
    output_rows: int,
    *,
    assume_sorted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a stable edge order and CSR pointer for destination indices."""
    if assume_sorted:
        order = torch.arange(indices.numel(), device=indices.device)
    else:
        order = torch.argsort(indices, stable=True)
    counts = torch.bincount(indices, minlength=output_rows)
    segment_ptr = F.pad(counts.cumsum(0), (1, 0))
    return order, segment_ptr


class _DeterministicSegmentSum(torch.autograd.Function):
    """Fixed-order segment sum with a gather-only reverse operation."""

    @staticmethod
    def forward(values, indices, order, segment_ptr):
        return _deterministic_segmented_index_sum_op(
            values, order, segment_ptr
        )

    @staticmethod
    def setup_context(ctx, inputs, _output):
        _values, indices, _order, _segment_ptr = inputs
        ctx.save_for_backward(indices)

    @staticmethod
    def backward(ctx, grad_out):
        (indices,) = ctx.saved_tensors
        return grad_out[..., indices, :], None, None, None


def deterministic_segment_sum(
    values: torch.Tensor,
    indices: torch.Tensor,
    output_rows: int,
    *,
    assume_sorted: bool = False,
) -> torch.Tensor:
    """Reduce edge values by destination with deterministic CUDA ordering."""
    if (
        deterministic_graph_reductions_enabled()
        and values.is_cuda
        and values.ndim == 2
        and values.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and _deterministic_segmented_index_sum_op is not None
    ):
        order, segment_ptr = _segment_metadata(
            indices, output_rows, assume_sorted=assume_sorted
        )
        return _DeterministicSegmentSum.apply(
            values, indices, order, segment_ptr
        )
    return scatter(
        values, indices, dim=0, dim_size=output_rows, reduce="sum"
    )


class _ProbeIndexedGather(torch.autograd.Function):
    """Repeated row gather with a probe-aware scatter backward."""

    @staticmethod
    def forward(x, indices, order, segment_ptr):
        return x[indices]

    @staticmethod
    def setup_context(ctx, inputs, _output):
        x, indices, order, segment_ptr = inputs
        ctx.save_for_backward(indices, order, segment_ptr)
        ctx.input_rows = x.shape[0]

    @staticmethod
    def backward(ctx, grad_out):
        indices, order, segment_ptr = ctx.saved_tensors
        if segment_ptr.numel():
            grad_x = _deterministic_segmented_index_sum_op(
                grad_out, order, segment_ptr
            )
        else:
            grad_x = _indexed_gather_backward_op(
                grad_out, indices, ctx.input_rows
            )
        return grad_x, None, None, None


def probe_index(
    x: torch.Tensor,
    indices: torch.Tensor,
    *,
    assume_sorted: bool = False,
) -> torch.Tensor:
    """Index rows using the opt-in probe-aware backward on CUDA."""
    if (
        optimized_graph_vjp_enabled()
        and x.is_cuda
        and x.ndim == 2
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and _indexed_gather_backward_op is not None
    ):
        if deterministic_graph_reductions_enabled():
            order, segment_ptr = _segment_metadata(
                indices, x.shape[0], assume_sorted=assume_sorted
            )
        else:
            order = indices.new_empty(0)
            segment_ptr = indices.new_empty(0)
        return _ProbeIndexedGather.apply(x, indices, order, segment_ptr)
    return x[indices]


class _ProbePeriodicEdgeDisplacement(torch.autograd.Function):
    """Periodic edge differences with one probe-aware reduction backward."""

    @staticmethod
    def forward(x, rows, cols, box, row_order, row_ptr, col_order, col_ptr):
        return minimum_image(x[rows] - x[cols], box)

    @staticmethod
    def setup_context(ctx, inputs, _output):
        x, rows, cols, _box, row_order, row_ptr, col_order, col_ptr = inputs
        ctx.save_for_backward(
            rows, cols, row_order, row_ptr, col_order, col_ptr
        )
        ctx.node_count = x.shape[0]

    @staticmethod
    def backward(ctx, grad_out):
        rows, cols, row_order, row_ptr, col_order, col_ptr = ctx.saved_tensors
        if row_ptr.numel():
            row_gradient = _deterministic_segmented_index_sum_op(
                grad_out, row_order, row_ptr
            )
            col_gradient = _deterministic_segmented_index_sum_op(
                grad_out, col_order, col_ptr
            )
            grad_x = row_gradient - col_gradient
        else:
            grad_x = _indexed_difference_backward_op(
                grad_out, rows, cols, ctx.node_count
            )
        return grad_x, None, None, None, None, None, None, None


def periodic_edge_displacement(x, rows, cols, box):
    """Build retained-edge displacements using the opt-in batched VJP rule."""
    if (
        optimized_graph_vjp_enabled()
        and x.is_cuda
        and x.dtype == torch.float32
        and _indexed_difference_backward_op is not None
    ):
        if deterministic_graph_reductions_enabled():
            row_order, row_ptr = _segment_metadata(
                rows, x.shape[0], assume_sorted=True
            )
            col_order, col_ptr = _segment_metadata(cols, x.shape[0])
        else:
            empty = rows.new_empty(0)
            row_order = row_ptr = col_order = col_ptr = empty
        return _ProbePeriodicEdgeDisplacement.apply(
            x, rows, cols, box, row_order, row_ptr, col_order, col_ptr
        )
    return minimum_image(x[rows] - x[cols], box)


class _ExactValueSurrogateGradient(torch.autograd.Function):
    """Return an existing value exactly while routing a surrogate gradient."""

    @staticmethod
    def forward(value, surrogate):
        return value

    @staticmethod
    def setup_context(ctx, inputs, _output):
        pass

    @staticmethod
    def backward(ctx, grad_out):
        return None, grad_out


def exact_value_surrogate_gradient(value, surrogate):
    return _ExactValueSurrogateGradient.apply(value, surrogate)


def compute_dense_index(
    batch_idx: torch.Tensor, batch_size: int, max_seqlen: int
) -> torch.Tensor:
    """Flat-node -> dense-slot map ``b * max_seqlen + intra_graph_pos``.

    ``batch_idx`` is graph-contiguous here (same assumption ``cu_seqlens`` makes),
    so the intra-graph position is the running offset within each graph.
    """
    counts = torch.bincount(batch_idx, minlength=batch_size)
    offsets = torch.cumsum(counts, 0) - counts
    intra = torch.arange(batch_idx.shape[0], device=batch_idx.device) - offsets[batch_idx]
    return batch_idx * max_seqlen + intra


def interleave_reservoir_tokens(
    batch_idx: torch.Tensor, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the stable particle/reservoir packing permutation in linear time.

    ``batch_idx`` is graph-contiguous by construction of ``ChemBatch``.  The
    old implementation formed ``[batch_idx, arange(batch_size)]`` and sorted
    it, which launches a device sort over every token on every forward.  The
    desired order is simply each graph's particle range followed by its
    reservoir embedding, so a repeat-interleave plus arithmetic produces the
    identical permutation without sorting.

    Returns ``(permutation, token_batch, is_reservoir)`` where permutation maps
    packed positions to the concatenated ``[particles, reservoirs]`` source.
    """
    counts = torch.bincount(batch_idx, minlength=batch_size)
    graph = torch.repeat_interleave(
        torch.arange(batch_size, device=batch_idx.device), counts + 1,
        output_size=batch_idx.numel() + batch_size,
    )
    starts = torch.cumsum(counts + 1, dim=0) - (counts + 1)
    local = torch.arange(graph.numel(), device=batch_idx.device) - starts[graph]
    offsets = torch.cumsum(counts, dim=0) - counts
    is_reservoir = local == counts[graph]
    permutation = torch.where(
        is_reservoir,
        batch_idx.numel() + graph,
        offsets[graph] + local,
    )
    return permutation, graph, is_reservoir


class _TritonPackedToDense(torch.autograd.Function):
    """Packed-row scatter with an explicit probe-batched reverse rule."""

    @staticmethod
    def forward(x, dense_slot, dense_rows):
        if not BATCHED_FLASH_VJP:
            output = x.new_zeros((dense_rows, *x.shape[1:]))
            output[dense_slot] = x
            return output
        return indexed_scatter_rows(x, dense_slot, dense_rows, row_dim=0)

    @staticmethod
    def setup_context(ctx, inputs, _output):
        _x, dense_slot, _dense_rows = inputs
        ctx.save_for_backward(dense_slot)

    @staticmethod
    def backward(ctx, grad_out):
        (dense_slot,) = ctx.saved_tensors
        return _indexed_gather_rows_op(grad_out, dense_slot, 0), None, None


class _TritonDenseToPacked(torch.autograd.Function):
    """Dense-row gather with an explicit probe-batched reverse rule."""

    @staticmethod
    def forward(x, dense_slot):
        if not BATCHED_FLASH_VJP:
            return x[dense_slot]
        return indexed_gather_rows(x, dense_slot, row_dim=0)

    @staticmethod
    def setup_context(ctx, inputs, _output):
        x, dense_slot = inputs
        ctx.save_for_backward(dense_slot)
        ctx.dense_rows = x.shape[0]

    @staticmethod
    def backward(ctx, grad_out):
        (dense_slot,) = ctx.saved_tensors
        return (
            _indexed_scatter_rows_op(
                grad_out, dense_slot, ctx.dense_rows, 0
            ),
            None,
        )


def pad_dense(x: torch.Tensor, dense_slot, batch_size, max_seqlen) -> torch.Tensor:
    """Scatter packed ``(total_N, *rest)`` into dense ``(batch_size, max_seqlen, *rest)``."""
    if (
        optimized_graph_vjp_enabled()
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and _indexed_gather_rows_op is not None
    ):
        return _TritonPackedToDense.apply(
            x, dense_slot, batch_size * max_seqlen
        ).view(batch_size, max_seqlen, *x.shape[1:])
    flat = x.new_zeros((batch_size * max_seqlen, *x.shape[1:]))
    flat[dense_slot] = x
    return flat.view(batch_size, max_seqlen, *x.shape[1:])


def unpad_dense(x_dense: torch.Tensor, dense_slot) -> torch.Tensor:
    """Gather dense ``(B, max_seqlen, *rest)`` back to packed ``(total_N, *rest)``."""
    flat = x_dense.reshape(-1, *x_dense.shape[2:])
    if (
        optimized_graph_vjp_enabled()
        and flat.is_cuda
        and flat.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and _indexed_scatter_rows_op is not None
    ):
        return _TritonDenseToPacked.apply(flat, dense_slot)
    return flat[dense_slot]


# ---------------------------------------------------------------------------
#  Attention helper
# ---------------------------------------------------------------------------


def _attn_varlen(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    batch_idx: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
    dense_slot: torch.Tensor | None = None,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Variable-length self-attention on packed sequences.

    Args:
        qkv: (total_N, 3, H, D) packed q/k/v.
        cu_seqlens: (B+1,) int32 cumulative sequence lengths.
        max_seqlen: largest sequence length in the batch (Python int).
        batch_idx: (total_N,) batch assignment, used by the SDPA path.
        attn_bias: optional (B, H, max_seqlen, max_seqlen) float bias added
            to attention logits (padded keys carry ``-inf``). When given,
            flash-attn is bypassed (it can't take arbitrary bias) and the
            dense SDPA path runs.
        atom_mask: (B, max_seqlen) bool, True at valid atoms. Required when
            ``attn_bias`` is provided so we don't recompute it.

    Returns:
        (total_N, H, D)
    """
    use_flash = (
        attn_bias is None
        and not FORCE_MATH_SDP
        and not BATCHED_FLASH_VJP
        and _HAS_FLASH_ATTN
        and qkv.is_cuda
        and qkv.dtype in (torch.float16, torch.bfloat16)
    )
    if use_flash:
        return flash_attn_varlen_qkvpacked_func(
            qkv, cu_seqlens, max_seqlen, dropout_p=0.0, causal=False
        )

    # PyTorch 2.8 contains native packed FlashAttention operators even though
    # its public varlen wrapper is not yet exposed. This path is bias-free: an
    # arbitrary learned pair bias still requires dense SDPA (or FlexAttention).
    use_torch_varlen = (
        attn_bias is None
        and not FORCE_MATH_SDP
        and qkv.is_cuda
        and qkv.dtype in (torch.float16, torch.bfloat16)
        and hasattr(torch.ops.aten, "_flash_attention_forward")
    )
    if use_torch_varlen:
        if BATCHED_FLASH_VJP and supports_probe_attention_backward(
            qkv[:, 0], max_seqlen
        ):
            return _TorchPackedVarlenFlashAttention.apply(
                qkv, cu_seqlens, max_seqlen
            )
        q, k, v = qkv.unbind(dim=1)
        return _TorchVarlenFlashAttention.apply(
            q, k, v, cu_seqlens, max_seqlen
        )

    if (
        BATCHED_FLASH_VJP
        and attn_bias is not None
        and supports_probe_attention_backward(qkv[:, 0], max_seqlen)
    ):
        if batch_size is None:
            batch_size = int(cu_seqlens.numel()) - 1
        if dense_slot is None:
            dense_slot = compute_dense_index(
                batch_idx, batch_size, max_seqlen
            )
        return _TorchPackedBiasedAttention.apply(
            qkv,
            attn_bias,
            cu_seqlens,
            max_seqlen,
            dense_slot,
            batch_size,
        )

    # Dense SDPA path. Used when (a) flash-attn is unavailable, or (b) we
    # have a pair bias that flash-attn varlen can't consume. ``dense_slot`` (when
    # provided) uses the cached scatter index instead of recomputing it here.
    if dense_slot is not None:
        if batch_size is None:
            batch_size = int(cu_seqlens.numel()) - 1
        qkv_padded = pad_dense(qkv, dense_slot, batch_size, max_seqlen)
        if atom_mask is None:
            m = torch.zeros(batch_size * max_seqlen, dtype=torch.bool, device=qkv.device)
            m[dense_slot] = True
            atom_mask = m.view(batch_size, max_seqlen)

        def _unpad(out):
            return unpad_dense(out, dense_slot)
    else:
        qkv_padded, mask = to_dense_batch(qkv, batch_idx, max_num_nodes=max_seqlen)
        if atom_mask is None:
            atom_mask = mask

        def _unpad(out):
            return out[atom_mask]

    q, k, v = qkv_padded.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    attn_mask = attn_bias if attn_bias is not None else atom_mask[:, None, None, :]
    attention_context = (
        sdpa_kernel(SDPBackend.MATH)
        if FORCE_MATH_SDP and qkv.is_cuda
        else nullcontext()
    )
    with attention_context:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    out = out.transpose(1, 2)
    return _unpad(out)


# ---------------------------------------------------------------------------
#  Pair bias for attention
# ---------------------------------------------------------------------------


class AllPairsGeometryAttentionBias(nn.Module):
    """Per-head additive attention bias from pairwise distance.

    Logically the bias is::

        bias[b, h, i, j] = down_proj(GELU(Linear(rbf(||x_i - x_j||))))[h]

    ``down_proj`` is zero-init so the bias is exactly 0 on valid pairs at
    init; blocks gate via adaLN-Zero so contribution gates in during training.
    Padded pairs are ``-inf``-masked here once so the bias can be shared by
    reference across all blocks (one ``(B, H, N, N)`` allocation per forward,
    not per layer). ``down_proj`` is left at its Xavier init (inherited from
    the parent backbone's ``_basic_init``).
    """

    def __init__(
        self,
        rbf_embedding: nn.Module,
        rbf_out_dim: int,
        num_heads: int,
        hidden_dim: int,
        periodic_box_size: float | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.rbf_embedding = rbf_embedding
        self.dist_to_hidden = nn.Linear(rbf_out_dim, hidden_dim, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.down_proj = nn.Linear(hidden_dim, num_heads, bias=False)
        self.periodic_box_size = periodic_box_size
        self.reservoir_to_particle = nn.Parameter(torch.zeros(num_heads))
        self.particle_to_reservoir = nn.Parameter(torch.zeros(num_heads))
        self.reservoir_to_reservoir = nn.Parameter(torch.zeros(num_heads))

    def forward(
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
        batch_size: int,
        max_seqlen: int,
        is_reservoir: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            bias: (B, num_heads, max_seqlen, max_seqlen) additive attention
                bias, already ``-inf`` at padded pairs so softmax masks them.
            atom_mask: (B, max_seqlen) True at valid atoms (cached for the
                attention path so it doesn't repad).
        """
        x_dense, atom_mask = to_dense_batch(
            x, batch, batch_size=batch_size, max_num_nodes=max_seqlen
        )
        diff = x_dense.unsqueeze(2) - x_dense.unsqueeze(1)
        if self.periodic_box_size is not None:
            diff = minimum_image(diff, self.periodic_box_size)
        dist = diff.norm(dim=-1)
        if getattr(self.rbf_embedding, "expects_displacement", False):
            geom = self.rbf_embedding(diff.reshape(-1, 3)).reshape(
                *diff.shape[:-1], -1
            )
        else:
            geom = self.rbf_embedding(dist.reshape(-1)).reshape(*dist.shape, -1)
        h = self.dist_to_hidden(geom)  # (B, N, N, hidden_dim)

        h = self.act(h)
        bias = self.down_proj(h)  # (B, N, N, H)
        bias = bias.permute(0, 3, 1, 2).contiguous()  # (B, H, N, N)

        if is_reservoir is not None:
            reservoir_dense, _ = to_dense_batch(
                is_reservoir, batch, batch_size=batch_size,
                max_num_nodes=max_seqlen,
            )
            query_res = reservoir_dense.unsqueeze(2)
            key_res = reservoir_dense.unsqueeze(1)
            bias = torch.where(
                (query_res & ~key_res).unsqueeze(1),
                self.reservoir_to_particle.view(1, -1, 1, 1), bias,
            )
            bias = torch.where(
                (~query_res & key_res).unsqueeze(1),
                self.particle_to_reservoir.view(1, -1, 1, 1), bias,
            )
            bias = torch.where(
                (query_res & key_res).unsqueeze(1),
                self.reservoir_to_reservoir.view(1, -1, 1, 1), bias,
            )

        pad_mask = ~(atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1))
        bias.masked_fill_(pad_mask.unsqueeze(1), float("-inf"))
        return bias, atom_mask


def _make_adaln_norm(dim: int, norm_type: str) -> nn.Module:
    if norm_type == "layernorm":
        return _ProbeAwareLayerNorm(
            dim, elementwise_affine=False, eps=1e-6
        )
    if norm_type == "rmsnorm":
        return nn.RMSNorm(dim, elementwise_affine=False, eps=1e-6)
    raise ValueError(f"Unknown adaLN norm type: {norm_type!r}")


def _aggregate_pair_vectors(
    vectors: torch.Tensor,
    rows: torch.Tensor,
    num_nodes: int,
    mode: str,
    normalizer_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Aggregate pair vectors without fixing their count scaling."""
    summed = deterministic_segment_sum(
        vectors, rows, num_nodes, assume_sorted=True
    )
    if mode == "sum":
        return summed

    if normalizer_weights is None:
        degree = scatter(
            rows.new_ones(rows.shape[0]),
            rows,
            dim=0,
            dim_size=num_nodes,
            reduce="sum",
        ).clamp_min(1)
    else:
        if normalizer_weights.ndim == 1:
            normalizer_weights = normalizer_weights.unsqueeze(-1)
        degree = deterministic_segment_sum(
            normalizer_weights, rows, num_nodes, assume_sorted=True
        ).squeeze(-1).clamp_min(1)
    if mode == "mean":
        normalizer = degree
    elif mode == "sqrt_degree":
        normalizer = degree.sqrt()
    else:
        raise ValueError(
            "equivariant_output_aggregation must be 'mean', 'sum', or "
            f"'sqrt_degree', got {mode!r}"
        )
    return summed / normalizer.unsqueeze(-1)


def cosine_cutoff_envelope(
    distance: torch.Tensor, cutoff: float, width: float | None = None
) -> torch.Tensor:
    """C1 cutoff, optionally confined to a shell adjacent to ``cutoff``.

    A finite shell leaves shorter-range contributions unchanged. The default
    retains the original whole-radius cosine envelope.
    """
    if width is None:
        ratio = (distance / float(cutoff)).clamp(0.0, 1.0)
    else:
        if not 0.0 < float(width) <= float(cutoff):
            raise ValueError("cutoff width must lie in (0, cutoff]")
        ratio = ((distance - (float(cutoff) - float(width))) / float(width)).clamp(0.0, 1.0)
    return 0.5 * (torch.cos(torch.pi * ratio) + 1.0)


class RadiusGraphEdgeMLPUpdate(nn.Module):
    """Edge-MLP update over a radius graph between bias-free DiT blocks."""

    def __init__(
        self,
        d_model: int,
        geom_nf: int,
        norm_type: str,
        cutoff: float | None = None,
        smooth_cutoff: bool = False,
    ):
        super().__init__()
        self.cutoff = None if cutoff is None else float(cutoff)
        self.smooth_cutoff = bool(smooth_cutoff)
        if self.smooth_cutoff and self.cutoff is None:
            raise ValueError("smooth radius updates require a cutoff")
        self.norm = _make_adaln_norm(d_model, norm_type)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, 3 * d_model, bias=True)
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d_model + geom_nf, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.out_proj = nn.Linear(d_model, d_model)

        # Compile the complete edge-MLP region only when explicitly
        # requested. This preserves checkpoint layout and leaves production
        # runs unchanged while allowing Inductor to fuse pointwise work around
        # the unavoidable GEMMs/reduction.
        self._fused_forward = (
            torch.compile(self._forward_impl, dynamic=True, mode="reduce-overhead")
            if FUSE_RADIUS_GRAPH_UPDATES and hasattr(torch, "compile")
            else None
        )

    def _forward_impl(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        batch_idx: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
        geom_embed: torch.Tensor,
        distance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift, scale, gate = self.adaLN_modulation(c).chunk(3, dim=1)
        h_norm = modulate(self.norm(h), shift, scale, batch_idx)
        edge_updates = self.edge_mlp(
            torch.cat(
                [
                    probe_index(h_norm, rows, assume_sorted=True),
                    probe_index(h_norm, cols),
                    geom_embed,
                ],
                dim=-1,
            )
        )
        envelope = None
        if self.smooth_cutoff:
            if distance is None:
                raise ValueError("smooth radius updates require edge distances")
            envelope = cosine_cutoff_envelope(
                distance, self.cutoff
            )
            edge_updates = edge_updates * envelope.unsqueeze(-1)
        if envelope is None and not deterministic_graph_reductions_enabled():
            aggregated = scatter(
                edge_updates,
                rows,
                dim=0,
                dim_size=h.shape[0],
                reduce="mean",
            )
        else:
            summed = deterministic_segment_sum(
                edge_updates, rows, h.shape[0], assume_sorted=True
            )
            degree_weights = (
                edge_updates.new_ones((rows.numel(), 1))
                if envelope is None
                else envelope.to(edge_updates.dtype).unsqueeze(-1)
            )
            degree = deterministic_segment_sum(
                degree_weights,
                rows,
                h.shape[0],
                assume_sorted=True,
            ).clamp_min(1)
            aggregated = summed / degree
        return h + gate[batch_idx] * self.out_proj(aggregated)

    def forward(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        batch_idx: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
        geom_embed: torch.Tensor,
        distance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._fused_forward is not None:
            return self._fused_forward(
                h, c, batch_idx, rows, cols, geom_embed, distance
            )
        return self._forward_impl(
            h, c, batch_idx, rows, cols, geom_embed, distance
        )


# ---------------------------------------------------------------------------
#  Building blocks
# ---------------------------------------------------------------------------


class Mlp(nn.Module):
    """MLP as used in Vision Transformer, MLP-Mixer and related networks."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        norm_layer=None,
        bias=True,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = (
            norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        )
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


def modulate(x, shift, scale, batch_idx):
    """Apply adaptive modulation in packed layout: x * (1 + scale) + shift.

    Args:
        x: (total_N, d) packed node features
        shift: (B, d) per-graph shift parameters
        scale: (B, d) per-graph scale parameters
        batch_idx: (total_N,) batch assignment for gather
    """
    if (
        optimized_graph_vjp_enabled()
        and x.is_cuda
        and not shift.requires_grad
        and not scale.requires_grad
    ):
        return _TorchProbeModulate.apply(x, shift, scale, batch_idx)
    return x * (1 + scale[batch_idx]) + shift[batch_idx]


class DiTBlock(nn.Module):
    """Transformer block with adaLN-Zero conditioning, packed-sequence layout.

    Self-attention is computed with flash-attn varlen on CUDA (when available
    and the inputs are fp16/bf16) and SDPA on the fallback path. The MLP and
    LayerNorms operate on the packed ``(total_N, d)`` tensor so no compute is
    wasted on padded positions.
    """

    def __init__(
        self, hidden_dim, num_heads, mlp_ratio=4.0, norm_type="layernorm"
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm1 = _make_adaln_norm(hidden_dim, norm_type)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=True)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.norm2 = _make_adaln_norm(hidden_dim, norm_type)
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=hidden_dim,
            hidden_features=mlp_hidden_dim,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim, bias=True)
        )

    def forward(self, x, c, batch_idx, cu_seqlens, max_seqlen,
                pair_bias=None, atom_mask=None, dense_slot=None, batch_size=None,
                modulation=None):
        """
        Args:
            x: (total_N, d) packed node features
            c: (B, d) graph-level conditioning
            batch_idx: (total_N,) batch assignment
            cu_seqlens: (B+1,) int32 cumulative sequence lengths
            max_seqlen: largest sequence length in the batch (Python int)
            pair_bias: optional (B, H, max_seqlen, max_seqlen) pair bias
                already ``-inf``-masked at padded pairs.
            atom_mask: (B, max_seqlen) True at valid atoms; required iff
                ``pair_bias`` is given.
        """
        if modulation is None:
            modulation = self.adaLN_modulation(c)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            modulation.chunk(6, dim=1)
        )

        _x = modulate(self.norm1(x), shift_msa, scale_msa, batch_idx)
        qkv = self.qkv(_x).view(-1, 3, self.num_heads, self.head_dim)
        attn_out = _attn_varlen(
            qkv, cu_seqlens, max_seqlen, batch_idx,
            attn_bias=pair_bias, atom_mask=atom_mask,
            dense_slot=dense_slot, batch_size=batch_size,
        )
        attn_out = attn_out.reshape(-1, self.hidden_dim)
        attn_out = self.proj(attn_out)

        x = gated_residual(x, attn_out, gate_msa, batch_idx)
        mlp_out = self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp, batch_idx)
        )
        x = gated_residual(x, mlp_out, gate_mlp, batch_idx)
        return x


class FinalLayer(nn.Module):
    """Final DiT layer with adaLN conditioning, packed-sequence layout."""

    def __init__(self, hidden_dim, out_dim, norm_type="layernorm"):
        super().__init__()
        self.norm_final = _make_adaln_norm(hidden_dim, norm_type)
        self.linear = nn.Linear(hidden_dim, out_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        )

    def forward(self, x, c, batch_idx, modulation=None):
        if modulation is None:
            modulation = self.adaLN_modulation(c)
        shift, scale = modulation.chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale, batch_idx)
        return self.linear(x)


# ---------------------------------------------------------------------------
#  DiT backbone
# ---------------------------------------------------------------------------


class DiTBackbone(nn.Module):
    """Core DiT backbone for molecular graphs.

    Nodewise layers operate in packed ``(total_N, d)`` layout. Self-attention
    uses ``cu_seqlens`` when bias-free and temporarily pads when an arbitrary
    learned pair bias is requested.

    Returns node features and predicted positions.
    """

    def __init__(
        self,
        d_input: int,
        d_cond: int,
        d_model: int = 512,
        out_node_nf: int = 256,
        num_layers: int = 12,
        nhead: int = 16,
        mlp_ratio: float = 4.0,
        rbf_embedding_args: DictConfig | None = None,
        geometry_attention_bias_hidden_dim: int = 32,
        periodic_box_size: float | None = None,
        use_absolute_position_embedding: bool = True,
        position_output_mode: str = "absolute",
        equivariant_output_pairs: str | None = None,
        position_embedding_args: DictConfig | None = None,
        use_geometry_attention_bias: bool = True,
        radius_graph_cutoff: float | None = None,
        num_radius_graph_updates: int | None = None,
        smooth_radius_graph_cutoff: bool = False,
        smooth_equivariant_output_cutoff: bool | None = None,
        equivariant_output_cutoff_width: float | None = None,
        equivariant_output_aggregation: str = "mean",
        equivariant_output_direction_epsilon: float | None = None,
        allow_geometry_blind_attention: bool = False,
        adaln_norm_type: str = "layernorm",
        fuse_adaln_projections: bool = False,
        use_reservoir_token: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.periodic_box_size = periodic_box_size
        self.use_reservoir_token = bool(use_reservoir_token)
        self.use_absolute_position_embedding = bool(use_absolute_position_embedding)
        self.position_output_mode = str(position_output_mode)
        self.equivariant_output_pairs = (
            None
            if equivariant_output_pairs is None
            else str(equivariant_output_pairs).lower()
        )
        self.use_geometry_attention_bias = bool(use_geometry_attention_bias)
        self.allow_geometry_blind_attention = bool(allow_geometry_blind_attention)
        self.adaln_norm_type = str(adaln_norm_type).lower()
        self.fuse_adaln_projections = bool(fuse_adaln_projections)
        if self.adaln_norm_type not in {"layernorm", "rmsnorm"}:
            raise ValueError("adaln_norm_type must be 'layernorm' or 'rmsnorm'")
        self.radius_graph_cutoff = (
            None if radius_graph_cutoff is None else float(radius_graph_cutoff)
        )
        self.smooth_radius_graph_cutoff = bool(smooth_radius_graph_cutoff)
        self.smooth_equivariant_output_cutoff = (
            self.equivariant_output_pairs == "cutoff"
            if smooth_equivariant_output_cutoff is None
            else bool(smooth_equivariant_output_cutoff)
        )
        self.equivariant_output_cutoff_width = (
            None if equivariant_output_cutoff_width is None else float(equivariant_output_cutoff_width)
        )
        if self.equivariant_output_cutoff_width is not None:
            if not self.smooth_equivariant_output_cutoff:
                raise ValueError("cutoff width requires smooth_equivariant_output_cutoff")
            if self.radius_graph_cutoff is None or not 0 < self.equivariant_output_cutoff_width <= self.radius_graph_cutoff:
                raise ValueError("cutoff width must lie in (0, radius_graph_cutoff]")
        if self.radius_graph_cutoff is not None and self.radius_graph_cutoff <= 0:
            raise ValueError("radius_graph_cutoff must be positive")
        if (
            self.smooth_radius_graph_cutoff
            or self.smooth_equivariant_output_cutoff
        ) and self.radius_graph_cutoff is None:
            raise ValueError("smooth cutoff envelopes require radius_graph_cutoff")
        self.equivariant_output_aggregation = str(
            equivariant_output_aggregation
        ).lower()
        if self.equivariant_output_aggregation not in {
            "mean",
            "sum",
            "sqrt_degree",
        }:
            raise ValueError(
                "equivariant_output_aggregation must be 'mean', 'sum', or "
                f"'sqrt_degree', got {equivariant_output_aggregation!r}"
            )
        self.equivariant_output_direction_epsilon = (
            None
            if equivariant_output_direction_epsilon is None
            else float(equivariant_output_direction_epsilon)
        )
        if (
            self.equivariant_output_direction_epsilon is not None
            and self.equivariant_output_direction_epsilon <= 0
        ):
            raise ValueError(
                "equivariant_output_direction_epsilon must be positive"
            )
        if num_radius_graph_updates is None:
            num_radius_graph_updates = (
                num_layers if radius_graph_cutoff is not None else 0
            )
        self.num_radius_graph_updates = int(num_radius_graph_updates)
        if not 0 <= self.num_radius_graph_updates <= num_layers:
            raise ValueError(
                "num_radius_graph_updates must lie between zero and num_layers"
            )
        if (
            self.num_radius_graph_updates > 0
            and self.radius_graph_cutoff is None
        ):
            raise ValueError(
                "positive num_radius_graph_updates requires radius_graph_cutoff"
            )
        if (
            not self.use_geometry_attention_bias
            and self.num_radius_graph_updates == 0
            and not self.allow_geometry_blind_attention
        ):
            raise ValueError(
                "Bias-free attention without radius-graph updates is "
                "geometry-blind; "
                "set allow_geometry_blind_attention=true only for diagnostics"
            )
        if self.position_output_mode not in {
            "absolute",
            "displacement",
            "equivariant_displacement",
        }:
            raise ValueError(
                "position_output_mode must be 'absolute', 'displacement', or "
                f"'equivariant_displacement', got {self.position_output_mode!r}"
            )
        if self.position_output_mode == "equivariant_displacement":
            if self.equivariant_output_pairs not in {"all_pairs", "cutoff"}:
                raise ValueError(
                    "equivariant_displacement requires "
                    "equivariant_output_pairs='all_pairs' or 'cutoff'"
                )
            if (
                self.equivariant_output_pairs == "cutoff"
                and self.radius_graph_cutoff is None
            ):
                raise ValueError(
                    "equivariant_output_pairs='cutoff' requires "
                    "radius_graph_cutoff"
                )
            if (
                self.smooth_equivariant_output_cutoff
                and self.equivariant_output_pairs != "cutoff"
            ):
                raise ValueError(
                    "smooth_equivariant_output_cutoff requires "
                    "equivariant_output_pairs='cutoff'"
                )
        elif self.equivariant_output_pairs is not None:
            raise ValueError(
                "equivariant_output_pairs applies only when "
                "position_output_mode='equivariant_displacement'"
            )
        if self.use_reservoir_token:
            self.reservoir_token = nn.Parameter(torch.zeros(1, d_model))
        else:
            self.register_parameter("reservoir_token", None)

        self.input_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        if not self.use_absolute_position_embedding:
            self.pos_embedding = None
        elif position_embedding_args is not None:
            self.pos_embedding = hydra.utils.instantiate(position_embedding_args)
        else:
            self.pos_embedding = nn.Sequential(
                nn.Linear(3, d_model, bias=False),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )

        self.cond_proj = nn.Sequential(
            nn.Linear(d_cond, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    d_model,
                    nhead,
                    mlp_ratio=mlp_ratio,
                    norm_type=self.adaln_norm_type,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_layer = FinalLayer(
            d_model, d_model, norm_type=self.adaln_norm_type
        )

        self.node_out = nn.Sequential(
            nn.Linear(d_model, out_node_nf),
            nn.SiLU(),
            nn.Linear(out_node_nf, out_node_nf),
        )

        self.rbf_embedding = hydra.utils.instantiate(rbf_embedding_args)
        rbf_out_dim = rbf_embedding_args.get(
            "out_dim", rbf_embedding_args.get("num_rbf", 16)
        )
        self.rbf_out_dim = int(rbf_out_dim)

        self.geometry_attention_bias = (
            AllPairsGeometryAttentionBias(
                rbf_embedding=self.rbf_embedding,
                rbf_out_dim=rbf_out_dim,
                num_heads=nhead,
                hidden_dim=geometry_attention_bias_hidden_dim,
                periodic_box_size=periodic_box_size,
            )
            if self.use_geometry_attention_bias
            else None
        )
        self.radius_graph_updates = (
            nn.ModuleList(
                [
                    RadiusGraphEdgeMLPUpdate(
                        d_model,
                        rbf_out_dim,
                        norm_type=self.adaln_norm_type,
                        cutoff=self.radius_graph_cutoff,
                        smooth_cutoff=self.smooth_radius_graph_cutoff,
                    )
                    for _ in range(self.num_radius_graph_updates)
                ]
            )
            if self.num_radius_graph_updates > 0
            else None
        )
        self.radius_graph_update_block_indices = tuple(
            (i * num_layers) // self.num_radius_graph_updates
            for i in range(self.num_radius_graph_updates)
        ) if self.num_radius_graph_updates > 0 else ()

        pair_in_dim = 2 * out_node_nf + rbf_out_dim
        if self.position_output_mode == "equivariant_displacement":
            self.pos_out = None
            self.pos_pair_weight = nn.Sequential(
                nn.LayerNorm(pair_in_dim),
                nn.Linear(pair_in_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, 1, bias=False),
            )
        else:
            self.pos_out = nn.Sequential(
                nn.Linear(out_node_nf, d_model),
                nn.SiLU(),
                nn.Linear(d_model, 3),
            )
            self.pos_pair_weight = None
        self._initialize_weights()
        if self.reservoir_token is not None:
            nn.init.normal_(self.reservoir_token, std=0.02)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Translate module names used by checkpoints from before the rename."""
        renamed_modules = {
            "pair_bias.": "geometry_attention_bias.",
            "mic_message_layers.": "radius_graph_updates.",
        }
        for old_name, new_name in renamed_modules.items():
            old_prefix = prefix + old_name
            new_prefix = prefix + new_name
            for key in tuple(state_dict):
                if key.startswith(old_prefix):
                    suffix = key.removeprefix(old_prefix).replace(
                        ".message.", ".edge_mlp."
                    )
                    new_key = new_prefix + suffix
                    if new_key not in state_dict:
                        state_dict[new_key] = state_dict[key]
                    del state_dict[key]
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        if self.radius_graph_updates is not None:
            for update in self.radius_graph_updates:
                nn.init.constant_(update.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(update.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        # Pair-bias init: ``down_proj`` keeps the Xavier init from
        # ``_basic_init`` above, so the bias is non-trivial from step 0. The
        # bias is added inside softmax and the whole attention output is then
        # gated by ``gate_msa(c)`` (adaLN-Zero) downstream, so we don't need
        # an extra per-block bias gate.

    @property
    def needs_pair_geometry(self) -> bool:
        """Whether the backbone needs coordinate-derived physical pairs."""
        return (
            self.num_radius_graph_updates > 0
            or self.position_output_mode == "equivariant_displacement"
        )

    @property
    def generated_pair_cutoff(self) -> float | None:
        """Cutoff used to construct the backbone's physical pair set."""
        if self.equivariant_output_pairs == "all_pairs":
            return None
        return self.radius_graph_cutoff

    def _dense_pair_index(
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
        batch_size: int,
        max_seqlen: int,
        cutoff: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build packed intra-graph pairs, optionally within a distance cutoff."""
        if x.shape[0] == 0:
            empty = torch.zeros(0, dtype=torch.long, device=x.device)
            return empty, empty
        x_dense = pad_dense(x, compute_dense_index(batch, batch_size, max_seqlen), batch_size, max_seqlen)
        counts = torch.bincount(batch, minlength=batch_size)
        node_mask = (
            torch.arange(max_seqlen, device=x.device).unsqueeze(0) < counts.unsqueeze(1)
        )
        pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
        pair_mask = pair_mask & ~torch.eye(
            max_seqlen, dtype=torch.bool, device=x.device
        )
        if cutoff is not None:
            delta = x_dense.unsqueeze(2) - x_dense.unsqueeze(1)
            if self.periodic_box_size is not None:
                delta = minimum_image(delta, self.periodic_box_size)
            distance = torch.linalg.vector_norm(delta, dim=-1)
            pair_mask = pair_mask & (distance <= cutoff)
        graph, rows_local, cols_local = torch.nonzero(pair_mask, as_tuple=True)
        offsets = torch.cumsum(counts, 0) - counts
        return offsets[graph] + rows_local, offsets[graph] + cols_local

    def _embed_positions(self, x: torch.Tensor) -> torch.Tensor:
        if self.pos_embedding is None:
            return x.new_zeros((x.shape[0], self.d_model))
        return self.pos_embedding(x)

    def _position_prediction(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        pair_inputs: torch.Tensor,
        dist_vec: torch.Tensor,
        distance: torch.Tensor,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        if self.position_output_mode == "equivariant_displacement":
            weights = self.pos_pair_weight(pair_inputs)
            pair_vectors = dist_vec
            cutoff_envelope = None
            if self.equivariant_output_direction_epsilon is not None:
                # A pair at separation s contributes (w_ij + w_ji) * s to its own
                # separation rate, so the raw displacement suppresses the one term
                # that both knows the pair is close and points along the escape
                # direction. Matching an O(1) relative velocity at separation r
                # then needs w = O(1/r), a divergence the MLP must learn from a
                # region training rarely visits.
                #
                # Softly normalizing lets the same output act as a radial speed:
                # an O(1) relative velocity needs O(1) weight for r >> epsilon,
                # and the long-range behaviour needs only w = O(r), which is
                # smooth. This replaces the channel rather than adding to it, so
                # the conditional velocity target stays exactly representable and
                # there is nothing for the network to cancel.
                #
                # epsilon keeps the field Lipschitz: a pure unit vector has a
                # divergence term (d - 1) * w / r that is singular at contact and
                # would degrade the CNF log-det and dopri5 adaptivity. Below
                # epsilon this reverts to the linear-in-separation form above.
                scale = torch.rsqrt(
                    distance.square()
                    + self.equivariant_output_direction_epsilon ** 2
                )
                pair_vectors = dist_vec * scale.unsqueeze(-1)
            if getattr(self, "smooth_equivariant_output_cutoff", False):
                cutoff_envelope = cosine_cutoff_envelope(
                    distance, self.radius_graph_cutoff,
                    getattr(self, "equivariant_output_cutoff_width", None),
                )
                pair_vectors = pair_vectors * cutoff_envelope.unsqueeze(-1)
            displacement = _aggregate_pair_vectors(
                weights * pair_vectors,
                rows,
                x.shape[0],
                self.equivariant_output_aggregation,
                normalizer_weights=cutoff_envelope,
            )
            return x + displacement
        prediction = self.pos_out(h)
        if self.position_output_mode == "displacement":
            return x + prediction
        return prediction

    def _prepare_pair_geometry(
        self,
        x: torch.Tensor,
        pair_indices: tuple[torch.Tensor, torch.Tensor],
    ) -> PairGeometry:
        """Build physical pair geometry once for all backbone consumers."""
        rows, cols = pair_indices
        displacement = x[rows] - x[cols]
        if self.periodic_box_size is not None:
            displacement = minimum_image(displacement, self.periodic_box_size)
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        if distance.numel() == 0:
            rbf = x.new_empty((0, self.rbf_out_dim))
        else:
            rbf = self.rbf_embedding(
                displacement
                if getattr(self.rbf_embedding, "expects_displacement", False)
                else distance
            )
        return PairGeometry(rows, cols, displacement, distance, rbf)

    def _pair_inputs(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        geometry: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble node and geometric pair features."""
        return torch.cat([h_i, h_j, geometry], dim=-1)

    def build_pair_geometry(
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
        batch_size: int,
        max_seqlen: int,
    ) -> PairGeometry:
        """Build the configured model-owned pair set and shared geometry."""
        if self.needs_pair_geometry:
            cutoff = self.generated_pair_cutoff
            if cutoff is not None and self.periodic_box_size is not None:
                if optimized_graph_vjp_enabled():
                    # Radius membership is discrete. Keeping the cell-list
                    # candidate construction on the autograd tape makes a
                    # batched VJP scatter through tens of thousands of rejected
                    # candidates. Rebuild geometry only for retained edges.
                    with torch.no_grad():
                        rows, cols, original_displacement = periodic_radius_graph(
                            x,
                            batch,
                            self.periodic_box_size,
                            cutoff,
                            batch_size=batch_size,
                        )
                    differentiable_displacement = periodic_edge_displacement(
                        x, rows, cols, self.periodic_box_size
                    )
                    displacement = exact_value_surrogate_gradient(
                        original_displacement, differentiable_displacement
                    )
                else:
                    rows, cols, displacement = periodic_radius_graph(
                        x,
                        batch,
                        self.periodic_box_size,
                        cutoff,
                        batch_size=batch_size,
                    )
                distance = torch.linalg.vector_norm(displacement, dim=-1)
                rbf = self.rbf_embedding(
                    displacement
                    if getattr(
                        self.rbf_embedding, "expects_displacement", False
                    )
                    else distance
                )
                return PairGeometry(
                    rows, cols, displacement, distance, rbf
                )
            if optimized_graph_vjp_enabled():
                with torch.no_grad():
                    rows, cols = self._dense_pair_index(
                        x, batch, batch_size, max_seqlen, cutoff=cutoff
                    )
            else:
                rows, cols = self._dense_pair_index(
                    x,
                    batch,
                    batch_size,
                    max_seqlen,
                    cutoff=cutoff,
                )
        else:
            rows = cols = torch.zeros(
                0, dtype=torch.long, device=x.device
            )
        return self._prepare_pair_geometry(x, (rows, cols))

    def encode(
        self,
        a_embed: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project inputs and compute ``cu_seqlens`` for flash-attn varlen.

        Returns:
            h: (total_N, d_model) packed node features.
            cu_seqlens: (B+1,) int32 cumulative sequence lengths.
            c: (B, d_model) projected graph-level conditioning.
        """
        batch_size = cond.shape[0]
        h = self.input_proj(a_embed) + self._embed_positions(x)
        c = self.cond_proj(cond)

        counts = scatter(
            batch.new_ones(batch.size(0)),
            batch,
            dim=0,
            dim_size=batch_size,
            reduce="sum",
        )
        cu_seqlens = F.pad(counts.cumsum(dim=0), (1, 0)).to(torch.int32)
        return h, cu_seqlens, c

    def decode(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        batch_idx: torch.Tensor,
        x: torch.Tensor,
        pairs: PairGeometry,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply final layer and node/position heads on packed inputs."""
        h = self.final_layer(h, c, batch_idx)
        h = self.node_out(h)

        pair_inputs = self._pair_inputs(
            probe_index(h, pairs.rows, assume_sorted=True),
            probe_index(h, pairs.cols),
            pairs.rbf,
        )
        x_out = self._position_prediction(
            h,
            x,
            pair_inputs,
            pairs.displacement,
            pairs.distance,
            pairs.rows,
        )
        return h, x_out

    def _apply_blocks(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        token_batch: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        pair_bias: torch.Tensor,
        atom_mask: torch.Tensor,
        block_modulations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply every DiT block to one packed group of independent graphs."""
        batch_size = c.shape[0]
        dense_slot = (
            compute_dense_index(token_batch, batch_size, max_seqlen)
            if USE_DENSE_INDEX
            else None
        )
        for block_idx, block in enumerate(self.blocks):
            modulation = (
                None
                if block_modulations is None
                else block_modulations[:, block_idx]
            )
            if GRAD_CKPT and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    block, h, c, token_batch, cu_seqlens, max_seqlen,
                    pair_bias=pair_bias, atom_mask=atom_mask,
                    dense_slot=dense_slot, batch_size=batch_size,
                    modulation=modulation,
                    use_reentrant=False,
                )
            else:
                h = block(
                    h, c, token_batch, cu_seqlens, max_seqlen,
                    pair_bias=pair_bias, atom_mask=atom_mask,
                    dense_slot=dense_slot, batch_size=batch_size,
                    modulation=modulation,
                )
        return h

    def _apply_bias_free_blocks(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        token_batch: torch.Tensor,
        token_pair_indices: tuple[torch.Tensor, torch.Tensor],
        pairs: PairGeometry,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        block_modulations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run packed attention with zero or more radius-graph geometry updates."""
        rows = cols = geom = edge_distance = None
        if self.radius_graph_updates is not None:
            rows, cols = token_pair_indices
            keep = pairs.distance <= self.radius_graph_cutoff
            rows, cols = rows[keep], cols[keep]
            geom = pairs.rbf[keep]
            edge_distance = pairs.distance[keep]

        dense_slot = (
            compute_dense_index(token_batch, c.shape[0], max_seqlen)
            if USE_DENSE_INDEX
            else None
        )
        update_by_block = {
            block_idx: self.radius_graph_updates[update_idx]
            for update_idx, block_idx in enumerate(
                self.radius_graph_update_block_indices
            )
        } if self.radius_graph_updates is not None else {}
        for block_idx, block in enumerate(self.blocks):
            radius_graph_update = update_by_block.get(block_idx)
            if radius_graph_update is not None:
                h = radius_graph_update(
                    h, c, token_batch, rows, cols, geom, edge_distance
                )
            if GRAD_CKPT and self.training:
                modulation = (
                    None
                    if block_modulations is None
                    else block_modulations[:, block_idx]
                )
                h = torch.utils.checkpoint.checkpoint(
                    block, h, c, token_batch, cu_seqlens, max_seqlen,
                    pair_bias=None, atom_mask=None, dense_slot=dense_slot,
                    batch_size=c.shape[0], modulation=modulation,
                    use_reentrant=False,
                )
            else:
                modulation = (
                    None
                    if block_modulations is None
                    else block_modulations[:, block_idx]
                )
                h = block(
                    h, c, token_batch, cu_seqlens, max_seqlen,
                    pair_bias=None, atom_mask=None, dense_slot=dense_slot,
                    batch_size=c.shape[0], modulation=modulation,
                )
        return h

    def _grouped_adaln_projections(
        self, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project shared conditioning for all DiT blocks in one GEMM."""
        linears = [block.adaLN_modulation[1] for block in self.blocks]
        linears.append(self.final_layer.adaLN_modulation[1])
        weight = torch.cat([linear.weight for linear in linears], dim=0)
        bias = torch.cat([linear.bias for linear in linears], dim=0)
        projected = F.linear(F.silu(c), weight, bias)
        block_width = 6 * self.d_model
        block_total = len(self.blocks) * block_width
        block_modulations = projected[:, :block_total].reshape(
            c.shape[0], len(self.blocks), block_width
        )
        return block_modulations, projected[:, block_total:]

    def forward(
        self,
        a_embed: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        batch: torch.Tensor,
        max_seqlen: int,
        node_cond: torch.Tensor | None = None,
        graph_cond: torch.Tensor | None = None,
        pairs: PairGeometry | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            a_embed: (N, d_input) atom feature embeddings
            x: (N, 3) atomic positions
            cond: (B, d_cond) graph-level conditioning (time + count + props)
            batch: (N,) batch assignment
            max_seqlen: largest sequence length in the batch (precomputed
                CPU-side in ``ChemBatch.from_data_list``; flash-attn varlen
                requires a Python int and computing it here would graph-break).

        Returns:
            h: (N, out_node_nf) node features
            x_out: (N, 3) predicted positions
            reservoir_h: (B, out_node_nf) graph reservoir features
        """
        batch_size = cond.shape[0]
        if pairs is None:
            pairs = self.build_pair_geometry(
                x, batch, batch_size, max_seqlen
            )
        c = self.cond_proj(cond)
        if graph_cond is not None:
            if graph_cond.shape != c.shape:
                raise ValueError(
                    f"graph_cond shape {tuple(graph_cond.shape)} must match {tuple(c.shape)}"
                )
            c = c + graph_cond.to(dtype=c.dtype)

        h_physical = self.input_proj(a_embed) + self._embed_positions(x)
        if node_cond is not None:
            if node_cond.shape != h_physical.shape:
                raise ValueError(
                    f"node_cond shape {tuple(node_cond.shape)} must match "
                    f"{tuple(h_physical.shape)}"
                )
            h_physical = h_physical + node_cond.to(dtype=h_physical.dtype)
        rows, cols = pairs.pair_indices

        if self.use_reservoir_token:
            # One non-spatial token per graph makes an empty graph a valid
            # one-token sequence. Learned biases replace its dummy geometry.
            h_unsorted = torch.cat(
                [h_physical, self.reservoir_token.expand(batch_size, -1) + c],
                dim=0,
            )
            x_unsorted = torch.cat([x, x.new_zeros((batch_size, 3))], dim=0)
            permutation, token_batch, is_reservoir = interleave_reservoir_tokens(
                batch, batch_size
            )
            inverse_permutation = torch.empty_like(permutation)
            inverse_permutation[permutation] = torch.arange(
                permutation.numel(), device=permutation.device
            )
            h = h_unsorted[permutation]
            x_tokens = x_unsorted[permutation]
            token_pair_indices = (
                inverse_permutation[rows],
                inverse_permutation[cols],
            )
            token_max_seqlen = max_seqlen + 1
        else:
            # Upstream Morph V2 uses physical particles only. Empty graphs
            # therefore remain unsupported and cannot acquire a first parent.
            h = h_physical
            x_tokens = x
            token_batch = batch
            is_reservoir = None
            token_pair_indices = (rows, cols)
            token_max_seqlen = max_seqlen

        counts = torch.bincount(token_batch, minlength=batch_size)
        cu_seqlens = F.pad(counts.cumsum(dim=0), (1, 0)).to(torch.int32)
        block_modulations = final_modulation = None
        if self.fuse_adaln_projections:
            block_modulations, final_modulation = (
                self._grouped_adaln_projections(c)
            )

        if self.geometry_attention_bias is None:
            h = self._apply_bias_free_blocks(
                h, c, token_batch, token_pair_indices, pairs,
                cu_seqlens, token_max_seqlen, block_modulations,
            )
        else:
            pair_bias, atom_mask = self.geometry_attention_bias(
                x_tokens,
                token_batch,
                batch_size,
                token_max_seqlen,
                is_reservoir,
            )
            h = self._apply_blocks(
                h, c, token_batch, cu_seqlens, token_max_seqlen,
                pair_bias, atom_mask, block_modulations,
            )

        h = self.final_layer(
            h, c, token_batch, modulation=final_modulation
        )
        h = self.node_out(h)
        if is_reservoir is None:
            if deterministic_graph_reductions_enabled():
                reservoir_h = deterministic_segment_sum(
                    h,
                    token_batch,
                    batch_size,
                    assume_sorted=True,
                )
                token_counts = torch.bincount(
                    token_batch, minlength=batch_size
                ).clamp_min(1)
                reservoir_h = reservoir_h / token_counts.to(
                    reservoir_h
                ).unsqueeze(-1)
            else:
                reservoir_h = scatter(
                    h,
                    token_batch,
                    dim=0,
                    dim_size=batch_size,
                    reduce="mean",
                )
        else:
            reservoir_h = h[is_reservoir]
            h = h[~is_reservoir]

        pair_inputs = self._pair_inputs(
            probe_index(h, pairs.rows, assume_sorted=True),
            probe_index(h, pairs.cols),
            pairs.rbf,
        )
        x_out = self._position_prediction(
            h,
            x,
            pair_inputs,
            pairs.displacement,
            pairs.distance,
            pairs.rows,
        )
        return h, x_out, reservoir_h


# ---------------------------------------------------------------------------
#  Embedding layer (DiT-specific: keeps conditioning separate from input)
# ---------------------------------------------------------------------------


class DiTEmbedding(nn.Module):
    """Embedding module for DiT.

    Produces atom embeddings and graph-level conditioning.

    Unlike the legacy embedding wrapper, this module keeps all
    conditioning into the node features, this module returns conditioning
    as a separate tensor so DiTBackbone can feed it through adaLN.
    """

    def __init__(
        self,
        atom_type_embedding_args: DictConfig,
        time_embedding_args: DictConfig,
        node_count_embedding_args: DictConfig,
        chemical_potential_embedding_args: DictConfig | None = None,
    ):
        super().__init__()
        self.atom_type_embedding = hydra.utils.instantiate(atom_type_embedding_args)
        self.time_embedding = hydra.utils.instantiate(time_embedding_args)
        self.node_count_embedding = hydra.utils.instantiate(node_count_embedding_args)
        self.chemical_potential_embedding = (
            hydra.utils.instantiate(chemical_potential_embedding_args)
            if chemical_potential_embedding_args is not None
            else None
        )

    def forward(
        self,
        mols: ChemBatch,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            a_embed: (N, atom_dim) atom embeddings (per-node)
            cond: (B, cond_dim) graph-level conditioning vector
        """
        a, batch = mols.a, mols.batch
        N_nodes = torch.bincount(batch, minlength=t.shape[0])

        a_embed = self.atom_type_embedding(a)

        t_embed = self.time_embedding(t)
        n_embed = self.node_count_embedding(N_nodes)
        conditioning = [t_embed, n_embed]
        if self.chemical_potential_embedding is not None:
            chemical_potential = getattr(mols, "chemical_potential", None)
            if chemical_potential is None:
                raise ValueError(
                    "chemical-potential-conditioned DiT requires every graph "
                    "to carry the chemical_potential system property"
                )
            chemical_potential = chemical_potential.reshape(t.shape[0], -1)
            if chemical_potential.shape[1] != 1:
                raise ValueError(
                    "chemical_potential must contain one scalar per graph, got "
                    f"shape {tuple(chemical_potential.shape)}"
                )
            conditioning.append(
                self.chemical_potential_embedding(chemical_potential)
            )

        cond = torch.cat(conditioning, dim=-1)

        return a_embed, cond


# ---------------------------------------------------------------------------
#  Top-level DiT model
# ---------------------------------------------------------------------------


class DiTBackboneWithHeads(nn.Module):
    """Full DiT Model: Embedding -> DiT Backbone -> Prediction Heads.

    Full DiT model with the standard constructor and output dictionary format.
    """

    def __init__(
        self,
        atom_type_embedding_args: DictConfig,
        time_embedding_args: DictConfig,
        node_count_embedding_args: DictConfig,
        backbone_model_args: DictConfig,
        heads_args: DictConfig | None = None,
        ins_head_args: DictConfig | None = None,
        reservoir_insertion_head_args: DictConfig | None = None,
        insertion_location_head_args: DictConfig | None = None,
        chemical_potential_embedding_args: DictConfig | None = None,
        ideal_gas_mu_intensity_skip: bool = False,
    ):
        super().__init__()
        self.ideal_gas_mu_intensity_skip = bool(ideal_gas_mu_intensity_skip)
        self.backbone = hydra.utils.instantiate(backbone_model_args)

        self.embedding_backbone = DiTEmbedding(
            atom_type_embedding_args=atom_type_embedding_args,
            time_embedding_args=time_embedding_args,
            node_count_embedding_args=node_count_embedding_args,
            chemical_potential_embedding_args=chemical_potential_embedding_args,
        )

        self.heads = instantiate_optional_module(heads_args)
        self.ins_head = instantiate_optional_module(ins_head_args)
        self.reservoir_insertion_head = instantiate_optional_module(
            reservoir_insertion_head_args
        )
        if (
            self.ideal_gas_mu_intensity_skip
            and (
                self.reservoir_insertion_head is None
                or self.reservoir_insertion_head.rate_parameterization != "exp"
            )
        ):
            raise ValueError(
                "ideal_gas_mu_intensity_skip requires the reservoir insertion "
                "head's exp rate parameterization"
            )
        self.insertion_location_head = instantiate_optional_module(
            insertion_location_head_args
        )

    def set_training(self):
        pass

    def set_inference(self):
        pass

    def forward(
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        prev_outs=None,
        is_random_self_conditioning: bool = False,
        max_seqlen: int | None = None,
    ) -> dict[str, Any]:
        """Forward pass through Embedding -> DiT Backbone -> Heads.

        ``prev_outs`` and ``is_random_self_conditioning`` are ignored. DiT has
        no self-conditioning path.
        """
        x, batch = mols_t.x, mols_t.batch
        # max_seqlen must be a precomputed Python int on the compiled (training)
        # path: computing it here reads segment_lengths -> .item()
        # (aten._local_scalar_dense), which fails torch.compile's backend and drops
        # the whole DiT to eager. Eager callers (sampling) leave it None.
        if max_seqlen is None:
            max_seqlen = mols_t.max_seqlen

        a_embed, cond = self.embedding_backbone(mols_t, t)
        pairs = self.backbone.build_pair_geometry(
            x, batch, cond.shape[0], max_seqlen
        )

        h, x_out, reservoir_h = self.backbone(
            a_embed,
            x,
            cond,
            batch,
            max_seqlen,
            pairs=pairs,
        )

        out_dict = apply_optional_heads(self.heads, h, batch)
        out_dict["pos_head"] = x_out
        if self.ins_head is not None:
            out_dict["ins_head"] = self.ins_head(h, x, pairs.pair_indices)
        out_dict["h_latent"] = h
        out_dict["graph_h"] = reservoir_h
        if self.reservoir_insertion_head is not None:
            rate, log_rate = self.reservoir_insertion_head(
                reservoir_h, add_empty_token=False, return_log_rate=True
            )
            if self.ideal_gas_mu_intensity_skip:
                chemical_potential = getattr(mols_t, "chemical_potential", None)
                if chemical_potential is None:
                    raise ValueError(
                        "ideal_gas_mu_intensity_skip requires chemical_potential"
                    )
                log_rate = (
                    log_rate
                    + chemical_potential.to(log_rate.dtype).view_as(log_rate)
                ).clamp(min=-20.0, max=11.0)
                rate = torch.exp(log_rate)
            out_dict["reservoir_insertion_intensity"] = rate
            if log_rate is not None:
                out_dict["reservoir_insertion_log_intensity"] = log_rate

        return out_dict
