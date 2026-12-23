"""Morph modern DiT v2 trunk adapted to the grand-canonical PBC interface.

The port keeps the v2 Transformer changes: equal-budget SwiGLU, QK
normalization, alternating geometric/global attention, a nonzero final latent
projection, and a zero-initialized residual coordinate readout. It reuses the
local :class:`DiTBackbone` data path so minimum-image pair bias, reservoir
tokens, chemical-potential conditioning, and all existing prediction heads
remain unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint

from grand_canonical_generator.model.backbones.dit import (
    GRAD_CKPT,
    USE_DENSE_INDEX,
    DiTBackbone,
    _attn_varlen,
    _make_adaln_norm,
    compute_dense_index,
    gated_residual,
    modulate,
    probe_qkv_rms_norm,
    probe_rms_norm,
    probe_silu,
    probe_swiglu,
)


def _swiglu_width(hidden_dim: int, mlp_ratio: float, multiple_of: int) -> int:
    """Match the parameter budget of a two-layer GELU feed-forward network."""
    if mlp_ratio <= 0:
        raise ValueError(f"mlp_ratio must be positive, got {mlp_ratio}")
    if multiple_of <= 0:
        raise ValueError(f"multiple_of must be positive, got {multiple_of}")
    target = 2.0 * hidden_dim * mlp_ratio / 3.0
    return max(multiple_of, int(round(target / multiple_of)) * multiple_of)


class SwiGLU(nn.Module):
    """Equal-budget SwiGLU feed-forward network."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.gate_value = nn.Linear(input_dim, 2 * hidden_dim)
        self.output = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        return self.output(probe_swiglu(gate, value))


class ModernDiTBlock(nn.Module):
    """AdaLN-Zero block with QK normalization and SwiGLU."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        ffn_hidden_dim: int | None = None,
        ffn_multiple_of: int = 64,
        qk_norm: bool = True,
        norm_type: str = "layernorm",
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm1 = _make_adaln_norm(hidden_dim, norm_type)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.q_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = _make_adaln_norm(hidden_dim, norm_type)
        if ffn_hidden_dim is None:
            ffn_hidden_dim = _swiglu_width(
                hidden_dim, mlp_ratio, ffn_multiple_of
            )
        if ffn_hidden_dim <= 0:
            raise ValueError("ffn_hidden_dim must be positive")
        self.mlp = SwiGLU(hidden_dim, ffn_hidden_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        batch_idx: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        pair_bias: torch.Tensor | None = None,
        atom_mask: torch.Tensor | None = None,
        dense_slot: torch.Tensor | None = None,
        batch_size: int | None = None,
        modulation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if modulation is None:
            modulation = self.adaLN_modulation(c)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            modulation.chunk(6, dim=1)
        )

        x_mod = modulate(self.norm1(x), shift_msa, scale_msa, batch_idx)
        qkv = self.qkv(x_mod).view(
            -1, 3, self.num_heads, self.head_dim
        )
        qkv = probe_qkv_rms_norm(qkv, self.q_norm, self.k_norm)
        attention = _attn_varlen(
            qkv,
            cu_seqlens,
            max_seqlen,
            batch_idx,
            attn_bias=pair_bias,
            atom_mask=atom_mask,
            dense_slot=dense_slot,
            batch_size=batch_size,
        )
        x = gated_residual(
            x,
            self.proj(attention.reshape(-1, self.hidden_dim)),
            gate_msa,
            batch_idx,
        )
        x = gated_residual(
            x,
            self.mlp(
                modulate(self.norm2(x), shift_mlp, scale_mlp, batch_idx)
            ),
            gate_mlp,
            batch_idx,
        )
        return x


class ResidualCoordinateReadout(nn.Module):
    """Predict the displacement used by the PBC-aware endpoint integrator."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_init_std: float = 0.0,
    ):
        super().__init__()
        if output_init_std < 0:
            raise ValueError("output_init_std must be non-negative")
        self.norm = nn.RMSNorm(input_dim, eps=1e-6)
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 3)
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.zeros_(self.hidden.bias)
        if output_init_std == 0:
            nn.init.zeros_(self.output.weight)
        else:
            nn.init.normal_(self.output.weight, std=output_init_std)
        nn.init.zeros_(self.output.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.output(
            probe_silu(self.hidden(probe_rms_norm(h, self.norm)))
        )


class ModernDiTBackboneV2(DiTBackbone):
    """Modern v2 blocks with the existing PBC and reservoir-token data path."""

    def __init__(
        self,
        *args,
        d_model: int = 512,
        out_node_nf: int = 256,
        num_layers: int = 8,
        nhead: int = 16,
        mlp_ratio: float = 4.0,
        ffn_hidden_dim: int | None = None,
        ffn_multiple_of: int = 64,
        qk_norm: bool = True,
        geometry_attention_bias_stride: int = 2,
        geometry_attention_every: int | None = None,
        gradient_checkpointing: bool | None = None,
        coordinate_output_init_std: float = 0.0,
        position_output_mode: str = "displacement",
        **kwargs,
    ):
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        # Early Modern DiT-v2 checkpoints stored this setting under its
        # original name. Keep them loadable for likelihood validation.
        if geometry_attention_every is not None:
            geometry_attention_bias_stride = geometry_attention_every
        if geometry_attention_bias_stride <= 0:
            raise ValueError("geometry_attention_bias_stride must be positive")
        if position_output_mode not in {
            "displacement",
            "equivariant_displacement",
        }:
            raise ValueError(
                "ModernDiTBackboneV2 requires position_output_mode to be "
                "'displacement' or 'equivariant_displacement'"
            )
        super().__init__(
            *args,
            d_model=d_model,
            out_node_nf=out_node_nf,
            num_layers=num_layers,
            nhead=nhead,
            mlp_ratio=mlp_ratio,
            position_output_mode=position_output_mode,
            **kwargs,
        )
        self.gradient_checkpointing = (
            GRAD_CKPT
            if gradient_checkpointing is None
            else bool(gradient_checkpointing)
        )
        geometry_bias_blocks = set(
            range(0, num_layers, geometry_attention_bias_stride)
        )
        self.geometry_attention_bias_block_mask = tuple(
            index in geometry_bias_blocks for index in range(num_layers)
        )
        norm_type = self.adaln_norm_type
        self.blocks = nn.ModuleList(
            [
                ModernDiTBlock(
                    d_model,
                    nhead,
                    mlp_ratio=mlp_ratio,
                    ffn_hidden_dim=ffn_hidden_dim,
                    ffn_multiple_of=ffn_multiple_of,
                    qk_norm=qk_norm,
                    norm_type=norm_type,
                )
                for _ in range(num_layers)
            ]
        )
        for block in self.blocks:
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

        # The final projection is a shared latent, not a direct prediction.
        nn.init.xavier_uniform_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)
        if position_output_mode == "displacement":
            self.pos_out = ResidualCoordinateReadout(
                input_dim=out_node_nf,
                hidden_dim=d_model,
                output_init_std=coordinate_output_init_std,
            )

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
        """Alternate PBC-aware geometric attention with global attention."""
        batch_size = c.shape[0]
        dense_slot = (
            compute_dense_index(token_batch, batch_size, max_seqlen)
            if USE_DENSE_INDEX
            else None
        )
        for index, block in enumerate(self.blocks):
            modulation = (
                None
                if block_modulations is None
                else block_modulations[:, index]
            )
            block_bias = (
                pair_bias
                if self.geometry_attention_bias_block_mask[index]
                else None
            )
            if self.gradient_checkpointing and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    block,
                    h,
                    c,
                    token_batch,
                    cu_seqlens,
                    max_seqlen,
                    pair_bias=block_bias,
                    atom_mask=atom_mask,
                    dense_slot=dense_slot,
                    batch_size=batch_size,
                    modulation=modulation,
                    use_reentrant=False,
                )
            else:
                h = block(
                    h,
                    c,
                    token_batch,
                    cu_seqlens,
                    max_seqlen,
                    pair_bias=block_bias,
                    atom_mask=atom_mask,
                    dense_slot=dense_slot,
                    batch_size=batch_size,
                    modulation=modulation,
                )
        return h
