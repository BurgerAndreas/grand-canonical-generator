"""DiT with optional cross-attention, node, and graph conditioning.

External encoders supply context tokens or projected conditioning features.
Each enabled input uses a gate initialized to zero. Disabled inputs add no
conditioning modules.

Cross-attention accepts context tokens shaped (B, K, ctx_dim) and an optional
pair bias shaped (B, K, N_padded). Node conditioning uses (N, d_model) features
aligned with the packed atoms. Graph conditioning uses (B, d_model) features.

ConditionalDiTBackbone contains a DiTBackbone as self.dit. It applies gated
cross-attention before each DiT block when context tokens are supplied.
The load_dit_state_dict method loads weights into the contained DiT backbone.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch_geometric.utils import to_dense_batch

from grand_canonical_generator.dataset.core.atomic_data import ChemBatch
from grand_canonical_generator.model.assembly import apply_optional_heads
from grand_canonical_generator.model.backbones import dit as _dit
from grand_canonical_generator.model.backbones.dit import (
    DiTBackbone,
    DiTBackboneWithHeads,
    Mlp,
    compute_dense_index,
    pad_dense,
    unpad_dense,
)
from grand_canonical_generator.model.pair_geometry import PairGeometry


# ---------------------------------------------------------------------------
#  Gated cross-attention block (Flamingo-style)
# ---------------------------------------------------------------------------


class GatedCrossAttention(nn.Module):
    """Gated cross-attention: atoms (queries) attend to conditioning tokens.

    Both the attention and feed-forward branches are wrapped in a tanh gate
    on a learnable scalar initialised to 0, so the layer is the identity at
    init (Flamingo, https://arxiv.org/abs/2204.14198).

    Attention logits accept an additive per-pair bias of shape ``(B, K, N)``
    (token-then-atom indexing); ``bias[b, k, n]`` is added to the logit of
    atom ``n`` attending to token ``k``.
    """

    def __init__(
        self,
        hidden_dim: int,
        ctx_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim**-0.5

        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(ctx_dim)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.kv_proj = nn.Linear(ctx_dim, 2 * hidden_dim, bias=True)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.attn_gate = nn.Parameter(torch.zeros(1))

        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = Mlp(
            in_features=hidden_dim,
            hidden_features=mlp_hidden,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self.ffn_gate = nn.Parameter(torch.zeros(1))

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        nn.init.zeros_(self.attn_gate)
        nn.init.zeros_(self.ffn_gate)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        ctx_mask: torch.Tensor | None,
        attn_bias: torch.Tensor | None,
        query_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, N, d) atom features (queries).
            ctx: (B, K, d_ctx) conditioning tokens.
            ctx_mask: (B, K) bool, True for valid tokens. ``None`` attends to all.
            attn_bias: (B, K, N) additive bias on attention logits, or ``None``.
            query_mask: (B, N) bool, True for valid atoms. Used to zero out
                cross-attention output at padded query positions.

        Returns:
            (B, N, d) updated features.
        """
        B, N, _ = x.shape
        K = ctx.shape[1]
        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(self.norm_q(x))
        kv = self.kv_proj(self.norm_kv(ctx))
        k, v = kv.chunk(2, dim=-1)

        q = q.view(B, N, H, Dh).transpose(1, 2)  # (B, H, N, Dh)
        k = k.view(B, K, H, Dh).transpose(1, 2)
        v = v.view(B, K, H, Dh).transpose(1, 2)

        attn_mask: torch.Tensor | None = None
        if attn_bias is not None or ctx_mask is not None:
            if attn_bias is not None:
                attn_mask = attn_bias.transpose(1, 2).unsqueeze(1).to(q.dtype)
            else:
                attn_mask = torch.zeros((B, 1, N, K), dtype=q.dtype, device=q.device)
            if ctx_mask is not None:
                attn_mask = attn_mask.masked_fill(
                    ~ctx_mask[:, None, None, :], float("-inf")
                )

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, N, -1)
        out = self.out_proj(out)

        if query_mask is not None:
            out = out * query_mask.unsqueeze(-1).to(out.dtype)

        x = x + torch.tanh(self.attn_gate) * out
        x = x + torch.tanh(self.ffn_gate) * self.ffn(self.norm_ffn(x))
        return x


# ---------------------------------------------------------------------------
#  Backbone (composes a DiTBackbone with optional gated conditioning ports)
# ---------------------------------------------------------------------------


class ConditionalDiTBackbone(nn.Module):
    """DiT backbone with optional cross-attention, node, and graph conditioning.

    Holds a :class:`DiTBackbone` (``self.dit``) plus, when ``use_cross_attn`` is
    set, a parallel ``ModuleList`` of :class:`GatedCrossAttention` modules
    (``self.cross_attn_blocks``). The forward delegates input projection / final
    layer / heads to ``self.dit.encode`` / ``self.dit.decode``, iterates
    ``self.dit.blocks``, and interleaves a gated cross-attention block before
    each block when the cross-attention port is enabled and ``cond_tokens`` is
    supplied.

    Loading a pretrained vanilla DiT is just::

        model.load_dit_state_dict(dit_backbone_sd)

    which forwards to ``self.dit.load_state_dict`` — the conditioning modules
    keep their zero-gated init so the augmented model behaves
    identically to the loaded DiT until the gates train away from 0.
    """

    def __init__(
        self,
        d_input: int,
        d_cond: int,
        ctx_dim: int,
        d_model: int = 512,
        out_node_nf: int = 256,
        num_layers: int = 12,
        nhead: int = 16,
        mlp_ratio: float = 4.0,
        rbf_embedding_args: DictConfig | None = None,
        geometry_attention_bias_hidden_dim: int = 32,
        use_cross_attn: bool = False,
        use_node_cond: bool = False,
        use_graph_cond: bool = False,
        cross_attn_mlp_ratio: float | None = None,
        **dit_kwargs,
    ):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.d_model = d_model
        self.use_cross_attn = use_cross_attn
        self.use_node_cond = use_node_cond
        self.use_graph_cond = use_graph_cond
        self.num_layers = num_layers

        self.dit = DiTBackbone(
            d_input=d_input,
            d_cond=d_cond,
            d_model=d_model,
            out_node_nf=out_node_nf,
            num_layers=num_layers,
            nhead=nhead,
            mlp_ratio=mlp_ratio,
            rbf_embedding_args=rbf_embedding_args,
            geometry_attention_bias_hidden_dim=(
                geometry_attention_bias_hidden_dim
            ),
            **dit_kwargs,
        )

        # Cross-attention (sequence / cond_tokens) port. Built only when
        # enabled — the per-block blocks are the heaviest conditioning params,
        # and leaving them unused would trip ddp_find_unused_parameters_false.
        # Per-block cross-attention FFN dominates trainable-param count (~76% of
        # a block at mlp_ratio=4). Expose its width independently of the DiT
        # body's mlp_ratio (which must stay tied to the loaded pretrained
        # checkpoint) so adapter capacity can be tuned cheaply. ``None`` falls
        # back to ``mlp_ratio``.
        if use_cross_attn:
            x_attn_mlp_ratio = (
                mlp_ratio if cross_attn_mlp_ratio is None
                else float(cross_attn_mlp_ratio)
            )
            self.cross_attn_blocks = nn.ModuleList(
                [
                    GatedCrossAttention(
                        d_model, ctx_dim, nhead, mlp_ratio=x_attn_mlp_ratio
                    )
                    for _ in range(num_layers)
                ]
            )
        else:
            self.cross_attn_blocks = None

        # Embed-outside: conditioning arrives pre-projected, so the backbone
        # keeps only the zero-init fusion gate per port (built when enabled so
        # unused params never trip ddp_find_unused_parameters_false).
        if use_node_cond:
            self.node_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("node_gate", None)

        if use_graph_cond:
            self.graph_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("graph_gate", None)

    def forward(
        self,
        a_embed: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        batch: torch.Tensor,
        max_seqlen: int,
        cond_tokens: torch.Tensor | None = None,
        cond_token_mask: torch.Tensor | None = None,
        cond_token_attn_bias: torch.Tensor | None = None,
        node_cond: torch.Tensor | None = None,
        graph_cond: torch.Tensor | None = None,
        pairs: PairGeometry | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Same as :meth:`DiTBackbone.forward` plus the cross-attention / node /
        graph conditioning kwargs. All conditioning arrives pre-embedded
        at its port's fusion width (see the module docstring); each port is
        skipped when its kwarg is ``None``.

        Args:
            cond_tokens: (B, K, ctx_dim) external context tokens the atoms
                attend to. If ``None`` the gated cross-attention blocks are
                skipped (cheaper and equivalent to gate=0).
            cond_token_mask: (B, K) bool, True at valid tokens.
            cond_token_attn_bias: (B, K, N_padded) additive bias on
                cross-attention logits. ``N_padded`` is the max number of
                atoms across the current batch as produced by
                ``to_dense_batch``.
            node_cond: (N, d_model) per-atom conditioning aligned 1-to-1 with
                the denoised atoms (ragged batch order), added to ``h`` through a
                zero-init gate. Requires ``use_node_cond=True``.
            graph_cond: (B, d_model) graph-wise conditioning, added as a
                tanh-gated residual to the AdaLN ``c`` vector. Requires
                ``use_graph_cond=True``.

        See ``DiTBackbone.forward`` for the remaining arguments.
        """
        h, cu_seqlens, c = self.dit.encode(a_embed, x, cond, batch)

        if node_cond is not None:
            if self.node_gate is None:
                raise ValueError(
                    "node_cond was provided but the backbone was constructed "
                    "with use_node_cond=False. Set use_node_cond=True to enable "
                    "per-node conditioning."
                )
            if node_cond.shape != h.shape:
                raise ValueError(
                    f"node_cond shape {tuple(node_cond.shape)} != node feature "
                    f"shape {tuple(h.shape)} (N, d_model). node_cond must arrive "
                    "pre-embedded and aligned 1-to-1 with the atoms."
                )
            h = h + torch.tanh(self.node_gate) * node_cond.to(dtype=h.dtype)

        if graph_cond is not None:
            if self.graph_gate is None:
                raise ValueError(
                    "graph_cond was provided but the backbone was constructed "
                    "with use_graph_cond=False. Set use_graph_cond=True to "
                    "enable graph-level conditioning."
                )
            if graph_cond.shape[-1] != self.d_model:
                raise ValueError(
                    f"graph_cond last dim {graph_cond.shape[-1]} != backbone "
                    f"d_model {self.d_model}. graph_cond must arrive pre-embedded."
                )
            if graph_cond.shape[0] != c.shape[0]:
                raise ValueError(
                    f"graph_cond batch dim {graph_cond.shape[0]} != "
                    f"graph batch size {c.shape[0]}."
                )
            c = c + torch.tanh(self.graph_gate) * graph_cond.to(dtype=c.dtype)

        if cond_tokens is not None:
            if self.cross_attn_blocks is None:
                raise ValueError(
                    "cond_tokens was provided but the backbone was constructed "
                    "with use_cross_attn=False. Set use_cross_attn=True to enable "
                    "the cross-attention port."
                )
            if (
                cond_token_attn_bias is not None
                and cond_token_attn_bias.shape[-1] != max_seqlen
            ):
                raise ValueError(
                    "cond_token_attn_bias last dim "
                    f"{cond_token_attn_bias.shape[-1]} != padded num atoms "
                    f"{max_seqlen}. Bias must match the padded length produced "
                    "by to_dense_batch."
                )

        batch_size = cond.shape[0]
        if pairs is None:
            pairs = self.dit.build_pair_geometry(
                x, batch, batch_size, max_seqlen
            )
        if self.dit.geometry_attention_bias is None:
            pair_bias = None
            _, atom_mask = to_dense_batch(
                x,
                batch,
                batch_size=batch_size,
                max_num_nodes=max_seqlen,
            )
        else:
            pair_bias, atom_mask = self.dit.geometry_attention_bias(
                x,
                batch,
                batch_size,
                max_seqlen,
            )
        # One cached flat<->dense scatter index for all attention layers (the
        # cross-attn query padding here + the self-attn padding inside each
        # DiTBlock). Reused instead of recomputing to_dense_batch per layer.
        dense_slot = (
            compute_dense_index(batch, batch_size, max_seqlen)
            if _dit.USE_DENSE_INDEX
            else None
        )
        do_cross_attn = self.cross_attn_blocks is not None and cond_tokens is not None
        update_by_block = (
            {
                block_idx: self.dit.radius_graph_updates[update_idx]
                for update_idx, block_idx in enumerate(
                    self.dit.radius_graph_update_block_indices
                )
            }
            if self.dit.radius_graph_updates is not None
            else {}
        )
        radius_graph_keep = (
            pairs.distance <= self.dit.radius_graph_cutoff
            if self.dit.radius_graph_updates is not None
            else None
        )
        for i, block in enumerate(self.dit.blocks):
            radius_graph_update = update_by_block.get(i)
            if radius_graph_update is not None:
                assert radius_graph_keep is not None
                h = radius_graph_update(
                    h,
                    c,
                    batch,
                    pairs.rows[radius_graph_keep],
                    pairs.cols[radius_graph_keep],
                    pairs.rbf[radius_graph_keep],
                    pairs.distance[radius_graph_keep],
                )
            if do_cross_attn:
                if dense_slot is not None:
                    h_dense = pad_dense(h, dense_slot, batch_size, max_seqlen)
                else:
                    h_dense, _ = to_dense_batch(
                        h, batch, batch_size=batch_size, max_num_nodes=max_seqlen
                    )
                h_dense = self.cross_attn_blocks[i](
                    h_dense,
                    cond_tokens,
                    cond_token_mask,
                    cond_token_attn_bias,
                    query_mask=atom_mask,
                )
                h = (
                    unpad_dense(h_dense, dense_slot)
                    if dense_slot is not None
                    else h_dense[atom_mask]
                )

            h = block(
                h,
                c,
                batch,
                cu_seqlens,
                max_seqlen,
                pair_bias=pair_bias,
                atom_mask=atom_mask,
                dense_slot=dense_slot,
                batch_size=batch_size,
            )

        return self.dit.decode(h, c, batch, x, pairs)

    def load_dit_state_dict(
        self,
        dit_state_dict: dict[str, torch.Tensor],
        strict: bool = True,
    ) -> Any:
        """Load a vanilla ``DiTBackbone`` state_dict into ``self.dit``.

        Cross-attention blocks are unaffected and keep their zero-gated init.
        """
        return self.dit.load_state_dict(dit_state_dict, strict=strict)


# ---------------------------------------------------------------------------
#  Top-level wrapper (extends DiTBackboneWithHeads)
# ---------------------------------------------------------------------------


class ConditionalDiTBackboneWithHeads(DiTBackboneWithHeads):
    """:class:`DiTBackboneWithHeads` with cross-attention forward kwargs.

    Constructor is identical to the parent — set ``backbone_model_args._target_``
    to ``grand_canonical_generator.model.backbones.conditional_dit.ConditionalDiTBackbone`` to swap
    the backbone in via Hydra. The forward simply forwards the new kwargs into
    ``self.backbone``.
    """

    def freeze_pretrained(self) -> int:
        """Freeze every submodule whose weights load from the unconditional
        pretrained checkpoint.

        On a freshly-loaded checkpoint this leaves trainable only the
        modules introduced by ``ConditionalDiTBackbone`` itself: the gated
        cross-attention blocks, and (when present) the per-edge and
        per-graph conditioning streams. Subclasses can override to extend
        the freeze policy to their own auxiliary modules.
        """
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        # Clean-lane modules loaded from the pretrained checkpoint:
        self.embedding_backbone.requires_grad_(False)
        self.backbone.dit.requires_grad_(False)
        if self.heads is not None:
            self.heads.requires_grad_(False)
        if self.ins_head is not None:
            self.ins_head.requires_grad_(False)
        after = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return before - after

    def forward(
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        prev_outs=None,
        is_random_self_conditioning: bool = False,
        cond_tokens: torch.Tensor | None = None,
        cond_token_mask: torch.Tensor | None = None,
        cond_token_attn_bias: torch.Tensor | None = None,
        node_cond: torch.Tensor | None = None,
        graph_cond: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> dict[str, Any]:
        """DiT forward. ``prev_outs`` / ``is_random_self_conditioning`` are ignored."""
        x, batch = mols_t.x, mols_t.batch
        # Eager callers (sampling) leave max_seqlen None; the compiled training
        # path passes it precomputed to keep the graph host-read-free.
        if max_seqlen is None:
            max_seqlen = mols_t.max_seqlen

        a_embed, cond = self.embedding_backbone(mols_t, t)
        pairs = self.backbone.dit.build_pair_geometry(
            x, batch, cond.shape[0], max_seqlen
        )

        h, x_out = self.backbone(
            a_embed,
            x,
            cond,
            batch,
            max_seqlen,
            cond_tokens=cond_tokens,
            cond_token_mask=cond_token_mask,
            cond_token_attn_bias=cond_token_attn_bias,
            node_cond=node_cond,
            graph_cond=graph_cond,
            pairs=pairs,
        )

        out_dict = apply_optional_heads(self.heads, h, batch)
        out_dict["pos_head"] = x_out
        if self.ins_head is not None:
            out_dict["ins_head"] = self.ins_head(h, x, pairs.pair_indices)
        out_dict["h_latent"] = h

        return out_dict
