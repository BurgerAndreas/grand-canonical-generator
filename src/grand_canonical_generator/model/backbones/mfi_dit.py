"""MFI DiT with rigid framework conditioning."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from grand_canonical_generator.dataset.core.atomic_data import ChemBatch
from grand_canonical_generator.model.assembly import apply_optional_heads
from grand_canonical_generator.model.backbones.dit import DiTBackboneWithHeads
from grand_canonical_generator.model.layers.framework_context import SparseFrameworkContext


def _geometry_state_dim(state_condition_dim: int, condition_on_pressure: bool) -> int:
    dimension = int(state_condition_dim) - (0 if condition_on_pressure else 1)
    if dimension < 1:
        raise ValueError(
            "pressure-free MFI geometry requires at least one remaining state feature"
        )
    return dimension


def _geometry_state_features(
    state: torch.Tensor, num_graphs: int, condition_on_pressure: bool
) -> torch.Tensor:
    state = state.reshape(num_graphs, -1)
    if not condition_on_pressure:
        if state.shape[1] < 2:
            raise ValueError(
                "pressure-free MFI geometry requires pressure followed by at least one remaining state feature"
            )
        state = state[:, 1:]
    return state


class MfiConditionalDiTBackboneWithHeads(DiTBackboneWithHeads):
    """Factorized MFI DiT with mobile-particle geometry and rigid framework features."""

    def __init__(
        self,
        *args,
        framework_context_args: dict | None = None,
        state_condition_dim: int = 2,
        condition_on_pressure: bool = True,
        framework_gate_tanh: bool = True,
        node_gate_init: float = 0.0,
        **kwargs,
    ) -> None:
        backbone_args = kwargs.get("backbone_model_args")
        if (
            backbone_args is not None
            and backbone_args.get("position_output_mode") == "equivariant_displacement"
            and (backbone_args.get("equivariant_output_pairs") is None)
        ):
            backbone_args["equivariant_output_pairs"] = "cutoff"
        super().__init__(*args, **kwargs)
        d_model = self.backbone.d_model
        context_args = dict(framework_context_args)
        self.framework_context = SparseFrameworkContext(d_model=d_model, **context_args)
        self.condition_on_pressure = bool(condition_on_pressure)
        self.framework_gate_tanh = bool(framework_gate_tanh)
        geometry_state_dim = _geometry_state_dim(
            state_condition_dim, self.condition_on_pressure
        )
        self.state_embedding = nn.Sequential(
            nn.Linear(geometry_state_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.node_gate = nn.Parameter(torch.full((1,), float(node_gate_init)))
        self.graph_gate = nn.Parameter(torch.zeros(1))

    def _gated_node_features(self, features: torch.Tensor) -> torch.Tensor:
        scale = (
            torch.tanh(self.node_gate) if self.framework_gate_tanh else self.node_gate
        )
        return scale * features

    def forward(
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        prev_outs=None,
        is_random_self_conditioning: bool = False,
        max_seqlen: int | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        framework = getattr(mols_t, "framework", None)
        if framework is None:
            raise ValueError("MFI batches must carry a rigid `framework` graph")
        box = self.backbone.periodic_box_size
        state = getattr(mols_t, "state_condition", None)
        if state is None:
            raise ValueError(
                "MFI batches must carry pressure/temperature state_condition"
            )
        state = _geometry_state_features(
            state, mols_t.num_graphs, self.condition_on_pressure
        )
        graph_cond = self.state_embedding(state)
        if kwargs:
            raise TypeError(f"unexpected MFI DiT forward arguments: {sorted(kwargs)}")
        if max_seqlen is None:
            max_seqlen = mols_t.max_seqlen
        a_embed, cond = self.embedding_backbone(mols_t, t)
        context = self.framework_context(mols_t, framework, box)
        pairs = self.backbone.build_pair_geometry(
            mols_t.x, mols_t.batch, mols_t.num_graphs, max_seqlen
        )
        h, x_out, reservoir_h = self.backbone(
            a_embed,
            mols_t.x,
            cond,
            mols_t.batch,
            max_seqlen,
            node_cond=self._gated_node_features(context.node_features),
            graph_cond=torch.tanh(self.graph_gate) * graph_cond,
            pairs=pairs,
        )
        outputs = apply_optional_heads(self.heads, h, mols_t.batch)
        outputs["pos_head"] = x_out
        if self.ins_head is not None:
            outputs["ins_head"] = self.ins_head(h, mols_t.x, pairs.pair_indices)
        outputs["h_latent"] = h
        outputs["graph_h"] = reservoir_h
        if self.reservoir_insertion_head is not None:
            rate, log_rate = self.reservoir_insertion_head(
                reservoir_h, add_empty_token=False, return_log_rate=True
            )
            outputs["reservoir_insertion_intensity"] = rate
            if log_rate is not None:
                outputs["reservoir_insertion_log_intensity"] = log_rate
        outputs["num_mobile_framework_edges"] = torch.tensor(
            context.geometry.rows.numel(), device=mols_t.x.device
        )
        return outputs
