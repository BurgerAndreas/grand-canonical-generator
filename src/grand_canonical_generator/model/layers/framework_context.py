"""Sparse periodic framework features for adsorption models."""

from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
from grand_canonical_generator.dataset.core.atomic_data import ChemBatch
from grand_canonical_generator.model.backbones.dit import (
    deterministic_graph_reductions_enabled,
    deterministic_segment_sum,
    exact_value_surrogate_gradient,
    optimized_graph_vjp_enabled,
    probe_index,
)
from grand_canonical_generator.model.layers.embedding import (
    RBFEmbedding,
    RandomFourierDistanceEmbedding,
)
from grand_canonical_generator.model.pair_geometry import PairGeometry
from grand_canonical_generator.utils.periodic import (
    minimum_image,
    periodic_radius_bipartite,
)


@dataclass
class FrameworkContextOutput:
    node_features: torch.Tensor
    geometry: PairGeometry


class SparseFrameworkContext(nn.Module):
    """Build only mobile--framework edges inside a periodic cutoff.

    Mobile--mobile edges remain owned by the base molecular backbone. This
    module supplies a distinct relation with its own host-type embedding, radial
    geometry, and message MLP. Framework coordinates are read-only and never
    enter the denoising state.
    """

    def __init__(
        self,
        d_model: int,
        num_atom_types: int = 3,
        host_embedding_dim: int = 32,
        rbf_dim: int = 32,
        cutoff: float = 1.4,
        num_rbf: int = 64,
        radial_embedding: str = "rff",
        rff_num_features: int = 128,
        rff_lengthscale: float = 0.15,
        message_chunk_size: int = 262144,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.cutoff = float(cutoff)
        self.message_chunk_size = int(message_chunk_size)
        if self.message_chunk_size < 1:
            raise ValueError("message_chunk_size must be positive")
        self.host_embedding = nn.Embedding(num_atom_types, host_embedding_dim)
        radial_embedding = str(radial_embedding).lower()
        if radial_embedding == "rbf":
            self.rbf = RBFEmbedding(
                num_rbf=num_rbf, rbf_dmax=cutoff, out_dim=rbf_dim, trainable=False
            )
        elif radial_embedding == "rff":
            self.rbf = RandomFourierDistanceEmbedding(
                num_features=int(rff_num_features),
                lengthscale=float(rff_lengthscale),
                out_dim=rbf_dim,
                dropout=0.0,
                trainable_scale=False,
                seed=0,
            )
        else:
            raise ValueError(
                f"radial_embedding must be 'rbf' or 'rff', got {radial_embedding!r}"
            )
        edge_dim = host_embedding_dim + rbf_dim
        self.edge_dim = edge_dim
        self.message = nn.Sequential(
            nn.Linear(edge_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )

    def _shared_host_index(self, framework: ChemBatch) -> torch.Tensor | None:
        """Return host atom indices when one rigid copy serves the whole batch."""
        if int(framework.num_graphs) != 1:
            return None
        n_host = int(framework.num_nodes)
        if n_host == 0:
            return None
        return torch.arange(n_host, device=framework.x.device, dtype=torch.long)

    def _edges(
        self, mobile: ChemBatch, framework: ChemBatch, box
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the sparse periodic mobile--framework radius graph."""
        host_index = self._shared_host_index(framework)
        if host_index is not None:
            return periodic_radius_bipartite(
                mobile.x, framework.x[host_index], box, self.cutoff
            )
        edges = []
        for graph_index in range(mobile.num_graphs):
            mi = torch.nonzero(mobile.batch == graph_index, as_tuple=False).flatten()
            fi = torch.nonzero(framework.batch == graph_index, as_tuple=False).flatten()
            if mi.numel() == 0 or fi.numel() == 0:
                continue
            local_m, local_f, displacement = periodic_radius_bipartite(
                mobile.x[mi], framework.x[fi], box, self.cutoff
            )
            edges.append((mi[local_m], fi[local_f], displacement))
        if not edges:
            empty_index = torch.zeros(0, dtype=torch.long, device=mobile.x.device)
            return (empty_index, empty_index, mobile.x.new_zeros((0, 3)))
        mobile_indices, framework_indices, displacements = zip(*edges)
        return (
            torch.cat(mobile_indices),
            torch.cat(framework_indices),
            torch.cat(displacements),
        )

    def forward(
        self, mobile: ChemBatch, framework: ChemBatch, box
    ) -> FrameworkContextOutput:
        if optimized_graph_vjp_enabled():
            with torch.no_grad():
                cached_mobile_index, cached_framework_index, original_displacement = (
                    self._edges(mobile, framework, box)
                )
            differentiable_displacement = minimum_image(
                probe_index(mobile.x, cached_mobile_index, assume_sorted=True)
                - framework.x[cached_framework_index],
                box,
            )
            cached_displacement = exact_value_surrogate_gradient(
                original_displacement, differentiable_displacement
            )
        else:
            cached_mobile_index, cached_framework_index, cached_displacement = (
                self._edges(mobile, framework, box)
            )
        node_features = mobile.x.new_zeros((mobile.num_nodes, self.d_model))
        degree = mobile.x.new_zeros(mobile.num_nodes)
        distance = torch.linalg.vector_norm(cached_displacement, dim=-1)
        pair_geometry = PairGeometry(
            rows=cached_mobile_index,
            cols=cached_framework_index,
            displacement=cached_displacement,
            distance=distance,
            rbf=self.rbf(distance),
        )
        if cached_mobile_index.numel():
            host_features = self.host_embedding(framework.a)
            for start in range(0, cached_mobile_index.numel(), self.message_chunk_size):
                stop = start + self.message_chunk_size
                mobile_index = cached_mobile_index[start:stop]
                framework_index = cached_framework_index[start:stop]
                radial_features = pair_geometry.rbf[start:stop]
                messages = self.message(
                    torch.cat([host_features[framework_index], radial_features], dim=-1)
                )
                envelope = 0.5 * (
                    torch.cos(torch.pi * distance[start:stop] / self.cutoff) + 1.0
                )
                weighted_messages = messages.to(
                    dtype=node_features.dtype
                ) * envelope.unsqueeze(-1)
                if deterministic_graph_reductions_enabled():
                    node_features = node_features + deterministic_segment_sum(
                        weighted_messages,
                        mobile_index,
                        mobile.num_nodes,
                        assume_sorted=True,
                    )
                    degree = degree + deterministic_segment_sum(
                        envelope.to(dtype=degree.dtype).unsqueeze(-1),
                        mobile_index,
                        mobile.num_nodes,
                        assume_sorted=True,
                    ).squeeze(-1)
                else:
                    node_features.index_add_(0, mobile_index, weighted_messages)
                    degree.index_add_(0, mobile_index, envelope.to(dtype=degree.dtype))
            node_features = node_features / degree.clamp_min(1).to(
                node_features.dtype
            ).unsqueeze(-1)
        return FrameworkContextOutput(
            node_features=node_features, geometry=pair_geometry
        )
