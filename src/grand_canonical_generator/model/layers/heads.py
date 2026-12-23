import math
from typing import Dict, Optional
import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from grand_canonical_generator.utils.scatter import (
    unsorted_segment_mean,
    unsorted_segment_sum,
)
from grand_canonical_generator.flow_matching.insertion_cfm_sequential import (
    causal_sibling_pair_mask,
)
from grand_canonical_generator.utils.periodic import minimum_image

_LOG_RATE_MIN = -20.0
_LOG_RATE_MAX = 11.0


def _inverse_softplus(y: float) -> float:
    """Return ``x`` such that ``softplus(x) = y`` for ``y > 0``."""
    if y <= 0.0 or not math.isfinite(y):
        raise ValueError(f"softplus inverse requires a positive finite value, got {y}")
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def _graph_local_cartesian_indices(
    particle_batch: torch.Tensor, location_batch: torch.Tensor, num_graphs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return location--particle pairs without a dense ``Q x N`` mask.

    ``ChemBatch`` follows the PyG convention that particles are contiguous by
    graph. Locations need not be ordered and there may be zero, one, or multiple
    locations per graph. The returned ordering is location-major, matching
    ``torch.where(location_batch[:, None] == particle_batch[None, :])`` exactly.
    """
    particle_counts = torch.bincount(particle_batch, minlength=num_graphs)
    particle_starts = F.pad(particle_counts.cumsum(0), (1, 0))[:-1]
    repeats = particle_counts[location_batch]
    location_idx = torch.repeat_interleave(
        torch.arange(location_batch.shape[0], device=location_batch.device), repeats
    )
    pair_count = location_idx.shape[0]
    repeated_pair_starts = torch.repeat_interleave(repeats.cumsum(0) - repeats, repeats)
    local_particle_idx = (
        torch.arange(pair_count, device=location_batch.device) - repeated_pair_starts
    )
    particle_idx = particle_starts[location_batch[location_idx]] + local_particle_idx
    return (location_idx, particle_idx)


class OutputHead(nn.Module):
    """
    A standard output MLP head for GNNs.

    Structure per hidden layer:
    Linear -> Norm -> Activation -> Dropout

    Final layer:
    Linear (Output Logits)
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int | None = None,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = input_dim
        layers = []
        cur_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(cur_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            cur_dim = hidden_dim
        layers.append(nn.Linear(cur_dim, output_dim))
        self.mlp = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for i, m in enumerate(self.mlp):
            if isinstance(m, nn.Linear):
                if i == len(self.mlp) - 1:
                    nn.init.zeros_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                else:
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h)


class ReservoirInsertionHead(nn.Module):
    """Graph-level first-insertion rate from a non-spatial reservoir state.

    ``graph_features`` is one row per graph. Empty graphs contribute the
    learned embedding alone; DiT supplies its attended reservoir embedding output.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int | None = None,
        rate_parameterization: str = "softplus",
        max_rate: float | None = None,
    ):
        super().__init__()
        if rate_parameterization not in {"softplus", "exp"}:
            raise ValueError(
                f"rate_parameterization must be 'softplus' or 'exp', got {rate_parameterization!r}"
            )
        if max_rate is not None and max_rate <= 0:
            raise ValueError(f"max_rate must be positive, got {max_rate}")
        self.rate_parameterization = str(rate_parameterization)
        self.max_rate = None if max_rate is None else float(max_rate)
        self.empty_token = nn.Parameter(torch.zeros(1, input_dim))
        nn.init.normal_(self.empty_token, std=0.02)
        self.rate_head = OutputHead(
            input_dim=input_dim, output_dim=1, hidden_dim=hidden_dim
        )

    def initialize_unconditional_rate(self, rate: float) -> None:
        """Set the last-layer bias so a zero last-layer weight yields ``rate``.

        ``OutputHead`` already zero-inits the final linear map, so the predicted
        intensity is feature-independent at construction. For the empty-source
        Grand-Canonical Generator interpolant this matches the first-order identity
        ``b* ≈ E[N]`` under ``schedule_time_base_intensity``, or
        ``E[M_0] ≈ E[N]`` under ``pending_count``.
        """
        target = float(rate)
        if not math.isfinite(target) or target <= 0.0:
            raise ValueError(
                f"unconditional rate must be a positive finite value, got {rate}"
            )
        if self.max_rate is not None and target > self.max_rate:
            raise ValueError(
                f"unconditional rate {target} exceeds max_rate {self.max_rate}"
            )
        last: nn.Linear | None = None
        for module in reversed(list(self.rate_head.mlp)):
            if isinstance(module, nn.Linear):
                last = module
                break
        if last is None or last.bias is None:
            raise ValueError(
                "reservoir rate head has no final linear bias to initialize"
            )
        nn.init.zeros_(last.weight)
        if self.rate_parameterization == "exp":
            last.bias.data.fill_(math.log(target))
        else:
            last.bias.data.fill_(_inverse_softplus(target))

    def forward(
        self,
        graph_features: torch.Tensor,
        *,
        add_empty_token: bool = True,
        return_log_rate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        h = graph_features
        if add_empty_token:
            h = h + self.empty_token.to(dtype=h.dtype)
        else:
            h = h + 0.0 * self.empty_token.to(dtype=h.dtype)
        raw = self.rate_head(h)
        log_rate: torch.Tensor | None = None
        if self.rate_parameterization == "exp":
            log_max = (
                math.log(self.max_rate) if self.max_rate is not None else _LOG_RATE_MAX
            )
            raw = torch.nan_to_num(raw, nan=0.0, posinf=log_max, neginf=_LOG_RATE_MIN)
            log_rate = raw.clamp(min=_LOG_RATE_MIN, max=log_max)
            rate = torch.exp(log_rate)
        else:
            raw = torch.nan_to_num(raw, nan=0.0, posinf=50.0, neginf=-50.0)
            rate = F.softplus(raw)
            if self.max_rate is not None:
                rate = rate.clamp(max=self.max_rate)
            rate = torch.nan_to_num(rate, nan=0.0, posinf=True, neginf=0.0)
        if return_log_rate:
            return (rate, log_rate)
        return rate


class MultiHeadModule(nn.Module):
    """Combine node-level and graph-level output heads."""

    def __init__(self, heads_configs: DictConfig, fuse_parallel_heads: bool = False):
        super().__init__()
        self.heads = nn.ModuleDict()
        self.head_types = {}
        self.fuse_parallel_heads = bool(fuse_parallel_heads)
        self.graph_aggregation = heads_configs.get("graph_aggregation", "mean")
        if "node_heads" in heads_configs:
            for name, config in heads_configs.node_heads.items():
                self.heads[name] = OutputHead(
                    input_dim=config.input_dim,
                    output_dim=config.output_dim,
                    hidden_dim=config.get("hidden_dim", None),
                )
                self.head_types[name] = "node"
        self.has_graph_heads = False
        if "graph_heads" in heads_configs:
            self.has_graph_heads = True
            for name, config in heads_configs.graph_heads.items():
                self.heads[name] = OutputHead(
                    input_dim=config.input_dim,
                    output_dim=config.output_dim,
                    hidden_dim=config.get("hidden_dim", None),
                )
                self.head_types[name] = "graph"

    def _fused_head_group(
        self, names: list[str], features: torch.Tensor
    ) -> dict[str, torch.Tensor] | None:
        """Evaluate compatible two-layer heads with two grouped GEMMs.

        Parameters remain owned by the original ``OutputHead`` modules, so
        optimizer and checkpoint layouts are unchanged. Return ``None`` when a
        custom head shape cannot use the generic fast path.
        """
        if len(names) < 2:
            return None
        modules = [self.heads[name].mlp for name in names]
        if not all(
            (
                len(module) == 4
                and isinstance(module[0], nn.Linear)
                and isinstance(module[1], nn.LayerNorm)
                and isinstance(module[2], nn.SiLU)
                and isinstance(module[3], nn.Linear)
                for module in modules
            )
        ):
            return None
        input_dim = modules[0][0].in_features
        hidden_dim = modules[0][0].out_features
        if not all(
            (
                module[0].in_features == input_dim
                and module[0].out_features == hidden_dim
                and (module[3].in_features == hidden_dim)
                and (module[1].normalized_shape == (hidden_dim,))
                for module in modules
            )
        ):
            return None
        num_heads = len(modules)
        first_weight = torch.stack([module[0].weight for module in modules])
        first_bias = torch.stack([module[0].bias for module in modules])
        hidden = F.linear(
            features,
            first_weight.reshape(num_heads * hidden_dim, input_dim),
            first_bias.reshape(num_heads * hidden_dim),
        ).reshape(features.shape[0], num_heads, hidden_dim)
        mean = hidden.mean(dim=-1, keepdim=True)
        variance = (hidden - mean).square().mean(dim=-1, keepdim=True)
        hidden = (hidden - mean) * torch.rsqrt(variance + modules[0][1].eps)
        norm_weight = torch.stack([module[1].weight for module in modules])
        norm_bias = torch.stack([module[1].bias for module in modules])
        hidden = F.silu(
            hidden * norm_weight.unsqueeze(0) + norm_bias.unsqueeze(0), inplace=False
        )
        output_dims = [module[3].out_features for module in modules]
        max_output_dim = max(output_dims)
        final_weight = torch.stack(
            [
                F.pad(module[3].weight, (0, 0, 0, max_output_dim - out_dim))
                for module, out_dim in zip(modules, output_dims)
            ]
        )
        final_bias = torch.stack(
            [
                F.pad(module[3].bias, (0, max_output_dim - out_dim))
                for module, out_dim in zip(modules, output_dims)
            ]
        )
        projected = torch.bmm(
            hidden.transpose(0, 1), final_weight.transpose(1, 2)
        ).transpose(0, 1)
        projected = projected + final_bias.unsqueeze(0)
        return {
            name: projected[:, head_idx, :out_dim]
            for head_idx, (name, out_dim) in enumerate(zip(names, output_dims))
        }

    def forward(
        self, h: torch.Tensor, batch: Optional[torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            h: Node features of shape (num_nodes, input_dim)
            batch: Batch assignment for each node (required for graph heads)
        Returns:
            Dictionary mapping head names to their outputs
        """
        outputs = {}
        graph_features = None
        if self.has_graph_heads:
            num_graphs = batch.max() + 1
            if self.graph_aggregation == "mean":
                graph_features = unsorted_segment_mean(h, batch, num_graphs)
            elif self.graph_aggregation == "sum":
                graph_features = unsorted_segment_sum(h, batch, num_graphs)
            else:
                raise ValueError(f"Unknown aggregation: {self.graph_aggregation}")
        handled: set[str] = set()
        if self.fuse_parallel_heads:
            for head_type, features in (("node", h), ("graph", graph_features)):
                names = [
                    name for name in self.heads if self.head_types[name] == head_type
                ]
                if features is None:
                    continue
                fused = self._fused_head_group(names, features)
                if fused is not None:
                    outputs.update(fused)
                    handled.update(names)
        for name, head in self.heads.items():
            if name in handled:
                continue
            if self.head_types[name] == "node":
                outputs[name] = head(h)
            elif self.head_types[name] == "graph":
                outputs[name] = head(graph_features)
        if "ins_intensity_head" in outputs:
            with torch.autocast(device_type=h.device.type, enabled=False):
                outputs["ins_intensity_head"] = F.softplus(
                    outputs["ins_intensity_head"].float()
                )
        for name in outputs:
            if "rate" in name:
                with torch.autocast(device_type=h.device.type, enabled=False):
                    outputs[name] = F.softplus(outputs[name].float())
        return outputs


class EquivariantGMMHead(nn.Module):
    def __init__(
        self,
        hidden_dim,
        K,
        N_a,
        N_c,
        rbf_embedding_args: DictConfig = None,
        mean_param: str = "equivariant",
        periodic_box_size: float | None = None,
    ):
        """
        Args:
            hidden_dim: Input dimension of invariant features h.
            K: Number of Gaussian components.
            N_a: Number of atom types.
            N_c: Number of charge types.
            mean_param: "equivariant" (edge-weighted neighbour-offset aggregation)
                or "mlp" (free R^3 offsets from spawn-node features, per component;
                consistent with the non-equivariant DiT move head). Only the
                chosen path's modules are built (unused params would trip DDP).
        """
        super().__init__()
        if mean_param not in ("equivariant", "mlp"):
            raise ValueError(
                f"mean_param must be 'equivariant' or 'mlp', got {mean_param}"
            )
        self.K = K
        self.N_a = N_a
        self.N_c = N_c
        self.mean_param = mean_param
        self.periodic_box_size = periodic_box_size
        scalar_out_dim = K + K + K * N_a + K * N_c
        self.scalar_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, scalar_out_dim),
        )
        if mean_param == "mlp":
            self.offset_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, K * 3),
            )
        else:
            self.rbf_embedding = hydra.utils.instantiate(rbf_embedding_args)
            dist_feat_dim = rbf_embedding_args.get(
                "out_dim", rbf_embedding_args.get("num_rbf", 16)
            )
            input_dim_coord = hidden_dim * 2 + dist_feat_dim
            self.coord_mlp = nn.Sequential(
                nn.Linear(input_dim_coord, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, K, bias=False),
            )
            self.coord_scale = nn.Parameter(torch.tensor(1.0))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.scalar_mlp[0].weight, nonlinearity="relu")
        nn.init.zeros_(self.scalar_mlp[0].bias)
        nn.init.zeros_(self.scalar_mlp[-1].weight)
        nn.init.zeros_(self.scalar_mlp[-1].bias)
        if self.mean_param == "mlp":
            nn.init.kaiming_normal_(self.offset_mlp[0].weight, nonlinearity="relu")
            nn.init.zeros_(self.offset_mlp[0].bias)
            nn.init.normal_(self.offset_mlp[-1].weight, mean=0.0, std=0.001)
            nn.init.zeros_(self.offset_mlp[-1].bias)
        else:
            nn.init.kaiming_normal_(self.coord_mlp[0].weight, nonlinearity="relu")
            nn.init.zeros_(self.coord_mlp[0].bias)
            nn.init.normal_(self.coord_mlp[-1].weight, mean=0.0, std=0.001)

    def forward(self, h, x, pair_indices):
        """
        Args:
            h: [N, hidden_dim] Final node features from the backbone.
            x: [N, 3] Final coordinates from the backbone.
            pair_indices: Directed row and column indices.
        """
        N = h.shape[0]
        scalar_pred = self.scalar_mlp(h)
        pi = F.softmax(scalar_pred[:, : self.K], dim=-1)
        sigma = F.softplus(scalar_pred[:, self.K : 2 * self.K]) + 1e-05
        start_a = 2 * self.K
        end_a = start_a + self.K * self.N_a
        a_probs = F.softmax(
            scalar_pred[:, start_a:end_a].view(N, self.K, self.N_a), dim=-1
        )
        start_c = end_a
        end_c = start_c + self.K * self.N_c
        c_probs = F.softmax(
            scalar_pred[:, start_c:end_c].view(N, self.K, self.N_c), dim=-1
        )
        if self.mean_param == "mlp":
            offsets = self.offset_mlp(h).view(N, self.K, 3)
            mu = x.unsqueeze(1) + offsets
            return {
                "pi": pi,
                "mu": mu,
                "sigma": sigma,
                "a_probs": a_probs,
                "c_probs": c_probs,
            }
        row, col = pair_indices
        diff = x[row] - x[col]
        if self.periodic_box_size is not None:
            diff = minimum_image(diff, self.periodic_box_size)
        dist_sq = torch.sum(diff**2, dim=1, keepdim=True)
        dist = torch.sqrt(dist_sq + 1e-08)
        dist_feat = self.rbf_embedding(dist)
        pair_features = torch.cat([h[row], h[col], dist_feat], dim=1)
        weights = self.coord_mlp(pair_features)
        weights = F.tanh(weights) * self.coord_scale
        weighted_diff = diff.unsqueeze(1) * weights.unsqueeze(2)
        shift = torch.zeros(N, self.K, 3, device=x.device)
        row_expanded = row.view(-1, 1, 1).expand(-1, self.K, 3)
        shift.scatter_add_(0, row_expanded, weighted_diff)
        deg = torch.zeros(N, 1, device=x.device)
        deg.index_add_(0, row, torch.ones(row.shape[0], 1, device=x.device))
        deg = deg.clamp(min=1.0)
        shift = shift / deg.unsqueeze(-1)
        mu = x.unsqueeze(1) + shift
        return {
            "pi": pi,
            "mu": mu,
            "sigma": sigma,
            "a_probs": a_probs,
            "c_probs": c_probs,
        }


class EquivariantUnimodalInsertionHead(nn.Module):
    """Unimodal (single-mode) drop-in replacement for :class:`EquivariantGMMHead`.

    Where the GMM head predicts a ``K``-component mixture per node (to cover the
    several atoms that may be spawned from one node under the one-to-many
    ``insertion -> nearest node`` assignment), this head predicts exactly **one**
    insertion per node: the position, atom type and charge of that node's single
    *nearest pending* insertion. It is meant to be trained with the one-to-one
    ``node -> nearest insertion`` supervision (see ``InsertionTargets.nearest_*``),
    which removes the mode-averaging that would otherwise sink a unimodal head.

    The architecture mirrors the GMM head with ``K=1`` collapsed away:
      * an invariant scalar MLP -> atom-type logits ``[N, N_a]`` + charge logits
        ``[N, N_c]``;
      * an equivariant edge-weighted aggregation -> a single mean ``mu`` ``[N, 3]``.

    Position is supervised by a fixed-variance Gaussian (MSE); the spatial spread
    at sampling time is supplied by the integrator's insertion renoising, exactly
    as for the GMM path. ``K`` is accepted and ignored so this head can share the
    ``insertion_head`` config block.
    """

    def __init__(
        self,
        hidden_dim,
        N_a,
        N_c,
        rbf_embedding_args: DictConfig = None,
        K=1,
        mean_param: str = "equivariant",
        periodic_box_size: float | None = None,
    ):
        super().__init__()
        self.N_a = N_a
        self.N_c = N_c
        if mean_param not in ("equivariant", "mlp"):
            raise ValueError(
                f"mean_param must be 'equivariant' or 'mlp', got {mean_param}"
            )
        self.mean_param = mean_param
        self.periodic_box_size = periodic_box_size
        scalar_out_dim = N_a + N_c
        self.scalar_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, scalar_out_dim),
        )
        if mean_param == "mlp":
            self.offset_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, 3),
            )
        else:
            self.rbf_embedding = hydra.utils.instantiate(rbf_embedding_args)
            dist_feat_dim = rbf_embedding_args.get(
                "out_dim", rbf_embedding_args.get("num_rbf", 16)
            )
            input_dim_coord = hidden_dim * 2 + dist_feat_dim
            self.coord_mlp = nn.Sequential(
                nn.Linear(input_dim_coord, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_dim, 1, bias=False),
            )
            self.coord_scale = nn.Parameter(torch.tensor(1.0))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.scalar_mlp[0].weight, nonlinearity="relu")
        nn.init.zeros_(self.scalar_mlp[0].bias)
        nn.init.zeros_(self.scalar_mlp[-1].weight)
        nn.init.zeros_(self.scalar_mlp[-1].bias)
        if self.mean_param == "mlp":
            nn.init.kaiming_normal_(self.offset_mlp[0].weight, nonlinearity="relu")
            nn.init.zeros_(self.offset_mlp[0].bias)
            nn.init.normal_(self.offset_mlp[-1].weight, mean=0.0, std=0.001)
            nn.init.zeros_(self.offset_mlp[-1].bias)
        else:
            nn.init.kaiming_normal_(self.coord_mlp[0].weight, nonlinearity="relu")
            nn.init.zeros_(self.coord_mlp[0].bias)
            nn.init.normal_(self.coord_mlp[-1].weight, mean=0.0, std=0.001)

    def forward(self, h, x, pair_indices):
        """
        Args:
            h: [N, hidden_dim] invariant features from the backbone.
            x: [N, 3] equivariant coordinates from the backbone.
            pair_indices: Directed row and column indices.
        Returns:
            dict with ``mu`` [N, 3], ``a_logits`` [N, N_a], ``c_logits`` [N, N_c].
        """
        N = h.shape[0]
        scalar_pred = self.scalar_mlp(h)
        a_logits = scalar_pred[:, : self.N_a]
        c_logits = scalar_pred[:, self.N_a : self.N_a + self.N_c]
        if self.mean_param == "mlp":
            mu = x + self.offset_mlp(h)
            return {"mu": mu, "a_logits": a_logits, "c_logits": c_logits}
        row, col = pair_indices
        diff = x[row] - x[col]
        if self.periodic_box_size is not None:
            diff = minimum_image(diff, self.periodic_box_size)
        dist = torch.sqrt(torch.sum(diff**2, dim=1, keepdim=True) + 1e-08)
        dist_feat = self.rbf_embedding(dist)
        pair_features = torch.cat([h[row], h[col], dist_feat], dim=1)
        weights = F.tanh(self.coord_mlp(pair_features)) * self.coord_scale
        weighted_diff = diff.unsqueeze(1) * weights.unsqueeze(2)
        shift = torch.zeros(N, 1, 3, device=x.device)
        row_expanded = row.view(-1, 1, 1).expand(-1, 1, 3)
        shift.scatter_add_(0, row_expanded, weighted_diff)
        deg = torch.zeros(N, 1, device=x.device)
        deg.index_add_(0, row, torch.ones(row.shape[0], 1, device=x.device))
        deg = deg.clamp(min=1.0)
        shift = shift / deg.unsqueeze(-1)
        mu = (x.unsqueeze(1) + shift).squeeze(1)
        return {"mu": mu, "a_logits": a_logits, "c_logits": c_logits}


class InsertionCFMCoordinateHead(nn.Module):
    """Conditional flow field for a stochastic periodic insertion location.

    The location starts uniformly in the periodic box. The head transports it
    using only minimum-image location-to-particle vectors and scalar features.
    Empty or spatially uninformative graphs therefore preserve the uniform
    measure instead of collapsing an insertion onto an origin or parent particle.

    The forward pass returns an equivariant 3-vector. Training and sampling
    interpret that vector according to
    ``insertion_params.coordinate_parametrization``:

    - ``velocity``: OT conditional velocity ``MIC(x1 - x0)``.
    - ``endpoint``: remaining MIC displacement ``MIC(x1 - x_t)`` used to form
      the predicted clean endpoint ``wrap(x_t + raw)``.
    """

    def __init__(
        self,
        hidden_dim: int,
        periodic_box_size: float,
        num_rbf: int = 32,
        hidden_layers: int = 2,
        rbf_max_distance: float | None = None,
        interaction_cutoff: float | None = None,
        use_geometry_residual: bool = False,
        distance_floor: float = 0.001,
        steric_aggregation: str = "mean",
        steric_softmin_temperature: float = 0.15,
    ):
        super().__init__()
        if periodic_box_size is None:
            raise ValueError("InsertionCFMCoordinateHead requires periodic_box_size")
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be positive")
        if distance_floor <= 0.0:
            raise ValueError("distance_floor must be positive")
        steric_aggregation = str(steric_aggregation)
        if steric_aggregation not in {"mean", "softmin"}:
            raise ValueError(
                f"steric_aggregation must be 'mean' or 'softmin'; got {steric_aggregation!r}"
            )
        if float(steric_softmin_temperature) <= 0.0:
            raise ValueError("steric_softmin_temperature must be positive")
        if steric_aggregation == "softmin" and (not bool(use_geometry_residual)):
            raise ValueError(
                "steric_aggregation='softmin' requires use_geometry_residual=True"
            )
        self.use_geometry_residual = bool(use_geometry_residual)
        self.distance_floor = float(distance_floor)
        self.steric_aggregation = steric_aggregation
        self.steric_softmin_temperature = float(steric_softmin_temperature)
        self.periodic_box_size = float(periodic_box_size)
        self.num_rbf = int(num_rbf)
        maximum_periodic_distance = math.sqrt(3.0) / 2.0 * self.periodic_box_size
        self.rbf_max_distance = (
            maximum_periodic_distance
            if rbf_max_distance is None
            else float(rbf_max_distance)
        )
        if self.rbf_max_distance <= 0.0:
            raise ValueError("rbf_max_distance must be positive")
        self.interaction_cutoff = (
            None if interaction_cutoff is None else float(interaction_cutoff)
        )
        if self.interaction_cutoff is not None:
            if self.interaction_cutoff <= 0.0:
                raise ValueError("interaction_cutoff must be positive")
            if self.interaction_cutoff > maximum_periodic_distance:
                raise ValueError(
                    "interaction_cutoff cannot exceed the maximum minimum-image distance"
                )
        if self.use_geometry_residual:
            if self.num_rbf < 2:
                raise ValueError(
                    "num_rbf must be at least two when use_geometry_residual"
                )
            unit_centers = torch.linspace(0.0, 1.0, self.num_rbf)
            centers = self.rbf_max_distance * unit_centers.square()
            spacing = torch.diff(centers)
            widths = torch.cat([spacing[:1], spacing]).clamp_min(0.0001)
            self.register_buffer("rbf_centers", centers, persistent=False)
            self.register_buffer(
                "rbf_gamma", widths.reciprocal().square(), persistent=False
            )
            geom_dim = self.num_rbf + 2
        else:
            centers = torch.linspace(0.0, self.rbf_max_distance, self.num_rbf)
            self.register_buffer("rbf_centers", centers, persistent=False)
            spacing = (
                float(centers[1] - centers[0])
                if self.num_rbf > 1
                else self.rbf_max_distance
            )
            self.register_buffer(
                "rbf_gamma",
                torch.tensor(1.0 / max(spacing**2, 1e-08)),
                persistent=False,
            )
            geom_dim = self.num_rbf
        time_dim = min(64, hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim), nn.SiLU()
        )
        in_dim = 2 * hidden_dim + time_dim + geom_dim
        layers: list[nn.Module] = []
        for layer_idx in range(hidden_layers):
            layers.extend(
                [
                    nn.Linear(in_dim if layer_idx == 0 else hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                ]
            )
        layers.append(nn.Linear(hidden_dim, 1, bias=False))
        self.pair_mlp = nn.Sequential(*layers)
        self.velocity_scale = nn.Parameter(torch.tensor(1.0))
        nn.init.zeros_(self.pair_mlp[-1].weight)
        self.geometry_velocity = (
            nn.Linear(geom_dim, 1, bias=False) if self.use_geometry_residual else None
        )
        if self.geometry_velocity is not None:
            nn.init.zeros_(self.geometry_velocity.weight)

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
        if self.geometry_velocity is not None:
            residual_key = f"{prefix}geometry_velocity.weight"
            if residual_key not in state_dict:
                state_dict[residual_key] = (
                    self.geometry_velocity.weight.detach().clone()
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _geometry_features(self, distance: torch.Tensor) -> torch.Tensor:
        centers = self.rbf_centers.to(distance.dtype).view(1, -1)
        gamma = self.rbf_gamma.to(distance.dtype)
        if gamma.ndim == 0:
            rbf = torch.exp(-gamma * (distance - centers).square())
        else:
            rbf = torch.exp(-gamma.view(1, -1) * (distance - centers).square())
        if not self.use_geometry_residual:
            return rbf
        safe_distance = distance.clamp_min(self.distance_floor)
        near_features = torch.cat(
            [
                torch.log(safe_distance / self.distance_floor),
                self.distance_floor / safe_distance,
            ],
            dim=-1,
        )
        return torch.cat([rbf, near_features], dim=-1)

    def _mean_aggregate(
        self,
        location_idx: torch.Tensor,
        num_locations: int,
        edge_values: torch.Tensor,
        envelope: torch.Tensor,
    ) -> torch.Tensor:
        """Cutoff-smoothed mean aggregation (structural path)."""
        vector = edge_values.new_zeros((num_locations, edge_values.shape[-1]))
        vector.index_add_(0, location_idx, edge_values * envelope)
        normalizer = envelope.new_zeros((num_locations, 1))
        normalizer.index_add_(0, location_idx, envelope)
        return vector / normalizer.clamp_min(1e-08)

    def _softmin_aggregate(
        self,
        location_idx: torch.Tensor,
        num_locations: int,
        distance: torch.Tensor,
        edge_values: torch.Tensor,
    ) -> torch.Tensor:
        """Distance soft-min aggregation (steric residual path).

        Attention is ``softmax(-r / tau)`` within each insertion location, so
        the nearest neighbor dominates without a hard discontinuous switch.
        """
        logits = -(distance.squeeze(-1) / self.steric_softmin_temperature)
        max_logits = logits.new_full((num_locations,), float("-inf"))
        max_logits.scatter_reduce_(
            0, location_idx, logits, reduce="amax", include_self=False
        )
        stable = logits - max_logits[location_idx]
        weights = stable.exp()
        denom = weights.new_zeros(num_locations)
        denom.index_add_(0, location_idx, weights)
        attn = weights / denom[location_idx].clamp_min(1e-08)
        vector = edge_values.new_zeros((num_locations, edge_values.shape[-1]))
        vector.index_add_(0, location_idx, attn.unsqueeze(-1) * edge_values)
        return vector

    def forward(
        self,
        particle_h: torch.Tensor,
        particle_x: torch.Tensor,
        particle_batch: torch.Tensor,
        graph_h: torch.Tensor,
        location_x: torch.Tensor,
        location_batch: torch.Tensor,
        coordinate_t: torch.Tensor,
        particle_sibling_rank: torch.Tensor | None = None,
        location_sibling_rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict a periodic, translation-equivariant insertion location vector.

        See the class docstring for velocity vs endpoint interpretation. The head returns one deterministic coordinate vector.

        Optional ``particle_sibling_rank`` / ``location_sibling_rank`` enable causal
        sequential sibling conditioning during training: original particles use
        rank ``-1`` (visible to all insertion locations); appended siblings use ranks
        ``0..K-1`` and are visible only to locations with strictly larger rank.

        Computed in float32 even under bf16-mixed training. The MIC geometry path is sensitive to low-precision overflow; this head
        is ~1-2% of model params so FP32 is cheap relative to DiT.
        """
        device_type = location_x.device.type
        if device_type in {"cuda", "cpu", "mps"}:
            autocast_ctx = torch.autocast(device_type=device_type, enabled=False)
        else:
            autocast_ctx = torch.autocast(device_type="cuda", enabled=False)
        with autocast_ctx:
            return self._forward_fp32(
                particle_h.float(),
                particle_x.float(),
                particle_batch,
                graph_h.float(),
                location_x.float(),
                location_batch,
                coordinate_t.float(),
                particle_sibling_rank,
                location_sibling_rank,
            )

    def _forward_fp32(
        self,
        particle_h: torch.Tensor,
        particle_x: torch.Tensor,
        particle_batch: torch.Tensor,
        graph_h: torch.Tensor,
        location_x: torch.Tensor,
        location_batch: torch.Tensor,
        coordinate_t: torch.Tensor,
        particle_sibling_rank: torch.Tensor | None = None,
        location_sibling_rank: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        num_locations = location_x.shape[0]
        if num_locations == 0:
            zero = location_x.new_zeros((0, 3))
            return zero
        location_idx, particle_idx = _graph_local_cartesian_indices(
            particle_batch, location_batch, graph_h.shape[0]
        )
        if (
            particle_sibling_rank is not None
            and location_sibling_rank is not None
            and (location_idx.numel() > 0)
        ):
            visible = causal_sibling_pair_mask(
                particle_sibling_rank, location_sibling_rank, location_idx, particle_idx
            )
            location_idx = location_idx[visible]
            particle_idx = particle_idx[visible]
        if location_idx.numel() == 0:
            dummy = sum((parameter.sum() for parameter in self.parameters())) * 0.0
            zero = location_x.new_zeros((num_locations, 3)) + dummy
            return zero
        delta = particle_x[particle_idx] - location_x[location_idx]
        box = self.periodic_box_size
        delta = delta - box * torch.round(delta / box)
        distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        if self.interaction_cutoff is not None:
            within_cutoff = distance.squeeze(-1) < self.interaction_cutoff
            location_idx = location_idx[within_cutoff]
            particle_idx = particle_idx[within_cutoff]
            delta = delta[within_cutoff]
            distance = distance[within_cutoff]
            if location_idx.numel() == 0:
                dummy = sum((parameter.sum() for parameter in self.parameters())) * 0.0
                zero = location_x.new_zeros((num_locations, 3)) + dummy
                return zero
            cutoff_envelope = 0.5 * (
                torch.cos(math.pi * distance / self.interaction_cutoff) + 1.0
            )
        else:
            cutoff_envelope = torch.ones_like(distance)
        geom_features = self._geometry_features(distance)
        time_features = self.time_mlp(coordinate_t.view(-1, 1))[location_idx]
        pair_features = torch.cat(
            [
                particle_h[particle_idx],
                graph_h[location_batch[location_idx]],
                time_features,
                geom_features,
            ],
            dim=-1,
        )
        structural_weights = (
            torch.tanh(self.pair_mlp(pair_features)) * self.velocity_scale
        )
        vector = self._mean_aggregate(
            location_idx, num_locations, structural_weights * delta, cutoff_envelope
        )
        if self.geometry_velocity is not None:
            residual_weights = self.geometry_velocity(geom_features)
            residual_values = residual_weights * delta
            if self.steric_aggregation == "softmin":
                vector = vector + self._softmin_aggregate(
                    location_idx, num_locations, distance, residual_values
                )
            else:
                vector = vector + self._mean_aggregate(
                    location_idx, num_locations, residual_values, cutoff_envelope
                )
        return vector

    def wrap_coordinates(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Wrap coordinates into the centered periodic cell."""
        box = self.periodic_box_size
        return torch.remainder(coordinates + 0.5 * box, box) - 0.5 * box

    def predict_endpoint(
        self, location_x: torch.Tensor, remaining_displacement: torch.Tensor
    ) -> torch.Tensor:
        """Form the predicted clean endpoint from a remaining MIC displacement."""
        return self.wrap_coordinates(location_x + remaining_displacement)


class CandidateScoringHead(nn.Module):
    """Candidate-scoring insertion-location head.

    Learns a translation-invariant log-density ratio relative to the uniform
    measure on the torus by scoring insertion locations against existing particles.
    Empty graphs yield a constant score and therefore an exactly uniform
    insertion law. Summed local contributions retain short-range signals
    instead of diluting them by the total particle count.
    """

    def __init__(
        self,
        hidden_dim: int,
        periodic_box_size: float,
        num_rbf: int = 64,
        hidden_layers: int = 2,
        rbf_max_distance: float | None = None,
        interaction_cutoff: float | None = None,
        distance_floor: float = 0.001,
        trainable_rbf: bool = False,
        geometry_encoding: str = "rbf",
        fourier_max_freq: int = 4,
        rff_num_features: int = 64,
        rff_lengthscale: float = 1.0,
        rff_seed: int = 0,
        use_geometry_residual: bool = False,
    ):
        super().__init__()
        if periodic_box_size is None:
            raise ValueError("CandidateScoringHead requires periodic_box_size")
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be positive")
        if distance_floor <= 0.0:
            raise ValueError("distance_floor must be positive")
        self.periodic_box_size = float(periodic_box_size)
        self.distance_floor = float(distance_floor)
        self.trainable_rbf = bool(trainable_rbf)
        self.geometry_encoding = str(geometry_encoding)
        if self.geometry_encoding not in {"rbf", "fourier", "mic_mlp", "rff"}:
            raise ValueError(
                f"geometry_encoding must be one of rbf, fourier, mic_mlp, rff; got {self.geometry_encoding!r}"
            )
        maximum_periodic_distance = math.sqrt(3.0) / 2.0 * self.periodic_box_size
        self.rbf_max_distance = (
            maximum_periodic_distance
            if rbf_max_distance is None
            else float(rbf_max_distance)
        )
        self.interaction_cutoff = (
            None if interaction_cutoff is None else float(interaction_cutoff)
        )
        if self.rbf_max_distance <= 0.0:
            raise ValueError("rbf_max_distance must be positive")
        if self.interaction_cutoff is not None and (
            not 0.0 < self.interaction_cutoff <= maximum_periodic_distance
        ):
            raise ValueError(
                "interaction_cutoff must lie within the minimum-image cell"
            )
        self.num_rbf = int(num_rbf)
        self.fourier_max_freq = int(fourier_max_freq)
        geom_dim: int
        if self.geometry_encoding == "rbf":
            if self.num_rbf < 2:
                raise ValueError("num_rbf must be at least two")
            unit_centers = torch.linspace(0.0, 1.0, self.num_rbf)
            centers = self.rbf_max_distance * unit_centers.square()
            spacing = torch.diff(centers)
            widths = torch.cat([spacing[:1], spacing]).clamp_min(0.0001)
            if self.trainable_rbf:
                self.rbf_centers = nn.Parameter(centers)
                self.rbf_sigma = nn.Parameter(widths)
            else:
                self.register_buffer("rbf_centers", centers, persistent=False)
                self.register_buffer(
                    "rbf_gamma", widths.reciprocal().square(), persistent=False
                )
            geom_dim = self.num_rbf + 2
        elif self.geometry_encoding == "fourier":
            if self.fourier_max_freq < 1:
                raise ValueError("fourier_max_freq must be at least 1")
            freqs = torch.arange(1, self.fourier_max_freq + 1, dtype=torch.float32)
            self.register_buffer("fourier_freqs", freqs, persistent=False)
            geom_dim = 6 * self.fourier_max_freq + 1
        elif self.geometry_encoding == "mic_mlp":
            geom_dim = 4
        else:
            if int(rff_num_features) < 1:
                raise ValueError("rff_num_features must be positive")
            if float(rff_lengthscale) <= 0.0:
                raise ValueError("rff_lengthscale must be positive")
            generator = torch.Generator().manual_seed(int(rff_seed))
            omega = torch.randn(int(rff_num_features), generator=generator) / float(
                rff_lengthscale
            )
            phase = (
                2.0 * math.pi * torch.rand(int(rff_num_features), generator=generator)
            )
            self.register_buffer("rff_omega", omega, persistent=False)
            self.register_buffer("rff_phase", phase, persistent=False)
            self.register_buffer(
                "rff_scale",
                torch.tensor(math.sqrt(2.0 / float(rff_num_features))),
                persistent=False,
            )
            geom_dim = int(rff_num_features)
        in_dim = 2 * hidden_dim + geom_dim
        layers: list[nn.Module] = []
        for layer_idx in range(hidden_layers):
            layers.extend(
                [
                    nn.Linear(in_dim if layer_idx == 0 else hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                ]
            )
        layers.append(nn.Linear(hidden_dim, 1, bias=False))
        self.pair_energy = nn.Sequential(*layers)
        nn.init.zeros_(self.pair_energy[-1].weight)
        self.geometry_energy = (
            nn.Linear(geom_dim, 1, bias=False) if bool(use_geometry_residual) else None
        )
        if self.geometry_energy is not None:
            nn.init.zeros_(self.geometry_energy.weight)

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
        residual_key = f"{prefix}geometry_energy.weight"
        if self.geometry_energy is not None and residual_key not in state_dict:
            state_dict[residual_key] = self.geometry_energy.weight.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _geometry_features(
        self, delta: torch.Tensor, distance: torch.Tensor
    ) -> torch.Tensor:
        if self.geometry_encoding == "rbf":
            centers = self.rbf_centers.to(distance.dtype).view(1, -1)
            if self.trainable_rbf:
                sigma = self.rbf_sigma.abs().to(distance.dtype) + 1e-05
                gamma = (1.0 / sigma.square()).view(1, -1)
            else:
                gamma = self.rbf_gamma.to(distance.dtype).view(1, -1)
            rbf = torch.exp(-gamma * (distance - centers).square())
            safe_distance = distance.clamp_min(self.distance_floor)
            near_features = torch.cat(
                [
                    torch.log(safe_distance / self.distance_floor),
                    self.distance_floor / safe_distance,
                ],
                dim=-1,
            )
            return torch.cat([rbf, near_features], dim=-1)
        if self.geometry_encoding == "fourier":
            phase = (
                2.0
                * math.pi
                * delta.unsqueeze(-1)
                * self.fourier_freqs.to(delta.dtype).view(1, 1, -1)
                / self.periodic_box_size
            )
            fourier = torch.cat([phase.sin(), phase.cos()], dim=-1).reshape(
                delta.shape[0], -1
            )
            return torch.cat([fourier, distance], dim=-1)
        if self.geometry_encoding == "mic_mlp":
            return torch.cat([delta, distance], dim=-1)
        return self.rff_scale.to(distance.dtype) * torch.cos(
            distance * self.rff_omega.to(distance.dtype)
            + self.rff_phase.to(distance.dtype)
        )

    def forward(
        self,
        particle_h: torch.Tensor,
        particle_x: torch.Tensor,
        particle_batch: torch.Tensor,
        graph_h: torch.Tensor,
        location_x: torch.Tensor,
        location_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Return one unnormalised log-density-ratio score per insertion location.

        Scores are computed in float32 even under bf16-mixed training. The
        contrastive / categorical sampling paths are sensitive to low-precision
        softmax inputs; keeping only this head in FP32 is cheap relative to DiT.
        """
        device_type = location_x.device.type
        if device_type in {"cuda", "cpu", "mps"}:
            autocast_ctx = torch.autocast(device_type=device_type, enabled=False)
        else:
            autocast_ctx = torch.autocast(device_type="cuda", enabled=False)
        with autocast_ctx:
            return self._forward_fp32(
                particle_h.float(),
                particle_x.float(),
                particle_batch,
                graph_h.float(),
                location_x.float(),
                location_batch,
            )

    def _forward_fp32(
        self,
        particle_h: torch.Tensor,
        particle_x: torch.Tensor,
        particle_batch: torch.Tensor,
        graph_h: torch.Tensor,
        location_x: torch.Tensor,
        location_batch: torch.Tensor,
    ) -> torch.Tensor:
        num_locations = location_x.shape[0]
        if num_locations == 0:
            return location_x.new_zeros((0,))
        location_idx, particle_idx = _graph_local_cartesian_indices(
            particle_batch, location_batch, graph_h.shape[0]
        )
        if location_idx.numel() == 0:
            dummy = sum((parameter.sum() for parameter in self.parameters())) * 0.0
            return location_x.new_zeros(num_locations) + dummy
        delta = particle_x[particle_idx] - location_x[location_idx]
        box = self.periodic_box_size
        delta = delta - box * torch.round(delta / box)
        distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        if self.interaction_cutoff is not None:
            within_cutoff = distance.squeeze(-1) < self.interaction_cutoff
            location_idx = location_idx[within_cutoff]
            particle_idx = particle_idx[within_cutoff]
            delta = delta[within_cutoff]
            distance = distance[within_cutoff]
            if location_idx.numel() == 0:
                dummy = sum((parameter.sum() for parameter in self.parameters())) * 0.0
                return location_x.new_zeros(num_locations) + dummy
            envelope = 0.5 * (
                torch.cos(math.pi * distance / self.interaction_cutoff) + 1.0
            )
        else:
            envelope = torch.ones_like(distance)
        geom = self._geometry_features(delta, distance)
        pair_features = torch.cat(
            [particle_h[particle_idx], graph_h[location_batch[location_idx]], geom],
            dim=-1,
        )
        pair_score = self.pair_energy(pair_features)
        if self.geometry_energy is not None:
            pair_score = pair_score + self.geometry_energy(geom)
        pair_score = pair_score * envelope
        score = location_x.new_zeros((num_locations, 1))
        score.index_add_(0, location_idx, pair_score)
        return score.squeeze(-1)


class GraphConditionalPeriodicDensityHead(nn.Module):
    """Parent-free GMM density on the periodic simulation cell.

    The mixture is conditioned on the graph token and optionally a mean-pooled
    particle context. Component means live in the absolute box frame, which is
    the natural gauge for DiT. Empty graphs remain well-defined because the
    density does not require a spawn parent.

    ``covariance`` selects the local Gaussian shape:
    - ``isotropic``: one scale per component (historical default)
    - ``diagonal``: three axis-aligned scales per component
    - ``full``: lower-triangular Cholesky factor (full SPD covariance)
    """

    _COVARIANCE_MODES = ("isotropic", "diagonal", "full")

    def __init__(
        self,
        hidden_dim: int,
        periodic_box_size: float,
        num_components: int = 8,
        hidden_layers: int = 2,
        use_particle_context: bool = True,
        covariance: str = "isotropic",
    ):
        super().__init__()
        if periodic_box_size is None:
            raise ValueError(
                "GraphConditionalPeriodicDensityHead requires periodic_box_size"
            )
        if num_components < 1:
            raise ValueError("num_components must be positive")
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be positive")
        if covariance not in self._COVARIANCE_MODES:
            raise ValueError(
                f"covariance must be one of {self._COVARIANCE_MODES}; got {covariance!r}"
            )
        self.periodic_box_size = float(periodic_box_size)
        self.num_components = int(num_components)
        self.use_particle_context = bool(use_particle_context)
        self.covariance = str(covariance)
        if self.covariance == "isotropic":
            self._scale_dim = 1
        elif self.covariance == "diagonal":
            self._scale_dim = 3
        else:
            self._scale_dim = 6
        self._params_per_component = 1 + self._scale_dim + 3
        in_dim = 2 * hidden_dim if self.use_particle_context else hidden_dim
        layers: list[nn.Module] = []
        for layer_idx in range(hidden_layers):
            layers.extend(
                [
                    nn.Linear(in_dim if layer_idx == 0 else hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                ]
            )
        self.trunk = nn.Sequential(*layers)
        self.param_proj = nn.Linear(
            hidden_dim, self.num_components * self._params_per_component, bias=True
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.trunk:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.param_proj.weight)
        target_sigma = max(self.periodic_box_size / 4.0, 0.001)
        sigma_bias = math.log(math.expm1(target_sigma))
        bias = self.param_proj.bias.detach().view(
            self.num_components, self._params_per_component
        )
        bias.zero_()
        if self.covariance == "isotropic":
            bias[:, 1] = sigma_bias
            mean_offset = 2
        elif self.covariance == "diagonal":
            bias[:, 1:4] = sigma_bias
            mean_offset = 4
        else:
            bias[:, 1] = sigma_bias
            bias[:, 3] = sigma_bias
            bias[:, 6] = sigma_bias
            mean_offset = 7
        half = 0.5 * self.periodic_box_size
        centers = torch.linspace(-0.6 * half, 0.6 * half, self.num_components)
        bias[:, mean_offset] = centers
        bias[:, mean_offset + 1] = centers.flip(0)
        bias[:, mean_offset + 2] = 0.5 * (centers + centers.flip(0))

    def _condition(
        self,
        graph_h: torch.Tensor,
        particle_h: torch.Tensor | None,
        particle_batch: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.use_particle_context:
            return graph_h
        num_graphs = graph_h.shape[0]
        if particle_h is None or particle_h.numel() == 0:
            pooled = graph_h.new_zeros(num_graphs, graph_h.shape[-1])
        else:
            pooled = unsorted_segment_mean(particle_h, particle_batch, num_graphs)
        return torch.cat([graph_h, pooled], dim=-1)

    def _scale_tril_from_raw(self, scale_raw: torch.Tensor) -> torch.Tensor:
        """Map unconstrained scale features to lower-triangular Cholesky factors.

        ``scale_raw`` has shape ``[B, K, scale_dim]``. Returns ``[B, K, 3, 3]``.
        """
        batch, components, _ = scale_raw.shape
        tril = scale_raw.new_zeros(batch, components, 3, 3)
        if self.covariance == "isotropic":
            sigma = F.softplus(scale_raw[..., 0]) + 1e-05
            eye = torch.eye(3, device=scale_raw.device, dtype=scale_raw.dtype)
            tril = sigma.unsqueeze(-1).unsqueeze(-1) * eye
        elif self.covariance == "diagonal":
            sigma = F.softplus(scale_raw) + 1e-05
            tril = torch.diag_embed(sigma)
        else:
            diag = F.softplus(scale_raw[..., [0, 2, 5]]) + 1e-05
            tril[..., 0, 0] = diag[..., 0]
            tril[..., 1, 0] = scale_raw[..., 1]
            tril[..., 1, 1] = diag[..., 1]
            tril[..., 2, 0] = scale_raw[..., 3]
            tril[..., 2, 1] = scale_raw[..., 4]
            tril[..., 2, 2] = diag[..., 2]
        return tril

    def forward(
        self,
        graph_h: torch.Tensor,
        particle_h: torch.Tensor | None = None,
        particle_batch: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict mixture parameters for every graph in the batch."""
        cond = self._condition(graph_h, particle_h, particle_batch)
        raw = self.param_proj(self.trunk(cond)).view(
            graph_h.shape[0], self.num_components, self._params_per_component
        )
        pi_logits = raw[..., 0]
        scale_raw = raw[..., 1 : 1 + self._scale_dim]
        box = self.periodic_box_size
        mu = (
            torch.remainder(raw[..., 1 + self._scale_dim :] + 0.5 * box, box)
            - 0.5 * box
        )
        scale_tril = self._scale_tril_from_raw(scale_raw)
        pi = torch.softmax(pi_logits, dim=-1)
        diag = torch.diagonal(scale_tril, dim1=-2, dim2=-1).clamp_min(1e-05)
        sigma = diag.prod(dim=-1).pow(1.0 / 3.0)
        return {
            "pi": pi,
            "pi_logits": pi_logits,
            "mu": mu,
            "sigma": sigma,
            "scale_tril": scale_tril,
            "covariance": self.covariance,
        }

    def negative_log_likelihood(
        self,
        params: dict[str, torch.Tensor],
        target_x: torch.Tensor,
        target_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Per-target wrapped Gaussian-mixture NLL (single nearest image)."""
        box = self.periodic_box_size
        mu = params["mu"][target_batch]
        scale_tril = params["scale_tril"][target_batch]
        log_pi = F.log_softmax(params["pi_logits"][target_batch], dim=-1)
        delta = target_x.unsqueeze(1) - mu
        delta = delta - box * torch.round(delta / box)
        num_targets, components = (delta.shape[0], delta.shape[1])
        flat_L = scale_tril.reshape(num_targets * components, 3, 3)
        flat_delta = delta.reshape(num_targets * components, 3, 1)
        y = torch.linalg.solve_triangular(flat_L, flat_delta, upper=False)
        mahal = y.square().sum(dim=(-2, -1)).view(num_targets, components)
        log_det = (
            torch.diagonal(scale_tril, dim1=-2, dim2=-1)
            .clamp_min(1e-05)
            .log()
            .sum(dim=-1)
        )
        log_prob = -0.5 * (mahal + 3.0 * math.log(2.0 * math.pi)) - log_det
        return -torch.logsumexp(log_pi + log_prob, dim=-1)

    def sample(
        self, params: dict[str, torch.Tensor], sample_batch: torch.Tensor
    ) -> torch.Tensor:
        """Sample insertion coordinates for the requested graph indices."""
        if sample_batch.numel() == 0:
            return params["mu"].new_zeros((0, 3))
        box = self.periodic_box_size
        pi = params["pi"][sample_batch]
        mu = params["mu"][sample_batch]
        scale_tril = params["scale_tril"][sample_batch]
        component = torch.multinomial(pi, num_samples=1).squeeze(-1)
        gather_mu = component.view(-1, 1, 1).expand(-1, 1, 3)
        chosen_mu = torch.gather(mu, 1, gather_mu).squeeze(1)
        gather_L = component.view(-1, 1, 1, 1).expand(-1, 1, 3, 3)
        chosen_L = torch.gather(scale_tril, 1, gather_L).squeeze(1)
        z = torch.randn_like(chosen_mu)
        x = chosen_mu + torch.einsum("nij,nj->ni", chosen_L, z)
        return torch.remainder(x + 0.5 * box, box) - 0.5 * box


class _AxisCouplingLayer(nn.Module):
    """One-coordinate affine coupling transform on ``R^3``.

    ``y[axis] = x[axis] * exp(log_scale) + shift``, with ``log_scale`` and
    ``shift`` predicted from the other two coordinates plus a context vector.
    ``forward`` is base -> data; ``inverse`` is data -> base. Both directions
    read the *unchanged* two coordinates, so their scale/shift agree exactly
    and the two directions are literal inverses (log-determinants are exact
    negatives of one another).
    """

    def __init__(self, axis: int, context_dim: int, hidden_dim: int = 64):
        super().__init__()
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2; got {axis}")
        self.axis = axis
        self.cond_axes = [a for a in range(3) if a != axis]
        self.net = nn.Sequential(
            nn.Linear(2 + context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _scale_shift(
        self, value: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond_value = value[..., self.cond_axes]
        raw = self.net(torch.cat([cond_value, context], dim=-1))
        log_scale, shift = raw.unbind(dim=-1)
        log_scale = torch.tanh(log_scale) * 2.0
        return (log_scale, shift)

    def forward(
        self, value: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_scale, shift = self._scale_shift(value, context)
        new_value = value.clone()
        new_value[..., self.axis] = value[..., self.axis] * torch.exp(log_scale) + shift
        return (new_value, log_scale)

    def inverse(
        self, value: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_scale, shift = self._scale_shift(value, context)
        new_value = value.clone()
        new_value[..., self.axis] = (value[..., self.axis] - shift) * torch.exp(
            -log_scale
        )
        return (new_value, -log_scale)


class PeriodicConditionalCouplingFlow(nn.Module):
    """Conditional normalizing flow mapping an isotropic base to a local
    (small-scale, non-periodic) displacement.

    Used inside :class:`GraphConditionalPeriodicFlowHead` to replace each
    mixture component's isotropic Gaussian shape with a correlated, and
    (via composed nonlinear coupling) potentially multimodal, local density.
    Evaluated by exact one-shot maximum likelihood: a fixed stack of
    ``num_layers`` coupling layers, no ODE integration or step-count budget.
    """

    def __init__(
        self,
        context_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 6,
        base_scale: float = 1.0,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if base_scale <= 0.0:
            raise ValueError("base_scale must be positive")
        self.layers = nn.ModuleList(
            [
                _AxisCouplingLayer(
                    axis=i % 3, context_dim=context_dim, hidden_dim=hidden_dim
                )
                for i in range(num_layers)
            ]
        )
        self.log_base_scale = nn.Parameter(torch.tensor(math.log(base_scale)))

    def forward(
        self, z: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Base sample -> local displacement. Returns ``(x, log_det)``."""
        x = z * torch.exp(self.log_base_scale)
        log_det = x.new_zeros(x.shape[:-1]) + 3.0 * self.log_base_scale
        for layer in self.layers:
            x, layer_log_det = layer.forward(x, context)
            log_det = log_det + layer_log_det
        return (x, log_det)

    def inverse(
        self, x: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Local displacement -> base sample. Returns ``(z, log_det)``."""
        z = x
        log_det = x.new_zeros(x.shape[:-1])
        for layer in reversed(self.layers):
            z, layer_log_det = layer.inverse(z, context)
            log_det = log_det + layer_log_det
        z = z / torch.exp(self.log_base_scale)
        log_det = log_det - 3.0 * self.log_base_scale
        return (z, log_det)


class GraphConditionalPeriodicFlowHead(nn.Module):
    """Parent-free periodic mixture-of-flows density on the simulation cell.

    Generalizes :class:`GraphConditionalPeriodicDensityHead` by replacing
    each mixture component's isotropic Gaussian with a shared conditional
    normalizing flow applied to an isotropic base sample. Exposes the same
    three-method interface (``forward`` / ``negative_log_likelihood`` /
    ``sample``), so it is a drop-in ``head_mode=cell_density`` alternative
    selected purely through the ``_target_`` in the Hydra head config.

    Density evaluation still uses the mixture head's existing
    single-nearest-image approximation (valid when the local scale is well
    within the periodic box, exactly as for the isotropic-Gaussian head);
    this is a genuine one-shot, MLE-trained density, not a CFM/ODE map, so it
    has no per-insert integration-step budget or path-averaging objective.
    """

    def __init__(
        self,
        hidden_dim: int,
        periodic_box_size: float,
        num_components: int = 8,
        hidden_layers: int = 2,
        use_particle_context: bool = True,
        flow_layers: int = 6,
        flow_hidden_dim: int = 64,
    ):
        super().__init__()
        if periodic_box_size is None:
            raise ValueError(
                "GraphConditionalPeriodicFlowHead requires periodic_box_size"
            )
        if num_components < 1:
            raise ValueError("num_components must be positive")
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be positive")
        self.periodic_box_size = float(periodic_box_size)
        self.num_components = int(num_components)
        self.use_particle_context = bool(use_particle_context)
        in_dim = 2 * hidden_dim if self.use_particle_context else hidden_dim
        layers: list[nn.Module] = []
        for layer_idx in range(hidden_layers):
            layers.extend(
                [
                    nn.Linear(in_dim if layer_idx == 0 else hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                ]
            )
        self.trunk = nn.Sequential(*layers)
        self.param_proj = nn.Linear(hidden_dim, self.num_components * 4, bias=True)
        self.flow = PeriodicConditionalCouplingFlow(
            context_dim=hidden_dim,
            hidden_dim=flow_hidden_dim,
            num_layers=flow_layers,
            base_scale=max(self.periodic_box_size / 4.0, 0.001),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.trunk:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.param_proj.weight)
        bias = self.param_proj.bias.detach().view(self.num_components, 4)
        bias.zero_()
        half = 0.5 * self.periodic_box_size
        centers = torch.linspace(-0.6 * half, 0.6 * half, self.num_components)
        bias[:, 1] = centers
        bias[:, 2] = centers.flip(0)
        bias[:, 3] = 0.5 * (centers + centers.flip(0))

    def _condition(
        self,
        graph_h: torch.Tensor,
        particle_h: torch.Tensor | None,
        particle_batch: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.use_particle_context:
            return graph_h
        num_graphs = graph_h.shape[0]
        if particle_h is None or particle_h.numel() == 0:
            pooled = graph_h.new_zeros(num_graphs, graph_h.shape[-1])
        else:
            pooled = unsorted_segment_mean(particle_h, particle_batch, num_graphs)
        return torch.cat([graph_h, pooled], dim=-1)

    def forward(
        self,
        graph_h: torch.Tensor,
        particle_h: torch.Tensor | None = None,
        particle_batch: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict mixture anchors and the shared flow-conditioning context."""
        cond = self._condition(graph_h, particle_h, particle_batch)
        context = self.trunk(cond)
        raw = self.param_proj(context).view(graph_h.shape[0], self.num_components, 4)
        pi_logits = raw[..., 0]
        box = self.periodic_box_size
        mu = torch.remainder(raw[..., 1:] + 0.5 * box, box) - 0.5 * box
        pi = torch.softmax(pi_logits, dim=-1)
        return {"pi": pi, "pi_logits": pi_logits, "mu": mu, "context": context}

    def negative_log_likelihood(
        self,
        params: dict[str, torch.Tensor],
        target_x: torch.Tensor,
        target_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Per-target exact mixture-of-flows NLL (single nearest image)."""
        box = self.periodic_box_size
        num_targets = target_x.shape[0]
        K = self.num_components
        mu = params["mu"][target_batch]
        log_pi = F.log_softmax(params["pi_logits"][target_batch], dim=-1)
        context = params["context"][target_batch]
        delta = target_x.unsqueeze(1) - mu
        delta = delta - box * torch.round(delta / box)
        flat_delta = delta.reshape(num_targets * K, 3)
        flat_context = (
            context.unsqueeze(1).expand(-1, K, -1).reshape(num_targets * K, -1)
        )
        z, log_det = self.flow.inverse(flat_delta, flat_context)
        z = z.view(num_targets, K, 3)
        log_det = log_det.view(num_targets, K)
        base_log_prob = -0.5 * z.square().sum(dim=-1) - 1.5 * math.log(2.0 * math.pi)
        log_prob_k = base_log_prob + log_det
        return -torch.logsumexp(log_pi + log_prob_k, dim=-1)

    def sample(
        self, params: dict[str, torch.Tensor], sample_batch: torch.Tensor
    ) -> torch.Tensor:
        """Sample insertion coordinates for the requested graph indices."""
        if sample_batch.numel() == 0:
            return params["mu"].new_zeros((0, 3))
        box = self.periodic_box_size
        pi = params["pi"][sample_batch]
        mu = params["mu"][sample_batch]
        context = params["context"][sample_batch]
        component = torch.multinomial(pi, num_samples=1).squeeze(-1)
        gather_idx = component.view(-1, 1, 1).expand(-1, 1, 3)
        chosen_mu = torch.gather(mu, 1, gather_idx).squeeze(1)
        z = torch.randn_like(chosen_mu)
        displacement, _ = self.flow.forward(z, context)
        x = chosen_mu + displacement
        return torch.remainder(x + 0.5 * box, box) - 0.5 * box
