"""Jointly learned periodic GMM coordinate source for factorized flow matching.

Citation:
  Denis Blessing, Xiaogang Jia, and Gerhard Neumann.
  "End-to-End Learning of Gaussian Mixture Priors for Diffusion Sampler."
  ICLR 2025. arXiv:2503.00524.

The Blessing et al. diffusion sampler replaces a fixed Gaussian prior with an
end-to-end trainable Gaussian mixture prior (GMP).  Here we adapt that idea to
factorized grand-canonical geometry CFM: after the terminal count ``N`` is
fixed, each particle is drawn i.i.d. from a torus GMM ``p_phi(x | N)`` that is
trained jointly with the coordinate velocity field.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LearnedPeriodicGMMSource(nn.Module):
    """Product-measure periodic GMM source for fixed-count coordinate CFM.

    Configurations of ``N`` particles are sampled as
    ``x_i ~ GMM_phi(. | N)`` independently on the simulation torus.  Mixture
    parameters are global, with an optional additive count embedding so the
    source can adapt mildly with occupancy.
    """

    def __init__(
        self,
        periodic_box_size: float,
        num_components: int = 8,
        max_count: int = 80,
        min_count: int = 0,
        count_conditioned: bool = True,
        count_embed_dim: int = 16,
        min_sigma: float = 1e-3,
        init_sigma_fraction: float = 0.25,
        target_sigma_fraction: float = 0.25,
    ) -> None:
        super().__init__()
        if periodic_box_size <= 0.0:
            raise ValueError("periodic_box_size must be positive")
        if num_components < 1:
            raise ValueError("num_components must be positive")
        if min_count < 0 or max_count < min_count:
            raise ValueError("count support must satisfy 0 <= min_count <= max_count")
        if not 0.0 < init_sigma_fraction <= 0.5:
            raise ValueError("init_sigma_fraction must lie in (0, 0.5]")
        if not 0.0 < target_sigma_fraction <= 0.5:
            raise ValueError("target_sigma_fraction must lie in (0, 0.5]")

        self.periodic_box_size = float(periodic_box_size)
        self.num_components = int(num_components)
        self.min_count = int(min_count)
        self.max_count = int(max_count)
        self.count_conditioned = bool(count_conditioned)
        self.min_sigma = float(min_sigma)
        self.target_sigma = max(
            self.min_sigma, self.periodic_box_size * float(target_sigma_fraction)
        )

        counts = torch.arange(self.min_count, self.max_count + 1, dtype=torch.long)
        self.register_buffer("counts", counts)

        # Shared mixture parameters; softplus(raw_sigma) + min_sigma gives scale.
        self.pi_logits = nn.Parameter(torch.zeros(self.num_components))
        half = 0.5 * self.periodic_box_size
        centers = torch.linspace(-0.6 * half, 0.6 * half, self.num_components)
        mu0 = torch.stack(
            [centers, centers.flip(0), 0.5 * (centers + centers.flip(0))],
            dim=-1,
        )
        self.mu = nn.Parameter(mu0)
        init_sigma = max(
            self.min_sigma, self.periodic_box_size * float(init_sigma_fraction)
        )
        raw_sigma0 = math.log(math.expm1(max(init_sigma - self.min_sigma, 1e-6)))
        self.raw_sigma = nn.Parameter(
            torch.full((self.num_components,), raw_sigma0)
        )

        if self.count_conditioned:
            n_support = int(self.counts.numel())
            self.count_embed = nn.Embedding(n_support, count_embed_dim)
            self.count_to_pi = nn.Linear(count_embed_dim, self.num_components)
            self.count_to_mu = nn.Linear(count_embed_dim, self.num_components * 3)
            self.count_to_raw_sigma = nn.Linear(count_embed_dim, self.num_components)
            nn.init.zeros_(self.count_to_pi.weight)
            nn.init.zeros_(self.count_to_pi.bias)
            nn.init.zeros_(self.count_to_mu.weight)
            nn.init.zeros_(self.count_to_mu.bias)
            nn.init.zeros_(self.count_to_raw_sigma.weight)
            nn.init.zeros_(self.count_to_raw_sigma.bias)

    def _count_index(self, counts: torch.Tensor) -> torch.Tensor:
        counts = torch.as_tensor(counts, device=self.mu.device).reshape(-1).long()
        indices = counts - self.min_count
        if ((indices < 0) | (indices >= self.counts.numel())).any():
            raise ValueError(
                f"count lies outside [{self.min_count}, {self.max_count}]"
            )
        return indices

    def mixture_params(
        self, counts: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Return per-graph mixture parameters for the requested counts.

        When ``counts`` is ``None``, returns a single shared mixture with batch
        dimension 1.  Otherwise returns tensors shaped ``[B, K, ...]``.
        """
        if counts is None:
            pi_logits = self.pi_logits.unsqueeze(0)
            mu = self.mu.unsqueeze(0)
            raw_sigma = self.raw_sigma.unsqueeze(0)
        else:
            counts = torch.as_tensor(counts, device=self.mu.device).reshape(-1)
            batch = int(counts.numel())
            pi_logits = self.pi_logits.unsqueeze(0).expand(batch, -1)
            mu = self.mu.unsqueeze(0).expand(batch, -1, -1)
            raw_sigma = self.raw_sigma.unsqueeze(0).expand(batch, -1)
            if self.count_conditioned:
                emb = self.count_embed(self._count_index(counts))
                pi_logits = pi_logits + self.count_to_pi(emb)
                mu = mu + self.count_to_mu(emb).view(batch, self.num_components, 3)
                raw_sigma = raw_sigma + self.count_to_raw_sigma(emb)

        box = self.periodic_box_size
        mu = torch.remainder(mu + 0.5 * box, box) - 0.5 * box
        sigma = F.softplus(raw_sigma) + self.min_sigma
        pi = torch.softmax(pi_logits, dim=-1)
        return {
            "pi": pi,
            "pi_logits": pi_logits,
            "mu": mu,
            "sigma": sigma,
        }

    def _expand_params_to_nodes(
        self,
        params: dict[str, torch.Tensor],
        batch: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {
            "pi": params["pi"][batch],
            "pi_logits": params["pi_logits"][batch],
            "mu": params["mu"][batch],
            "sigma": params["sigma"][batch],
        }

    def sample_coordinates(
        self,
        counts: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a packed point cloud for one graph per count entry.

        Returns:
            coords: ``[sum(N_b), 3]`` packed coordinates.
            batch: ``[sum(N_b)]`` graph index for each coordinate.
        """
        counts = torch.as_tensor(counts, device=self.mu.device).reshape(-1).long()
        if (counts < 0).any():
            raise ValueError("counts must be non-negative")
        num_graphs = int(counts.numel())
        total = int(counts.sum().item())
        if total == 0:
            empty = self.mu.new_zeros((0, 3))
            batch = torch.zeros(0, dtype=torch.long, device=self.mu.device)
            return empty, batch

        batch = torch.repeat_interleave(
            torch.arange(num_graphs, device=self.mu.device), counts
        )
        params = self._expand_params_to_nodes(self.mixture_params(counts), batch)
        return self.sample(params, batch, generator=generator), batch

    def sample(
        self,
        params: dict[str, torch.Tensor],
        sample_batch: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Reparameterized samples for the packed node batch."""
        if sample_batch.numel() == 0:
            return params["mu"].new_zeros((0, 3))
        box = self.periodic_box_size
        pi = params["pi"]
        mu = params["mu"]
        sigma = params["sigma"]
        component = torch.multinomial(
            pi, num_samples=1, generator=generator
        ).squeeze(-1)
        gather_idx = component.view(-1, 1, 1).expand(-1, 1, 3)
        chosen_mu = torch.gather(mu, 1, gather_idx).squeeze(1)
        chosen_sigma = torch.gather(sigma, 1, component.view(-1, 1)).squeeze(-1)
        noise = torch.randn(
            chosen_mu.shape,
            device=chosen_mu.device,
            dtype=chosen_mu.dtype,
            generator=generator,
        )
        x = chosen_mu + chosen_sigma.unsqueeze(-1) * noise
        return torch.remainder(x + 0.5 * box, box) - 0.5 * box

    def negative_log_likelihood(
        self,
        params: dict[str, torch.Tensor],
        target_x: torch.Tensor,
        target_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Per-particle wrapped isotropic GMM NLL."""
        if target_x.numel() == 0:
            return target_x.new_zeros((0,))
        box = self.periodic_box_size
        node_params = self._expand_params_to_nodes(params, target_batch)
        mu = node_params["mu"]
        sigma = node_params["sigma"]
        log_pi = F.log_softmax(node_params["pi_logits"], dim=-1)
        delta = target_x.unsqueeze(1) - mu
        delta = delta - box * torch.round(delta / box)
        dist_sq = (delta * delta).sum(dim=-1)
        log_prob = (
            -0.5
            * (
                dist_sq / sigma.square()
                + 3.0 * (math.log(2.0 * math.pi) + 2.0 * torch.log(sigma))
            )
        )
        return -torch.logsumexp(log_pi + log_prob, dim=-1)

    def variance_regularization(
        self, params: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Penalize deviation of component scales from the target torus scale."""
        return (params["sigma"] - self.target_sigma).square().mean()


def match_source_to_target_periodic(
    source_x: torch.Tensor,
    target_x: torch.Tensor,
    batch: torch.Tensor,
    box_size: float,
    *,
    coupling: str = "periodic_ot",
) -> torch.Tensor:
    """Permute packed source coordinates toward targets within each graph.

    ``periodic_ot`` uses Hungarian matching under the minimum-image squared
    distance.  ``independent`` leaves the sampled order unchanged.  The
    assignment is treated as constant w.r.t. autograd; values of ``source_x``
    still receive gradients through the selected permutation.
    """
    if source_x.shape != target_x.shape:
        raise ValueError("source and target coordinates must share shape")
    if source_x.shape[0] != batch.shape[0]:
        raise ValueError("batch index must align with packed coordinates")
    coupling = str(coupling)
    if coupling == "independent":
        return source_x
    if coupling not in {"periodic_ot", "ot", "periodic"}:
        raise ValueError(
            "gmm source coupling must be 'periodic_ot' or 'independent'; "
            f"got {coupling!r}"
        )
    if source_x.numel() == 0:
        return source_x

    matched = source_x.clone()
    box = float(box_size)
    graph_ids, count_tensor = torch.unique_consecutive(batch, return_counts=True)
    graph_metadata = torch.stack((graph_ids, count_tensor)).detach().cpu().tolist()
    graph_ids_cpu, counts = graph_metadata
    if graph_ids_cpu != list(range(len(graph_ids_cpu))):
        raise ValueError("batch indices must be contiguous and ordered")

    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)

    if source_x.is_cuda:
        from grand_canonical_generator.flow_matching.assignment import batched_periodic_squared_cost
        from grand_canonical_generator.flow_matching.hungarian import batched_hungarian

        groups: dict[int, list[int]] = {}
        for graph, count in enumerate(counts):
            groups.setdefault(count, []).append(graph)

        has_large_graph = False
        for num_nodes, graphs in groups.items():
            if num_nodes <= 1:
                continue
            if num_nodes > 256:
                has_large_graph = True
                continue
            source_group = torch.stack(
                [source_x[offsets[g] : offsets[g + 1]] for g in graphs]
            )
            target_group = torch.stack(
                [target_x[offsets[g] : offsets[g + 1]] for g in graphs]
            )
            with torch.no_grad():
                costs = batched_periodic_squared_cost(
                    source_group, target_group, box
                )
                rows, columns = batched_hungarian(costs)
                source_for_target = torch.empty_like(columns)
                source_for_target.scatter_(1, columns, rows)
            aligned = source_group.gather(
                1, source_for_target[:, :, None].expand(-1, -1, 3)
            )
            for group_index, graph in enumerate(graphs):
                matched[offsets[graph] : offsets[graph + 1]] = aligned[group_index]
        if not has_large_graph:
            return matched

    # CPU path, and fallback for CUDA graphs larger than the kernel limit.
    from scipy.optimize import linear_sum_assignment

    for graph, num_nodes in enumerate(counts):
        if source_x.is_cuda and num_nodes <= 64:
            continue
        if num_nodes <= 1:
            continue
        start, stop = offsets[graph], offsets[graph + 1]
        x0 = source_x[start:stop]
        x1 = target_x[start:stop]
        delta = x0[:, None, :] - x1[None, :, :]
        delta = delta - box * torch.round(delta / box)
        cost = delta.square().sum(dim=-1).detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost)
        order = torch.empty(num_nodes, dtype=torch.long, device=source_x.device)
        order[torch.as_tensor(col_ind, device=source_x.device)] = torch.as_tensor(
            row_ind, device=source_x.device
        )
        matched[start:stop] = x0[order]
    return matched


def wrap_periodic(x: torch.Tensor, box_size: float) -> torch.Tensor:
    """Wrap coordinates into ``[-box/2, box/2)``."""
    box = float(box_size)
    return torch.remainder(x + 0.5 * box, box) - 0.5 * box


def interpolate_periodic(
    x0: torch.Tensor,
    x1: torch.Tensor,
    t: torch.Tensor,
    box_size: float,
) -> torch.Tensor:
    """Straight-line MIC interpolant on the torus."""
    box = float(box_size)
    if t.ndim == 1:
        t = t.unsqueeze(-1)
    delta = x1 - x0
    delta = delta - box * torch.round(delta / box)
    return wrap_periodic(x0 + t * delta, box)
