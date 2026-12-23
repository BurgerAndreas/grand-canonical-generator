"""Source-batch construction for native transdimensional evaluation."""

from __future__ import annotations

import torch

from grand_canonical_generator.dataset.core.atomic_data import chembatch_from_lean
from grand_canonical_generator.flow_matching.sampling_atomic import sample_prior_graph


def sample_source_count(module) -> int:
    """Draw one source count from the law configured during training."""
    strategy = str(module.n_atoms_strategy)
    distributions = module.distributions
    target_pmf = distributions.n_atoms_distribution

    if strategy == "empty":
        return 0
    if strategy == "empirical":
        return int(
            torch.distributions.Categorical(
                probs=target_pmf, validate_args=False
            ).sample()
        )
    if strategy == "median":
        return int(
            (torch.cumsum(target_pmf, dim=0) >= 0.5)
            .nonzero(as_tuple=True)[0][0]
            .item()
        )
    if strategy == "uniform":
        low = getattr(distributions, "source_uniform_min", None)
        high = getattr(distributions, "source_uniform_max", None)
        if (low is None) != (high is None):
            raise ValueError(
                "source_uniform_min and source_uniform_max must be set together"
            )
        if low is None:
            nonzero = (target_pmf > 0).nonzero(as_tuple=True)[0]
            low = max(int(nonzero[0].item()) - 5, 3)
            high = int(nonzero[-1].item()) + 5
        return int(torch.randint(int(low), int(high) + 1, ()).item())
    if strategy == "empty_fixed_mixture":
        p_empty = getattr(distributions, "source_empty_probability", None)
        fixed_n = getattr(distributions, "source_fixed_n", None)
        if p_empty is None or fixed_n is None:
            raise ValueError(
                "empty_fixed_mixture requires source_empty_probability and "
                "source_fixed_n"
            )
        return 0 if float(torch.rand(())) < float(p_empty) else int(fixed_n)
    raise ValueError(
        f"native transdimensional evaluation does not support "
        f"n_atoms_strategy={strategy!r}"
    )


def make_source_batch(module, n_graphs: int, beta_mu: float):
    """Sample a batch from the checkpoint's configured transdimensional source."""
    priors = []
    for _ in range(n_graphs):
        prior = sample_prior_graph(
            module.distributions,
            module.vocab,
            n_atoms=sample_source_count(module),
        )
        prior.extra["chemical_potential"] = torch.tensor(
            [[beta_mu]], dtype=torch.float32
        )
        priors.append(prior)
    system_extra_keys = ["chemical_potential"]
    if any("prior_global_shift" in prior.extra for prior in priors):
        system_extra_keys.append("prior_global_shift")
    return chembatch_from_lean(
        priors, system_extra_keys=tuple(system_extra_keys)
    )


def require_supported_sampling(particle_number_model, sampling: str) -> bool:
    """Validate evaluator mode and return whether native count generation is used."""
    native_counts = particle_number_model is None
    if native_counts and sampling != "regular":
        raise ValueError(
            "transdimensional checkpoints support regular sample-based evaluation; "
            "SNIS requires a transdimensional path likelihood"
        )
    return native_counts
