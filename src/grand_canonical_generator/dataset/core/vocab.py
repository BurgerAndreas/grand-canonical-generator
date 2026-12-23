import math
from dataclasses import dataclass
from typing import Any

import torch

from grand_canonical_generator.utils.vocab_utils import compute_token_weights


def mean_n_atoms_from_pmf(n_atoms_distribution) -> float:
    """Return ``E[N]`` under a count PMF.

    Index ``n`` is particle count ``N=n`` (histogram ``bincount`` convention).
    Accepts a tensor or a sequence so Hydra structured configs work.
    """
    if torch.is_tensor(n_atoms_distribution):
        p = n_atoms_distribution.detach().to(dtype=torch.float64).reshape(-1)
    else:
        p = torch.as_tensor(list(n_atoms_distribution), dtype=torch.float64).reshape(-1)
    if p.numel() == 0:
        raise ValueError("n_atoms_distribution is empty")
    total = float(p.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("n_atoms_distribution must have positive finite mass")
    p = p / total
    counts = torch.arange(p.numel(), dtype=p.dtype, device=p.device)
    mean = float((p * counts).sum())
    if not math.isfinite(mean) or mean <= 0.0:
        raise ValueError(f"mean particle count must be positive, got {mean}")
    return mean


@dataclass
class Vocab:
    atom_tokens: list[str]
    charge_tokens: list[str]


@dataclass
class Distributions:
    atom_type_distribution: torch.Tensor
    charge_type_distribution: torch.Tensor
    n_atoms_distribution: torch.Tensor
    coordinate_std: torch.Tensor
    # Pointcloud-mode evaluation targets in Angstroms (computed on centered,
    # un-normalized training coords). Shape (A, A, B) with the (lo, hi)
    # atom-type-index convention; None if not computed.
    pairwise_distance_histogram: torch.Tensor | None = None
    # Shape (B,). None if not computed.
    radius_of_gyration_histogram: torch.Tensor | None = None
    # Periodic-materials lattice statistics over the 6 cell parameters
    # (a, b, c, alpha, beta, gamma). Used to standardize the lattice into a
    # ~N(0, 1) flow-matching target. Both shape (6,); None for non-crystal
    # datasets (molecule runs never touch these).
    lattice_mean: torch.Tensor | None = None
    lattice_std: torch.Tensor | None = None
    # FlowMM-style informative lattice *prior* (arXiv:2406.04713): cell lengths
    # ~ LogNormal(loc, scale) fit by MLE to log-lengths, angles ~ Uniform(low,
    # high) over the observed range. Sampling lengths through exp() keeps the
    # prior's cells physical (positive lengths, in-range angles) by construction,
    # unlike a raw N(0, 1) draw in standardized space. All shape (3,); None for
    # non-crystal datasets. See sampling_atomic.sample_prior_graph.
    lattice_length_logmean: torch.Tensor | None = None
    lattice_length_logstd: torch.Tensor | None = None
    lattice_angle_low: torch.Tensor | None = None
    lattice_angle_high: torch.Tensor | None = None
    # Cubic periodic box length in the model's normalized coordinate units.
    # None preserves the ordinary non-periodic molecular path.
    periodic_box_size: Any = None
    # Optional finite box used only for base distribution/target coordinate sampling. This
    # stays populated in the ideal-gas no-PBC control so it has the same uniform
    # cube as the PBC arm without enabling minimum-image geometry or wrapping.
    prior_box_size: Any = None
    # Optional source-count prior used by grand-canonical experiments. Generic
    # strategies such as ``empty`` and ``empirical`` need only the target PMF;
    # this metadata configures the legacy empty/fixed and bounded-uniform laws.
    source_empty_probability: float | None = None
    source_fixed_n: int | None = None
    source_uniform_min: int | None = None
    source_uniform_max: int | None = None
    # Coordinate-flow source family: ``uniform`` (uniform location source),
    # ``gaussian`` (isotropic Gaussian
    # wrapped into the periodic box; BG-like fixed-N base), or ``mog``
    # (equal-weight wrapped eight-component mixture, one Gaussian per octant).
    prior_coordinate_family: str = "uniform"
    # Optional support constraint for sequential coordinate insertion, expressed
    # in model-coordinate units. This is deliberately data metadata rather than
    # an energy function. Molecular extensions can replace the scalar with
    # atom-pair-conditioned support radii without changing the sampler design.
    minimum_interparticle_distance: float | None = None
    # Optional particle-number model. Each row is an empirical count PMF
    # at the corresponding (dimensionless) beta*chemical-potential value.
    # The factorized sampler reweights the nearest row for queries
    # between state points, which is the exact grand-canonical dependence of
    # p(N) on beta*mu at fixed temperature, volume, and Hamiltonian.
    chemical_potential_values: torch.Tensor | None = None
    conditional_n_atoms_distributions: torch.Tensor | None = None
    # Multi-histogram estimate of log g(N), defined up to an additive constant,
    # such that p(N | beta*mu) is proportional to g(N) exp(beta*mu*N).
    def mean_n_atoms(self) -> float:
        """Return ``E[N]`` under the empirical count PMF ``n_atoms_distribution``."""
        return mean_n_atoms_from_pmf(self.n_atoms_distribution)

    def _to_primitive_types(self):
        return self(
            atom_type_distribution=self.atom_type_distribution.tolist(),
            charge_type_distribution=self.charge_type_distribution.tolist(),
            n_atoms_distribution=self.n_atoms_distribution.tolist(),
            coordinate_std=self.coordinate_std.item(),
        )

    def _to_tensors(self):
        return self(
            atom_type_distribution=torch.tensor(self.atom_type_distribution),
            charge_type_distribution=torch.tensor(self.charge_type_distribution),
            n_atoms_distribution=torch.tensor(self.n_atoms_distribution),
            coordinate_std=torch.tensor(self.coordinate_std),
        )


def setup_token_weights(
    vocab: Vocab,
    distributions: Distributions,
    weight_alpha: float,
    type_loss_token_weights: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute atom and charge token weights from training distributions.

    Returns:
        Atom and charge token weights.
    """
    atom_type_weights = compute_token_weights(
        token_list=vocab.atom_tokens,
        distribution=distributions.atom_type_distribution,
        special_token_names=[],
        weight_alpha=weight_alpha,
        type_loss_token_weights=type_loss_token_weights,
    )
    charge_token_weights = compute_token_weights(
        token_list=vocab.charge_tokens,
        distribution=distributions.charge_type_distribution,
        special_token_names=[],
        weight_alpha=weight_alpha,
        type_loss_token_weights=type_loss_token_weights,
    )
    return atom_type_weights, charge_token_weights
