"""Molecular validity metrics adapted from an external toolkit.

Package layout (split by dependency):
- ``tensor``      : geometric tensor metrics + bin edges/accumulators (no RDKit)
- ``distribution``: KL distribution metrics, batch-fed (no RDKit)
- ``plotting``    : GT-vs-generated marginal plots

Public surface re-exported here so ``from grand_canonical_generator.utils.metrics import X``
keeps working unchanged.
"""

import torch
from torchmetrics import MetricCollection

from grand_canonical_generator.utils.metrics.tensor import (
    BatchMetric,
    MinDistanceViolation,
    PairwiseDistanceL1,
    RangeOverflow,
    RoGL1,
    build_batch_metrics,
)
from grand_canonical_generator.utils.metrics.distribution import (
    AtomCountKL,
    AtomCountTransitionDiagnostics,
    AtomTypeKL,
    ChargeTypeKL,
)
from grand_canonical_generator.utils.metrics.plotting import (
    build_batch_marginal_plots,
    build_marginal_plots,
    plot_marginal_comparison,
)


def init_metrics(
    train_smiles: list[str] | None = None,
    target_n_atoms_distribution: torch.Tensor | None = None,
    atom_type_distribution: torch.Tensor | None = None,
    charge_type_distribution: torch.Tensor | None = None,
    atom_tokens: list[str] | None = None,
    charge_tokens: list[str] | None = None,
    allow_charged: bool = False,
    distributions=None,
    representation=None,
):

    metrics = {}

    # Distribution metrics: tensor-native KLs computed straight from the batch,
    # so they run in every representation. Kept in their own collection so they
    # accumulate across an entire validation epoch (rather than per batch) and
    # drive the ground-truth-vs-generated marginal plots.
    want_charges = representation is None or representation.requires_charges
    distribution_metrics: dict = {}
    if target_n_atoms_distribution is not None:
        distribution_metrics["atom_count_dist_kl"] = AtomCountKL(
            target_n_atoms_distribution
        )
    if atom_type_distribution is not None and atom_tokens is not None:
        distribution_metrics["atom_type_dist_kl"] = AtomTypeKL(
            atom_type_distribution, labels=atom_tokens
        )
    if charge_type_distribution is not None and charge_tokens is not None and want_charges:
        distribution_metrics["charge_type_dist_kl"] = ChargeTypeKL(
            charge_type_distribution, labels=charge_tokens
        )

    stability_metrics = {}

    metrics = MetricCollection(metrics, compute_groups=False)
    stability_metrics = MetricCollection(stability_metrics, compute_groups=False)
    distribution_metrics = MetricCollection(distribution_metrics, compute_groups=False)

    # Geometric batch metrics — built from training-set target stats stored in
    # Distributions. Run in every representation. The collection may be empty if
    # Distributions lacks the geometric target stats.
    batch_metrics_dict: dict = {}
    if distributions is not None:
        batch_metrics_dict = build_batch_metrics(distributions)
    batch_metrics = MetricCollection(batch_metrics_dict, compute_groups=False)

    return metrics, stability_metrics, distribution_metrics, batch_metrics


def calc_metrics_(rdkit_mols, metrics) -> dict:
    """Run an RDKit-mol metric collection over a list of mols and return the
    scalar results. Stability lives in its own collection with a different
    input contract (precomputed bools) — drive it separately. Atom-count KL
    runs tensor-side as ``AtomCountKL``."""
    metrics.reset()
    metrics.update(rdkit_mols)
    return {
        k: v.item() if isinstance(v, torch.Tensor) else v
        for k, v in metrics.compute().items()
    }
