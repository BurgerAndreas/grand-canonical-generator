"""Geometric tensor metrics consumed directly from ``ChemBatch``.

These run in every representation (no RDKit, no validity conditioning). Target
stats (per-element-pair distance histogram, RoG histogram) are computed once at
preprocessing time on training-set coords in Angstroms and stored in
``Distributions``. Generated coords are expected to arrive in Angstroms too —
``sample()`` in the LightningModule already multiplies by ``coordinate_std``
before returning the final ``ChemBatch``.

Also hosts the shared bin edges + histogram accumulators because both this
module and ``preprocessing.py`` must agree on them exactly.
"""

import math

import torch
from torchmetrics import Metric

from grand_canonical_generator.dataset.core.atomic_data import ChemBatch

# Shared bin edges (Angstroms). Used both at preprocessing time to compute
# target histograms and at metric time to bin generated samples — they must
# match exactly. Defaults are generous enough for QM9 / GEOM / TMQM; values
# above the upper bound are counted in an overflow accumulator (see the binning
# helpers below) so silent clamping is visible at validation time.
DIST_RANGE = (0.0, 15.0)
DIST_N_BINS = 150
RG_RANGE = (0.0, 8.0)
RG_N_BINS = 80


def dist_edges() -> torch.Tensor:
    return torch.linspace(DIST_RANGE[0], DIST_RANGE[1], DIST_N_BINS + 1)


def rg_edges() -> torch.Tensor:
    return torch.linspace(RG_RANGE[0], RG_RANGE[1], RG_N_BINS + 1)


def accumulate_pairwise_distance_hist(
    hist: torch.Tensor,
    coord: torch.Tensor,
    atom_idx: torch.Tensor,
    edges: torch.Tensor,
) -> tuple[int, int]:
    """Add upper-triangular pair distances to ``hist`` (A, A, B), in place.

    The pair key is ``(min(a_i, a_j), max(a_i, a_j))`` so the histogram is
    naturally invariant to atom ordering.

    Returns ``(n_overflow, n_total)`` for the pairs in this molecule, so callers
    can track the fraction of distances that fell beyond the histogram range
    (silent clamping otherwise hides "the cloud is way too large").
    """
    n = coord.shape[0]
    if n < 2:
        return 0, 0
    i_idx, j_idx = torch.triu_indices(n, n, offset=1, device=coord.device)
    dists = (coord[i_idx] - coord[j_idx]).norm(dim=-1)
    lo = torch.minimum(atom_idx[i_idx], atom_idx[j_idx])
    hi = torch.maximum(atom_idx[i_idx], atom_idx[j_idx])
    edges_d = edges.to(coord.device)
    n_overflow = int((dists >= edges_d[-1]).sum().item())
    bin_idx = torch.bucketize(dists, edges_d).sub_(1).clamp_(0, hist.shape[-1] - 1)
    a = hist.shape[0]
    flat = (lo.long() * a + hi.long()) * hist.shape[-1] + bin_idx
    hist.view(-1).index_add_(
        0, flat, torch.ones_like(flat, dtype=hist.dtype, device=coord.device)
    )
    return n_overflow, int(dists.numel())


def accumulate_rog_hist(
    hist: torch.Tensor, coord: torch.Tensor, edges: torch.Tensor
) -> tuple[int, int]:
    """Add one molecule's radius of gyration into ``hist`` (B,), in place.

    Returns ``(n_overflow, n_total)`` (0 or 1 each) for the same reason as
    ``accumulate_pairwise_distance_hist``.
    """
    if coord.shape[0] == 0:
        return 0, 0
    centered = coord - coord.mean(dim=0)
    rog = (centered.pow(2).sum(dim=-1).mean()).sqrt()
    edges_d = edges.to(coord.device)
    overflow = int((rog >= edges_d[-1]).item())
    bin_idx = (
        torch.bucketize(rog.unsqueeze(0), edges_d).sub_(1).clamp_(0, hist.shape[0] - 1)
    )
    hist.index_add_(0, bin_idx, torch.ones(1, dtype=hist.dtype, device=coord.device))
    return overflow, 1


class BatchMetric(Metric):
    """Base class for metrics that consume a ``ChemBatch`` directly."""

    def update(self, batch: ChemBatch) -> None:
        raise NotImplementedError

    def compute(self) -> torch.Tensor:
        raise NotImplementedError


class PairwiseDistanceL1(BatchMetric):
    """Mean per-element-pair L1 distance between gen and target distance histograms.

    For every ordered (lo, hi) atom-type pair the *target* has meaningful mass
    for, we normalize gen and target slices independently and report
    ``|gen - target|.sum()``. The mean over those pairs is a 0-2 metric where 0
    means perfect distributional match.

    Note: gen-empty pairs are *not* excluded. If the target has C-N distances
    but the model never generates a C-N pair, the L1 against zeros is 1.0 and
    that pair counts in the average — which is what we want.
    """

    def __init__(
        self, target_hist: torch.Tensor, min_pair_count: float = 10.0, **kwargs
    ):
        super().__init__(**kwargs)
        self.register_buffer("target_hist", target_hist.detach().to(torch.float32))
        self.register_buffer("edges", dist_edges())
        self.min_pair_count = min_pair_count
        self.add_state(
            "gen_hist",
            default=torch.zeros_like(self.target_hist),
            dist_reduce_fx="sum",
        )

    def update(self, batch: ChemBatch) -> None:
        for g in batch.batch.unique():
            mask = batch.batch == g
            accumulate_pairwise_distance_hist(
                self.gen_hist, batch.x[mask], batch.a[mask], self.edges
            )

    def compute(self) -> torch.Tensor:
        gen = self.gen_hist  # (A, A, B)
        tgt = self.target_hist
        pair_t = tgt.sum(dim=-1)
        # Target-populated only: a pair the training set knows about counts in
        # the metric even if the model generates zero of them (gen_n = 0 →
        # L1 == tgt_n.sum() == 1, which is maximal pain).
        populated = pair_t >= self.min_pair_count
        if not populated.any():
            return torch.tensor(0.0, device=gen.device)
        gen_n = gen / gen.sum(dim=-1).unsqueeze(-1).clamp(min=1.0)
        tgt_n = tgt / pair_t.unsqueeze(-1).clamp(min=1.0)
        l1 = (gen_n - tgt_n).abs().sum(dim=-1)  # (A, A)
        return l1[populated].mean()


class MinDistanceViolation(BatchMetric):
    """Fraction of generated molecules whose smallest pairwise distance is below
    a physical threshold (default 0.5 Å). Catches collapse and overlap."""

    def __init__(self, threshold: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.threshold = float(threshold)
        self.add_state("violations", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, batch: ChemBatch) -> None:
        for g in batch.batch.unique():
            mask = batch.batch == g
            coord = batch.x[mask]
            n = coord.shape[0]
            if n < 2:
                continue
            i_idx, j_idx = torch.triu_indices(n, n, offset=1, device=coord.device)
            dmin = (coord[i_idx] - coord[j_idx]).norm(dim=-1).min()
            if dmin.item() < self.threshold:
                self.violations += 1.0
            self.total += 1.0

    def compute(self) -> torch.Tensor:
        if self.total <= 0:
            return torch.tensor(0.0, device=self.violations.device)
        return self.violations / self.total


class RangeOverflow(BatchMetric):
    """Fraction of generated values that landed outside the histogram range.

    If this is non-trivial (say >1%), the fixed range in this module is too
    small for the dataset and we're silently clamping into the last bin —
    revisit ``DIST_RANGE`` / ``RG_RANGE`` or switch to target-derived edges.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("dist_edges_buf", dist_edges())
        self.register_buffer("rog_edges_buf", rg_edges())
        self.add_state("dist_over", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("dist_total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("rog_over", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("rog_total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, batch: ChemBatch) -> None:
        d_max = self.dist_edges_buf[-1]
        r_max = self.rog_edges_buf[-1]
        for g in batch.batch.unique():
            mask = batch.batch == g
            coord = batch.x[mask]
            n = coord.shape[0]
            if n >= 2:
                i_idx, j_idx = torch.triu_indices(n, n, offset=1, device=coord.device)
                dists = (coord[i_idx] - coord[j_idx]).norm(dim=-1)
                self.dist_over += (dists >= d_max).sum().float()
                self.dist_total += float(dists.numel())
            if n >= 1:
                rog = (coord - coord.mean(dim=0)).pow(2).sum(dim=-1).mean().sqrt()
                self.rog_over += (rog >= r_max).float()
                self.rog_total += 1.0

    def compute(self) -> torch.Tensor:
        d = self.dist_over / self.dist_total.clamp(min=1.0)
        r = self.rog_over / self.rog_total.clamp(min=1.0)
        return torch.maximum(d, r)


class RoGL1(BatchMetric):
    """L1 distance between gen and target normalized radius-of-gyration histograms."""

    def __init__(self, target_hist: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("target_hist", target_hist.detach().to(torch.float32))
        self.register_buffer("edges", rg_edges())
        self.add_state(
            "gen_hist",
            default=torch.zeros_like(self.target_hist),
            dist_reduce_fx="sum",
        )

    def update(self, batch: ChemBatch) -> None:
        for g in batch.batch.unique():
            mask = batch.batch == g
            accumulate_rog_hist(self.gen_hist, batch.x[mask], self.edges)

    def compute(self) -> torch.Tensor:
        gen = self.gen_hist
        tgt = self.target_hist
        if gen.sum() <= 0 or tgt.sum() <= 0:
            return torch.tensor(0.0, device=gen.device)
        gen_n = gen / gen.sum().clamp(min=1.0)
        tgt_n = tgt / tgt.sum().clamp(min=1.0)
        return (gen_n - tgt_n).abs().sum()


class UniformBoxCoordinateTV(BatchMetric):
    """Mean per-axis TV distance from the ideal gas's uniform coordinate law."""

    def __init__(self, box_length, bins: int = 32, **kwargs):
        super().__init__(**kwargs)
        box = torch.as_tensor(box_length, dtype=torch.float32)
        self.register_buffer("box_length", box.expand(3).clone())
        self.bins = int(bins)
        self.add_state(
            "hist",
            default=torch.zeros(3, self.bins, dtype=torch.float32),
            dist_reduce_fx="sum",
        )

    def update(self, batch: ChemBatch) -> None:
        if batch.x.numel() == 0:
            return
        scaled = (batch.x / self.box_length.to(batch.x) + 0.5) * self.bins
        idx = scaled.floor().long().clamp(0, self.bins - 1)
        for axis in range(3):
            self.hist[axis] += torch.bincount(idx[:, axis], minlength=self.bins).to(
                torch.float32
            )

    def compute(self) -> torch.Tensor:
        denom = self.hist.sum(dim=1, keepdim=True).clamp(min=1.0)
        observed = self.hist / denom
        target = torch.full_like(observed, 1.0 / self.bins)
        return (0.5 * (observed - target).abs().sum(dim=1)).mean()


class PeriodicPairDisplacementTV(BatchMetric):
    """Mean per-axis TV of minimum-image pair displacements from uniform.

    Uniform one-particle marginals do not imply independent particles. For a
    periodic ideal gas, every component of ``x_i - x_j`` is itself uniform on
    ``[-L/2, L/2)``, so this directly exposes coincident-particle clustering.
    """

    def __init__(self, box_length, bins: int = 32, **kwargs):
        super().__init__(**kwargs)
        box = torch.as_tensor(box_length, dtype=torch.float32)
        self.register_buffer("box_length", box.expand(3).clone())
        self.bins = int(bins)
        self.add_state(
            "hist",
            default=torch.zeros(3, self.bins, dtype=torch.float32),
            dist_reduce_fx="sum",
        )

    def update(self, batch: ChemBatch) -> None:
        for graph_idx in batch.batch.unique():
            coord = batch.x[batch.batch == graph_idx]
            if coord.shape[0] < 2:
                continue
            i_idx, j_idx = torch.triu_indices(
                coord.shape[0], coord.shape[0], offset=1, device=coord.device
            )
            delta = coord[i_idx] - coord[j_idx]
            box = self.box_length.to(delta)
            delta = delta - box * torch.round(delta / box)
            scaled = (delta / box + 0.5) * self.bins
            idx = scaled.floor().long().clamp(0, self.bins - 1)
            for axis in range(3):
                self.hist[axis] += torch.bincount(idx[:, axis], minlength=self.bins).to(
                    torch.float32
                )

    def compute(self) -> torch.Tensor:
        denom = self.hist.sum(dim=1, keepdim=True).clamp(min=1.0)
        observed = self.hist / denom
        target = torch.full_like(observed, 1.0 / self.bins)
        return (0.5 * (observed - target).abs().sum(dim=1)).mean()


class PeriodicClosePairFraction(BatchMetric):
    """Fraction of periodic pairs closer than a fixed fraction of box length."""

    def __init__(self, box_length, relative_threshold: float = 0.02, **kwargs):
        super().__init__(**kwargs)
        box = torch.as_tensor(box_length, dtype=torch.float32)
        self.register_buffer("box_length", box.expand(3).clone())
        self.threshold = float(relative_threshold) * float(box.min())
        self.add_state("close", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, batch: ChemBatch) -> None:
        for graph_idx in batch.batch.unique():
            coord = batch.x[batch.batch == graph_idx]
            if coord.shape[0] < 2:
                continue
            i_idx, j_idx = torch.triu_indices(
                coord.shape[0], coord.shape[0], offset=1, device=coord.device
            )
            delta = coord[i_idx] - coord[j_idx]
            box = self.box_length.to(delta)
            delta = delta - box * torch.round(delta / box)
            distance = torch.linalg.vector_norm(delta, dim=-1)
            self.close += (distance < self.threshold).sum()
            self.total += float(distance.numel())

    def compute(self) -> torch.Tensor:
        return self.close / self.total.clamp(min=1.0)


class PeriodicPairRadialStats(BatchMetric):
    """Ideal-gas style radial diagnostics matching the offline eval convention.

    Accumulates minimum-image pair distances and reports ``gr_max`` and
    ``gr_mean_abs_dev`` from a histogram on ``[0, L/2]`` with shell-volume
    weights. The ideal-gas reference is the flat law ``g(r)=1``.
    """

    def __init__(self, box_length, n_bins: int = 25, **kwargs):
        super().__init__(**kwargs)
        box = torch.as_tensor(box_length, dtype=torch.float32)
        self.register_buffer("box_length", box.expand(3).clone())
        self.n_bins = int(n_bins)
        half = 0.5 * float(box.min())
        edges = torch.linspace(0.0, half, self.n_bins + 1)
        shell = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        self.register_buffer("edges", edges)
        self.register_buffer("shell", shell.clamp_min(1e-12))
        self.add_state(
            "hist",
            default=torch.zeros(self.n_bins, dtype=torch.float32),
            dist_reduce_fx="sum",
        )
        self.add_state("n_pairs", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, batch: ChemBatch) -> None:
        for graph_idx in batch.batch.unique():
            coord = batch.x[batch.batch == graph_idx]
            if coord.shape[0] < 2:
                continue
            i_idx, j_idx = torch.triu_indices(
                coord.shape[0], coord.shape[0], offset=1, device=coord.device
            )
            delta = coord[i_idx] - coord[j_idx]
            box = self.box_length.to(delta)
            delta = delta - box * torch.round(delta / box)
            distance = torch.linalg.vector_norm(delta, dim=-1)
            # histc is inclusive on the rightmost edge; clamp to stay in range.
            clipped = distance.clamp(min=0.0, max=float(self.edges[-1]) - 1e-6)
            self.hist += torch.histc(
                clipped.float(),
                bins=self.n_bins,
                min=float(self.edges[0]),
                max=float(self.edges[-1]),
            )
            self.n_pairs += float(distance.numel())

    def compute(self) -> torch.Tensor:
        """Primary scalar for MetricCollection: mean |g(r)-1|."""
        return self.radial_summary()["gr_mean_abs_dev"]

    def radial_summary(self) -> dict[str, torch.Tensor]:
        if self.n_pairs <= 0:
            zero = torch.tensor(0.0, device=self.hist.device)
            return {"gr_max": zero, "gr_mean_abs_dev": zero}
        dens = self.hist / self.n_pairs.clamp(min=1.0)
        gr = dens / self.shell.to(device=self.hist.device, dtype=self.hist.dtype)
        return {
            "gr_max": gr.max(),
            "gr_mean_abs_dev": (gr - 1.0).abs().mean(),
        }


class UniformBoxOverflow(BatchMetric):
    """Fraction of generated coordinate components outside the target cube."""

    def __init__(self, box_length, **kwargs):
        super().__init__(**kwargs)
        box = torch.as_tensor(box_length, dtype=torch.float32)
        self.register_buffer("half_box", 0.5 * box.expand(3).clone())
        self.add_state("outside", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, batch: ChemBatch) -> None:
        self.outside += (batch.x.abs() >= self.half_box.to(batch.x)).sum()
        self.total += float(batch.x.numel())

    def compute(self) -> torch.Tensor:
        return self.outside / self.total.clamp(min=1.0)


def build_batch_metrics(distributions) -> dict[str, BatchMetric]:
    """Construct the geometric batch-side metric set from training target stats.

    Atom-count / atom-type / edge / charge KLs live in the distribution
    collection (see ``init_metrics``), not here — this set is purely geometric.

    Returns an empty dict if Distributions lacks either geometric target stat
    (e.g. an older cache built before these were added). Both are checked
    independently in case one is added without the other later.
    """
    metrics: dict[str, BatchMetric] = {}
    prior_box_size = getattr(distributions, "prior_box_size", None)
    if prior_box_size is not None:
        physical_box = torch.as_tensor(prior_box_size) * float(
            distributions.coordinate_std
        )
        box_metrics = {
            "coordinate_uniformity_tv": UniformBoxCoordinateTV(physical_box),
            "coordinate_box_overflow": UniformBoxOverflow(physical_box),
        }
        if getattr(distributions, "periodic_box_size", None) is not None:
            box_metrics.update(
                {
                    "pair_displacement_uniformity_tv": (
                        PeriodicPairDisplacementTV(physical_box)
                    ),
                    "close_pair_fraction_002": PeriodicClosePairFraction(
                        physical_box, relative_threshold=0.02
                    ),
                    "pair_radial_stats": PeriodicPairRadialStats(physical_box),
                }
            )
        metrics.update(box_metrics)
    if (
        distributions.pairwise_distance_histogram is not None
        and distributions.radius_of_gyration_histogram is not None
    ):
        metrics.update(
            {
                "min_dist_violation": MinDistanceViolation(threshold=0.5),
                "range_overflow": RangeOverflow(),
                "pair_dist_l1": PairwiseDistanceL1(
                    distributions.pairwise_distance_histogram
                ),
                "rog_l1": RoGL1(distributions.radius_of_gyration_histogram),
            }
        )
    return metrics
