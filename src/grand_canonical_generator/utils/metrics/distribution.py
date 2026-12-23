"""KL(gen || target) distribution metrics, computed directly from the batch.

All four are marginal over every generated sample (no RDKit, no validity
conditioning) so they run in every representation that carries the field.
They share one attribute contract — ``gen_hist`` / ``target`` / ``labels`` —
so ``plotting.build_marginal_plots`` can render any of them generically. They
live in their own epoch-accumulated collection (see ``init_metrics``).
"""

import torch

from grand_canonical_generator.dataset.core.atomic_data import ChemBatch
from grand_canonical_generator.utils.metrics.tensor import BatchMetric


def _kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p / p.sum().clamp(min=eps)
    q = q / q.sum().clamp(min=eps)
    return (p * (p.clamp(min=eps).log() - q.clamp(min=eps).log())).sum()


class _HistogramKL(BatchMetric):
    """Shared machinery: a fixed-length generated histogram vs a target one.

    Subclasses implement ``_indices(batch) -> LongTensor`` returning the token
    indices to bin for one update; everything else (binning, KL, plotting
    attributes) is common.
    """

    def __init__(
        self,
        target_distribution: torch.Tensor,
        labels: list[str] | None = None,
        eps: float = 1e-8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        target = target_distribution.detach().to(torch.float32)
        self.eps = eps
        self.K = int(target.numel())
        self.labels = list(labels) if labels is not None else None
        self.register_buffer("target", target / target.sum().clamp(min=eps))
        self.add_state(
            "gen_hist",
            default=torch.zeros(self.K, dtype=torch.float32),
            dist_reduce_fx="sum",
        )

    def _indices(self, batch: ChemBatch) -> torch.Tensor:
        raise NotImplementedError

    def update(self, batch: ChemBatch) -> None:
        idx = self._indices(batch)
        if idx.numel() == 0:
            return
        idx = idx.clamp(0, self.K - 1)
        self.gen_hist += torch.bincount(idx, minlength=self.K).to(torch.float32)

    def compute(self) -> torch.Tensor:
        if self.gen_hist.sum() <= 0:
            return torch.tensor(0.0, device=self.gen_hist.device)
        return _kl(self.gen_hist, self.target, self.eps)


class AtomCountKL(_HistogramKL):
    """KL over per-molecule atom counts."""

    def _indices(self, batch: ChemBatch) -> torch.Tensor:
        return torch.bincount(batch.batch, minlength=batch.num_graphs)

    def distribution_summary(self) -> dict[str, torch.Tensor]:
        """Return interpretable count diagnostics from the pooled histogram.

        Call this inside ``sync_context`` in distributed runs so ``gen_hist``
        contains counts from every rank.
        """
        p = self.gen_hist / self.gen_hist.sum().clamp(min=self.eps)
        q = self.target / self.target.sum().clamp(min=self.eps)
        n = torch.arange(self.K, device=p.device, dtype=p.dtype)
        p_mean = (n * p).sum()
        q_mean = (n * q).sum()
        p_var = ((n - p_mean).square() * p).sum()
        q_var = ((n - q_mean).square() * q).sum()
        return {
            "atom_count_mean": p_mean,
            "atom_count_target_mean": q_mean,
            "atom_count_mean_abs_error": (p_mean - q_mean).abs(),
            "count_deficit": q_mean - p_mean,
            "atom_count_variance": p_var,
            "atom_count_target_variance": q_var,
            "atom_count_variance_abs_error": (p_var - q_var).abs(),
            "empty_probability": p[0],
            "empty_target_probability": q[0],
            "empty_probability_abs_error": (p[0] - q[0]).abs(),
            "atom_count_total_variation": 0.5 * (p - q).abs().sum(),
            "count_tv": 0.5 * (p - q).abs().sum(),
        }


class AtomCountTransitionDiagnostics(BatchMetric):
    """Diagnostics for paired source-to-generated particle-count transitions.

    In particular, ``empty_to_nonempty_rate`` directly tests whether the model
    can insert particles from the reservoir when the sampled source graph has
    zero nodes. All states are sums so TorchMetrics can reduce them across DDP
    workers without biased averaging.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for name in (
            "total_graphs",
            "source_empty",
            "source_empty_to_nonempty",
            "source_empty_final_atoms",
            "source_nonempty",
            "source_nonempty_to_empty",
            "final_empty",
            "absolute_count_change",
        ):
            self.add_state(
                name,
                default=torch.tensor(0.0, dtype=torch.float32),
                dist_reduce_fx="sum",
            )

    def update(self, source: ChemBatch, generated: ChemBatch) -> None:
        source_counts = torch.bincount(
            source.batch, minlength=source.num_graphs
        ).to(torch.float32)
        generated_counts = torch.bincount(
            generated.batch, minlength=generated.num_graphs
        ).to(torch.float32)
        if source_counts.numel() != generated_counts.numel():
            raise ValueError(
                "source and generated batches must contain the same number of graphs"
            )

        source_empty = source_counts == 0
        source_nonempty = ~source_empty
        generated_empty = generated_counts == 0
        self.total_graphs += float(source_counts.numel())
        self.source_empty += source_empty.sum()
        self.source_empty_to_nonempty += (source_empty & ~generated_empty).sum()
        self.source_empty_final_atoms += generated_counts[source_empty].sum()
        self.source_nonempty += source_nonempty.sum()
        self.source_nonempty_to_empty += (source_nonempty & generated_empty).sum()
        self.final_empty += generated_empty.sum()
        self.absolute_count_change += (generated_counts - source_counts).abs().sum()

    def compute(self) -> dict[str, torch.Tensor]:
        total = self.total_graphs.clamp(min=1.0)
        n_empty = self.source_empty.clamp(min=1.0)
        n_nonempty = self.source_nonempty.clamp(min=1.0)
        return {
            "source_empty_fraction": self.source_empty / total,
            "empty_to_nonempty_rate": self.source_empty_to_nonempty / n_empty,
            "mean_final_count_given_source_empty": (
                self.source_empty_final_atoms / n_empty
            ),
            "nonempty_to_empty_rate": self.source_nonempty_to_empty / n_nonempty,
            "final_empty_probability": self.final_empty / total,
            "mean_absolute_count_change": self.absolute_count_change / total,
        }


class AtomTypeKL(_HistogramKL):
    """KL over the atom-type histogram."""

    def _indices(self, batch: ChemBatch) -> torch.Tensor:
        return batch.a


class ChargeTypeKL(_HistogramKL):
    """KL over the formal-charge-token histogram."""

    def _indices(self, batch: ChemBatch) -> torch.Tensor:
        return batch.c
