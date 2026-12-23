"""Analytic periodic ideal-gas data for the grand-canonical pilot.

The target is the exact finite-support representation of a Poisson count law,
including the empty state. The omitted tail above ``max_particles`` is recorded
and can be made arbitrarily small by raising the cap.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from grand_canonical_generator.dataset.core.atomic_data import make_lean_atomic
from grand_canonical_generator.dataset.core.representation import Capabilities
from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab


def poisson_pmf(activity: float, max_particles: int) -> torch.Tensor:
    """Return normalized ``P(N=n)`` on ``0 <= n <= max_particles``."""
    n = torch.arange(max_particles + 1, dtype=torch.float64)
    log_p = n * math.log(activity) - activity - torch.lgamma(n + 1)
    p = log_p.exp()
    p /= p.sum()
    return p.float()


def zero_truncated_poisson_pmf(
    activity: float, max_particles: int
) -> torch.Tensor:
    """Backward-compatible helper for explicitly truncated diagnostic runs."""
    p = poisson_pmf(activity, max_particles)
    p[0] = 0.0
    return p / p.sum()


class IdealGasPreprocessing:
    """Supply the analytic vocabulary and distributions without data scanning."""

    def __init__(
        self,
        activity: float = 4.0,
        box_length: float = 1.0,
        max_particles: int = 16,
        source_empty_probability: float = 0.1,
        source_fixed_n: int = 4,
        source_uniform_min: int | None = None,
        source_uniform_max: int | None = None,
        use_pbc: bool = True,
        fixed_particle_count: int | None = None,
        activities: list[float] | tuple[float, ...] | None = None,
        coordinate_normalization: str = "unit_std",
    ):
        if activity <= 0 or box_length <= 0:
            raise ValueError("activity and box_length must be positive")
        if max_particles < 2:
            raise ValueError("max_particles must be at least 2")
        if not 0.0 <= source_empty_probability <= 1.0:
            raise ValueError("source_empty_probability must lie in [0, 1]")
        if not 1 <= source_fixed_n <= max_particles:
            raise ValueError("source_fixed_n must lie in [1, max_particles]")
        if (source_uniform_min is None) != (source_uniform_max is None):
            raise ValueError(
                "source_uniform_min and source_uniform_max must be set together"
            )
        if source_uniform_min is not None and not (
            0 <= source_uniform_min <= source_uniform_max
        ):
            raise ValueError("uniform base distribution-count bounds must satisfy 0 <= min <= max")
        if fixed_particle_count is not None and not (
            0 <= fixed_particle_count <= max_particles
        ):
            raise ValueError(
                "fixed_particle_count must lie in [0, max_particles]"
            )
        if coordinate_normalization not in {"unit_std", "unit_box"}:
            raise ValueError(
                "coordinate_normalization must be 'unit_std' or 'unit_box'"
            )

        self.vocab = Vocab(atom_tokens=["H"], charge_tokens=["0"])
        # Archives and on-the-fly samples live in the model coordinate frame.
        # unit_std: divide physical coords by L/sqrt(12) so Unif has std 1
        #   (normalized box length sqrt(12)).
        # unit_box: keep the physical cell length 1 in model space
        #   (fractional-style coords on [-1/2, 1/2]).
        if coordinate_normalization == "unit_std":
            coordinate_std = box_length / math.sqrt(12.0)
            normalized_box_size = box_length / coordinate_std
        else:
            coordinate_std = 1.0
            normalized_box_size = float(box_length)
        self.coordinate_normalization = coordinate_normalization
        if activities is None:
            count_distribution = poisson_pmf(activity, max_particles)
        else:
            activities = tuple(float(value) for value in activities)
            if not activities or any(value <= 0 for value in activities):
                raise ValueError("activities must contain positive values")
            count_distribution = torch.stack(
                [poisson_pmf(value, max_particles) for value in activities]
            ).mean(dim=0)
        if fixed_particle_count is not None:
            count_distribution.zero_()
            count_distribution[int(fixed_particle_count)] = 1.0
        self.distributions = Distributions(
            atom_type_distribution=torch.ones(1),
            charge_type_distribution=torch.ones(1),
            n_atoms_distribution=count_distribution,
            coordinate_std=coordinate_std,
            periodic_box_size=normalized_box_size if use_pbc else None,
            prior_box_size=normalized_box_size,
            source_empty_probability=source_empty_probability,
            source_fixed_n=source_fixed_n,
            source_uniform_min=source_uniform_min,
            source_uniform_max=source_uniform_max,
        )


class PeriodicIdealGasDataset(Dataset):
    """Stateless deterministic archive of ideal-gas configurations."""

    CAPABILITIES = Capabilities(provides_charges=False)
    _SPLIT_OFFSET = {"train": 0, "val": 10_000_000, "test": 20_000_000}

    def __init__(
        self,
        vocab: Vocab,
        distributions: Distributions,
        split: str = "train",
        num_samples: int = 65536,
        seed: int = 20260720,
        archive_root: str | None = None,
        activity: float | None = None,
        max_particles: int | None = None,
        require_archive: bool = True,
        fixed_particle_count: int | None = None,
        coordinate_normalization: str = "unit_std",
    ):
        if split not in self._SPLIT_OFFSET:
            raise ValueError(f"unknown split {split!r}")
        if coordinate_normalization not in {"unit_std", "unit_box"}:
            raise ValueError(
                "coordinate_normalization must be 'unit_std' or 'unit_box'"
            )
        self.vocab = vocab
        self.distributions = distributions
        self.split = split
        self.num_samples = int(num_samples)
        self.seed = int(seed) + self._SPLIT_OFFSET[split]
        self.coordinate_normalization = coordinate_normalization
        # Materialized archives are stored in the unit_std frame (box length
        # sqrt(12)). Rescale into the configured model frame on load.
        self._archive_position_scale = (
            1.0
            if coordinate_normalization == "unit_std"
            else 1.0 / math.sqrt(12.0)
        )
        self.fixed_particle_count = (
            None
            if fixed_particle_count is None
            else int(fixed_particle_count)
        )
        self.activity = None if activity is None else float(activity)
        if self.activity is not None and self.activity <= 0:
            raise ValueError("activity must be positive")
        self.archive_path = None
        self._archive_counts = None
        self._archive_offsets = None
        self._archive_positions = None
        if archive_root is not None and self.fixed_particle_count is None:
            if activity is None or max_particles is None:
                raise ValueError(
                    "materialized ideal-gas data require activity and max_particles"
                )
            activity_tag = f"{float(activity):g}"
            self.archive_path = (
                Path(archive_root)
                / f"lambda_{activity_tag}"
                / f"max_{int(max_particles)}"
                / f"{split}.pt"
            )
            if not self.archive_path.is_file() and require_archive:
                raise FileNotFoundError(
                    f"materialized ideal-gas split not found: {self.archive_path}"
                )
            if not self.archive_path.is_file():
                return
            archive = torch.load(
                self.archive_path, map_location="cpu", weights_only=True
            )
            if archive["split"] != split:
                raise ValueError(
                    f"archive split {archive['split']!r} does not match {split!r}"
                )
            available = int(archive["counts"].numel())
            if self.num_samples > available:
                raise ValueError(
                    f"requested {self.num_samples} {split} samples but archive "
                    f"contains only {available}"
                )
            expected_pmf = poisson_pmf(float(activity), int(max_particles))
            if not torch.allclose(
                archive["count_pmf"].float(), expected_pmf.float(), atol=1e-7
            ):
                raise ValueError(
                    f"count law in {self.archive_path} does not match configuration"
                )
            self._archive_counts = archive["counts"]
            self._archive_offsets = archive["offsets"]
            self._archive_positions = archive["positions"]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        if not 0 <= int(index) < self.num_samples:
            raise IndexError(index)
        if self._archive_counts is not None:
            start = int(self._archive_offsets[index])
            stop = int(self._archive_offsets[index + 1])
            positions = self._archive_positions[start:stop].clone()
            if self._archive_position_scale != 1.0:
                positions = positions * self._archive_position_scale
            return make_lean_atomic(
                x=positions,
                a=torch.zeros(stop - start, dtype=torch.long),
                chemical_potential=self._chemical_potential_tensor(),
            )

        generator = torch.Generator().manual_seed(self.seed + int(index))
        if self.fixed_particle_count is None:
            n_particles = int(
                torch.multinomial(
                    self.distributions.n_atoms_distribution,
                    1,
                    generator=generator,
                ).item()
            )
        else:
            n_particles = self.fixed_particle_count
        box = float(
            self.distributions.prior_box_size
            if self.distributions.prior_box_size is not None
            else self.distributions.periodic_box_size
        )
        positions = (torch.rand(n_particles, 3, generator=generator) - 0.5) * box
        return make_lean_atomic(
            x=positions,
            a=torch.zeros(n_particles, dtype=torch.long),
            chemical_potential=self._chemical_potential_tensor(),
        )

    def _chemical_potential_tensor(self) -> torch.Tensor | None:
        """Reduced chemical potential with the ideal-gas standard state absorbed."""
        if self.activity is None:
            return None
        return torch.tensor([[math.log(self.activity)]], dtype=torch.float32)


class ContinuousActivityIdealGasDataset(Dataset):
    """Deterministic on-the-fly ideal gas over a continuous log-activity range."""

    CAPABILITIES = Capabilities(provides_charges=False)
    _SPLIT_OFFSET = PeriodicIdealGasDataset._SPLIT_OFFSET

    def __init__(
        self,
        vocab: Vocab,
        distributions: Distributions,
        split: str = "train",
        num_samples: int = 65536,
        seed: int = 20260720,
        log_activity_min: float = 0.0,
        log_activity_max: float = math.log(16.0),
        max_particles: int = 48,
        coordinate_normalization: str = "unit_std",
        # Accepted because Hydra merges the inherited discrete-dataset mapping.
        archive_root: str | None = None,
        require_archive: bool = False,
        activity: float | None = None,
        activities: list[float] | tuple[float, ...] | None = None,
        max_particles_by_activity: list[int] | tuple[int, ...] | None = None,
    ):
        del archive_root, require_archive, activity, activities, max_particles_by_activity
        if split not in self._SPLIT_OFFSET:
            raise ValueError(f"unknown split {split!r}")
        if coordinate_normalization not in {"unit_std", "unit_box"}:
            raise ValueError(
                "coordinate_normalization must be 'unit_std' or 'unit_box'"
            )
        if not log_activity_min < log_activity_max:
            raise ValueError("log_activity_min must be less than log_activity_max")
        if max_particles < 1:
            raise ValueError("max_particles must be positive")
        self.vocab = vocab
        self.distributions = distributions
        self.split = split
        self.num_samples = int(num_samples)
        self.seed = int(seed) + self._SPLIT_OFFSET[split]
        self.log_activity_min = float(log_activity_min)
        self.log_activity_max = float(log_activity_max)
        self.max_particles = int(max_particles)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        if not 0 <= int(index) < self.num_samples:
            raise IndexError(index)
        generator = torch.Generator().manual_seed(self.seed + int(index))
        fraction = float(torch.rand((), generator=generator))
        log_activity = self.log_activity_min + fraction * (
            self.log_activity_max - self.log_activity_min
        )
        activity = math.exp(log_activity)
        n_particles = int(
            torch.multinomial(
                poisson_pmf(activity, self.max_particles),
                1,
                generator=generator,
            ).item()
        )
        box = float(
            self.distributions.prior_box_size
            if self.distributions.prior_box_size is not None
            else self.distributions.periodic_box_size
        )
        positions = (torch.rand(n_particles, 3, generator=generator) - 0.5) * box
        return make_lean_atomic(
            x=positions,
            a=torch.zeros(n_particles, dtype=torch.long),
            chemical_potential=torch.tensor([[log_activity]], dtype=torch.float32),
        )


class MixedActivityIdealGasDataset(Dataset):
    """Equal-weight deterministic mixture of materialized ideal-gas activities."""

    CAPABILITIES = Capabilities(provides_charges=False)

    def __init__(
        self,
        vocab: Vocab,
        distributions: Distributions,
        split: str = "train",
        num_samples: int = 65535,
        seed: int = 20260720,
        archive_root: str | None = None,
        activities: list[float] | tuple[float, ...] = (1.0, 4.0, 8.0),
        max_particles_by_activity: list[int] | tuple[int, ...] = (16, 16, 24),
        require_archive: bool = True,
        activity: float | None = None,
        max_particles: int | None = None,
        coordinate_normalization: str = "unit_std",
    ):
        # ``ideal_gas_mu_mixture`` inherits the single-activity data config, so
        # Hydra retains scalar keys while replacing the dataset target.
        # Activity and capacity are superseded by the per-activity lists;
        # coordinate normalization remains common to every component.
        self.activities = tuple(float(value) for value in activities)
        maxima = tuple(int(value) for value in max_particles_by_activity)
        if not self.activities or len(self.activities) != len(maxima):
            raise ValueError(
                "activities and max_particles_by_activity must have equal "
                "nonzero length"
            )
        if any(value <= 0 for value in self.activities):
            raise ValueError("activities must be positive")
        self.num_samples = int(num_samples)
        if self.num_samples < 1:
            raise ValueError("num_samples must be positive")
        per_component = math.ceil(self.num_samples / len(self.activities))
        self.components = tuple(
            PeriodicIdealGasDataset(
                vocab=vocab,
                distributions=distributions,
                split=split,
                num_samples=per_component,
                seed=seed + 1_000_000 * component,
                archive_root=archive_root,
                activity=component_activity,
                max_particles=component_max_particles,
                require_archive=require_archive,
                coordinate_normalization=coordinate_normalization,
            )
            for component, (component_activity, component_max_particles) in enumerate(
                zip(self.activities, maxima, strict=True)
            )
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        if not 0 <= int(index) < self.num_samples:
            raise IndexError(index)
        component = int(index) % len(self.components)
        local_index = int(index) // len(self.components)
        return self.components[component][local_index]
