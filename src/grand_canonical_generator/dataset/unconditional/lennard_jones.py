"""FEASST grand-canonical Lennard-Jones archives for the single-state pilot."""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset
from grand_canonical_generator.dataset.core.atomic_data import make_lean_atomic
from grand_canonical_generator.dataset.core.representation import Capabilities
from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab

class LennardJonesPreprocessing:
    """Build vocab/distributions from the frozen FEASST small-system protocol."""

    def __init__(self, box_length: float=6.5, max_particles: int=80, source_empty_probability: float=0.1, source_fixed_n: int=28, use_pbc: bool=True, beta_chemical_potential: float=-2.75, minimum_distance_reduced: float=0.95, prior_coordinate_family: str='uniform', archive_root: str | None=None, count_pmf_path: str | None=None):
        if box_length <= 0:
            raise ValueError('box_length must be positive')
        if max_particles < 2:
            raise ValueError('max_particles must be at least 2')
        if not 0.0 <= source_empty_probability <= 1.0:
            raise ValueError('source_empty_probability must lie in [0, 1]')
        if not 1 <= source_fixed_n <= max_particles:
            raise ValueError('source_fixed_n must lie in [1, max_particles]')
        if minimum_distance_reduced < 0.0:
            raise ValueError('minimum_distance_reduced must be non-negative')
        family = str(prior_coordinate_family).lower()
        if family not in {'uniform', 'gaussian', 'mog'}:
            raise ValueError("prior_coordinate_family must be 'uniform', 'gaussian', or 'mog'")
        self.beta_chemical_potential = float(beta_chemical_potential)
        self.vocab = Vocab(atom_tokens=['LJ'], charge_tokens=['0'])
        coordinate_std = box_length / math.sqrt(12.0)
        normalized_box_size = box_length / coordinate_std
        count_distribution = self._load_count_pmf(archive_root=archive_root, count_pmf_path=count_pmf_path, max_particles=max_particles)
        self.distributions = Distributions(atom_type_distribution=torch.ones(1), charge_type_distribution=torch.ones(1), n_atoms_distribution=count_distribution, coordinate_std=coordinate_std, periodic_box_size=normalized_box_size if use_pbc else None, prior_box_size=normalized_box_size, source_empty_probability=source_empty_probability, source_fixed_n=source_fixed_n, prior_coordinate_family=family, minimum_interparticle_distance=minimum_distance_reduced * normalized_box_size / box_length)

    @staticmethod
    def _load_count_pmf(archive_root: str | None, count_pmf_path: str | None, max_particles: int) -> torch.Tensor:
        path = None
        if count_pmf_path is not None:
            path = Path(count_pmf_path)
        elif archive_root is not None:
            path = Path(archive_root) / 'train_count_pmf.pt'
        if path is None or not path.is_file():
            return torch.full((max_particles + 1,), 1.0 / (max_particles + 1))
        payload = torch.load(path, map_location='cpu', weights_only=True)
        pmf = payload['count_pmf'].float()
        archived_max = int(payload['max_particles'])
        if archived_max > max_particles:
            raise ValueError(f'archived max_particles={archived_max} exceeds configured max_particles={max_particles}')
        if pmf.numel() < max_particles + 1:
            padded = torch.zeros(max_particles + 1, dtype=torch.float32)
            padded[:pmf.numel()] = pmf
            pmf = padded
        elif pmf.numel() > max_particles + 1:
            pmf = pmf[:max_particles + 1]
            pmf = pmf / pmf.sum()
        return pmf

class MultiChemicalPotentialLennardJonesPreprocessing(LennardJonesPreprocessing):
    """Build shared metadata and conditional count PMFs for a multi-mu grid."""

    def __init__(self, archive_root: str, state_tags: list[str] | tuple[str, ...], box_length: float=6.5, max_particles: int=80, use_pbc: bool=True, minimum_distance_reduced: float=0.95, prior_coordinate_family: str='uniform', source_empty_probability: float | None=None, source_fixed_n: int | None=None, beta_chemical_potential: float | None=None, count_pmf_path: str | None=None):
        del (source_empty_probability, source_fixed_n, beta_chemical_potential, count_pmf_path)
        root = Path(archive_root)
        if not state_tags:
            raise ValueError('state_tags must be non-empty')
        mus = []
        pmfs = []
        count_histograms = []
        sample_counts = []
        weighted_pmf = torch.zeros(max_particles + 1, dtype=torch.float32)
        total_frames = 0
        for tag in state_tags:
            state_root = root / f'state_{tag}'
            train = torch.load(state_root / 'train.pt', map_location='cpu', weights_only=True)
            payload = torch.load(state_root / 'train_count_pmf.pt', map_location='cpu', weights_only=True)
            pmf = payload['count_pmf'].float()
            if pmf.numel() < max_particles + 1:
                pmf = torch.nn.functional.pad(pmf, (0, max_particles + 1 - pmf.numel()))
            elif pmf.numel() > max_particles + 1:
                pmf = pmf[:max_particles + 1]
                pmf = pmf / pmf.sum()
            frames = int(train['counts'].numel())
            histogram = torch.bincount(train['counts'].long(), minlength=max_particles + 1).to(torch.float64)
            mus.append(float(train['beta_chemical_potential']))
            pmfs.append(pmf)
            count_histograms.append(histogram)
            sample_counts.append(frames)
            weighted_pmf += frames * pmf
            total_frames += frames
        super().__init__(box_length=box_length, max_particles=max_particles, source_empty_probability=1.0, source_fixed_n=1, use_pbc=use_pbc, beta_chemical_potential=mus[0], minimum_distance_reduced=minimum_distance_reduced, prior_coordinate_family=prior_coordinate_family)
        order = torch.tensor(mus).argsort()
        self.distributions.n_atoms_distribution = weighted_pmf / total_frames
        self.distributions.chemical_potential_values = torch.tensor(mus)[order]
        self.distributions.conditional_n_atoms_distributions = torch.stack(pmfs)[order]

class PeriodicLennardJonesDataset(Dataset):
    """Materialized FEASST LJ frames in Grand-Canonical Generator's normalized periodic coordinates."""
    CAPABILITIES = Capabilities(provides_charges=False)

    def __init__(self, vocab: Vocab, distributions: Distributions, split: str='train', num_samples: int | None=None, archive_root: str | None=None, beta_chemical_potential: float=-2.75, require_archive: bool=True, copy_archive_tensors: bool=False):
        if split not in {'train', 'val', 'test'}:
            raise ValueError(f'unknown split {split!r}')
        self.vocab = vocab
        self.distributions = distributions
        self.split = split
        self.beta_chemical_potential = float(beta_chemical_potential)
        self.copy_archive_tensors = bool(copy_archive_tensors)
        if archive_root is None:
            raise ValueError('archive_root is required for Lennard-Jones data')
        self.archive_path = Path(archive_root) / f'{split}.pt'
        if not self.archive_path.is_file():
            if require_archive:
                raise FileNotFoundError(f'materialized LJ split not found: {self.archive_path}')
            self.num_samples = 0
            self._counts = None
            self._offsets = None
            self._positions = None
            self._zero_atom_types = None
            self._chemical_potential = None
            return
        archive = torch.load(self.archive_path, map_location='cpu', weights_only=True)
        if archive['split'] != split:
            raise ValueError(f"archive split {archive['split']!r} does not match {split!r}")
        expected_box = distributions.periodic_box_size
        if expected_box is None:
            expected_box = distributions.prior_box_size
        if expected_box is None:
            raise ValueError('LJ data requires a periodic or finite source box')
        expected_box = float(expected_box)
        if abs(float(archive['periodic_box_size']) - expected_box) > 1e-06:
            raise ValueError(f"archive periodic_box_size={archive['periodic_box_size']} does not match configured {expected_box}")
        available = int(archive['counts'].numel())
        if num_samples is None:
            self.num_samples = available
        else:
            self.num_samples = int(num_samples)
            if self.num_samples > available:
                raise ValueError(f'requested {self.num_samples} {split} samples but archive contains only {available}')
        self._counts = archive['counts']
        self._offsets = archive['offsets']
        self._positions = archive['positions']
        max_count = int(self._counts[:self.num_samples].max().item()) if self.num_samples > 0 else 0
        self._zero_atom_types = torch.zeros(max_count, dtype=torch.long)
        self._chemical_potential = torch.tensor([[self.beta_chemical_potential]], dtype=torch.float32)

    def __len__(self) -> int:
        return self.num_samples

    def particle_counts(self) -> torch.Tensor:
        """Particle count of every frame, aligned with ``__getitem__`` order.

        Exposed so a sampler can reweight the count marginal without reading
        frames. Errors concentrate at high counts while the loss weights every
        graph equally, so the training count marginal is a free design choice:
        the geometry factor is conditioned on ``N`` and the particle-number model is
        trained by a separate term.
        """
        if self._counts is None:
            return torch.zeros(self.num_samples, dtype=torch.long)
        return self._counts[:self.num_samples].long()

    def __getitem__(self, index: int):
        if self._counts is None:
            raise RuntimeError(f'LJ archive for split {self.split!r} was not loaded')
        if not 0 <= int(index) < self.num_samples:
            raise IndexError(index)
        start = int(self._offsets[index])
        stop = int(self._offsets[index + 1])
        positions = self._positions[start:stop]
        atom_types = self._zero_atom_types[:stop - start]
        chemical_potential = self._chemical_potential
        if self.copy_archive_tensors:
            positions = positions.clone()
            atom_types = atom_types.clone()
            chemical_potential = chemical_potential.clone()
        return make_lean_atomic(x=positions, a=atom_types, chemical_potential=chemical_potential)

class MixedChemicalPotentialLennardJonesDataset(Dataset):
    """Deterministic equal-weight mixture of materialized LJ state points."""
    CAPABILITIES = Capabilities(provides_charges=False)

    def __init__(self, vocab: Vocab, distributions: Distributions, archive_root: str, state_tags: list[str] | tuple[str, ...], split: str='train', num_samples: int | None=None, require_archive: bool=True, beta_chemical_potential: float | None=None, archive_split: str | None=None, copy_archive_tensors: bool=False):
        del beta_chemical_potential
        split = split if archive_split is None else str(archive_split)
        if not state_tags:
            raise ValueError('state_tags must be non-empty')
        root = Path(archive_root)
        self.components = []
        for tag in state_tags:
            state_root = root / f'state_{tag}'
            archive = torch.load(state_root / f'{split}.pt', map_location='cpu', weights_only=True)
            self.components.append(PeriodicLennardJonesDataset(vocab=vocab, distributions=distributions, split=split, archive_root=str(state_root), beta_chemical_potential=float(archive['beta_chemical_potential']), require_archive=require_archive, copy_archive_tensors=copy_archive_tensors))
        available = min((len(component) for component in self.components))
        balanced_available = available * len(self.components)
        self.num_samples = balanced_available if num_samples is None else int(num_samples)
        if self.num_samples > balanced_available:
            raise ValueError(f'requested {self.num_samples} balanced samples, only {balanced_available} are available')

    def __len__(self) -> int:
        return self.num_samples

    def particle_counts(self) -> torch.Tensor:
        """Particle count of every frame, in the interleaved mixture order."""
        counts = torch.zeros(self.num_samples, dtype=torch.long)
        stride = len(self.components)
        for component, dataset in enumerate(self.components):
            local = dataset.particle_counts()
            indices = torch.arange(component, self.num_samples, stride)
            counts[indices] = local[:indices.numel()]
        return counts

    def __getitem__(self, index: int):
        if not 0 <= int(index) < self.num_samples:
            raise IndexError(index)
        component = int(index) % len(self.components)
        local_index = int(index) // len(self.components)
        return self.components[component][local_index]

def load_protocol_manifest(path: str | Path) -> dict:
    """Read the frozen FEASST small-system protocol JSON."""
    return json.loads(Path(path).read_text())
