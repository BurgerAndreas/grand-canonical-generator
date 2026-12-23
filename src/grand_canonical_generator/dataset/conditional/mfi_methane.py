"""Loader for the rigid MFI methane GCMC benchmark.

The archive is a compact variable-size NumPy dataset.  This loader keeps the
archive in memory and returns one frame at a time as a dictionary containing
the framework, periodic box, thermodynamic condition, and methane centers.
"""
from __future__ import annotations
import bisect
import csv
import math
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset
from grand_canonical_generator.dataset.core.atomic_data import make_lean_atomic
from grand_canonical_generator.dataset.core.representation import Capabilities
from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab
from grand_canonical_generator.utils.periodic import wrap_centered
PRESSURE_HELDOUT_V1: dict[str, tuple[float, ...]] = {'train': (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 70.0), 'val': (50.0,), 'test': (100.0,)}
PRESSURE_HELDOUT_V2: dict[str, tuple[float, ...]] = {'train': PRESSURE_HELDOUT_V1['train'], 'val': PRESSURE_HELDOUT_V1['val'], 'test': PRESSURE_HELDOUT_V1['test']}
PRESSURE_EXTRAPOLATION_V3: dict[str, tuple[float, ...]] = {'train': (0.1, 0.3, 1.0, 3.0, 10.0, 15.0, 20.0, 30.0, 35.0), 'val': (50.0,), 'test': (70.0, 100.0)}
PRESSURE_EXTRAPOLATION_EXISTING: dict[str, tuple[float, ...]] = {'train': (0.1, 0.3, 1.0, 3.0, 10.0, 30.0), 'val': (50.0,), 'test': (70.0, 100.0)}
PRESSURE_HELDOUT_SCHEMES = {'pressure_heldout_v1': PRESSURE_HELDOUT_V1, 'pressure_heldout_v2': PRESSURE_HELDOUT_V2, 'pressure_extrapolation_v3': PRESSURE_EXTRAPOLATION_V3, 'pressure_extrapolation_existing': PRESSURE_EXTRAPOLATION_EXISTING}
_SPLITS = ('train', 'val', 'test')
METHANE_FUGACITY_COEFFICIENT_298K = {0.1: 0.9997776338, 0.3: 0.9993331511, 1.0: 0.9977800827, 3.0: 0.9933652046, 10.0: 0.978174947, 30.0: 0.9370149863, 50.0: 0.8991735908, 70.0: 0.864654197, 100.0: 0.8190827002}
METHANE_PR_TC_K = 190.564
METHANE_PR_PC_BAR = 45.992
METHANE_PR_ACENTRIC = 0.01142
BOLTZMANN_CONSTANT_J_K = 1.380649e-23
PASCAL_PER_BAR = 100000.0
CUBIC_METERS_PER_CUBIC_ANGSTROM = 1e-30

def peng_robinson_fugacity_coefficient(pressure_bar: float, temperature_K: float=298.0, tc_K: float=METHANE_PR_TC_K, pc_bar: float=METHANE_PR_PC_BAR, acentric: float=METHANE_PR_ACENTRIC) -> float:
    """Gas-like Peng--Robinson fugacity coefficient (largest real Z)."""
    tr = temperature_K / tc_K
    pr = pressure_bar / pc_bar
    kappa = 0.37464 + 1.54226 * acentric - 0.26992 * acentric * acentric
    alpha = (1.0 + kappa * (1.0 - math.sqrt(tr))) ** 2
    a_coeff = 0.457235528921 * alpha * pr / (tr * tr)
    b_coeff = 0.0777960739039 * pr / tr
    roots = np.roots([1.0, -(1.0 - b_coeff), a_coeff - 2.0 * b_coeff - 3.0 * b_coeff * b_coeff, -(a_coeff * b_coeff - b_coeff * b_coeff - b_coeff ** 3)])
    real_roots = [float(root.real) for root in roots if abs(root.imag) < 1e-10]
    if not real_roots:
        raise ValueError(f'Peng-Robinson Z has no real root at {pressure_bar:g} bar')
    compressibility = max(real_roots)
    log_phi = compressibility - 1.0 - math.log(compressibility - b_coeff) - a_coeff / (2.0 * math.sqrt(2.0) * b_coeff) * math.log((compressibility + (1.0 + math.sqrt(2.0)) * b_coeff) / (compressibility + (1.0 - math.sqrt(2.0)) * b_coeff))
    return math.exp(log_phi)

def methane_fugacity_coefficient_298K(pressure_bar: float) -> float:
    """Return the 298 K Peng--Robinson fugacity coefficient.

    Grid pressures use the frozen RASPA2 coefficients. Off-grid pressures in
    the tabulated range use linear interpolation in \\(P\\). Pressures above the
    table use the same methane Peng--Robinson constants as RASPA2.
    """
    pressure = float(pressure_bar)
    matched_pressure = min(METHANE_FUGACITY_COEFFICIENT_298K, key=lambda value: abs(value - pressure))
    if abs(matched_pressure - pressure) <= 1e-05 * max(1.0, abs(pressure)):
        return METHANE_FUGACITY_COEFFICIENT_298K[matched_pressure]
    known = sorted(METHANE_FUGACITY_COEFFICIENT_298K)
    if known[0] <= pressure <= known[-1]:
        index = bisect.bisect_right(known, pressure)
        lower, upper = (known[index - 1], known[index])
        weight = (pressure - lower) / (upper - lower)
        table = METHANE_FUGACITY_COEFFICIENT_298K
        return (1.0 - weight) * table[lower] + weight * table[upper]
    if pressure > known[-1]:
        return peng_robinson_fugacity_coefficient(pressure)
    raise ValueError(f'no fugacity coefficient for {pressure:g} bar')

def methane_beta_mu(pressure_bar: float) -> float:
    """Return the protocol's dimensionless log fugacity at 298 K."""
    pressure = float(pressure_bar)
    return math.log(methane_fugacity_coefficient_298K(pressure) * pressure)

def methane_log_activity_A3(pressure_bar: float, temperature_K: float=298.0) -> float:
    """Return log(beta*f) in inverse cubic ångström for RASPA insertion."""
    pressure = float(pressure_bar)
    temperature = float(temperature_K)
    if pressure <= 0.0 or temperature <= 0.0:
        raise ValueError('pressure and temperature must be positive')
    if math.isclose(temperature, 298.0):
        fugacity_coefficient = methane_fugacity_coefficient_298K(pressure)
    else:
        fugacity_coefficient = peng_robinson_fugacity_coefficient(pressure, temperature_K=temperature)
    fugacity_pa = fugacity_coefficient * pressure * PASCAL_PER_BAR
    activity_A3 = fugacity_pa / (BOLTZMANN_CONSTANT_J_K * temperature) * CUBIC_METERS_PER_CUBIC_ANGSTROM
    return math.log(activity_A3)

def pressure_heldout_source_row(row: dict[str, str], split_scheme: str='pressure_heldout_v1') -> str | None:
    """Return the pressure-held-out split for an original frame row.

    ``pressure_heldout_v1`` keeps the original chain-split policy: train
    pressures use original ``train`` chains, validation uses original ``val``
    chains, and test uses original ``test`` chains.

    ``pressure_heldout_v2`` keeps that training restriction, but uses every
    independent chain at a held-out pressure: all 50-bar chains for
    validation and all 100-bar chains for test.
    """
    if split_scheme not in PRESSURE_HELDOUT_SCHEMES:
        raise ValueError(f'unknown split scheme: {split_scheme!r}')
    pressure = float(row['pressure_bar'])
    source = row['split']
    if source not in _SPLITS:
        raise ValueError(f'unknown source split: {source!r}')
    heldout = PRESSURE_HELDOUT_SCHEMES[split_scheme]
    if split_scheme in {'pressure_heldout_v2', 'pressure_extrapolation_v3', 'pressure_extrapolation_existing'}:
        if pressure in heldout['val']:
            return 'val'
        if pressure in heldout['test']:
            return 'test'
        if source == 'train' and pressure in heldout['train']:
            return 'train'
        return None
    if pressure in heldout[source]:
        return source
    return None

def pressure_heldout_manifest(rows: list[dict[str, str]], split_scheme: str='pressure_heldout_v1') -> list[dict[str, str]]:
    """Filter original frame metadata into a pressure-held-out benchmark."""
    selected = []
    for row in rows:
        split = pressure_heldout_source_row(row, split_scheme)
        if split is None:
            continue
        selected_row = dict(row)
        selected_row['split'] = split
        selected_row['source_split'] = row['split']
        selected.append(selected_row)
    return selected

def _read_framework(path: Path) -> tuple[np.ndarray, np.ndarray]:
    coordinates, atom_types = ([], [])
    for line in path.read_text().splitlines():
        if not line.startswith('ATOM'):
            continue
        fields = line.split()
        if len(fields) < 7:
            continue
        atom_types.append(fields[2])
        coordinates.append([float(value) for value in fields[4:7]])
    if not coordinates:
        raise ValueError(f'no framework atoms found in {path}')
    return (np.asarray(coordinates, dtype=np.float32), np.asarray(atom_types))

class MfiMethaneGCMCDataset(Dataset):
    """Frame-level MFI methane GCMC dataset.

    Args:
        root: Dataset directory containing ``mfi_methane_gcmc.npz``,
            ``frames.csv``, and ``framework.pdb``.
        split: ``train``, ``val``, or ``test``.
        split_scheme: ``"chain_v1"`` uses the original independent-chain
            split. ``"pressure_heldout_v1"`` and ``"pressure_heldout_v2"``
            use the pressure interpolation benchmarks defined by
            :data:`PRESSURE_HELDOUT_V1` and :data:`PRESSURE_HELDOUT_V2`.
    """

    def __init__(self, root: str | Path, split: str='train', split_scheme: str='chain_v1') -> None:
        if split not in _SPLITS:
            raise ValueError(f'split must be one of {_SPLITS}, got {split!r}')
        if split_scheme not in {'chain_v1', *PRESSURE_HELDOUT_SCHEMES}:
            raise ValueError(f'unknown split scheme: {split_scheme!r}')
        self.root = Path(root)
        self.split = split
        self.split_scheme = split_scheme
        with np.load(self.root / 'mfi_methane_gcmc.npz') as archive:
            self.archive = {key: archive[key] for key in archive.files}
        self.box_lengths_A = np.asarray(self.archive['box_lengths_A'], dtype=np.float32)
        self.framework_positions, self.framework_types = _read_framework(self.root / 'framework.pdb')
        with (self.root / 'frames.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        if split_scheme == 'chain_v1':
            self.rows = [row for row in rows if row['split'] == split]
        else:
            self.rows = [row for row in pressure_heldout_manifest(rows, split_scheme) if row['split'] == split]
        if not self.rows:
            raise ValueError(f'no frames found for {split_scheme}/{split} under {self.root}')
        self._indices = []
        for row in self.rows:
            start, stop = (int(row['frame_start']), int(row['frame_stop']))
            self._indices.extend(((row, index) for index in range(start, stop)))

    def __len__(self) -> int:
        return len(self._indices)

    def frame_counts(self) -> np.ndarray:
        """Methane count for each dataset index, aligned with ``__getitem__``."""
        counts = self.archive['counts']
        return np.fromiter((int(counts[frame_index]) for _, frame_index in self._indices), dtype=np.int32, count=len(self._indices))

    def __getitem__(self, index: int) -> dict[str, Any]:
        row, frame_index = self._indices[index]
        offsets = self.archive['offsets']
        positions = np.mod(self.archive['positions'][offsets[frame_index]:offsets[frame_index + 1]], self.box_lengths_A)
        pressure = float(row['pressure_bar'])
        return {'positions': positions, 'count': np.int64(len(positions)), 'framework_positions': self.framework_positions, 'framework_types': self.framework_types, 'box_lengths_A': self.box_lengths_A, 'pressure_bar': np.float32(pressure), 'temperature_K': np.float32(298.0), 'frame_index': np.int64(frame_index), 'chain': np.int64(row['chain']), 'split': row['split'], 'source_split': row.get('source_split', row['split'])}

    @property
    def state_points(self) -> list[tuple[float, int]]:
        """Unique pressure/chain records represented by this split."""
        return sorted({(float(row['pressure_bar']), int(row['chain'])) for row in self.rows})

class MfiMethanePreprocessing:
    """Build model metadata and pressure-conditional count histograms."""

    def __init__(self, root: str | Path, split_scheme: str='pressure_heldout_v2', max_particles: int=160, prior_coordinate_family: str='uniform', use_pbc: bool=True) -> None:
        family = str(prior_coordinate_family).lower()
        if family not in {'uniform', 'gaussian', 'mog'}:
            raise ValueError(f'unknown periodic source family: {family!r}')
        raw = MfiMethaneGCMCDataset(root, 'train', split_scheme)
        coordinate_std = float(np.prod(raw.box_lengths_A) ** (1.0 / 3.0) / math.sqrt(12.0))
        box = (raw.box_lengths_A / coordinate_std).tolist()
        counts_by_pressure: dict[float, list[int]] = {}
        for row, frame_index in raw._indices:
            counts_by_pressure.setdefault(float(row['pressure_bar']), []).append(int(raw.archive['counts'][frame_index]))
        pmfs = []
        histograms = []
        sample_counts = []
        pressures = sorted(counts_by_pressure)
        for pressure in pressures:
            counts = torch.tensor(counts_by_pressure[pressure], dtype=torch.long)
            if int(counts.max()) > max_particles:
                raise ValueError(f'observed count {int(counts.max())} exceeds max_particles={max_particles}')
            histogram = torch.bincount(counts, minlength=max_particles + 1)
            histograms.append(histogram.to(torch.float64))
            sample_counts.append(float(counts.numel()))
            pmfs.append(histogram.float() / counts.numel())
        weighted = torch.stack(pmfs).sum(0)
        weighted /= weighted.sum()
        beta_mus = torch.tensor([methane_beta_mu(p) for p in pressures], dtype=torch.float64)
        self.vocab = Vocab(atom_tokens=['CH4', 'Si', 'O'], charge_tokens=['0'])
        self.distributions = Distributions(atom_type_distribution=torch.tensor([1.0, 0.0, 0.0]), charge_type_distribution=torch.ones(1), n_atoms_distribution=weighted, coordinate_std=coordinate_std, periodic_box_size=box if use_pbc else None, prior_box_size=box, prior_coordinate_family=family, chemical_potential_values=beta_mus.to(torch.float32), conditional_n_atoms_distributions=torch.stack(pmfs))

class MfiMethaneFlowDataset(MfiMethaneGCMCDataset):
    """Torch graph view: mobile methane target plus a shared rigid framework."""
    CAPABILITIES = Capabilities(provides_charges=False)

    def __init__(self, vocab: Vocab, distributions: Distributions, **kwargs) -> None:
        super().__init__(**kwargs)
        self.vocab = vocab
        self.distributions = distributions
        self.coordinate_std = float(distributions.coordinate_std)
        self._box = torch.from_numpy(self.box_lengths_A.copy()) / self.coordinate_std
        host_types = {'Si': 1, 'O': 2}
        try:
            self._framework_types = torch.tensor([host_types[str(token)] for token in self.framework_types], dtype=torch.long)
        except KeyError as error:
            raise ValueError(f'unsupported MFI framework atom type: {error.args[0]}') from error
        framework = torch.from_numpy(self.framework_positions.copy()) / self.coordinate_std
        self._framework_positions = wrap_centered(framework - self._box / 2, self._box)
        self._framework_graph = None

    def get_framework(self, index: int):
        del index
        if self._framework_graph is None:
            n = self._framework_types.numel()
            self._framework_graph = make_lean_atomic(x=self._framework_positions.clone(), a=self._framework_types.clone(), c=torch.zeros(n, dtype=torch.long))
        return self._framework_graph

    def __getitem__(self, index: int):
        frame = super().__getitem__(index)
        positions = torch.from_numpy(np.asarray(frame['positions'], dtype=np.float32))
        positions = positions / self.coordinate_std
        positions = wrap_centered(positions - self._box / 2, self._box)
        n = positions.shape[0]
        pressure = float(frame['pressure_bar'])
        temperature = float(frame['temperature_K'])
        log_pressure = math.log(pressure)
        beta_mu = methane_beta_mu(pressure)
        return make_lean_atomic(x=positions, a=torch.zeros(n, dtype=torch.long), chemical_potential=torch.tensor([[beta_mu]], dtype=torch.float32), state_condition=torch.tensor([[log_pressure, (temperature - 298.0) / 100.0]], dtype=torch.float32), pressure_bar=torch.tensor([[pressure]], dtype=torch.float32), temperature_K=torch.tensor([[temperature]], dtype=torch.float32))
