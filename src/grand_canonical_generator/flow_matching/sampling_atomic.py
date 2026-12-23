"""nvalchemi-backed port of the base distribution-graph sampling.

Parallel to :mod:`grand_canonical_generator.flow_matching.sampling`; builds a
:class:`~grand_canonical_generator.dataset.core.atomic_data.ChemAtomicData` prior instead of a
``MoleculeData``. A ``Vocab`` is required to fill nvalchemi's mandatory
``atomic_numbers`` from the sampled atom-type tokens.

The random-draw order matches the original, so the two agree under the same seed.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch.distributions import Categorical

from grand_canonical_generator.dataset.core.atomic_data import LeanAtomic
from grand_canonical_generator.flow_matching.periodic_sources import periodic_source
from grand_canonical_generator.utils.periodic import uniform_centered, wrap_centered

if TYPE_CHECKING:
    from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab


# Cache the (fixed) prior categoricals per distributions object with
# validate_args=False: rebuilding + simplex-validating them per __getitem__ cost
# ~6s in the dataloader profile. Construction draws no RNG -> sample stream unchanged.
_PRIOR_CAT_CACHE: dict[int, tuple] = {}


def prior_coordinate_log_prob(
    distributions,
    num_atoms: int,
    *,
    include_auxiliary_shift: bool = False,
) -> float:
    """Exact joint log-density of the uniform periodic coordinate source."""
    del include_auxiliary_shift
    box = getattr(distributions, "periodic_box_size", None)
    if box is None:
        box = getattr(distributions, "prior_box_size", None)
    if box is None:
        raise ValueError("coordinate source log-density requires a periodic box")
    box_tensor = torch.as_tensor(box, dtype=torch.float64)
    volume = box_tensor.pow(3) if box_tensor.ndim == 0 else box_tensor.prod()
    return -float(num_atoms) * math.log(float(volume))


def sample_periodic_excluded_volume_location_sources(
    location_batch: torch.Tensor,
    particle_x: torch.Tensor,
    particle_batch: torch.Tensor,
    box_size: float,
    minimum_distance: float,
    *,
    candidate_block_size: int = 64,
    max_candidate_blocks: int = 64,
    exclude_among_locations: bool = True,
) -> torch.Tensor:
    """Sample location sources that respect a PBC exclusion radius around particles.

    When ``minimum_distance <= 0``, this is uniform on the torus. Empty graphs
    also fall back to uniform. With ``exclude_among_locations``, later locations in
    the same graph also avoid earlier accepted location sources (needed when several
    insertions are proposed in one step).
    """
    num_locations = int(location_batch.shape[0])
    if num_locations == 0:
        return particle_x.new_empty((0, 3))
    if minimum_distance <= 0.0:
        return (torch.rand(num_locations, 3, device=particle_x.device, dtype=particle_x.dtype) - 0.5) * box_size
    if minimum_distance >= 0.5 * box_size:
        raise ValueError("location exclusion radius must be smaller than half the box")

    accepted = particle_x.new_empty((num_locations, 3))
    min_dist_sq = float(minimum_distance) ** 2
    for location_idx in range(num_locations):
        graph_id = int(location_batch[location_idx].item())
        occupied = particle_x[particle_batch == graph_id]
        if exclude_among_locations and location_idx > 0:
            earlier = [
                accepted[j]
                for j in range(location_idx)
                if int(location_batch[j].item()) == graph_id
            ]
            if earlier:
                occupied = (
                    torch.stack(earlier, dim=0)
                    if occupied.numel() == 0
                    else torch.cat([occupied, torch.stack(earlier, dim=0)], dim=0)
                )
        for _ in range(max_candidate_blocks):
            candidates = (
                torch.rand(
                    candidate_block_size,
                    3,
                    device=particle_x.device,
                    dtype=particle_x.dtype,
                )
                - 0.5
            ) * box_size
            if occupied.numel() == 0:
                accepted[location_idx] = candidates[0]
                break
            displacement = candidates[:, None, :] - occupied[None, :, :]
            displacement = displacement - box_size * torch.round(displacement / box_size)
            valid = displacement.square().sum(dim=-1).ge(min_dist_sq).all(dim=1)
            valid_indices = valid.nonzero(as_tuple=True)[0]
            if valid_indices.numel() > 0:
                accepted[location_idx] = candidates[valid_indices[0]]
                break
        else:
            # Dense packing can make exact exclusion infeasible; fall back to
            # uniform so training/sampling continue rather than aborting.
            accepted[location_idx] = (
                torch.rand(3, device=particle_x.device, dtype=particle_x.dtype) - 0.5
            ) * box_size
    return accepted


def _wrap_to_centered_box(coord: torch.Tensor, box_size) -> torch.Tensor:
    return wrap_centered(coord, box_size)


def _sample_periodic_gaussian_coordinates(
    num_atoms: int,
    box_size,
) -> torch.Tensor:
    """Sample a wrapped isotropic Gaussian on the periodic box.

    Each coordinate is drawn from ``N(0, (L/4)^2)`` and folded into
    ``[-L/2, L/2)``.  The scale matches a BG-like Gaussian base that still
    lives predominantly inside one image of the simulation cell.
    """
    return periodic_source("gaussian").sample(num_atoms, box_size)


def _octant_centers(box_size) -> torch.Tensor:
    """Eight octant centers of the centered cube ``[-L/2, L/2)``."""
    half = 0.25 * torch.as_tensor(box_size)
    signs = torch.tensor(
        [
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    return signs * half


def _sample_periodic_mog_coordinates(
    num_atoms: int,
    box_size,
) -> torch.Tensor:
    """Equal-weight wrapped Gaussian mixture, one component per octant.

    Component means sit at ``(±L/4, ±L/4, ±L/4)``.  The isotropic scale is
    ``L/8``, the octant analogue of the single wrapped Gaussian's ``L/4``.
    Draws are folded into ``[-L/2, L/2)``.  The interpolant conditional
    density is a wrapped eight-component MoG and is therefore available in
    closed form for a SCALLOP-style CDM derivation.
    """
    return periodic_source("mog").sample(num_atoms, box_size)


def _prior_categoricals(distributions: "Distributions") -> tuple:
    key = id(distributions)
    cats = _PRIOR_CAT_CACHE.get(key)
    if cats is None:
        cats = tuple(
            Categorical(probs=p, validate_args=False)
            for p in (
                distributions.atom_type_distribution,
                distributions.charge_type_distribution,
                distributions.n_atoms_distribution,
            )
        )
        _PRIOR_CAT_CACHE[key] = cats
    return cats


def sample_prior_graph(
    distributions: Distributions,
    vocab: Vocab,
    n_atoms: int | None = None,
) -> LeanAtomic:
    """Sample a point cloud from the training distributions.

    Atom and charge types are drawn from their categorical priors,
    coordinates from a centered standard normal, and (for periodic materials) a
    standardized-space lattice from a unit Gaussian.
    """
    p_atom_types, p_charge_types, p_n_atoms = _prior_categoricals(
        distributions
    )

    num_atoms = n_atoms if n_atoms is not None else int(p_n_atoms.sample())

    if num_atoms == 0:
        atom_types = torch.empty(0, dtype=torch.long)
        charge_types = torch.empty(0, dtype=torch.long)
    else:
        atom_types = p_atom_types.sample(sample_shape=(num_atoms,)).to(torch.long)
        charge_types = p_charge_types.sample(sample_shape=(num_atoms,)).to(torch.long)

    periodic_box_size = getattr(distributions, "periodic_box_size", None)
    prior_box_size = getattr(distributions, "prior_box_size", None)
    sampling_box_size = (
        prior_box_size if prior_box_size is not None else periodic_box_size
    )
    prior_family = None
    if sampling_box_size is None:
        coord = torch.randn(num_atoms, 3)
        if num_atoms > 0:
            coord = coord - coord.mean(dim=0)
    else:
        # The ideal-gas base measure is uniform in its box. Do not remove the
        # centre of mass: absolute translation is part of the target law. The
        # no-PBC control retains this same prior box without periodic wrapping.
        prior_family = str(
            getattr(distributions, "prior_coordinate_family", "uniform") or "uniform"
        ).lower()
        if prior_family == "gaussian":
            coord = _sample_periodic_gaussian_coordinates(num_atoms, sampling_box_size)
        elif prior_family == "mog":
            coord = _sample_periodic_mog_coordinates(num_atoms, sampling_box_size)
        elif prior_family == "uniform":
            coord = uniform_centered((num_atoms, 3), sampling_box_size)
        else:
            raise ValueError(
                "prior_coordinate_family must be 'uniform', 'gaussian', or 'mog', "
                f"got {prior_family!r}"
            )

    prior = LeanAtomic(
        positions=coord,
        atom_types=atom_types,
        charge_types=charge_types,
    )
    # Periodic materials: lattice prior. FlowMM-style (arXiv:2406.04713) when the
    # informative-prior params are present -- lengths ~ LogNormal, angles ~
    # Uniform(low, high), so de-standardizing always yields a physical cell --
    # standardized into the model's working space. Falls back to a raw N(0, 1)
    # draw when those params are missing (older caches / debug crystals).
    if getattr(distributions, "lattice_mean", None) is not None:
        prior.extra["lattice"] = _sample_lattice_prior(distributions)

    return prior


def _sample_lattice_prior(distributions: Distributions) -> torch.Tensor:
    """Draw a (1, 6) standardized-space lattice from the base distribution (see caller)."""
    mean = distributions.lattice_mean
    std = distributions.lattice_std
    logmean = getattr(distributions, "lattice_length_logmean", None)
    if logmean is None:
        # Back-compat: standardized N(0, 1) prior over all 6 params.
        return torch.randn(1, mean.numel())

    logstd = distributions.lattice_length_logstd
    low = distributions.lattice_angle_low
    high = distributions.lattice_angle_high
    # Physical cell: lengths ~ LogNormal(logmean, logstd), angles ~ U(low, high).
    lengths = torch.exp(logmean + logstd * torch.randn(3))
    angles = low + (high - low) * torch.rand(3)
    cellpar = torch.cat([lengths, angles]).unsqueeze(0)  # (1, 6) physical
    # Standardize into the model's working space (matches the dataset target).
    return (cellpar - mean.view(1, -1)) / std.view(1, -1).clamp(min=1e-6)
