"""Point-cloud representation modes for Grand-Canonical Generator training runs."""

from dataclasses import dataclass, replace
from enum import Enum

import torch
import torch.nn.functional as F

from grand_canonical_generator.dataset.core.atomic_data import ChemAtomicData
from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab


class Representation(str, Enum):
    POINTCLOUD = "pointcloud"
    CHARGED_POINTCLOUD = "charged_pointcloud"
    # Periodic point cloud with a graph-level lattice.
    CRYSTAL = "crystal"

    @property
    def requires_charges(self) -> bool:
        return self in {
            Representation.CHARGED_POINTCLOUD,
        }

    @property
    def requires_lattice(self) -> bool:
        return self in {
            Representation.CRYSTAL,
        }


@dataclass(frozen=True)
class Capabilities:
    provides_charges: bool
    provides_lattice: bool = False


def validate_representation(caps: Capabilities, mode: Representation) -> None:
    """Raise if the dataset cannot satisfy the requested representation."""
    if mode.requires_charges and not caps.provides_charges:
        raise ValueError(
            f"Representation {mode} requires charges but dataset does not provide them"
        )
    if mode.requires_lattice and not caps.provides_lattice:
        raise ValueError(
            f"Representation {mode} requires a lattice but dataset does not provide one"
        )


def neutral_charge_index(vocab: Vocab) -> int:
    """Index of the neutral ``"0"`` charge token in the canonical vocab; falls back
    to literal 0 when ``"0"`` isn't a discovered token (e.g. TMQM without charges).
    The fallback is just a constant the embedding absorbs into bias.
    """
    try:
        return vocab.charge_tokens.index("0")
    except (ValueError, AttributeError):
        return 0


def project_data_to_representation(
    mol: ChemAtomicData,
    vocab: Vocab,
    mode: Representation,
) -> ChemAtomicData:
    """Project atomic data onto the requested point-cloud representation.

    Mutates and returns ``mol`` so any extra attributes (e.g. ``y``) are preserved.
    """
    n = mol.positions.shape[0]
    device = mol.positions.device

    if not mode.requires_charges:
        mol.charge_types = torch.full(
            (n,), neutral_charge_index(vocab), dtype=torch.long, device=device
        )

    return mol


def project_distributions_to_representation(
    distributions: Distributions, vocab: Vocab, mode: Representation
) -> Distributions:
    """Project token priors onto the requested point-cloud representation."""
    new = replace(distributions)
    if not mode.requires_charges:
        new.charge_type_distribution = F.one_hot(
            torch.tensor(neutral_charge_index(vocab)), len(vocab.charge_tokens)
        ).float()
    return new
