"""RASPA2-compatible energy for single-site methane in rigid MFI."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

MFI_BOX_LENGTHS_A = (40.044, 39.798, 26.766)
MFI_CUTOFF_A = 12.0

# RASPA2 ExampleZeolitesForceField values. Epsilon is in kelvin.
CH4_EPSILON_K = 158.5
CH4_SIGMA_A = 3.72
O_EPSILON_K = 53.0
O_SIGMA_A = 3.30
SI_EPSILON_K = 22.0
SI_SIGMA_A = 2.30


def read_mfi_framework_pdb(path: str | Path) -> tuple[torch.Tensor, list[str]]:
    """Read framework coordinates and Si/O labels from a materialized PDB."""
    coordinates: list[list[float]] = []
    atom_types: list[str] = []
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        fields = line.split()
        if len(fields) < 7:
            raise ValueError(f"invalid framework PDB line: {line!r}")
        atom_type = fields[2]
        if atom_type not in {"O", "Si"}:
            raise ValueError(f"unsupported MFI framework atom type: {atom_type!r}")
        atom_types.append(atom_type)
        coordinates.append([float(value) for value in fields[4:7]])
    if not coordinates:
        raise ValueError(f"framework PDB contains no atoms: {path}")
    return torch.tensor(coordinates, dtype=torch.float32), atom_types


def _mixed_parameters(
    atom_types: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Lorentz--Berthelot methane--framework parameters."""
    epsilon = []
    sigma = []
    for atom_type in atom_types:
        if atom_type == "O":
            host_epsilon, host_sigma = O_EPSILON_K, O_SIGMA_A
        elif atom_type == "Si":
            host_epsilon, host_sigma = SI_EPSILON_K, SI_SIGMA_A
        else:
            raise ValueError(f"unsupported MFI framework atom type: {atom_type!r}")
        epsilon.append((CH4_EPSILON_K * host_epsilon) ** 0.5)
        sigma.append(0.5 * (CH4_SIGMA_A + host_sigma))
    return (
        torch.tensor(epsilon, dtype=torch.float32),
        torch.tensor(sigma, dtype=torch.float32),
    )


class MfiMethaneEnergy(torch.nn.Module):
    """Shifted 12 Å Lennard--Jones energy used by the RASPA2 benchmark.

    The module includes methane--methane and methane--framework interactions.
    It applies Lorentz--Berthelot mixing and no tail correction. Coordinates
    and box lengths use ångström. Returned energies use kelvin.
    """

    def __init__(
        self,
        framework_positions_A: torch.Tensor,
        framework_atom_types: Sequence[str],
        *,
        box_lengths_A: Sequence[float] = MFI_BOX_LENGTHS_A,
        cutoff_A: float = MFI_CUTOFF_A,
        host_chunk_size: int = 256,
        min_distance_A: float = 0.0,
    ) -> None:
        super().__init__()
        framework = torch.as_tensor(
            framework_positions_A, dtype=torch.float32
        )
        if framework.ndim != 2 or framework.shape[1] != 3:
            raise ValueError("framework positions must have shape (n_atoms, 3)")
        if len(framework_atom_types) != len(framework):
            raise ValueError("framework positions and atom types must align")
        box = torch.as_tensor(box_lengths_A, dtype=torch.float32)
        if box.shape != (3,) or bool((box <= 0).any()):
            raise ValueError("box_lengths_A must contain three positive values")
        if cutoff_A <= 0.0 or cutoff_A > 0.5 * float(box.min()):
            raise ValueError(
                "cutoff_A must be positive and at most half the shortest box"
            )
        if host_chunk_size < 1:
            raise ValueError("host_chunk_size must be positive")
        if min_distance_A < 0.0:
            raise ValueError("min_distance_A must be nonnegative")

        host_epsilon, host_sigma = _mixed_parameters(framework_atom_types)
        self.register_buffer("framework_positions_A", framework)
        self.register_buffer("host_epsilon_K", host_epsilon)
        self.register_buffer("host_sigma_A", host_sigma)
        self.register_buffer("box_lengths_A", box)
        self.cutoff_A = float(cutoff_A)
        self.host_chunk_size = int(host_chunk_size)
        self.min_distance_A = float(min_distance_A)

    @classmethod
    def from_pdb(cls, path: str | Path, **kwargs) -> MfiMethaneEnergy:
        """Build the evaluator from the materialized rigid-framework PDB."""
        coordinates, atom_types = read_mfi_framework_pdb(path)
        return cls(coordinates, atom_types, **kwargs)

    def _minimum_image(self, displacement: torch.Tensor) -> torch.Tensor:
        box = self.box_lengths_A.to(
            device=displacement.device, dtype=displacement.dtype
        )
        return displacement - box * torch.round(displacement / box)

    def _shifted_lj(
        self,
        distance_squared: torch.Tensor,
        epsilon_K: torch.Tensor | float,
        sigma_A: torch.Tensor | float,
    ) -> torch.Tensor:
        cutoff_squared = self.cutoff_A**2
        within_cutoff = distance_squared < cutoff_squared
        floor_squared = self.min_distance_A**2
        safe_distance_squared = torch.where(
            within_cutoff,
            distance_squared.clamp_min(floor_squared),
            torch.ones_like(distance_squared),
        )
        epsilon = torch.as_tensor(
            epsilon_K,
            dtype=distance_squared.dtype,
            device=distance_squared.device,
        )
        sigma = torch.as_tensor(
            sigma_A,
            dtype=distance_squared.dtype,
            device=distance_squared.device,
        )
        ratio6 = (sigma.square() / safe_distance_squared).pow(3)
        cutoff_ratio6 = (sigma / self.cutoff_A).pow(6)
        energy = 4.0 * epsilon * (
            ratio6 * (ratio6 - 1.0)
            - cutoff_ratio6 * (cutoff_ratio6 - 1.0)
        )
        return torch.where(within_cutoff, energy, torch.zeros_like(energy))

    def methane_methane_energy(
        self,
        positions_A: torch.Tensor,
        graph_index: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """Return the methane--methane energy for each graph."""
        totals = positions_A.new_zeros(num_graphs)
        for graph_id in range(num_graphs):
            positions = positions_A[graph_index == graph_id]
            if len(positions) < 2:
                continue
            displacement = self._minimum_image(
                positions[:, None, :] - positions[None, :, :]
            )
            row, col = torch.triu_indices(
                len(positions),
                len(positions),
                offset=1,
                device=positions.device,
            )
            distance_squared = displacement[row, col].square().sum(dim=-1)
            totals[graph_id] = self._shifted_lj(
                distance_squared, CH4_EPSILON_K, CH4_SIGMA_A
            ).sum()
        return totals

    def methane_framework_energy(
        self,
        positions_A: torch.Tensor,
        graph_index: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """Return the methane--framework energy for each graph."""
        per_methane = positions_A.new_zeros(len(positions_A))
        framework = self.framework_positions_A.to(
            device=positions_A.device, dtype=positions_A.dtype
        )
        epsilon = self.host_epsilon_K.to(
            device=positions_A.device, dtype=positions_A.dtype
        )
        sigma = self.host_sigma_A.to(
            device=positions_A.device, dtype=positions_A.dtype
        )
        for start in range(0, len(framework), self.host_chunk_size):
            stop = min(start + self.host_chunk_size, len(framework))
            displacement = self._minimum_image(
                positions_A[:, None, :] - framework[None, start:stop, :]
            )
            distance_squared = displacement.square().sum(dim=-1)
            per_methane = per_methane + self._shifted_lj(
                distance_squared,
                epsilon[start:stop],
                sigma[start:stop],
            ).sum(dim=1)
        totals = positions_A.new_zeros(num_graphs)
        totals.index_add_(0, graph_index, per_methane)
        return totals

    def per_methane_energies(
        self, positions_A: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return framework and methane--methane energies of each methane.

        ``positions_A`` holds one configuration. The methane--methane energy of
        a molecule sums all of its pairs, so each pair counts for both partners.
        """
        count = len(positions_A)
        framework = self.methane_framework_energy(
            positions_A,
            torch.arange(count, device=positions_A.device),
            count,
        )
        displacement = self._minimum_image(
            positions_A[:, None, :] - positions_A[None, :, :]
        )
        distance_squared = displacement.square().sum(dim=-1)
        distance_squared.fill_diagonal_(float("inf"))
        methane = self._shifted_lj(
            distance_squared, CH4_EPSILON_K, CH4_SIGMA_A
        ).sum(dim=1)
        return framework, methane

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Evaluate a ragged batch of methane coordinates."""
        positions = batch["positions"]
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions must have shape (n_methane, 3)")
        graph_index = batch.get("batch")
        if graph_index is None:
            graph_index = torch.zeros(
                len(positions), dtype=torch.long, device=positions.device
            )
        if graph_index.shape != positions.shape[:1]:
            raise ValueError("batch must have one graph index per methane")
        num_graphs = int(
            batch.get(
                "num_graphs",
                int(graph_index.max()) + 1 if len(graph_index) else 1,
            )
        )
        methane = self.methane_methane_energy(
            positions, graph_index, num_graphs
        )
        framework = self.methane_framework_energy(
            positions, graph_index, num_graphs
        )
        return {
            "energy": methane + framework,
            "methane_methane_energy": methane,
            "methane_framework_energy": framework,
        }

    def graph_energy(self, batch: dict) -> torch.Tensor:
        """Return one total energy per graph."""
        return self(batch)["energy"]
