# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copied from adjoint_sampling/energies/lennard_jones_energy.py.
# COM centering removed. Variable-N graphs use padding and a present mask.

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from hydra.utils import to_absolute_path
from torch_geometric.utils import to_dense_batch


_FEASST_RM = 2.0 ** (1.0 / 6.0)
_FEASST_TAU = 1.5
_FEASST_BOX = 6.5
_FEASST_CUTOFF = 3.0
_FEASST_SIGMA = 1.0


def feasst_lrc_total(
    n_particles: torch.Tensor,
    *,
    box_length: float = _FEASST_BOX,
    cutoff: float = _FEASST_CUTOFF,
    epsilon: float = 1.0,
    sigma: float = _FEASST_SIGMA,
) -> torch.Tensor:
    """FEASST LongRangeCorrections for truncated unshifted LJ, per graph."""
    n = n_particles.to(dtype=torch.float64)
    if n.ndim == 0:
        n = n.unsqueeze(0)
    volume = float(box_length) ** 3
    rho = n / volume
    sr = float(sigma) / float(cutoff)
    return (
        (8.0 / 3.0)
        * torch.pi
        * n
        * rho
        * float(epsilon)
        * (float(sigma) ** 3)
        * ((1.0 / 3.0) * sr**9 - sr**3)
    )


def lennard_jones_pair_energy(
    distances: torch.Tensor,
    eps: float = 1.0,
    rm: float = _FEASST_RM,
) -> torch.Tensor:
    return eps * ((rm / distances) ** 12 - 2 * (rm / distances) ** 6)


class PeriodicLennardJonesEnergy(torch.nn.Module):
    """Batched Lennard-Jones energy and forces matching FEASST muVT defaults.

    Pair well: eps=1, rm=2**(1/6) equals unshifted 4*eps*((sigma/r)**12
    - (sigma/r)**6) at sigma=1. Cubic MIC with box_length=6.5, cutoff
    r_c=3, LRC on U only. Forces are truncated pair forces; tau=1.5 is
    T*. Coordinates are physical (not COM-centered).

    Ragged graphs (positions plus batch) are padded to N_max with a
    present-particle mask. n_particles is only required to reshape flat
    Adjoint-Sampling tensors of size B * N * 3.

    min_distance floors the core for r**-14 stability; it does not change
    FEASST-valid configurations.

    Analytic Hessians from the Adjoint Sampling original are unused.
    """

    def __init__(
        self,
        n_particles: Optional[int] = None,
        spatial_dim: int = 3,
        eps: float = 1.0,
        rm: float = _FEASST_RM,
        oscillator: bool = False,
        oscillator_scale: float = 1.0,
        energy_factor: float = 1.0,
        min_distance: float = 1e-3,
        tau: float = _FEASST_TAU,
        alpha: float = 1.0,
        box_length: float = _FEASST_BOX,
        cutoff: float = _FEASST_CUTOFF,
        sigma: float = _FEASST_SIGMA,
        use_lrc: bool = True,
        device: str = "cpu",
        ref_samples_path: Optional[str] = None,
        compile_forces: bool = False,
        compile_mode: str = "reduce-overhead",
    ):
        super().__init__()
        if n_particles is not None and int(n_particles) < 0:
            raise ValueError("n_particles must be non-negative or None")
        self.n_particles = None if n_particles is None else int(n_particles)
        self.n_spatial_dim = spatial_dim
        self.spatial_dim = spatial_dim
        self.dim = (
            None
            if self.n_particles is None
            else self.n_particles * spatial_dim
        )
        self.eps = eps
        self.rm = rm
        self.oscillator = oscillator
        self.oscillator_scale = oscillator_scale
        self.energy_factor = energy_factor
        self.min_distance = min_distance
        self.tau = tau
        self.alpha = alpha
        self.box_length = float(box_length)
        self.cutoff = float(cutoff)
        self.sigma = float(sigma)
        self.use_lrc = bool(use_lrc)
        self.device = device
        self.ref_samples_path = ref_samples_path
        self.compile_forces = compile_forces
        self.compile_mode = compile_mode
        self._compiled_forces_fn = None
        self.r_max = self.cutoff
        self.default_regularize = False
        self.register_buffer("atomic_numbers", torch.tensor([1], dtype=torch.long))

    def _minimum_image(self, displacement: torch.Tensor) -> torch.Tensor:
        if self.box_length <= 0.0:
            return displacement
        box = displacement.new_tensor(self.box_length)
        return displacement - box * torch.round(displacement / box)

    def _lrc(self, present: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        n_particles = present.sum(dim=1)
        zeros = torch.zeros(
            present.shape[0], dtype=dtype, device=present.device
        )
        if not self.use_lrc or self.box_length <= 0.0 or self.cutoff <= 0.0:
            return zeros
        return feasst_lrc_total(
            n_particles,
            box_length=self.box_length,
            cutoff=self.cutoff,
            epsilon=self.eps,
            sigma=self.sigma,
        ).to(dtype=dtype, device=present.device)

    def _energy_from_positions(
        self,
        positions: torch.Tensor,
        present: torch.Tensor | None = None,
    ) -> torch.Tensor:
        samples = self._as_dense(positions)
        n_systems, n_particles, _ = samples.shape
        if present is None:
            present = torch.ones(
                n_systems,
                n_particles,
                dtype=torch.bool,
                device=samples.device,
            )
        pair = samples.new_zeros(n_systems)
        if n_particles >= 2:
            diff = self._minimum_image(
                samples[:, :, None, :] - samples[:, None, :, :]
            )
            upper = torch.triu(
                torch.ones(
                    (n_particles, n_particles),
                    dtype=torch.bool,
                    device=samples.device,
                ),
                diagonal=1,
            )
            distances = torch.linalg.norm(diff, dim=-1)
            pair_mask = (
                present[:, :, None]
                & present[:, None, :]
                & upper
                & (distances < self.cutoff)
            )
            safe_distances = torch.where(
                pair_mask,
                distances.clamp_min(self.min_distance),
                torch.ones_like(distances),
            )
            pair_energy = lennard_jones_pair_energy(
                safe_distances, self.eps, self.rm
            )
            pair = (pair_energy * pair_mask.to(samples.dtype)).sum(dim=(1, 2))
        energy = pair * self.energy_factor
        if self.oscillator:
            oscillator_energy = (
                samples.pow(2).sum(dim=-1) * present.to(samples.dtype)
            ).sum(dim=-1)
            energy = energy + self.oscillator_scale * oscillator_energy
        return energy + self._lrc(present, energy.dtype)

    def eval_flat(self, samples: torch.Tensor) -> torch.Tensor:
        positions, present = self._dense_from_flat(samples)
        return self._energy_from_positions(positions, present)

    def load_reference_samples(
        self,
        max_samples: Optional[int] = None,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if self.ref_samples_path is None:
            raise ValueError("ref_samples_path is not configured")
        if self.dim is None:
            raise ValueError("load_reference_samples requires n_particles")
        samples_np = np.load(
            Path(to_absolute_path(self.ref_samples_path)), allow_pickle=True
        )
        samples = torch.as_tensor(samples_np, dtype=dtype or torch.get_default_dtype())
        samples = samples.reshape(-1, self.dim)
        if max_samples is not None:
            samples = samples[:max_samples]
        if device is not None:
            samples = samples.to(device)
        return samples

    def graph_energy(self, batch: dict) -> torch.Tensor:
        """Per-graph pair+LRC energy. Does not compute forces.

        For reported U use ``min_distance=0`` so overlapping cores can be
        ``+inf``. Training/forces keep a positive floor.
        """
        positions = batch["positions"]
        graph_index = batch.get("batch")
        num_graphs = batch.get("num_graphs")
        if positions.numel() == 0:
            n = 0 if num_graphs is None else int(num_graphs)
            return positions.new_zeros(n)
        dense, present, _ragged = self._pack_batch(batch)
        return self._energy_from_positions(dense, present)

    def __call__(self, batch, regularize: Optional[bool] = None):
        del regularize
        dense, present, ragged_positions = self._pack_batch(batch)
        energy = self._energy_from_positions(dense, present)
        forces_dense = self._compute_forces_from_positions(dense, present)
        forces = self._unflatten_forces(
            forces_dense, present, batch["positions"]
        )

        return {
            "energy": energy.detach(),
            "forces": forces.detach() / self.tau,
            "reg_energy": torch.zeros_like(energy.detach()),
            "reg_forces": torch.zeros_like(forces.detach()),
        }

    def compute_forces_autograd(self, batch) -> torch.Tensor:
        """Compute forces from autograd for validation."""
        dense, present, _ragged = self._pack_batch(batch)
        with torch.enable_grad():
            positions = dense.detach().requires_grad_(True)
            energy = self._energy_from_positions(positions, present)
            forces_dense = -torch.autograd.grad(energy.sum(), positions)[0]
        return self._unflatten_forces(
            forces_dense.detach(), present, batch["positions"]
        )

    def compute_forces(self, batch, create_graph: bool = False) -> torch.Tensor:
        """Compute per-particle analytical forces for the LJ energy."""
        dense, present, _ragged = self._pack_batch(batch)
        if create_graph or not self._should_compile_forces(dense):
            forces_dense = self._compute_forces_from_positions(dense, present)
        else:
            forces_dense = self._compute_forces_compiled(dense, present)

        forces = self._unflatten_forces(forces_dense, present, batch["positions"])
        if create_graph:
            return forces
        return forces.detach()

    def _should_compile_forces(self, positions: torch.Tensor) -> bool:
        return (
            self.compile_forces
            and positions.is_cuda
            and hasattr(torch, "compile")
        )

    def _compute_forces_compiled(
        self,
        positions: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        if self._compiled_forces_fn is None:
            self._compiled_forces_fn = torch.compile(
                self._compute_forces_from_positions,
                mode=self.compile_mode,
            )
        return self._compiled_forces_fn(positions, present)

    def _compute_forces_from_positions(
        self,
        positions: torch.Tensor,
        present: torch.Tensor | None = None,
    ) -> torch.Tensor:
        samples = self._as_dense(positions)
        n_systems, n_particles, _ = samples.shape
        if present is None:
            present = torch.ones(
                n_systems,
                n_particles,
                dtype=torch.bool,
                device=samples.device,
            )
        if n_particles == 0:
            return samples.new_zeros(n_systems, 0, self.n_spatial_dim)

        diff = self._minimum_image(samples[:, :, None, :] - samples[:, None, :, :])
        distances = torch.linalg.norm(diff, dim=-1)
        off_diag = ~torch.eye(
            n_particles,
            dtype=torch.bool,
            device=samples.device,
        )[None, :, :]
        active_pairs = (
            present[:, :, None]
            & present[:, None, :]
            & off_diag
            & (distances > self.min_distance)
            & (distances < self.cutoff)
        )
        safe_distances = torch.where(
            active_pairs,
            distances.clamp_min(self.min_distance),
            torch.ones_like(distances),
        )

        rm6 = self.rm**6
        rm12 = rm6**2
        inv_r8 = safe_distances.pow(-8)
        inv_r14 = safe_distances.pow(-14)
        pair_force_scale = (
            self.eps
            * self.energy_factor
            * (12.0 * rm12 * inv_r14 - 12.0 * rm6 * inv_r8)
        )
        pair_forces = (
            pair_force_scale[..., None]
            * diff
            * active_pairs.to(samples.dtype)[..., None]
        ).sum(dim=2)

        forces = pair_forces
        if self.oscillator:
            forces = forces - 2.0 * self.oscillator_scale * samples * present[..., None].to(
                samples.dtype
            )
        return forces

    def _as_dense(self, positions: torch.Tensor) -> torch.Tensor:
        if positions.ndim == 3:
            return positions
        if self.n_particles is None:
            raise ValueError(
                "flat positions require n_particles or a graph batch index"
            )
        return positions.reshape(-1, self.n_particles, self.n_spatial_dim)

    def _dense_from_flat(
        self, samples: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dense = self._as_dense(samples)
        present = torch.ones(
            dense.shape[0],
            dense.shape[1],
            dtype=torch.bool,
            device=dense.device,
        )
        return dense, present

    def _pack_batch(
        self, batch: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        positions = batch["positions"]
        graph_index = batch.get("batch")
        if positions.ndim == 3:
            present = batch.get("present")
            if present is None:
                present = torch.ones(
                    positions.shape[0],
                    positions.shape[1],
                    dtype=torch.bool,
                    device=positions.device,
                )
            return positions, present, positions.reshape(-1, self.n_spatial_dim)

        if graph_index is None:
            dense = self._as_dense(positions)
            present = torch.ones(
                dense.shape[0],
                dense.shape[1],
                dtype=torch.bool,
                device=dense.device,
            )
            return dense, present, positions

        num_graphs = batch.get("num_graphs")
        if num_graphs is None:
            num_graphs = int(graph_index.max().item()) + 1 if graph_index.numel() else 0
        if num_graphs < 1:
            empty = positions.new_zeros((0, 0, self.n_spatial_dim))
            present = torch.zeros((0, 0), dtype=torch.bool, device=positions.device)
            return empty, present, positions
        dense, present = to_dense_batch(
            positions,
            graph_index,
            batch_size=int(num_graphs),
        )
        return dense, present, positions

    @staticmethod
    def _unflatten_forces(
        forces_dense: torch.Tensor,
        present: torch.Tensor,
        source_positions: torch.Tensor,
    ) -> torch.Tensor:
        if source_positions.ndim == 3:
            return forces_dense.reshape_as(source_positions)
        return forces_dense[present].reshape_as(source_positions)

    # Hessian methods from the Adjoint Sampling original are unused for now
    # (Flow Sampling needs energy and forces only). Restore from
    # adjoint_sampling/energies/lennard_jones_energy.py if needed:
    # compute_hessian_autograd, compute_hessian, _should_compile_hessian,
    # _compute_hessian_compiled, _compute_hessian_from_positions.

    def to(self, *args, **kwargs):
        module = super().to(*args, **kwargs)
        device = kwargs.get("device", None)
        if device is None and args:
            device = args[0]
        if device is not None:
            self.device = str(device)
        return module


def eval_periodic_lj_energy(
    *,
    box_length: float = _FEASST_BOX,
    cutoff: float = _FEASST_CUTOFF,
    use_lrc: bool = True,
) -> PeriodicLennardJonesEnergy:
    """Reported-U kernel: unclamped core, no force evaluation required."""
    return PeriodicLennardJonesEnergy(
        box_length=box_length,
        cutoff=cutoff,
        use_lrc=use_lrc,
        min_distance=0.0,
        compile_forces=False,
    )
