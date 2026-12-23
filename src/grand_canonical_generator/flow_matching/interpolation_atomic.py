"""nvalchemi-backed port of the flow-matching interpolation.

Parallel to :mod:`grand_canonical_generator.flow_matching.interpolation`, operating on
:class:`~grand_canonical_generator.dataset.core.atomic_data.ChemAtomicData` and friends.

Two structural choices differ from the original (which attaches everything to
PyG ``Data`` objects):

* Per-node / per-edge / per-graph **rate targets** are declared fields on
  :class:`InterpolatedChemAtomicData`, so ``Batch.from_data_list`` batches them
  automatically and keeps them aligned with the interpolated graph.
* The ragged **insertion supervision** (spawn indices, insertion-edge targets)
  does not fit nvalchemi's node/edge/system levels, so it lives in a plain
  :class:`InsertionTargets` dataclass instead of being scattered across ~13 loose
  attributes on the data object.

The interpolation maths and the *order* of random draws are kept identical to
the original so that, under the same seed, the two produce identical results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from grand_canonical_generator.dataset.core.atomic_data import (
    AugmentedChemAtomicData,
    ChemAtomicData,
    LeanAtomic,
    chembatch_from_lean,
    cumulative_node_offsets,
)
from grand_canonical_generator.flow_matching.assignment import (
    canonicalize_coupling,
    partial_optimal_transport_single,
    scaffold_based_assignment_single,
)
from grand_canonical_generator.flow_matching.schedules import (
    FastPowerSchedule,
    KappaSchedule,
    LinearSchedule,
)
from grand_canonical_generator.utils.periodic import minimum_image

if TYPE_CHECKING:
    from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab


class InterpolatedChemAtomicData(AugmentedChemAtomicData):
    """Interpolated state carrying the flow-matching rate targets as fields.

    Node-level: ``lambda_ins``, ``n_ins``, ``lambda_del``, ``lambda_a_sub``,
    ``lambda_c_sub``. Graph-level (shape ``[1]``):
    ``n_ins_missing``, ``n_del_missing``. Registering them means
    ``Batch.from_data_list`` concatenates them per graph in lockstep with the
    graph itself -- no manual alignment needed.
    """

    lambda_ins: torch.Tensor | None = None
    n_ins: torch.Tensor | None = None
    lambda_del: torch.Tensor | None = None
    lambda_a_sub: torch.Tensor | None = None
    lambda_c_sub: torch.Tensor | None = None
    n_ins_missing: torch.Tensor | None = None
    n_del_missing: torch.Tensor | None = None

    _default_node_keys: ClassVar = AugmentedChemAtomicData._default_node_keys | {
        "lambda_ins",
        "n_ins",
        "lambda_del",
        "lambda_a_sub",
        "lambda_c_sub",
    }
    _default_system_keys: ClassVar = AugmentedChemAtomicData._default_system_keys | {
        "n_ins_missing",
        "n_del_missing",
    }


def _cat_offset(tensors: list[torch.Tensor], offsets: list[int]) -> torch.Tensor:
    """Concatenate per-graph index tensors, shifting each by its node offset."""
    return torch.cat([t + off for t, off in zip(tensors, offsets, strict=True)])


def _nearest_insertion_per_node(spawn_node_idx, spawn_dist, num_nodes):
    """Invert the one-to-many ``insertion -> nearest node`` map into a one-to-one
    ``node -> nearest insertion`` assignment.

    For every existing node that is the nearest node of at least one insertion,
    return ``(node_idx, ins_idx)`` where ``ins_idx`` is that node's *single
    closest* assigned insertion. Each node id appears at most once.

    Args:
        spawn_node_idx: ``[N_ins]`` nearest existing node per inserted atom.
        spawn_dist: ``[N_ins]`` distance of each insertion to its nearest node.
        num_nodes: number of existing nodes (size of the scatter target).
    """
    if spawn_node_idx.numel() == 0:
        empty = spawn_node_idx.new_empty((0,))
        return empty, empty.clone()

    # Order insertions by ascending distance; the earliest occurrence of a node
    # id in that order is its nearest insertion. A stable sort makes ties (which
    # are measure-zero for continuous coordinates anyway) deterministic.
    order = torch.argsort(spawn_dist, stable=True)
    nodes_in_order = spawn_node_idx[order]
    ranks = torch.arange(nodes_in_order.numel(), device=spawn_node_idx.device)

    sentinel = nodes_in_order.numel()
    earliest = torch.full(
        (num_nodes,), sentinel, dtype=torch.long, device=spawn_node_idx.device
    )
    earliest.scatter_reduce_(
        0, nodes_in_order, ranks, reduce="amin", include_self=True
    )

    has_ins = earliest < sentinel
    nearest_node_idx = torch.nonzero(has_ins, as_tuple=False).squeeze(1)
    nearest_ins_idx = order[earliest[nearest_node_idx]]
    return nearest_node_idx, nearest_ins_idx


@dataclass
class InsertionTargets:
    """Supervision for the atoms a model must insert, for one graph or a batch.

    ``positions`` / ``atom_types`` / ``charge_types`` are the future-inserted
    atoms. ``spawn_node_idx`` maps each inserted atom to the existing node it is
    spawned from (in ``mol_t``) -- a one-to-many ``insertion -> nearest node``
    map used by the insertion-location head.

    ``nearest_node_idx`` / ``nearest_ins_idx`` are the *inverse*, one-to-one
    ``node -> nearest insertion`` assignment used by the unimodal insertion head:
    for each existing node that spawns at least one insertion, ``nearest_node_idx``
    holds the node (in ``mol_t``) and ``nearest_ins_idx`` the single nearest
    pending insertion assigned to it (indexing these inserted atoms). Each node
    appears at most once, so the unimodal head has exactly one target per node.
    """

    positions: torch.Tensor
    atom_types: torch.Tensor
    charge_types: torch.Tensor
    spawn_node_idx: torch.Tensor
    nearest_node_idx: torch.Tensor
    nearest_ins_idx: torch.Tensor

    @property
    def num_nodes(self) -> int:
        """Number of future-inserted atoms."""
        return int(self.positions.shape[0])

    @staticmethod
    def empty(
        positions, atom_types, charge_types, device
    ) -> InsertionTargets:
        """An insertion target with inserted atoms but no supervised bonds."""
        e = torch.empty((0,), device=device, dtype=torch.long)
        return InsertionTargets(
            positions=positions,
            atom_types=atom_types,
            charge_types=charge_types,
            spawn_node_idx=e.clone(),
            nearest_node_idx=e.clone(),
            nearest_ins_idx=e.clone(),
        )

    @staticmethod
    def batch(
        items: list[InsertionTargets],
        mol_t_offsets: list[int],
        ins_offsets: list[int],
    ) -> InsertionTargets:
        """Concatenate per-graph insertion targets, offsetting index tensors.

        ``mol_t_offsets[b]`` / ``ins_offsets[b]`` are the cumulative node counts of
        the batched interpolated graph and batched insertion atoms for graph ``b``.
        """
        return InsertionTargets(
            positions=torch.cat([it.positions for it in items]),
            atom_types=torch.cat([it.atom_types for it in items]),
            charge_types=torch.cat([it.charge_types for it in items]),
            spawn_node_idx=_cat_offset(
                [it.spawn_node_idx for it in items], mol_t_offsets
            ),
            nearest_node_idx=_cat_offset(
                [it.nearest_node_idx for it in items], mol_t_offsets
            ),
            nearest_ins_idx=_cat_offset(
                [it.nearest_ins_idx for it in items], ins_offsets
            ),
        )


class Interpolator:
    """Flow-matching interpolator operating on :class:`ChemAtomicData`."""

    def __init__(
        self,
        vocab: Vocab,
        distributions: Distributions,
        n_atoms_strategy="flexible",
        optimal_transport="equivariant_ot",
        move_noise_scale=0.2,
        move_noise_schedule="quadratic_peak",
        move_noise_peak_time: float = 0.25,
        move_noise_rise_power: float = 2.0,
        move_velocity_parameterization="pathwise",
        move_velocity_denoiser_remaining_floor: float = 1e-2,
        ins_noise_scale=0.25,
        ins_schedule: KappaSchedule | None = None,
        del_schedule: KappaSchedule | None = None,
        sub_schedule: KappaSchedule | None = None,
        c_move=1.0,
        c_sub=0.0,
        c_ins=1e6,
        c_del=1e6,
        pre_align_iters: int = 0,
        remove_center_of_mass: bool = False,
    ):
        self.vocab = vocab
        self.distributions = distributions
        self.n_atoms_strategy = n_atoms_strategy
        self.optimal_transport = canonicalize_coupling(optimal_transport)
        self.remove_center_of_mass = bool(remove_center_of_mass)
        self.move_noise_scale = move_noise_scale
        valid_move_noise_schedules = {
            "brownian_bridge",
            "constant",
            "frontloaded_peak",
            "quadratic_peak",
        }
        if move_noise_schedule not in valid_move_noise_schedules:
            raise ValueError(
                "move_noise_schedule must be one of "
                f"{sorted(valid_move_noise_schedules)}"
            )
        self.move_noise_schedule = move_noise_schedule
        if not 0.0 < move_noise_peak_time < 0.5:
            raise ValueError(
                "move_noise_peak_time must lie in (0, 0.5), got "
                f"{move_noise_peak_time}"
            )
        if move_noise_rise_power < 1.0:
            raise ValueError(
                "move_noise_rise_power must be at least 1, got "
                f"{move_noise_rise_power}"
            )
        self.move_noise_peak_time = float(move_noise_peak_time)
        self.move_noise_rise_power = float(move_noise_rise_power)
        valid_move_velocity_parameterizations = {"pathwise", "denoiser"}
        if move_velocity_parameterization not in valid_move_velocity_parameterizations:
            raise ValueError(
                "move_velocity_parameterization must be one of "
                f"{sorted(valid_move_velocity_parameterizations)}"
            )
        self.move_velocity_parameterization = move_velocity_parameterization
        if not 0.0 < move_velocity_denoiser_remaining_floor <= 1.0:
            raise ValueError(
                "move_velocity_denoiser_remaining_floor must lie in (0, 1], got "
                f"{move_velocity_denoiser_remaining_floor}"
            )
        self.move_velocity_denoiser_remaining_floor = float(
            move_velocity_denoiser_remaining_floor
        )
        self.ins_noise_scale = ins_noise_scale

        self.del_schedule = del_schedule or FastPowerSchedule(beta=2.5)
        self.ins_schedule = ins_schedule or FastPowerSchedule(beta=2.5)
        self.sub_schedule = sub_schedule or LinearSchedule()

        # OT matching. The ground cost is *always* the squared-Euclidean (W2)
        # distance, so the permutation, the Kabsch alignment and the FM path all
        # minimize the same energy. The move cost is counted in ANGSTROM: c_move
        # multiplies the squared move distance in A^2. Positions are stored
        # normalized (÷ coordinate_std), so we fold coordinate_std^2 into c_move
        # here; c_ins / c_del / c_sub are then plain A^2 costs, directly
        # comparable and set straight from the config. The defaults
        # (c_ins=c_del=1e6, c_sub=0) heavily penalize insertion/deletion, so
        # overlapping atoms are always *moved* rather than del+ins'd.
        # pre_align_iters runs the equivariant-OT inner loop (Hungarian+Kabsch)
        # before the class-aware assignment.
        self.pre_align_iters = int(pre_align_iters)
        self.periodic_box_size = getattr(distributions, "periodic_box_size", None)
        self.prior_box_size = getattr(distributions, "prior_box_size", None)

        cstd = getattr(distributions, "coordinate_std", None)
        cstd = float(cstd) if cstd is not None else 1.0
        self.c_move = c_move * cstd * cstd  # squared: normalized -> A^2 move cost
        self.c_sub = c_sub
        self.c_ins = c_ins
        self.c_del = c_del

        self._cat_atom = torch.distributions.Categorical(
            probs=distributions.atom_type_distribution
        )
        self._cat_charge = torch.distributions.Categorical(
            probs=distributions.charge_type_distribution
        )

    # -- elementary interpolation (identical to the original) -----------------
    def interpolate_continuous(self, x0, x1, t):
        """Linear interpolation between continuous tensors at time ``t``."""
        return x0 * (1 - t) + x1 * t

    def interpolate_continuous_bridge(self, x0, x1, t):
        """Interpolate with a smooth Gaussian bridge and its velocity target.

        ``quadratic_peak`` uses ``4 t (1-t)``. ``brownian_bridge`` uses
        ``2 sqrt(t(1-t))``. Both vanish at the endpoints and make
        ``move_noise_scale`` the peak standard deviation.

        ``frontloaded_peak`` uses a normalized beta-shaped bridge. Its
        configurable peak occurs before ``t=1/2`` and it vanishes at both
        endpoints. ``move_noise_rise_power`` controls its early-time rise.

        ``constant`` uses the original Morph bridge, with
        ``gamma(t) = move_noise_scale``. It does not preserve either endpoint.
        Pair it with ``move_velocity_parameterization=denoiser`` to recover
        Morph's clean-endpoint regression target.

        Two velocity targets are available. ``pathwise`` returns the exact time
        derivative of the sampled path, ``x1 - x0 + gamma'(t) noise``. It is the
        marginal-preserving choice for deterministic ODE sampling, but for
        ``t < 1/2`` the schedules above have ``gamma' > 0``, so the target on a
        state whose contact the noise created still points inward.

        ``denoiser`` returns ``(x1 - x_t) / (1 - t) = x1 - x0 - gamma/(1-t) noise``,
        the target used by adjoint sampling's bridge-matching pretraining. Its
        noise coefficient is negative at every ``t``, so a noise-created contact
        is always supervised toward the separated endpoint. This is a different
        field, not a lower-variance form of the same one: the two targets differ
        by ``(gamma' + gamma/(1-t)) noise``, which is zero-mean given
        ``(x0, x1, t)`` but not given ``x_t``. Under ODE sampling the terminal
        marginal is therefore only approximate, and importance weights must
        absorb the residue.
        """
        noise = torch.randn_like(x0)
        if self.move_noise_schedule == "quadratic_peak":
            gamma = 4.0 * self.move_noise_scale * t * (1.0 - t)
            gamma_prime = 4.0 * self.move_noise_scale * (1.0 - 2.0 * t)
        elif self.move_noise_schedule == "brownian_bridge":
            t_var = t * (1.0 - t)
            gamma = 2.0 * self.move_noise_scale * torch.sqrt(t_var)
            safe_t_var = t_var.clamp_min(torch.finfo(t.dtype).tiny)
            gamma_prime = (
                self.move_noise_scale
                * (1.0 - 2.0 * t)
                / torch.sqrt(safe_t_var)
            )
        elif self.move_noise_schedule == "frontloaded_peak":
            peak = self.move_noise_peak_time
            alpha = self.move_noise_rise_power
            beta = alpha * (1.0 - peak) / peak
            normalization = peak**alpha * (1.0 - peak) ** beta
            one_minus_t = 1.0 - t
            shape = t.pow(alpha) * one_minus_t.pow(beta)
            shape_prime = (
                alpha * t.pow(alpha - 1.0) * one_minus_t.pow(beta)
                - beta * t.pow(alpha) * one_minus_t.pow(beta - 1.0)
            )
            scale = self.move_noise_scale / normalization
            gamma = scale * shape
            gamma_prime = scale * shape_prime
        else:
            gamma = self.move_noise_scale
            gamma_prime = torch.zeros_like(t)
        x_t = self.interpolate_continuous(x0, x1, t) + gamma * noise
        if self.move_velocity_parameterization == "denoiser":
            velocity = x1 - x0 - self._gamma_over_remaining(t) * noise
        else:
            velocity = x1 - x0 + gamma_prime * noise
        return x_t, velocity

    def _needs_move_velocity_target(self) -> bool:
        """Whether training needs the explicit sampled-path velocity.

        Morph's constant-noise denoiser predicts the clean endpoint directly.
        Omitting the velocity field sends that case through the exact endpoint
        target in endpoint mode and the equivalent denoiser target in velocity
        mode.
        """
        return self.move_noise_scale > 0.0 and not (
            self.move_noise_schedule == "constant"
            and self.move_velocity_parameterization == "denoiser"
        )

    def interpolate_single_fixed_n(
        self,
        sample_data: ChemAtomicData,
        target_data: ChemAtomicData,
        t_scalar: float,
    ) -> tuple[LeanAtomic, LeanAtomic]:
        r"""Fixed-N geometry interpolant: matching, \(x_t\), and the position target.

        This path does not build insert/delete/substitute rate fields or
        insertion-supervision tables.
        """
        if int(sample_data.num_nodes) != int(target_data.num_nodes):
            raise RuntimeError(
                "fixed-N interpolation requires equal source and target counts, "
                f"got {int(sample_data.num_nodes)} and {int(target_data.num_nodes)}"
            )
        device = sample_data.positions.device
        t_i = torch.tensor(t_scalar, device=device, dtype=sample_data.positions.dtype)
        if int(sample_data.num_nodes) == 0:
            interp_state = LeanAtomic(
                positions=sample_data.positions.clone(),
                atom_types=sample_data.atom_types.clone(),
                charge_types=sample_data.charge_types.clone(),
            )
            target_state = LeanAtomic(
                positions=target_data.positions.clone(),
                atom_types=target_data.atom_types.clone(),
                charge_types=target_data.charge_types.clone(),
            )
            move_velocity_target = sample_data.positions.new_zeros((0, 3))
        else:
            sample, target = partial_optimal_transport_single(
                sample_data,
                target_data,
                c_move=self.c_move,
                c_sub=self.c_sub,
                c_ins=self.c_ins,
                c_del=self.c_del,
                optimal_transport=self.optimal_transport,
                squared=True,
                pre_align_iters=self.pre_align_iters,
                periodic_box_size=self.periodic_box_size,
            )
            for graph, name in ((sample, "source"), (target, "target")):
                auxiliary = getattr(graph, "is_auxiliary", None)
                if auxiliary is not None and bool(auxiliary.any()):
                    raise RuntimeError(
                        "fixed-N interpolation produced auxiliary "
                        f"{name} nodes; use the transdimensional interpolant"
                    )
            x_t, move_velocity_target = self.interpolate_continuous_bridge(
                sample.positions, target.positions, t_i
            )
            interp_state = LeanAtomic(
                positions=x_t,
                atom_types=sample.atom_types.clone(),
                charge_types=sample.charge_types.clone(),
            )
            target_state = LeanAtomic(
                positions=target.positions.clone(),
                atom_types=target.atom_types.clone(),
                charge_types=target.charge_types.clone(),
            )

        if (
            self.remove_center_of_mass
            or self.periodic_box_size is None
            and self.prior_box_size is None
        ):
            if interp_state.num_nodes > 0:
                x_mean = interp_state.positions.mean(dim=0)
                interp_state.positions = interp_state.positions - x_mean
                if move_velocity_target.shape[0] > 0:
                    move_velocity_target = (
                        move_velocity_target - move_velocity_target.mean(dim=0)
                    )
                target_state.positions = (
                    target_state.positions - target_state.positions.mean(dim=0)
                )
        if self._needs_move_velocity_target():
            interp_state.extra["move_velocity_target"] = move_velocity_target

        sample_lattice = getattr(sample_data, "lattice", None)
        target_lattice = getattr(target_data, "lattice", None)
        if sample_lattice is not None and target_lattice is not None:
            interp_state.extra["lattice"] = self.interpolate_continuous(
                sample_lattice, target_lattice, t_i
            )
            target_state.extra["lattice"] = target_lattice.clone()
        return interp_state, target_state

    def _gamma_over_remaining(self, t):
        """Return ``gamma(t) / (1 - t)`` for the active bridge schedule.

        ``quadratic_peak`` cancels the pole exactly, so no floor is needed there.
        The other schedules diverge as ``t -> 1`` and use the floor.
        """
        if self.move_noise_schedule == "quadratic_peak":
            return 4.0 * self.move_noise_scale * t
        remaining = (1.0 - t).clamp_min(self.move_velocity_denoiser_remaining_floor)
        if self.move_noise_schedule == "constant":
            return self.move_noise_scale / remaining
        return (
            2.0
            * self.move_noise_scale
            * torch.sqrt((t * (1.0 - t)).clamp_min(0.0))
            / remaining
        )

    def interpolate_discrete(self, y0_idx, y1_idx, t):
        """Bernoulli interpolation of class indices: keep ``y0`` w.p. ``1 - t``."""
        n = y0_idx.shape[0]
        mask = (torch.rand(n, device=t.device) > t).view(n)  # True = keep from y0
        yt_idx = y1_idx.clone()
        yt_idx[mask] = y0_idx[mask]
        return yt_idx

    def interpolate_single(
        self,
        sample_data: ChemAtomicData,
        target_data: ChemAtomicData,
        t_scalar: float,
        scaffold_pairs: list[tuple[int, int]] | None = None,
        scaffold_substituents: tuple | None = None,
    ) -> tuple[InterpolatedChemAtomicData, ChemAtomicData, InsertionTargets]:
        """Per-sample interpolation (OT alignment + interpolation + rate targets)."""
        device = sample_data.positions.device
        t_i = torch.tensor(t_scalar, device=device)

        # ===== 1. OT alignment =====
        if scaffold_pairs:
            src_subs = tgt_subs = None
            if scaffold_substituents is not None:
                src_subs, tgt_subs = scaffold_substituents
            sample, target = scaffold_based_assignment_single(
                sample_data, target_data, scaffold_pairs=scaffold_pairs,
                src_subs=src_subs, tgt_subs=tgt_subs,
                c_move=self.c_move, c_sub=self.c_sub, c_ins=self.c_ins,
                c_del=self.c_del, optimal_transport=self.optimal_transport,
                squared=True,
            )
        else:
            sample, target = partial_optimal_transport_single(
                sample_data, target_data,
                c_move=self.c_move, c_sub=self.c_sub, c_ins=self.c_ins,
                c_del=self.c_del, optimal_transport=self.optimal_transport,
                squared=True, pre_align_iters=self.pre_align_iters,
                periodic_box_size=self.periodic_box_size,
            )

        n = sample.num_nodes
        xs, as_, cs = (
            sample.positions.clone(),
            sample.atom_types.clone(),
            sample.charge_types.clone(),
        )
        xt, at, ct = (
            target.positions.clone(),
            target.atom_types.clone(),
            target.charge_types.clone(),
        )
        is_aux_s = sample.is_auxiliary
        is_aux_t = target.is_auxiliary

        # ===== 2. Masks =====
        is_sub = ((~is_aux_s) & (~is_aux_t)).squeeze(-1)
        is_del = ((~is_aux_s) & (is_aux_t)).squeeze(-1)
        is_ins = ((is_aux_s) & (~is_aux_t)).squeeze(-1)

        inst_rate_sub = self.sub_schedule.rate(t_i)

        tau_del = torch.rand(n, 1, device=device)
        t_del = self.del_schedule.kappa_t(t_i)
        inst_rate_del = self.del_schedule.rate(t_i)

        tau_ins = torch.rand(n, 1, device=device)
        t_ins = self.ins_schedule.kappa_t(t_i)
        inst_rate_ins = self.ins_schedule.rate(t_i)

        mask_keep_sub = is_sub
        mask_keep_del = is_del & (t_del < tau_del).squeeze(-1)
        mask_keep_ins = is_ins & (t_ins > tau_ins).squeeze(-1)
        mask_future_ins = is_ins & (t_ins <= tau_ins).squeeze(-1)
        mask_exists = mask_keep_sub | mask_keep_del | mask_keep_ins

        # A. Deletions freeze at source
        if mask_keep_del.any():
            xt[mask_keep_del] = xs[mask_keep_del]
            at[mask_keep_del] = as_[mask_keep_del]
            ct[mask_keep_del] = cs[mask_keep_del]

        # B. Insertions jump to target with noise
        if mask_keep_ins.any():
            n_ins = int(mask_keep_ins.sum())
            xs[mask_keep_ins] = (
                xt[mask_keep_ins]
                + torch.randn(n_ins, xs.shape[-1], device=device) * self.ins_noise_scale
            )
            as_[mask_keep_ins] = self._cat_atom.sample((n_ins,)).to(device)
            cs[mask_keep_ins] = self._cat_charge.sample((n_ins,)).to(device)

        # C. Interpolate positions and node attributes.
        t_kappa = self.sub_schedule.kappa_t(t_i)

        x_t, move_velocity_target = self.interpolate_continuous_bridge(
            xs, xt, t_i
        )
        a_t = self.interpolate_discrete(as_, at, t_kappa)
        c_t = self.interpolate_discrete(cs, ct, t_kappa)

        # Build the full-N graphs, then filter to existing nodes -- all lean
        # (no pydantic) until the single conversion at the return below.
        interp_full = LeanAtomic(
            positions=x_t,
            atom_types=a_t,
            charge_types=c_t,
            is_auxiliary=is_aux_s | is_aux_t,
        )
        target_full = LeanAtomic(
            positions=xt,
            atom_types=at,
            charge_types=ct,
        )

        interp_state = interp_full.filter_nodes(mask_exists)
        target_state = target_full.filter_nodes(mask_exists)
        move_velocity_target = move_velocity_target[mask_exists]
        future_ins_nodes = target_full.filter_nodes(mask_future_ins)

        # F. Spawn logic + insertion supervision (local indices)
        ins_targets = self._build_insertion_targets(
            interp_state,
            future_ins_nodes,
            device,
        )

        # When the physical state is empty, ordinary node-parented insertion
        # supervision has no spawn node. The only allowed jump is 0 -> 1, but
        # its generator rate is the sum of the independent clocks of *all*
        # pending target particles. Therefore the Poisson-rate target is the
        # pending count, not merely an indicator that some insertion remains.
        reservoir_n_ins = (
            float(future_ins_nodes.num_nodes)
            if interp_state.num_nodes == 0
            else 0.0
        )
        interp_state.extra["reservoir_n_ins"] = torch.tensor(
            [reservoir_n_ins], device=device
        )

        # G. Rate targets (attach via __dict__ -- lengths are already consistent)
        num_interp_nodes = interp_state.num_nodes
        ins_counts = torch.zeros(num_interp_nodes, device=device)
        if ins_targets.spawn_node_idx.numel() > 0:
            ins_counts.index_add_(
                0,
                ins_targets.spawn_node_idx,
                torch.ones(ins_targets.spawn_node_idx.shape[0], device=device),
            )

        node_del_rate_target = torch.zeros((n,), device=device)
        node_del_rate_target[mask_keep_del] = inst_rate_del

        interp_state.extra["lambda_ins"] = ins_counts * inst_rate_ins
        interp_state.extra["n_ins"] = ins_counts
        interp_state.extra["lambda_del"] = node_del_rate_target[mask_exists]
        interp_state.extra["lambda_a_sub"] = (
            interp_state.atom_types != target_state.atom_types
        ).int() * inst_rate_sub
        interp_state.extra["lambda_c_sub"] = (
            interp_state.charge_types != target_state.charge_types
        ).int() * inst_rate_sub
        interp_state.extra["n_ins_missing"] = mask_future_ins.sum().float().reshape(1)
        interp_state.extra["n_del_missing"] = mask_keep_del.sum().float().reshape(1)

        # H. Coordinate gauge. Free molecules use the usual zero-CoM gauge.
        # Finite-box fluids retain absolute coordinates whether or not the
        # geometry is periodic; removing their CoM destroys the one-body law.
        if (
            interp_state.num_nodes > 0
            and (
                self.remove_center_of_mass
                or self.periodic_box_size is None
                and self.prior_box_size is None
            )
        ):
            x_mean = interp_state.positions.mean(dim=0)
            interp_state.positions = interp_state.positions - x_mean
            if move_velocity_target.shape[0] > 0:
                move_velocity_target = (
                    move_velocity_target - move_velocity_target.mean(dim=0)
                )
            if ins_targets.num_nodes > 0:
                ins_targets.positions = ins_targets.positions - x_mean
            target_state.positions = (
                target_state.positions - target_state.positions.mean(dim=0)
            )

        # Pathwise bridges need their sampled derivative as supervision.
        # Morph's constant-noise denoiser instead uses the clean endpoint.
        if self._needs_move_velocity_target():
            interp_state.extra["move_velocity_target"] = move_velocity_target

        # I. Lattice (periodic materials) -- graph-level, interpolate linearly.
        sample_lattice = getattr(sample_data, "lattice", None)
        target_lattice = getattr(target_data, "lattice", None)
        if sample_lattice is not None and target_lattice is not None:
            interp_state.extra["lattice"] = self.interpolate_continuous(
                sample_lattice, target_lattice, t_i
            )
            target_state.extra["lattice"] = target_lattice.clone()

        # Fully lean per-sample: no pydantic object here. The collate builds the
        # batched ChemBatch directly (chembatch_from_lean), so the *only* pydantic
        # object created is the one the model consumes.
        return interp_state, target_state, ins_targets

    def _build_insertion_targets(
        self,
        interp_state,
        future_ins_nodes,
        device,
    ) -> InsertionTargets:
        """Assign each future insertion to its nearest current node."""
        num_interp = interp_state.num_nodes
        num_inserted = future_ins_nodes.num_nodes
        pos = future_ins_nodes.positions
        atoms = future_ins_nodes.atom_types
        charges = future_ins_nodes.charge_types

        if num_inserted == 0 or num_interp == 0:
            return InsertionTargets.empty(pos, atoms, charges, device)

        # Each inserted atom is spawned from its nearest existing atom (the
        # one-to-many map used by the GMM head + insertion-edge supervision).
        if self.periodic_box_size is None:
            dist_to_interp = torch.cdist(pos, interp_state.positions)
        else:
            delta = pos[:, None, :] - interp_state.positions[None, :, :]
            delta = minimum_image(delta, self.periodic_box_size)
            dist_to_interp = torch.linalg.vector_norm(delta, dim=-1)
        spawn_node_idx = dist_to_interp.argmin(dim=1)
        # One-to-one inverse: each spawn node's single nearest insertion (used by
        # the unimodal insertion head).
        spawn_dist = dist_to_interp.gather(
            1, spawn_node_idx.unsqueeze(1)
        ).squeeze(1)
        nearest_node_idx, nearest_ins_idx = _nearest_insertion_per_node(
            spawn_node_idx, spawn_dist, num_interp
        )

        return InsertionTargets(
            positions=pos,
            atom_types=atoms,
            charge_types=charges,
            spawn_node_idx=spawn_node_idx,
            nearest_node_idx=nearest_node_idx,
            nearest_ins_idx=nearest_ins_idx,
        )

    def interpolate_batch(self, samples_batched, targets_batched, t: torch.Tensor):
        """Batch interpolation delegating to :meth:`interpolate_single` per pair.

        Returns ``(mol_t, mol_1, ins_targets)`` where ``mol_t`` / ``mol_1`` are
        nvalchemi ``Batch`` objects and ``ins_targets`` is a batched
        :class:`InsertionTargets`.
        """
        interp_list = []
        target_list = []
        ins_list = []
        for b in range(len(t)):
            interp_state, target_state, ins_targets = self.interpolate_single(
                samples_batched[b], targets_batched[b], t[b].item()
            )
            interp_list.append(interp_state)
            target_list.append(target_state)
            ins_list.append(ins_targets)

        mol_t = chembatch_from_lean(
            interp_list,
            node_extra_keys=MOL_T_NODE_EXTRA_KEYS,
            system_extra_keys=MOL_T_SYSTEM_EXTRA_KEYS,
        )
        mol_1 = chembatch_from_lean(
            target_list, system_extra_keys=MOL_1_SYSTEM_EXTRA_KEYS
        )
        mol_t_offsets = cumulative_node_offsets(interp_list)
        ins_offsets = cumulative_node_offsets(ins_list)
        ins_targets = InsertionTargets.batch(ins_list, mol_t_offsets, ins_offsets)
        return mol_t, mol_1, ins_targets


# ----------------------------------------------------------------------
# Insertion-target flattening for the training collate / model
# ----------------------------------------------------------------------
# The interpolation feeds the training collate / model a flat ``ChemAtomicData``
# carrying the rate and insertion-metadata attributes. Indices stay LOCAL;
# train_collate_fn applies the per-graph offsets (mirroring InsertionTargets.batch).
#: Insertion-supervision attributes carried (loose) on the ins_targets graph.
#: The collate offsets the first two groups (into the batched mol_t / ins_targets
#: node spaces) and concatenates all of them; the model reads them by name.
INSERTION_MOL_T_INDEX_FIELDS = (
    "spawn_node_idx",
    "nearest_node_idx",
)
INSERTION_INS_INDEX_FIELDS = (
    "nearest_ins_idx",
)
INSERTION_FIELDS = (
    *INSERTION_MOL_T_INDEX_FIELDS,
    *INSERTION_INS_INDEX_FIELDS,
)

# Level routing for the lean collate (chembatch_from_lean), mirroring the
# InterpolatedChemAtomicData node/edge/system field registration.
MOL_T_NODE_EXTRA_KEYS = (
    "is_auxiliary", "lambda_ins", "n_ins", "lambda_del", "lambda_a_sub", "lambda_c_sub",
    "move_velocity_target",
    # Include optional node conditioning only when every graph carries the key.
    "scaffold_mask", "fragment_mask", "linker_mask", "anchors",
)
MOL_T_SYSTEM_EXTRA_KEYS = (
    "n_ins_missing", "n_del_missing", "reservoir_n_ins", "lattice",
    "y", "target_props", "qed", "logp", "chemical_potential",
    "state_condition", "pressure_bar", "temperature_K",
    # graph-level conditioning
)
MOL_1_SYSTEM_EXTRA_KEYS = (
    "lattice", "chemical_potential", "state_condition", "pressure_bar",
    "temperature_K",
)
FACTORIZED_MOL_T_NODE_EXTRA_KEYS = (
    "move_velocity_target",
    "scaffold_mask", "fragment_mask", "linker_mask", "anchors",
)
FACTORIZED_MOL_T_SYSTEM_EXTRA_KEYS = MOL_1_SYSTEM_EXTRA_KEYS + (
    "y", "target_props", "qed", "logp",
)


def insertion_targets_to_chem_atomic(ins: InsertionTargets) -> LeanAtomic:
    """Flat :class:`LeanAtomic` view of the insertion targets.

    The inserted atoms' positions / atom- / charge-types batch as node-level
    fields; the insertion-supervision indices (:data:`INSERTION_FIELDS`) ride in
    ``extra`` and the collate offsets / concatenates them. No pydantic object.
    """
    g = LeanAtomic(
        positions=ins.positions,
        atom_types=ins.atom_types,
        charge_types=ins.charge_types,
    )
    g.extra.update(
        spawn_node_idx=ins.spawn_node_idx,
        nearest_node_idx=ins.nearest_node_idx,
        nearest_ins_idx=ins.nearest_ins_idx,
    )
    return g
