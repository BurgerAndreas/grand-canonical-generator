"""nvalchemi-backed port of the Euler rate integrator.

Parallel to :mod:`grand_canonical_generator.flow_matching.integration`. The Euler / rate / sampling
maths is data-structure-agnostic and is kept verbatim (same operations, same
random-draw order); only the data-layer touchpoints differ:

* ``mol_t.unpack()``      -> :func:`~grand_canonical_generator.dataset.core.atomic_data.batch_unpack`
* ``MoleculeBatch(...)``  -> :func:`~grand_canonical_generator.dataset.core.atomic_data.batch_from_flat`
* deletion / insertion via the ported ``filter_nodes`` / ``join_with_atoms``.
"""

from __future__ import annotations
import itertools
import math
from typing import TYPE_CHECKING
import torch
import torch.nn.functional as F
from scipy.stats import beta as scipy_beta
from grand_canonical_generator.dataset.core.atomic_data import (
    batch_from_flat,
    batch_unpack,
    filter_nodes,
)
from grand_canonical_generator.dataset.core.insertion_data import (
    InsertedAtoms,
    join_with_atoms,
)
from grand_canonical_generator.flow_matching.insertion_cfm_sequential import (
    extend_with_zero_feature_siblings,
    random_within_graph_ranks,
)
from grand_canonical_generator.flow_matching.schedules import (
    FastPowerSchedule,
    KappaSchedule,
    LinearSchedule,
)
from grand_canonical_generator.model.insertion_naming import (
    GRAPH,
    PARENT_FREE_HEAD_MODES,
    get_insertion_param,
    resolve_head_mode,
    resolve_intensity_mode,
)
from grand_canonical_generator.model.layers.gmm import sample_from_typed_gmm
from grand_canonical_generator.utils.periodic import minimum_image, wrap_centered

if TYPE_CHECKING:
    from nvalchemi.data import Batch
    from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab


def _system_property(batch, key):
    """Read a graph-level property off a nvalchemi batch (``None`` if absent)."""
    return batch[key] if key in batch else None


_ERR_CARRY_KEYS = (
    "err_node_tokens",
    "err_node_atom_idx",
    "err_graph_tokens",
    "err_graph_batch",
)
_IJD_LOGIT_CLAMP = 40.0


def _sanitize_ijd_logits(logits: torch.Tensor) -> torch.Tensor:
    """Replace non-finite IJD scores and clamp before softmax / Categorical."""
    clean = torch.nan_to_num(
        logits.float(), nan=0.0, posinf=_IJD_LOGIT_CLAMP, neginf=-_IJD_LOGIT_CLAMP
    )
    return clean.clamp(-_IJD_LOGIT_CLAMP, _IJD_LOGIT_CLAMP)


def _sample_index_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Sample one index per row from logits via the log-sum-exp Categorical path.

    Prefer this over ``softmax`` + ``multinomial``: it stays in log-space longer
    and survives non-finite rows after sanitization. True ``-inf`` support masks
    are preserved so rejected candidates stay rejected.
    """
    neg_inf_mask = torch.isneginf(logits)
    safe = _sanitize_ijd_logits(logits)
    if neg_inf_mask.any():
        safe = safe.masked_fill(neg_inf_mask, float("-inf"))
        all_masked = torch.isneginf(safe).all(dim=-1)
        if all_masked.any():
            safe = safe.clone()
            safe[all_masked] = 0.0
    return torch.distributions.Categorical(logits=safe).sample().unsqueeze(-1)


class RateIntegrator:
    """Integrate coordinates and configured discrete edits on atomic graph batches.

    Fixed-particle-number models update coordinates without insertion or deletion.
    Variable-particle-number models also sample the configured edit events.
    Learned insertion quantities are intensities. Schedule rates describe
    the interpolation hazard ``r(t) = kappa_dot(t) / (1 - kappa(t))``.

    ``EXPECTS_ATOMIC_BATCH`` selects atomic graph batches at the sampling boundary.
    """

    EXPECTS_ATOMIC_BATCH = True

    def __init__(
        self,
        vocab: Vocab,
        distributions: Distributions,
        insertion_params,
        n_atoms_strategy="flexible",
        num_integration_steps=100,
        time_strategy="log",
        time_beta_alpha: float = 2.0,
        time_beta_beta: float = 1.0,
        ins_noise_scale=0.25,
        renoise_insertions: bool = True,
        use_minimum_image_position_update: bool | None = None,
        position_flow_mode: str = "learned",
        position_parameterization: str = "endpoint",
        insertion_schedule_integration: str = "analytic_schedule_factor",
        graph_insertion_event_model: str = "bernoulli",
        del_schedule: KappaSchedule | None = None,
        ins_schedule: KappaSchedule | None = None,
        sub_schedule: KappaSchedule | None = None,
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.vocab = vocab
        self.distributions = distributions
        self.insertion_params = insertion_params
        self.ins_head_mode = resolve_head_mode(insertion_params, default="gmm")
        self.insertion_intensity_mode = resolve_intensity_mode(
            insertion_params, default="per_node"
        )
        self.graph_intensity_parameterization = (
            insertion_params.get("graph_intensity_parameterization", "pending_count")
            if hasattr(insertion_params, "get")
            else getattr(
                insertion_params, "graph_intensity_parameterization", "pending_count"
            )
        )
        if self.graph_intensity_parameterization not in {
            "pending_count",
            "schedule_time_base_intensity",
        }:
            raise ValueError(
                "graph_intensity_parameterization must be 'pending_count' or 'schedule_time_base_intensity'"
            )
        if (
            self.graph_intensity_parameterization == "schedule_time_base_intensity"
            and self.insertion_intensity_mode != GRAPH
        ):
            raise ValueError(
                "schedule_time_base_intensity requires insertion_intensity_mode='graph'"
            )
        if (
            self.insertion_intensity_mode == GRAPH
            and self.ins_head_mode not in PARENT_FREE_HEAD_MODES
        ):
            raise ValueError(
                "graph insertion intensities require a parent-free coordinate head_mode ('insertion_cfm', 'cell_density', or 'candidate_scoring')"
            )
        self.candidate_scoring_num_candidates = int(
            get_insertion_param(
                insertion_params, "candidate_scoring_num_candidates", 256
            )
        )
        if self.candidate_scoring_num_candidates < 2:
            raise ValueError("candidate_scoring_num_candidates must be at least two")
        self.candidate_scoring_temperature = float(
            get_insertion_param(insertion_params, "candidate_scoring_temperature", 1.0)
        )
        if self.candidate_scoring_temperature <= 0.0:
            raise ValueError("candidate_scoring_temperature must be positive")
        self.coordinate_num_steps = int(
            insertion_params.get("coordinate_num_steps", 8)
            if hasattr(insertion_params, "get")
            else getattr(insertion_params, "coordinate_num_steps", 8)
        )
        if self.coordinate_num_steps < 1:
            raise ValueError("coordinate_num_steps must be positive")
        self.coordinate_flow_mode = (
            insertion_params.get("coordinate_flow_mode", "learned")
            if hasattr(insertion_params, "get")
            else getattr(insertion_params, "coordinate_flow_mode", "learned")
        )
        if self.coordinate_flow_mode not in {"learned", "uniform"}:
            raise ValueError("coordinate_flow_mode must be 'learned' or 'uniform'")
        self.coordinate_parametrization = (
            insertion_params.get("coordinate_parametrization", "velocity")
            if hasattr(insertion_params, "get")
            else getattr(insertion_params, "coordinate_parametrization", "velocity")
        )
        if self.coordinate_parametrization not in {"velocity", "endpoint"}:
            raise ValueError(
                "coordinate_parametrization must be 'velocity' or 'endpoint'"
            )
        self.sequential_sibling_conditioning = bool(
            get_insertion_param(
                insertion_params, "sequential_sibling_conditioning", False
            )
        )
        self.ins_noise_scale = ins_noise_scale
        self.renoise_insertions = renoise_insertions
        self.periodic_box_size = getattr(distributions, "periodic_box_size", None)
        self.use_minimum_image_position_update = (
            self.periodic_box_size is not None
            if use_minimum_image_position_update is None
            else bool(use_minimum_image_position_update)
        )
        if self.use_minimum_image_position_update and self.periodic_box_size is None:
            raise ValueError(
                "use_minimum_image_position_update requires periodic_box_size"
            )
        self.position_flow_mode = str(position_flow_mode)
        if self.position_flow_mode not in {"learned", "frozen"}:
            raise ValueError("position_flow_mode must be 'learned' or 'frozen'")
        self.position_parameterization = str(position_parameterization)
        if self.position_parameterization not in {"endpoint", "velocity"}:
            raise ValueError(
                "position_parameterization must be 'endpoint' or 'velocity'"
            )
        self.n_atoms_strategy = n_atoms_strategy
        self.time_strategy = time_strategy
        self.time_beta_alpha = time_beta_alpha
        self.time_beta_beta = time_beta_beta
        self.num_integration_steps = num_integration_steps
        self.device = device
        self.prior_box_size = getattr(distributions, "prior_box_size", None)
        self.del_schedule = del_schedule or FastPowerSchedule(beta=2.5)
        self.ins_schedule = ins_schedule or FastPowerSchedule(beta=2.5)
        self.sub_schedule = sub_schedule or LinearSchedule()
        self.insertion_schedule_integration = str(insertion_schedule_integration)
        if self.insertion_schedule_integration not in {
            "euler",
            "analytic_schedule_factor",
        }:
            raise ValueError(
                "insertion_schedule_integration must be 'euler' or 'analytic_schedule_factor'"
            )
        self.graph_insertion_event_model = str(graph_insertion_event_model)
        if self.graph_insertion_event_model not in {
            "bernoulli",
            "poisson",
            "conditioned_count",
        }:
            raise ValueError(
                "graph_insertion_event_model must be 'bernoulli', 'poisson', or 'conditioned_count'"
            )
        if (
            self.graph_insertion_event_model == "conditioned_count"
            and n_atoms_strategy != "empty"
        ):
            raise ValueError(
                "conditioned_count requires n_atoms_strategy='empty' so every coordinate is generated conditionally"
            )
        self.reservoir_intensity_override = None
        self.insertion_diagnostic_callback = None
        self._conditioned_target_counts = None
        n_atoms_distribution = self.distributions.n_atoms_distribution
        self.max_atoms = len(n_atoms_distribution) + 10
        minimum_distance = getattr(
            distributions, "minimum_interparticle_distance", None
        )
        self.minimum_interparticle_distance = (
            None if minimum_distance is None else float(minimum_distance)
        )
        if (
            self.minimum_interparticle_distance is not None
            and self.minimum_interparticle_distance < 0.0
        ):
            raise ValueError("minimum_interparticle_distance must be non-negative")
        self._cat_atom = torch.distributions.Categorical(
            probs=distributions.atom_type_distribution.to(device)
        )
        self._cat_charge = torch.distributions.Categorical(
            probs=distributions.charge_type_distribution.to(device)
        )
        self._cat_device = (
            torch.device(device) if not isinstance(device, torch.device) else device
        )

    def _distr_to_device(self, device: torch.device):
        device = (
            torch.device(device) if not isinstance(device, torch.device) else device
        )
        if getattr(self, "_cat_device", None) == device:
            return
        self._cat_atom = torch.distributions.Categorical(
            probs=self._cat_atom.probs.to(device)
        )
        self._cat_charge = torch.distributions.Categorical(
            probs=self._cat_charge.probs.to(device)
        )
        self._cat_device = device

    def get_time_steps(self, num_steps: int | None = None) -> list[float]:
        """Return the per-step time deltas for the configured time strategy."""
        if num_steps is None:
            num_steps = self.num_integration_steps
        if self.time_strategy == "linear":
            time_points = torch.linspace(0, 1, num_steps + 1).tolist()
        elif self.time_strategy == "log":
            time_points = (1 - torch.logspace(0, -3, num_steps + 1)).tolist()
        elif self.time_strategy == "beta":
            u = torch.linspace(0, 1, num_steps + 1).numpy()
            ppf = scipy_beta.ppf(u, self.time_beta_alpha, self.time_beta_beta)
            time_points = torch.from_numpy(ppf).clamp(0.0, 1.0).tolist()
        else:
            raise ValueError(f"Invalid time strategy: {self.time_strategy}")
        return [t1 - t0 for t0, t1 in itertools.pairwise(time_points)]

    def insertion_schedule_mass(
        self, t: torch.Tensor, dt: float, eps: float = 1e-06
    ) -> torch.Tensor:
        """Integrate the known insertion-schedule factor over one interval.

        The learned multiplier is frozen at the left endpoint. For the legacy
        pending-count parameterization, ``analytic_schedule_factor`` integrates
        the schedule hazard ``kappa'(s)/(1-kappa(s))``. For schedule-time base
        intensity it integrates ``d kappa``. Neither mode integrates a fully
        state-dependent learned intensity along the trajectory.
        """
        if self.graph_intensity_parameterization == "schedule_time_base_intensity":
            if self.insertion_schedule_integration == "euler":
                return self.ins_schedule.kappa_t_dot(t) * dt
            t_next = (t + dt).clamp(max=1.0)
            return (
                self.ins_schedule.kappa_t(t_next) - self.ins_schedule.kappa_t(t)
            ).clamp_min(0.0)
        if self.insertion_schedule_integration == "euler":
            return self.ins_schedule.rate(t) * dt
        t_next = (t + dt).clamp(max=1.0)
        survival_t = (1.0 - self.ins_schedule.kappa_t(t)).clamp_min(eps)
        survival_next = (1.0 - self.ins_schedule.kappa_t(t_next)).clamp_min(eps)
        return torch.log(survival_t / survival_next).clamp_min(0.0)

    def sample_graph_insertion_counts(
        self, hazard: torch.Tensor, capacity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample graph-event multiplicities under a frozen interval hazard.

        Returns ``(counts, probability_of_any_event, expected_insertions)``.
        ``bernoulli`` preserves the historical one-event cap. ``poisson`` is a
        same-state tau leap used to diagnose cap-induced under-insertion.
        """
        event_probability = -torch.expm1(-hazard)
        if self.graph_insertion_event_model == "bernoulli":
            counts = (torch.rand_like(hazard) < event_probability).long()
            expected_insertions = event_probability
        else:
            counts = torch.poisson(hazard).long()
            expected_insertions = hazard
        counts = torch.minimum(counts, capacity.clamp_min(0))
        return (counts, event_probability, expected_insertions)

    def sample_conditioned_insertion_counts(
        self,
        *,
        occupancy: torch.Tensor,
        t: torch.Tensor,
        dt: float,
        chemical_potential: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance an exact binomial bridge to an empirical terminal count.

        Given terminal count ``N`` and current occupancy, every remaining atom
        receives an insertion time from the configured kappa schedule. The
        conditional probability of landing in ``[t, t+dt]`` is
        ``(kappa(t+dt)-kappa(t)) / (1-kappa(t))``. Consequently the final count
        is exactly ``N`` while intermediate states still follow the training
        schedule.
        """
        num_graphs = int(occupancy.shape[0])
        if (
            self._conditioned_target_counts is None
            or self._conditioned_target_counts.shape[0] != num_graphs
        ):
            conditional_pmfs = getattr(
                self.distributions, "conditional_n_atoms_distributions", None
            )
            reference_mus = getattr(
                self.distributions, "chemical_potential_values", None
            )
            log_density = getattr(
                self.distributions, "log_n_atoms_density_of_states", None
            )
            if log_density is not None:
                if chemical_potential is None:
                    raise ValueError(
                        "count density of states requires chemical_potential"
                    )
                query_mu = chemical_potential.to(occupancy.device).reshape(-1)
                if query_mu.numel() != num_graphs:
                    raise ValueError(
                        "chemical_potential must contain one value per graph"
                    )
                log_density = log_density.to(occupancy.device)
                counts = torch.arange(log_density.numel(), device=occupancy.device)
                probs = torch.softmax(
                    log_density[None, :] + query_mu[:, None] * counts[None, :], dim=-1
                )
            elif conditional_pmfs is None or reference_mus is None:
                probs = self.distributions.n_atoms_distribution.to(
                    occupancy.device
                ).expand(num_graphs, -1)
            else:
                if chemical_potential is None:
                    raise ValueError(
                        "conditional count PMFs require chemical_potential"
                    )
                query_mu = chemical_potential.to(occupancy.device).reshape(-1)
                if query_mu.numel() != num_graphs:
                    raise ValueError(
                        "chemical_potential must contain one value per graph"
                    )
                reference_mus = reference_mus.to(occupancy.device)
                conditional_pmfs = conditional_pmfs.to(occupancy.device)
                nearest = (query_mu[:, None] - reference_mus[None, :]).abs().argmin(1)
                base = conditional_pmfs[nearest]
                delta_mu = query_mu - reference_mus[nearest]
                counts = torch.arange(base.shape[1], device=base.device)
                logits = base.clamp_min(1e-12).log() + delta_mu[:, None] * counts
                probs = torch.softmax(logits, dim=-1)
            self._conditioned_target_counts = torch.multinomial(
                probs, num_samples=1
            ).squeeze(1)
        target = self._conditioned_target_counts.to(occupancy.device)
        remaining = (target - occupancy).clamp_min(0)
        kappa_now = self.ins_schedule.kappa_t(t)
        kappa_next = self.ins_schedule.kappa_t((t + dt).clamp(max=1.0))
        interval_probability = (
            (kappa_next - kappa_now) / (1.0 - kappa_now).clamp_min(1e-08)
        ).clamp(0.0, 1.0)
        interval_probability = torch.where(
            t + dt >= 1.0 - 1e-07,
            torch.ones_like(interval_probability),
            interval_probability,
        )
        counts = (
            torch.distributions.Binomial(
                total_count=remaining.to(torch.float32),
                probs=interval_probability,
                validate_args=False,
            )
            .sample()
            .to(torch.long)
        )
        event_probability = 1.0 - (1.0 - interval_probability).pow(
            remaining.to(interval_probability.dtype)
        )
        expected_insertions = remaining * interval_probability
        return (counts, event_probability, expected_insertions)

    def sample_insertions(self, ins_head_dict: dict, t: torch.Tensor) -> InsertedAtoms:
        """Sample one new atom per provided head output (works with batch ids)."""
        D = self.insertion_params.D
        if self.ins_head_mode in {
            "unimodal",
            "insertion_cfm",
            "cell_density",
            "candidate_scoring",
        }:
            mu = ins_head_dict["mu"]
            sampled_a = torch.multinomial(
                torch.softmax(ins_head_dict["a_logits"], dim=-1), 1
            ).squeeze(1)
            sampled_c = torch.multinomial(
                torch.softmax(ins_head_dict["c_logits"], dim=-1), 1
            ).squeeze(1)
            return InsertedAtoms(
                x=mu.view(-1, D), a=sampled_a.view(-1), c=sampled_c.view(-1)
            )
        num_ins = 1
        K = self.insertion_params.K
        A = len(self.vocab.atom_tokens)
        C = len(self.vocab.charge_tokens)
        sampled_x, sampled_a, sampled_c = sample_from_typed_gmm(
            ins_head_dict, num_ins, K, D, A, C
        )
        return InsertedAtoms(
            x=sampled_x.view(-1, D), a=sampled_a.view(-1), c=sampled_c.view(-1)
        )

    def _renoise_insertions(
        self, new_atoms: InsertedAtoms, t_ins: torch.Tensor
    ) -> InsertedAtoms:
        """Push freshly-inserted nodes to the t+dt marginal (matches training)."""
        if t_ins.numel() == 0:
            return new_atoms
        t_ins = t_ins.to(new_atoms.x.device).clamp(0.0, 1.0)
        noise_x = torch.randn_like(new_atoms.x)
        scale_x = ((1.0 - t_ins) * self.ins_noise_scale).unsqueeze(-1)
        new_atoms.x = new_atoms.x + scale_x * noise_x
        kappa = self.sub_schedule.kappa_t(t_ins).clamp(0.0, 1.0).unsqueeze(-1)
        new_atoms.a = self._kappa_mix_sample(new_atoms.a, self._cat_atom, kappa)
        new_atoms.c = self._kappa_mix_sample(new_atoms.c, self._cat_charge, kappa)
        return new_atoms

    def _kappa_mix_sample(self, clean_idx, prior_cat, kappa):
        """Resample class indices as a kappa-mix of the clean one-hot and a base distribution.

        Pushes a freshly predicted (clean) categorical sample toward the t+dt
        marginal: mix the clean one-hot with ``prior_cat``'s probabilities,
        weighted per-row by ``kappa`` (shape ``[N, 1]``), renormalize in fp32 to
        stay on the simplex, and resample. Shared by the atom / charge / edge
        renoising paths.
        """
        num_classes = prior_cat.probs.shape[-1]
        prior = prior_cat.probs.unsqueeze(0).expand(clean_idx.shape[0], -1)
        one_hot = F.one_hot(clean_idx, num_classes=num_classes).to(prior.dtype)
        mix = prior * (1.0 - kappa) + one_hot * kappa
        mix = mix.float()
        mix = mix / mix.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.multinomial(mix, 1).squeeze(1)

    def _transport_insertion_cfm_from_bases(
        self,
        *,
        insertion_location_head,
        particle_h,
        particle_x,
        particle_batch,
        graph_h,
        location_x,
        location_batch,
    ) -> torch.Tensor:
        """Integrate insertion CFM coordinates from uniform or excluded-volume bases."""
        if self.coordinate_flow_mode == "uniform":
            return location_x
        box = float(self.periodic_box_size)
        step_size = 1.0 / self.coordinate_num_steps
        eps = 1e-05
        diffusion_coefficient = 0.0
        sigma_max = 0.0
        for step in range(self.coordinate_num_steps):
            coordinate_t = location_x.new_full(
                (location_x.shape[0],), (step + 0.5) * step_size
            )
            raw = insertion_location_head(
                particle_h=particle_h,
                particle_x=particle_x,
                particle_batch=particle_batch,
                graph_h=graph_h,
                location_x=location_x,
                location_batch=location_batch,
                coordinate_t=coordinate_t,
            )
            eps_pred = None
            if isinstance(raw, tuple):
                raw, eps_pred = raw
            if self.coordinate_parametrization == "velocity":
                velocity = raw
            else:
                remaining = (1.0 - coordinate_t).clamp(min=eps, max=1.0 - eps)
                velocity = raw / remaining.unsqueeze(-1)
            noise_term = None
            location_x = location_x + step_size * velocity
            location_x = torch.remainder(location_x + 0.5 * box, box) - 0.5 * box
        return location_x

    def _sample_insertion_cfm_coordinates_sequential(
        self,
        *,
        insertion_location_head,
        particle_h,
        particle_x,
        particle_batch,
        graph_h,
        location_batch,
        sample_periodic_excluded_volume_location_sources,
    ) -> torch.Tensor:
        """Place Poisson multi-insert locations one sibling rank at a time."""
        box = float(self.periodic_box_size)
        min_dist = 0.0
        num_insertions = location_batch.shape[0]
        if num_insertions == 0:
            return particle_x.new_empty((0, 3))
        location_ranks = random_within_graph_ranks(location_batch)
        results = particle_x.new_empty((num_insertions, 3))
        placed_x = particle_x.new_empty((0, 3))
        placed_batch = location_batch.new_empty((0,), dtype=location_batch.dtype)
        for rank in range(num_insertions):
            at_rank = location_ranks == rank
            rank_batch = location_batch[at_rank]
            if rank_batch.shape[0] == 0:
                break
            context_h, context_x, context_batch = extend_with_zero_feature_siblings(
                particle_h, particle_x, particle_batch, placed_x, placed_batch
            )
            location_x = sample_periodic_excluded_volume_location_sources(
                rank_batch,
                context_x,
                context_batch,
                box,
                min_dist,
                exclude_among_locations=True,
            )
            coord = self._transport_insertion_cfm_from_bases(
                insertion_location_head=insertion_location_head,
                particle_h=context_h,
                particle_x=context_x,
                particle_batch=context_batch,
                graph_h=graph_h,
                location_x=location_x,
                location_batch=rank_batch,
            )
            results[at_rank] = coord
            placed_x = torch.cat([placed_x, coord.detach()], dim=0)
            placed_batch = torch.cat([placed_batch, rank_batch], dim=0)
        return results

    def sample_insertion_cfm_coordinates(
        self,
        *,
        insertion_location_head,
        particle_h,
        particle_x,
        particle_batch,
        graph_h,
        location_batch,
    ) -> torch.Tensor:
        """Transport uniform location sources into insertion-coordinate proposals.

        The location source is uniform on the periodic cell.
        """
        if self.periodic_box_size is None:
            raise RuntimeError("insertion_cfm requires a periodic box")
        if insertion_location_head is None:
            raise RuntimeError("insertion_cfm requires an insertion-coordinate head")
        from grand_canonical_generator.flow_matching.sampling_atomic import (
            sample_periodic_excluded_volume_location_sources,
        )

        if self.sequential_sibling_conditioning:
            return self._sample_insertion_cfm_coordinates_sequential(
                insertion_location_head=insertion_location_head,
                particle_h=particle_h,
                particle_x=particle_x,
                particle_batch=particle_batch,
                graph_h=graph_h,
                location_batch=location_batch,
                sample_periodic_excluded_volume_location_sources=sample_periodic_excluded_volume_location_sources,
            )
        box = float(self.periodic_box_size)
        min_dist = 0.0
        location_x = sample_periodic_excluded_volume_location_sources(
            location_batch,
            particle_x,
            particle_batch,
            box,
            min_dist,
            exclude_among_locations=True,
        )
        return self._transport_insertion_cfm_from_bases(
            insertion_location_head=insertion_location_head,
            particle_h=particle_h,
            particle_x=particle_x,
            particle_batch=particle_batch,
            graph_h=graph_h,
            location_x=location_x,
            location_batch=location_batch,
        )

    def sample_cell_density_insertion_coordinates(
        self,
        *,
        insertion_location_head,
        particle_h,
        particle_batch,
        graph_h,
        location_batch,
    ) -> torch.Tensor:
        """Sample insertion coordinates from the graph-conditioned cell density."""
        if self.periodic_box_size is None:
            raise RuntimeError("cell_density requires a periodic box")
        if insertion_location_head is None:
            raise RuntimeError("cell_density requires an insertion-density head")
        if graph_h is None:
            raise RuntimeError("cell_density requires graph features")
        if self.coordinate_flow_mode == "uniform":
            box = float(self.periodic_box_size)
            return (
                torch.rand(
                    location_batch.shape[0],
                    3,
                    device=graph_h.device,
                    dtype=graph_h.dtype,
                )
                - 0.5
            ) * box
        params = insertion_location_head(
            graph_h=graph_h, particle_h=particle_h, particle_batch=particle_batch
        )
        return insertion_location_head.sample(params, location_batch)

    def sample_candidate_scoring_coordinates(
        self,
        *,
        insertion_location_head,
        particle_h,
        particle_x,
        particle_batch,
        graph_h,
        location_batch,
    ) -> torch.Tensor:
        """Importance-resample uniform location-source candidates by the learned
        candidate-scoring head (legacy name: insertion jump distribution)."""
        if self.periodic_box_size is None:
            raise RuntimeError("candidate_scoring requires a periodic box")
        if insertion_location_head is None:
            raise RuntimeError(
                "candidate_scoring requires an insertion-coordinate head"
            )
        num_insertions = location_batch.shape[0]
        if num_insertions == 0:
            return particle_x.new_zeros((0, 3))
        box = float(self.periodic_box_size)
        candidates = (
            torch.rand(
                num_insertions,
                self.candidate_scoring_num_candidates,
                3,
                device=particle_x.device,
                dtype=particle_x.dtype,
            )
            - 0.5
        ) * box
        candidate_batch = location_batch[:, None].expand(
            -1, self.candidate_scoring_num_candidates
        )
        scores = insertion_location_head(
            particle_h=particle_h,
            particle_x=particle_x,
            particle_batch=particle_batch,
            graph_h=graph_h,
            location_x=candidates.reshape(-1, 3),
            location_batch=candidate_batch.reshape(-1),
        ).reshape(num_insertions, self.candidate_scoring_num_candidates)
        scores = scores / self.candidate_scoring_temperature
        minimum_distance = self.minimum_interparticle_distance
        if minimum_distance is None or minimum_distance == 0.0:
            selected = _sample_index_from_logits(scores)
            gather_idx = selected.unsqueeze(-1).expand(-1, 1, 3)
            return torch.gather(candidates, 1, gather_idx).squeeze(1)
        delta = candidates[:, :, None, :] - particle_x[None, None, :, :]
        delta = delta - box * torch.round(delta / box)
        distance = torch.linalg.vector_norm(delta, dim=-1)
        same_graph = location_batch[:, None, None] == particle_batch[None, None, :]
        valid = ~((distance < minimum_distance) & same_graph).any(dim=-1)
        chosen: list[torch.Tensor] = []
        chosen_batch: list[torch.Tensor] = []
        for insertion_idx in range(num_insertions):
            valid_i = valid[insertion_idx]
            if chosen:
                previous_x = torch.stack(chosen)
                previous_batch = torch.stack(chosen_batch)
                previous_delta = (
                    candidates[insertion_idx, :, None, :] - previous_x[None, :, :]
                )
                previous_delta = previous_delta - box * torch.round(
                    previous_delta / box
                )
                previous_distance = torch.linalg.vector_norm(previous_delta, dim=-1)
                same_previous_graph = (
                    location_batch[insertion_idx] == previous_batch
                ).unsqueeze(0)
                valid_i = valid_i & ~(
                    (previous_distance < minimum_distance) & same_previous_graph
                ).any(dim=-1)
            constrained_logits = scores[insertion_idx].masked_fill(
                ~valid_i, float("-inf")
            )
            constrained_logits = torch.where(
                valid_i.any(), constrained_logits, scores[insertion_idx]
            )
            selected = _sample_index_from_logits(
                constrained_logits.unsqueeze(0)
            ).reshape(-1)[0]
            selected_x = candidates[insertion_idx, int(selected.item())]
            chosen.append(selected_x)
            chosen_batch.append(location_batch[insertion_idx])
        return torch.stack(chosen)

    def integrate_positions_gnn(
        self,
        mol_t: Batch,
        x_1: torch.Tensor,
        t: torch.Tensor,
        dt: float,
        eps: float = 1e-06,
    ) -> Batch:
        """Euler update of coordinates only. Particle count and types stay fixed."""
        active_device = mol_t["positions"].device
        self._distr_to_device(active_device)
        x_t, _, _, batch_id = batch_unpack(mol_t)
        if x_t.shape[0] == 0:
            return mol_t
        move_rate = 1 / (1 - t).clamp(min=eps, max=1.0 - eps)
        move_rate_node = move_rate[batch_id]
        displacement = x_1 - x_t
        if self.use_minimum_image_position_update:
            displacement = minimum_image(displacement, self.periodic_box_size)
        drift = (
            displacement * move_rate_node.view(-1, 1)
            if self.position_parameterization == "endpoint"
            else displacement
        )
        if self.position_flow_mode == "frozen":
            drift = torch.zeros_like(drift)
        x_t = x_t + drift * dt
        if self.periodic_box_size is not None:
            x_t = wrap_centered(x_t, self.periodic_box_size)
        next_mol = mol_t.clone()
        next_mol.x = x_t
        return next_mol

    def integrate_step_gnn(
        self,
        mol_t: Batch,
        mol_1_pred: Batch,
        do_sub_a_probs: torch.Tensor,
        do_del_probs: torch.Tensor,
        num_ins_pred: torch.Tensor,
        ins_head_preds: dict,
        t: torch.Tensor,
        dt: float,
        eps: float = 1e-06,
        h_latent: torch.Tensor = None,
        insertion_location_head=None,
        graph_h: torch.Tensor | None = None,
        force_charge_idx: int | None = None,
        reservoir_insertion_intensity: torch.Tensor | None = None,
    ) -> Batch:
        """Integrate one Euler step; returns the next ``mol_t`` batch."""
        active_device = mol_t["positions"].device
        self._distr_to_device(active_device)
        x_t, a_t, _, batch_id = batch_unpack(mol_t)
        a_t = a_t.clone()
        x_1, a_1, c_1, _ = batch_unpack(mol_1_pred)
        num_graphs = t.shape[0]
        initially_empty = torch.bincount(batch_id, minlength=num_graphs) == 0
        _carry_start_mol = getattr(mol_t, "start_mol", None)
        _carry_pocket = getattr(mol_t, "pocket", None)
        _carry_framework = getattr(mol_t, "framework", None)
        _carry_target_props = _system_property(mol_t, "target_props")
        scaffold_mask = _system_property(mol_t, "scaffold_mask")
        system_extras = {key: mol_t[key] for key in mol_t.keys["system"]}
        _carry_invalid_mol = getattr(mol_t, "invalid_mol", None)
        _carry_err = (
            {k: getattr(mol_t, k, None) for k in _ERR_CARRY_KEYS}
            if _carry_invalid_mol is not None
            else None
        )
        _carry_force_uncond = getattr(mol_t, "force_uncond", None)
        "FOR NOISING"
        gamma = torch.clamp(1.0 - t**2, min=0.0)
        noise_scale = 0.0
        noise_weight = gamma * noise_scale
        noise_weight_node = noise_weight[batch_id]
        move_rate = 1 / (1 - t).clamp(min=eps, max=1.0 - eps)
        move_rate_node = move_rate[batch_id]
        sub_rate = self.sub_schedule.rate(t)
        sub_rate_node = sub_rate[batch_id]
        insertion_schedule_mass = self.insertion_schedule_mass(t, dt, eps=eps)
        del_rate = self.del_schedule.rate(t)
        del_rate_node = del_rate[batch_id]
        x_t_original = x_t
        displacement = x_1 - x_t
        if self.use_minimum_image_position_update:
            displacement = minimum_image(displacement, self.periodic_box_size)
        drift = (
            displacement * move_rate_node.view(-1, 1)
            if self.position_parameterization == "endpoint"
            else displacement
        )
        if self.position_flow_mode == "frozen":
            drift = torch.zeros_like(drift)
        x_t = x_t + drift * dt
        if self.periodic_box_size is not None:
            x_t = wrap_centered(x_t, self.periodic_box_size)
        "INSERTION"
        graph_insertion_counts = torch.zeros(
            num_graphs, dtype=torch.long, device=active_device
        )
        if self.insertion_intensity_mode == GRAPH:
            if reservoir_insertion_intensity is None:
                raise RuntimeError(
                    "graph insertion intensities require a graph-level intensity"
                )
            learned_reservoir_intensity = reservoir_insertion_intensity
            intensity_override = self.reservoir_intensity_override
            if intensity_override is not None:
                reservoir_insertion_intensity = intensity_override(
                    mol_t, t, learned_reservoir_intensity
                )
            max_hazard = float(True)
            graph_hazard = torch.nan_to_num(
                reservoir_insertion_intensity * insertion_schedule_mass,
                nan=0.0,
                posinf=max_hazard,
                neginf=0.0,
            ).clamp(0.0, max_hazard)
            n_atoms_per_graph = torch.bincount(batch_id, minlength=num_graphs)
            remaining_capacity = (self.max_atoms - n_atoms_per_graph).clamp_min(0)
            if self.graph_insertion_event_model == "conditioned_count":
                graph_insertion_counts, event_probability, expected_insertions = (
                    self.sample_conditioned_insertion_counts(
                        occupancy=n_atoms_per_graph,
                        t=t,
                        dt=dt,
                        chemical_potential=_system_property(
                            mol_t, "chemical_potential"
                        ),
                    )
                )
                graph_insertion_counts = torch.minimum(
                    graph_insertion_counts, remaining_capacity
                )
            else:
                graph_insertion_counts, event_probability, expected_insertions = (
                    self.sample_graph_insertion_counts(graph_hazard, remaining_capacity)
                )
            if self.insertion_diagnostic_callback is not None:
                self.insertion_diagnostic_callback(
                    {
                        "t": t.detach(),
                        "dt": torch.full_like(t, float(dt)),
                        "occupancy": n_atoms_per_graph.detach(),
                        "learned_intensity": learned_reservoir_intensity.detach(),
                        "effective_intensity": reservoir_insertion_intensity.detach(),
                        "schedule_mass": insertion_schedule_mass.detach(),
                        "hazard": graph_hazard.detach(),
                        "event_probability": event_probability.detach(),
                        "expected_insertions": expected_insertions.detach(),
                        "realized_insertions": graph_insertion_counts.detach(),
                    }
                )
            do_ins = torch.zeros_like(num_ins_pred, dtype=torch.bool)
        else:
            expected_num_ins = (
                num_ins_pred + noise_weight_node
            ) * insertion_schedule_mass[batch_id]
            do_ins = torch.rand_like(expected_num_ins) < expected_num_ins
        if do_ins.any():
            n_atoms_per_graph = torch.bincount(batch_id, minlength=num_graphs)
            n_ins_per_graph = torch.bincount(batch_id[do_ins], minlength=num_graphs)
            overflow = (n_atoms_per_graph + n_ins_per_graph - self.max_atoms).clamp(
                min=0
            )
            if overflow.any():
                overflow_graphs = (
                    torch.nonzero(overflow, as_tuple=False).flatten().tolist()
                )
                for g in overflow_graphs:
                    n_to_remove = int(overflow[g].item())
                    removed_indices = torch.where((batch_id == g) & do_ins)[0]
                    removed_indices = removed_indices[
                        torch.randperm(removed_indices.shape[0], device=do_ins.device)
                    ]
                    do_ins[removed_indices[:n_to_remove]] = False
        "NODE DELETION or SUBSTITUTION"
        p_sub_scaled = (
            (do_sub_a_probs.view(-1) + noise_weight_node) * sub_rate_node * dt
        )
        p_del_scaled = (do_del_probs.view(-1) + noise_weight_node) * del_rate_node * dt
        if self.graph_insertion_event_model == "conditioned_count":
            p_del_scaled = torch.zeros_like(p_del_scaled)
        p_any_edit = p_sub_scaled + p_del_scaled
        do_edit = torch.rand_like(p_any_edit) < p_any_edit
        prob_cond_del = p_del_scaled / (p_any_edit + 1e-08)
        is_deletion_type = torch.rand_like(prob_cond_del) < prob_cond_del
        do_del = do_edit & is_deletion_type
        do_sub_a = do_edit & ~is_deletion_type
        a_t[do_sub_a] = a_1[do_sub_a]
        mol = batch_from_flat(
            x_t,
            a_t,
            c_1,
            batch_id,
            num_graphs=num_graphs,
            node_extras={"scaffold_mask": scaffold_mask}
            if scaffold_mask is not None
            else None,
            system_extras=system_extras,
        )
        if self.n_atoms_strategy != "fixed":
            keep_mask = ~do_del
            if do_del.any():
                mol = filter_nodes(mol, keep_mask)
            do_ins_valid = do_ins
            if do_ins_valid.any():
                mol = self._apply_insertions(
                    mol=mol,
                    do_ins_valid=do_ins_valid,
                    ins_head_preds=ins_head_preds,
                    t=t,
                    dt=dt,
                    batch_id=batch_id,
                    num_graphs=num_graphs,
                    x_t_original=x_t_original,
                    h_latent=h_latent,
                    insertion_location_head=insertion_location_head,
                    graph_h=graph_h,
                    force_charge_idx=force_charge_idx,
                    active_device=active_device,
                )
            if reservoir_insertion_intensity is not None:
                if self.insertion_intensity_mode == GRAPH:
                    reservoir_insertion_counts = graph_insertion_counts
                else:
                    reservoir_hazard = (
                        reservoir_insertion_intensity * insertion_schedule_mass
                    ).clamp_min(0.0)
                    do_reservoir_insertion = initially_empty & (
                        torch.rand_like(reservoir_hazard)
                        < -torch.expm1(-reservoir_hazard)
                    )
                    reservoir_insertion_counts = do_reservoir_insertion.long()
                if reservoir_insertion_counts.any():
                    insertion_batch = torch.repeat_interleave(
                        torch.arange(num_graphs, device=active_device),
                        reservoir_insertion_counts,
                    )
                    num_insertions = insertion_batch.numel()
                    sampling_box_size = (
                        self.prior_box_size
                        if self.prior_box_size is not None
                        else self.periodic_box_size
                    )
                    if sampling_box_size is not None:
                        box = float(sampling_box_size)
                        insertion_x = (
                            torch.rand(num_insertions, 3, device=active_device) - 0.5
                        ) * box
                    else:
                        insertion_x = torch.randn(
                            num_insertions, 3, device=active_device
                        )
                    if self.ins_head_mode == "insertion_cfm":
                        insertion_x = self.sample_insertion_cfm_coordinates(
                            insertion_location_head=insertion_location_head,
                            particle_h=h_latent,
                            particle_x=x_t_original,
                            particle_batch=batch_id,
                            graph_h=graph_h,
                            location_batch=insertion_batch,
                        )
                    elif self.ins_head_mode == "cell_density":
                        insertion_x = self.sample_cell_density_insertion_coordinates(
                            insertion_location_head=insertion_location_head,
                            particle_h=h_latent,
                            particle_batch=batch_id,
                            graph_h=graph_h,
                            location_batch=insertion_batch,
                        )
                    elif self.ins_head_mode == "candidate_scoring":
                        insertion_x = self.sample_candidate_scoring_coordinates(
                            insertion_location_head=insertion_location_head,
                            particle_h=h_latent,
                            particle_x=x_t_original,
                            particle_batch=batch_id,
                            graph_h=graph_h,
                            location_batch=insertion_batch,
                        )
                    insertion_a = self._cat_atom.sample((num_insertions,))
                    if force_charge_idx is None:
                        insertion_c = self._cat_charge.sample((num_insertions,))
                    else:
                        insertion_c = torch.full(
                            (num_insertions,),
                            force_charge_idx,
                            dtype=torch.long,
                            device=active_device,
                        )
                    insertion_batch_data = batch_from_flat(
                        insertion_x,
                        insertion_a,
                        insertion_c,
                        insertion_batch,
                        num_graphs=num_graphs,
                    )
                    mol = join_with_atoms(mol, insertion_batch_data)
        if _carry_start_mol is not None:
            mol.start_mol = _carry_start_mol
        if _carry_pocket is not None:
            mol.pocket = _carry_pocket
        if _carry_framework is not None:
            mol.framework = _carry_framework
        if _carry_target_props is not None:
            mol.target_props = _carry_target_props
        if _carry_invalid_mol is not None:
            object.__setattr__(mol, "invalid_mol", _carry_invalid_mol)
            for k, v in _carry_err.items():
                if v is not None:
                    object.__setattr__(mol, k, v)
        if _carry_force_uncond is not None:
            object.__setattr__(mol, "force_uncond", _carry_force_uncond)
        if self.periodic_box_size is not None:
            mol["positions"] = wrap_centered(mol["positions"], self.periodic_box_size)
        return mol

    def _apply_insertions(
        self,
        *,
        mol,
        do_ins_valid,
        ins_head_preds,
        t,
        dt,
        batch_id,
        num_graphs,
        x_t_original,
        h_latent,
        insertion_location_head,
        graph_h,
        force_charge_idx,
        active_device,
    ):
        """Sample inserted atoms and append them to their graphs."""
        if self.ins_head_mode in {
            "unimodal",
            "insertion_cfm",
            "cell_density",
            "candidate_scoring",
        }:
            ins_head_keys = ("mu", "a_logits", "c_logits")
        else:
            ins_head_keys = ("mu", "sigma", "pi", "a_probs", "c_probs")
        ins_head_dict = {
            key: ins_head_preds[key][do_ins_valid] for key in ins_head_keys
        }
        t_ins = t[batch_id[do_ins_valid]] + dt
        clean_atoms = self.sample_insertions(ins_head_dict, t_ins)
        if self.ins_head_mode == "insertion_cfm":
            clean_atoms.x = self.sample_insertion_cfm_coordinates(
                insertion_location_head=insertion_location_head,
                particle_h=h_latent,
                particle_x=x_t_original,
                particle_batch=batch_id,
                graph_h=graph_h,
                location_batch=batch_id[do_ins_valid],
            )
        elif self.ins_head_mode == "cell_density":
            clean_atoms.x = self.sample_cell_density_insertion_coordinates(
                insertion_location_head=insertion_location_head,
                particle_h=h_latent,
                particle_batch=batch_id,
                graph_h=graph_h,
                location_batch=batch_id[do_ins_valid],
            )
        elif self.ins_head_mode == "candidate_scoring":
            clean_atoms.x = self.sample_candidate_scoring_coordinates(
                insertion_location_head=insertion_location_head,
                particle_h=h_latent,
                particle_x=x_t_original,
                particle_batch=batch_id,
                graph_h=graph_h,
                location_batch=batch_id[do_ins_valid],
            )
        if force_charge_idx is not None:
            clean_atoms.c = torch.full_like(clean_atoms.c, force_charge_idx)
        clean_atoms.batch = batch_id[do_ins_valid]
        new_atoms = InsertedAtoms(
            clean_atoms.x.clone(),
            clean_atoms.a.clone(),
            clean_atoms.c.clone(),
            clean_atoms.batch,
        )
        if self.renoise_insertions:
            new_atoms = self._renoise_insertions(new_atoms, t_ins)
        new_atoms_batch = batch_from_flat(
            new_atoms.x,
            new_atoms.a,
            new_atoms.c,
            new_atoms.batch,
            num_graphs=num_graphs,
        )
        return join_with_atoms(mol, new_atoms_batch)
