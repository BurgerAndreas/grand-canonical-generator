"""Training: the shared flow-matching loss step.

Mixin split out of :class:`grand_canonical_generator.model.lightning.base.LightningModuleRates`.
"""

from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from grand_canonical_generator.utils.scatter import (
    unsorted_segment_mean,
    unsorted_segment_sum,
)
from grand_canonical_generator.dataset.core.atomic_data import (
    filter_nodes,
    prefix_graphs,
)
from grand_canonical_generator.flow_matching.insertion_cfm_sequential import (
    extend_with_zero_feature_siblings,
    random_within_graph_ranks,
    sample_sequential_location_sources,
)
from grand_canonical_generator.model.insertion_naming import GRAPH, get_insertion_param
from grand_canonical_generator.model.learned_gmm_source import (
    interpolate_periodic,
    match_source_to_target_periodic,
)
from grand_canonical_generator.model.losses.functional import (
    class_loss,
    do_action_loss,
    rate_loss,
    typed_gmm_loss,
    unimodal_insertion_loss,
)
from grand_canonical_generator.utils.nonfinite_loss import (
    raise_if_nonfinite_loss,
    record_nonfinite_loss,
)
from grand_canonical_generator.utils.periodic import minimum_image


def _unused_module_dummy_loss(module) -> torch.Tensor:
    """Keep an instantiated module in the autograd graph without a training signal."""
    return 0.0 * sum((p.sum() for p in module.parameters()))


_NONFINITE_LOSS_CHECK_EVERY_N_STEPS = 500


class TrainingMixin:
    def _log_prediction_target_magnitudes(
        self, name: str, prediction: torch.Tensor, target: torch.Tensor
    ) -> None:
        """Log compact magnitude diagnostics without changing the training graph."""
        every = self.magnitude_log_interval
        if every <= 0 or self.global_step % every != 0:
            return
        entries = {}
        for label, value in (("prediction", prediction), ("target", target)):
            detached = value.detach().float()
            if detached.numel() == 0:
                zero = torch.zeros((), device=self.device)
                entries[f"magnitude/{name}_{label}_rms"] = zero
                entries[f"magnitude/{name}_{label}_absmax"] = zero
                entries[f"magnitude/{name}_{label}_finite_fraction"] = zero
                continue
            finite = torch.isfinite(detached)
            safe = torch.where(finite, detached, torch.zeros_like(detached))
            denom = finite.sum().clamp_min(1)
            entries[f"magnitude/{name}_{label}_rms"] = (
                safe.square().sum() / denom
            ).sqrt()
            entries[f"magnitude/{name}_{label}_absmax"] = safe.abs().max()
            entries[f"magnitude/{name}_{label}_finite_fraction"] = finite.float().mean()
        self.log_dict(
            entries, on_step=True, on_epoch=False, prog_bar=False, logger=True
        )

    def _clip_velocity_target(self, velocity: torch.Tensor) -> torch.Tensor:
        """Cap the per-node norm of the position velocity target.

        Rescaling, as in adjoint sampling's ``Clipper``, keeps the direction and
        only bounds the magnitude, so the head is never asked to express a rate
        it cannot reach. Inert when ``velocity_target_max_norm`` is ``None``.
        """
        max_norm = getattr(self, "velocity_target_max_norm", None)
        if max_norm is None or velocity.numel() == 0:
            return velocity
        norm = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
        coefficient = (max_norm / (norm + 1e-06)).clamp(max=1.0)
        if self._trainer is not None:
            self.log(
                "stats/velocity_target_clipped_fraction",
                (coefficient < 1.0).float().mean().detach(),
                prog_bar=False,
                logger=True,
            )
        return velocity * coefficient

    def _node_loss_exclusion_mask(self, mols_t) -> torch.Tensor | None:
        """Optional per-node bool mask: True = drop this node from
        non-deletion / substitution / position losses.

        Used by scaffold fine-tuning to exclude scaffold atoms from losses
        that they can't meaningfully contribute to (since they are frozen
        during inference). Default ``None`` keeps all nodes.
        """
        return None

    def _apply_inference_edit_masks(
        self,
        mol_t,
        do_sub_a_probs: torch.Tensor,
        do_del_probs: torch.Tensor,
        num_ins_pred: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Optional hook to zero out edit probabilities at certain positions
        before they reach the integrator. Default returns inputs unchanged.

        Subclasses can hard-zero deletion or substitution probabilities.
        """
        return (do_sub_a_probs, do_del_probs, num_ins_pred)

    def _resample_learned_gmm_source(self, mols_t, mols_1, t):
        """Replace dataloader priors by a jointly learned torus GMM source.

        For factorized fixed-N CFM the geometry path is ordinary
        ``x_t = (1-t) x_0 + t x_1`` with ``x_0 ~ GMM_phi(. | N)``.  Sampling
        happens on-device so GMM parameters receive gradients through the
        reparameterized source and through the optional target NLL term.
        """
        gmm = getattr(self.model, "learned_gmm_source", None)
        if gmm is None:
            return (mols_t, None, None)
        box = getattr(self.distributions, "periodic_box_size", None)
        if box is None:
            raise ValueError("learned_gmm_source requires periodic_box_size")
        box = float(box)
        counts = torch.bincount(mols_1.batch, minlength=mols_1.num_graphs)
        source_counts = torch.bincount(mols_t.batch, minlength=mols_t.num_graphs)
        if not torch.equal(counts, source_counts):
            raise ValueError(
                "learned_gmm_source requires fixed-N factorized batches where source and target share particle counts"
            )
        params = gmm.mixture_params(counts)
        sample_batch = torch.repeat_interleave(
            torch.arange(mols_1.num_graphs, device=mols_1.x.device), counts
        )
        if sample_batch.numel() == 0:
            gmm_nll = mols_1.x.new_zeros(())
            gmm_var = gmm.variance_regularization(params)
            return (mols_t, gmm_nll, gmm_var)
        node_params = {
            "pi": params["pi"][sample_batch],
            "pi_logits": params["pi_logits"][sample_batch],
            "mu": params["mu"][sample_batch],
            "sigma": params["sigma"][sample_batch],
        }
        x0 = gmm.sample(node_params, sample_batch)
        x0 = match_source_to_target_periodic(
            x0, mols_1.x, mols_1.batch, box, coupling=self.gmm_source_coupling
        )
        t_nodes = t[mols_1.batch]
        mols_t.x = interpolate_periodic(x0, mols_1.x, t_nodes, box)
        nll = gmm.negative_log_likelihood(params, mols_1.x, mols_1.batch)
        gmm_nll = nll.mean() if nll.numel() else mols_1.x.new_zeros(())
        gmm_var = gmm.variance_regularization(params)
        return (mols_t, gmm_nll, gmm_var)

    def _insertion_cfm_coordinate_loss_sequential(
        self, *, coordinate_head, ins_targets, mols_t, preds, coordinate_parametrization
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized causal insertion CFM loss with one coordinate-head forward."""
        from grand_canonical_generator.flow_matching.sampling_atomic import (
            sample_periodic_excluded_volume_location_sources,
        )

        box = float(self.distributions.periodic_box_size)
        coordinate_batch = ins_targets.batch
        num_graphs = mols_t.num_graphs
        num_targets = ins_targets.x.shape[0]
        location_min_dist = 0.0
        location_ranks = random_within_graph_ranks(coordinate_batch, num_graphs)
        context_h, context_x, context_batch = extend_with_zero_feature_siblings(
            preds["h_latent"], mols_t.x, mols_t.batch, ins_targets.x, coordinate_batch
        )
        num_original = mols_t.x.shape[0]
        particle_sibling_rank = torch.full(
            (context_x.shape[0],), -1, device=self.device, dtype=torch.long
        )
        particle_sibling_rank[num_original:] = location_ranks
        base_x = sample_sequential_location_sources(
            coordinate_batch,
            location_ranks,
            box=box,
            min_dist=location_min_dist,
            occupied_x=mols_t.x,
            occupied_batch=mols_t.batch,
            sibling_x=ins_targets.x,
            sample_excluded_volume=sample_periodic_excluded_volume_location_sources,
        )
        coordinate_t = torch.rand(
            num_targets, device=self.device, dtype=ins_targets.x.dtype
        )
        target_delta = ins_targets.x - base_x
        target_delta = target_delta - box * torch.round(target_delta / box)
        noise = None
        location_x = base_x + coordinate_t.unsqueeze(-1) * target_delta
        drift_target = target_delta
        location_x = torch.remainder(location_x + 0.5 * box, box) - 0.5 * box
        coordinate_raw = coordinate_head(
            particle_h=context_h,
            particle_x=context_x,
            particle_batch=context_batch,
            graph_h=preds["graph_h"],
            location_x=location_x,
            location_batch=coordinate_batch,
            coordinate_t=coordinate_t,
            particle_sibling_rank=particle_sibling_rank,
            location_sibling_rank=location_ranks,
        )
        velocity_raw = coordinate_raw
        if coordinate_parametrization == "velocity":
            per_coordinate_loss = F.mse_loss(
                velocity_raw, drift_target, reduction="none"
            ).mean(dim=-1, keepdim=True)
        else:
            endpoint_pred = coordinate_head.predict_endpoint(location_x, velocity_raw)
            endpoint_error = endpoint_pred - ins_targets.x
            endpoint_error = endpoint_error - box * torch.round(endpoint_error / box)
            per_coordinate_loss = endpoint_error.square().mean(dim=-1, keepdim=True)
        ins_coordinate_loss = unsorted_segment_mean(
            per_coordinate_loss, coordinate_batch, num_graphs
        )
        coordinate_batch_mask = torch.zeros(
            num_graphs, dtype=torch.bool, device=self.device
        )
        coordinate_batch_mask[coordinate_batch] = True
        return (ins_coordinate_loss, coordinate_batch_mask)

    def shared_step(self, batch, batch_idx):
        self.model.set_training()
        if self.vocab.atom_tokens is None:
            raise ValueError(
                "vocab.atom_tokens must be set before training. Call set_vocab() first."
            )
        if len(batch) == 3:
            mols_t, mols_1, t = batch
            ins_targets = None
            clean_targets = None
        elif len(batch) == 5:
            mols_t, mols_1, ins_targets, t, clean_targets = batch
        elif len(batch) == 4 and torch.is_tensor(batch[2]):
            mols_t, mols_1, t, clean_targets = batch
            ins_targets = None
        else:
            mols_t, mols_1, ins_targets, t = batch
            clean_targets = None
        if self._has_multi_heads and ins_targets is None:
            raise RuntimeError(
                "transdimensional training requires insertion-supervision tables"
            )
        mols_t, gmm_source_nll, gmm_source_var = self._resample_learned_gmm_source(
            mols_t, mols_1, t
        )
        is_random_self_conditioning = (
            bool((torch.rand(1) > 0.5).item()) if self.use_self_conditioning else False
        )
        max_seqlen = mols_t.max_seqlen
        preds = self.model(
            mols_t,
            t.view(-1, 1),
            is_random_self_conditioning=is_random_self_conditioning,
            max_seqlen=max_seqlen,
        )
        particle_number_loss = None
        particle_number_model = getattr(self.model, "particle_number_model", None)
        if particle_number_model is not None:
            beta_mu = getattr(mols_1, "chemical_potential", None)
            if beta_mu is None:
                raise ValueError(
                    "particle_number_model requires chemical_potential on targets"
                )
            target_particle_numbers = torch.bincount(mols_1.batch, minlength=mols_1.num_graphs)
            particle_number_loss = particle_number_model.negative_log_likelihood(
                target_particle_numbers, beta_mu, reduction="mean"
            )
            regularization_loss = getattr(
                particle_number_model, "regularization_loss", None
            )
            if regularization_loss is not None:
                particle_number_loss = particle_number_loss + regularization_loss()
        x_pred = preds["pos_head"]
        if self._has_multi_heads:
            to_delete_mask = mols_t.lambda_del > 0.0
            non_del_mask = ~to_delete_mask
        else:
            to_delete_mask = mols_t.x.new_zeros(mols_t.x.shape[0], dtype=torch.bool)
            non_del_mask = ~to_delete_mask
        _excl_mask = self._node_loss_exclusion_mask(mols_t)
        if _excl_mask is not None:
            _excl_mask = _excl_mask.bool()
            non_del_mask = non_del_mask & ~_excl_mask
        if not self._has_multi_heads:
            if self.n_atoms_strategy != "fixed":
                raise RuntimeError("variable-N training requires MultiHeadModule")
        else:
            a_pred = preds["atom_type_head"]
            c_pred = preds["charge_head"]
            ins_intensity_pred = preds["ins_intensity_head"]
            if self._has_reservoir_head:
                reservoir_intensity_pred = preds["reservoir_insertion_intensity"].view(
                    -1
                )
            else:
                reservoir_intensity_pred = ins_intensity_pred.new_zeros(
                    mols_t.num_graphs
                )
            ins_head_pred = preds["ins_head"] if self._has_ins_head else None
            do_del_head = preds["do_del_head"]
            do_sub_a_head = preds["do_sub_a_head"]
            if self.representation.requires_charges:
                c_loss, c_batch_mask = class_loss(
                    c_pred,
                    mols_1.c,
                    self.charge_token_weights,
                    non_del_mask,
                    mols_t.batch,
                    mols_t.num_graphs,
                    reduction="none",
                )
            else:
                c_loss = (
                    torch.zeros(mols_t.num_graphs, 1, device=self.device)
                    + 0.0 * c_pred.sum()
                )
                c_batch_mask = torch.zeros(
                    mols_t.num_graphs, dtype=torch.bool, device=self.device
                )
            do_sub_a_loss = do_action_loss(
                do_sub_a_head, mols_t.lambda_a_sub, mols_t.batch, mols_t.num_graphs
            )
            to_sub_mask = non_del_mask & (mols_t.lambda_a_sub > 0.0)
            sub_a_class_loss, sub_a_batch_mask = class_loss(
                a_pred,
                mols_1.a,
                self.atom_type_weights,
                to_sub_mask,
                mols_t.batch,
                mols_t.num_graphs,
                reduction="none",
            )
            do_del_loss = torch.tensor(0.0, device=self.device)
            if self.n_atoms_strategy != "fixed":
                if not self._has_ins_head:
                    raise RuntimeError("variable-N training requires model.ins_head")
                do_del_loss = do_action_loss(
                    do_del_head,
                    mols_t.lambda_del,
                    mols_t.batch,
                    mols_t.num_graphs,
                    reduction="none",
                )
                ins_head_loss = 0.0 * sum(
                    (p.sum() for p in self.model.ins_head.parameters())
                )
                ins_intensity_loss, ins_batch_mask = rate_loss(
                    ins_intensity_pred,
                    mols_t.n_ins,
                    mols_t.batch,
                    mols_t.num_graphs,
                    reduction="none",
                )
                ins_intensity_batch_mask = ins_batch_mask
                spawn_node_idx = ins_targets.spawn_node_idx
                if spawn_node_idx.numel() > 0:
                    if self.ins_head_mode in {
                        "unimodal",
                        "insertion_cfm",
                        "cell_density",
                        "candidate_scoring",
                    }:
                        node_idx = ins_targets.nearest_node_idx
                        ins_idx = ins_targets.nearest_ins_idx
                        uni_dict_pred = {
                            "mu": ins_head_pred["mu"][node_idx],
                            "a_logits": ins_head_pred["a_logits"][node_idx],
                            "c_logits": ins_head_pred["c_logits"][node_idx],
                        }
                        if self.ins_head_mode in {
                            "insertion_cfm",
                            "cell_density",
                            "candidate_scoring",
                        }:
                            uni_dict_pred["mu"] = (
                                ins_targets.x[ins_idx] + 0.0 * uni_dict_pred["mu"]
                            )
                        uni_loss, uni_components = unimodal_insertion_loss(
                            uni_dict_pred,
                            ins_targets.x[ins_idx],
                            ins_targets.a[ins_idx],
                            ins_targets.c[ins_idx],
                            self.atom_type_weights,
                            self.charge_token_weights,
                            reduction="none",
                            include_c=self.representation.requires_charges,
                            return_components=True,
                        )
                        ins_head_loss = uni_loss.view(-1)
                        self.loss_accumulator.add_stat(
                            "ins_pos", uni_components["pos"].mean().detach()
                        )
                        self.loss_accumulator.add_stat(
                            "ins_type", uni_components["type"].mean().detach()
                        )
                        if "charge" in uni_components:
                            self.loss_accumulator.add_stat(
                                "ins_charge", uni_components["charge"].mean().detach()
                            )
                        if not self.representation.requires_charges:
                            ins_head_loss = (
                                ins_head_loss + 0.0 * uni_dict_pred["c_logits"].sum()
                            )
                        ins_head_loss = unsorted_segment_mean(
                            ins_head_loss.view(-1, 1),
                            mols_t.batch[node_idx],
                            mols_t.num_graphs,
                        )
                    else:
                        current_counts_for_gmm = torch.bincount(
                            mols_t.batch, minlength=mols_t.num_graphs
                        )
                        target_has_parent = (
                            current_counts_for_gmm[ins_targets.batch] > 0
                        )
                        if int(target_has_parent.sum()) != spawn_node_idx.numel():
                            raise RuntimeError(
                                "parent-conditioned GMM targets are misaligned with spawn-node assignments"
                            )
                        ins_head_pred = {
                            "mu": ins_head_pred["mu"][spawn_node_idx],
                            "sigma": ins_head_pred["sigma"][spawn_node_idx],
                            "pi": ins_head_pred["pi"][spawn_node_idx],
                            "a_probs": ins_head_pred["a_probs"][spawn_node_idx],
                            "c_probs": ins_head_pred["c_probs"][spawn_node_idx],
                        }
                        gmm_loss, _ = typed_gmm_loss(
                            ins_head_pred,
                            ins_targets.x[target_has_parent],
                            ins_targets.a[target_has_parent],
                            ins_targets.c[target_has_parent],
                            self.atom_type_weights,
                            self.charge_token_weights,
                            reduction="none",
                            include_c=self.representation.requires_charges,
                        )
                        ins_head_loss = gmm_loss.view(-1)
                        if not self.representation.requires_charges:
                            ins_head_loss = (
                                ins_head_loss + 0.0 * ins_head_pred["c_probs"].sum()
                            )
                        ins_head_loss = unsorted_segment_mean(
                            ins_head_loss.view(-1, 1),
                            mols_t.batch[spawn_node_idx],
                            mols_t.num_graphs,
                        )
            else:
                keep = 0.0 * ins_intensity_pred.sum()
                ins_intensity_loss = _unused_module_dummy_loss(
                    self.model.heads.heads["ins_intensity_head"]
                )
                do_del_loss = _unused_module_dummy_loss(
                    self.model.heads.heads["do_del_head"]
                )
                ins_head_loss = keep
                if self._has_ins_head:
                    ins_head_loss = _unused_module_dummy_loss(self.model.ins_head)
                ins_batch_mask = torch.zeros(
                    mols_t.num_graphs, dtype=torch.bool, device=self.device
                )
                ins_intensity_batch_mask = ins_batch_mask
            if self._has_reservoir_head:
                current_counts = torch.bincount(
                    mols_t.batch, minlength=mols_t.num_graphs
                )
                reservoir_batch_mask = current_counts == 0
                if hasattr(mols_t, "reservoir_n_ins"):
                    reservoir_target = mols_t.reservoir_n_ins.view(-1).to(
                        reservoir_intensity_pred.dtype
                    )
                    reservoir_ins_intensity_loss = F.poisson_nll_loss(
                        reservoir_intensity_pred,
                        reservoir_target,
                        log_input=False,
                        full=True,
                        reduction="none",
                    ).view(-1, 1)
                else:
                    reservoir_ins_intensity_loss = (
                        reservoir_intensity_pred.new_zeros((mols_t.num_graphs, 1))
                        + 0.0 * reservoir_intensity_pred.sum()
                    )
                    reservoir_batch_mask = torch.zeros_like(reservoir_batch_mask)
            else:
                reservoir_ins_intensity_loss = ins_intensity_pred.new_zeros(
                    (mols_t.num_graphs, 1)
                )
                reservoir_batch_mask = ins_intensity_pred.new_zeros(
                    mols_t.num_graphs, dtype=torch.bool
                )
            graph_ins_intensity_loss = (
                torch.zeros(
                    mols_t.num_graphs,
                    1,
                    device=self.device,
                    dtype=reservoir_intensity_pred.dtype,
                )
                + 0.0 * reservoir_intensity_pred.sum()
            )
            graph_ins_intensity_batch_mask = torch.zeros(
                mols_t.num_graphs, dtype=torch.bool, device=self.device
            )
            if (
                self.n_atoms_strategy != "fixed"
                and self.insertion_intensity_mode == GRAPH
            ):
                if not hasattr(mols_t, "n_ins_missing"):
                    raise RuntimeError(
                        "graph insertion intensities require n_ins_missing targets"
                    )
                graph_intensity_target = mols_t.n_ins_missing.view(-1).to(
                    reservoir_intensity_pred.dtype
                )
                reservoir_log_intensity_pred = preds.get(
                    "reservoir_insertion_log_intensity"
                )
                log_space = reservoir_log_intensity_pred is not None
                if log_space:
                    graph_intensity_mean = reservoir_log_intensity_pred.view(-1)
                else:
                    graph_intensity_mean = reservoir_intensity_pred
                if (
                    self.graph_intensity_parameterization
                    == "schedule_time_base_intensity"
                ):
                    schedule_survival = (
                        1.0 - self.integrator.ins_schedule.kappa_t(t.view(-1))
                    ).to(reservoir_intensity_pred.dtype)
                    schedule_survival = schedule_survival.clamp_min(1e-06)
                    if log_space:
                        graph_intensity_mean = graph_intensity_mean + torch.log(
                            schedule_survival
                        )
                    else:
                        graph_intensity_mean = schedule_survival * graph_intensity_mean
                self._log_prediction_target_magnitudes(
                    "graph_insertion_intensity",
                    graph_intensity_mean.exp() if log_space else graph_intensity_mean,
                    graph_intensity_target,
                )
                graph_ins_intensity_loss = F.poisson_nll_loss(
                    graph_intensity_mean,
                    graph_intensity_target,
                    log_input=log_space,
                    full=True,
                    reduction="none",
                ).view(-1, 1)
                graph_ins_intensity_batch_mask.fill_(True)
                ins_intensity_loss = 0.0 * ins_intensity_loss
                ins_intensity_batch_mask = torch.zeros_like(ins_intensity_batch_mask)
                reservoir_ins_intensity_loss = 0.0 * reservoir_ins_intensity_loss
                reservoir_batch_mask = torch.zeros_like(reservoir_batch_mask)
        if self._train_insertion_cfm:
            if ins_targets is None:
                raise RuntimeError(
                    "insertion_cfm requires insertion-supervision tables"
                )
            coordinate_head = getattr(self.model, "insertion_location_head", None)
            if coordinate_head is None:
                raise RuntimeError(
                    "insertion_cfm requires model.insertion_location_head"
                )
            coordinate_parametrization = (
                self.insertion_params.get("coordinate_parametrization", "velocity")
                if hasattr(self.insertion_params, "get")
                else getattr(
                    self.insertion_params, "coordinate_parametrization", "velocity"
                )
            )
            if coordinate_parametrization not in {"velocity", "endpoint"}:
                raise ValueError(
                    "coordinate_parametrization must be 'velocity' or 'endpoint'"
                )
            sequential_sibling_conditioning = bool(
                get_insertion_param(
                    self.insertion_params, "sequential_sibling_conditioning", False
                )
            )
            coordinate_batch_mask = torch.zeros(
                mols_t.num_graphs, dtype=torch.bool, device=self.device
            )
            if ins_targets.x.shape[0] > 0:
                if sequential_sibling_conditioning:
                    ins_coordinate_loss, coordinate_batch_mask = (
                        self._insertion_cfm_coordinate_loss_sequential(
                            coordinate_head=coordinate_head,
                            ins_targets=ins_targets,
                            mols_t=mols_t,
                            preds=preds,
                            coordinate_parametrization=coordinate_parametrization,
                        )
                    )
                else:
                    from grand_canonical_generator.flow_matching.sampling_atomic import (
                        sample_periodic_excluded_volume_location_sources,
                    )

                    box = float(self.distributions.periodic_box_size)
                    coordinate_batch = ins_targets.batch
                    coordinate_t = torch.rand(
                        ins_targets.x.shape[0],
                        device=self.device,
                        dtype=ins_targets.x.dtype,
                    )
                    location_min_dist = 0.0
                    base_x = sample_periodic_excluded_volume_location_sources(
                        coordinate_batch,
                        mols_t.x,
                        mols_t.batch,
                        box,
                        location_min_dist,
                        exclude_among_locations=False,
                    )
                    if self.insertion_coordinate_coupling == "periodic_ot":
                        _, compact_batch = torch.unique_consecutive(
                            coordinate_batch, return_inverse=True
                        )
                        base_x = match_source_to_target_periodic(
                            base_x,
                            ins_targets.x,
                            compact_batch,
                            box,
                            coupling="periodic_ot",
                        )
                    target_delta = ins_targets.x - base_x
                    target_delta = target_delta - box * torch.round(target_delta / box)
                    noise = None
                    location_x = base_x + coordinate_t.unsqueeze(-1) * target_delta
                    drift_target = target_delta
                    location_x = (
                        torch.remainder(location_x + 0.5 * box, box) - 0.5 * box
                    )
                    coordinate_raw = coordinate_head(
                        particle_h=preds["h_latent"],
                        particle_x=mols_t.x,
                        particle_batch=mols_t.batch,
                        graph_h=preds["graph_h"],
                        location_x=location_x,
                        location_batch=coordinate_batch,
                        coordinate_t=coordinate_t,
                    )
                    velocity_raw = coordinate_raw
                    if coordinate_parametrization == "velocity":
                        per_coordinate_loss = F.mse_loss(
                            velocity_raw, drift_target, reduction="none"
                        ).mean(dim=-1, keepdim=True)
                    else:
                        endpoint_pred = coordinate_head.predict_endpoint(
                            location_x, velocity_raw
                        )
                        endpoint_error = endpoint_pred - ins_targets.x
                        endpoint_error = endpoint_error - box * torch.round(
                            endpoint_error / box
                        )
                        per_coordinate_loss = endpoint_error.square().mean(
                            dim=-1, keepdim=True
                        )
                    ins_coordinate_loss = unsorted_segment_mean(
                        per_coordinate_loss, coordinate_batch, mols_t.num_graphs
                    )
                    coordinate_batch_mask[coordinate_batch] = True
            else:
                ins_coordinate_loss = torch.zeros(
                    mols_t.num_graphs, 1, device=self.device, dtype=x_pred.dtype
                ) + 0.0 * sum((p.sum() for p in coordinate_head.parameters()))
        elif self.ins_head_mode == "candidate_scoring":
            coordinate_head = getattr(self.model, "insertion_location_head", None)
            if coordinate_head is None:
                raise RuntimeError(
                    "candidate_scoring requires model.insertion_location_head"
                )
            num_negatives = int(
                get_insertion_param(
                    self.insertion_params, "candidate_scoring_num_negatives", 64
                )
            )
            if num_negatives < 1:
                raise ValueError("candidate_scoring_num_negatives must be positive")
            coordinate_batch_mask = torch.zeros(
                mols_t.num_graphs, dtype=torch.bool, device=self.device
            )
            supervision = get_insertion_param(
                self.insertion_params, "candidate_scoring_supervision", "pending"
            )
            if supervision not in {
                "pending",
                "leave_one_out",
                "pending_and_leave_one_out",
            }:
                raise ValueError(
                    "candidate_scoring_supervision must be 'pending', 'leave_one_out', or 'pending_and_leave_one_out'"
                )
            supervision_batches = []
            if supervision in {"pending", "pending_and_leave_one_out"}:
                supervision_batches.append(
                    (
                        ins_targets.x,
                        ins_targets.batch,
                        preds["h_latent"],
                        mols_t.x,
                        mols_t.batch,
                        preds["graph_h"],
                    )
                )
            if supervision in {"leave_one_out", "pending_and_leave_one_out"}:
                if clean_targets is None:
                    raise RuntimeError(
                        "leave-one-out insertion jump distribution supervision requires the clean target batch"
                    )
                random_priority = torch.rand(
                    clean_targets.x.shape[0], device=self.device
                )
                graph_max = random_priority.new_full((mols_t.num_graphs,), -1.0)
                graph_max.scatter_reduce_(
                    0,
                    clean_targets.batch,
                    random_priority,
                    reduce="amax",
                    include_self=True,
                )
                selected_mask = random_priority == graph_max[clean_targets.batch]
                selected_idx = torch.where(selected_mask)[0]
                positive_x = clean_targets.x[selected_idx]
                coordinate_batch = clean_targets.batch[selected_idx]
                loo_mols = filter_nodes(clean_targets, ~selected_mask)
                loo_t = t.new_ones((mols_t.num_graphs, 1))
                loo_preds = self.model(
                    loo_mols,
                    loo_t,
                    is_random_self_conditioning=False,
                    max_seqlen=loo_mols.max_seqlen,
                )
                context_h = loo_preds["h_latent"]
                context_x = loo_mols.x
                context_batch = loo_mols.batch
                context_graph_h = loo_preds["graph_h"]
                supervision_batches.append(
                    (
                        positive_x,
                        coordinate_batch,
                        context_h,
                        context_x,
                        context_batch,
                        context_graph_h,
                    )
                )
            loss_sum = torch.zeros(
                mols_t.num_graphs, 1, device=self.device, dtype=x_pred.dtype
            )
            loss_count = torch.zeros_like(loss_sum)
            for (
                positive_x,
                coordinate_batch,
                context_h,
                context_x,
                context_batch,
                context_graph_h,
            ) in supervision_batches:
                if positive_x.shape[0] == 0:
                    continue
                box = float(self.distributions.periodic_box_size)
                negatives = (
                    torch.rand(
                        positive_x.shape[0],
                        num_negatives,
                        3,
                        device=self.device,
                        dtype=positive_x.dtype,
                    )
                    - 0.5
                ) * box
                candidates = torch.cat([positive_x.unsqueeze(1), negatives], dim=1)
                candidate_batch = coordinate_batch[:, None].expand(
                    -1, num_negatives + 1
                )
                scores = coordinate_head(
                    particle_h=context_h,
                    particle_x=context_x,
                    particle_batch=context_batch,
                    graph_h=context_graph_h,
                    location_x=candidates.reshape(-1, 3),
                    location_batch=candidate_batch.reshape(-1),
                ).reshape(positive_x.shape[0], num_negatives + 1)
                scores = torch.nan_to_num(
                    scores.float(), nan=0.0, posinf=40.0, neginf=-40.0
                ).clamp(-40.0, 40.0)
                per_coordinate_loss = F.cross_entropy(
                    scores,
                    torch.zeros(scores.shape[0], dtype=torch.long, device=self.device),
                    reduction="none",
                ).unsqueeze(-1)
                supervision_loss = unsorted_segment_mean(
                    per_coordinate_loss, coordinate_batch, mols_t.num_graphs
                )
                supervision_mask = torch.zeros(
                    mols_t.num_graphs, dtype=torch.bool, device=self.device
                )
                supervision_mask[coordinate_batch] = True
                loss_sum = loss_sum + supervision_loss
                loss_count = loss_count + supervision_mask.unsqueeze(-1)
                coordinate_batch_mask |= supervision_mask
            if coordinate_batch_mask.any():
                ins_coordinate_loss = loss_sum / loss_count.clamp_min(1.0)
            else:
                ins_coordinate_loss = torch.zeros(
                    mols_t.num_graphs, 1, device=self.device, dtype=x_pred.dtype
                ) + 0.0 * sum((p.sum() for p in coordinate_head.parameters()))
        elif self.ins_head_mode == "cell_density":
            coordinate_head = getattr(self.model, "insertion_location_head", None)
            if coordinate_head is None:
                raise RuntimeError(
                    "cell_density requires model.insertion_location_head"
                )
            if "graph_h" not in preds:
                raise RuntimeError("cell_density requires preds['graph_h']")
            coordinate_batch_mask = torch.zeros(
                mols_t.num_graphs, dtype=torch.bool, device=self.device
            )
            density_params = coordinate_head(
                graph_h=preds["graph_h"],
                particle_h=preds["h_latent"],
                particle_batch=mols_t.batch,
            )
            if ins_targets.x.shape[0] > 0:
                coordinate_batch = ins_targets.batch
                per_coordinate_loss = coordinate_head.negative_log_likelihood(
                    density_params, ins_targets.x, coordinate_batch
                ).unsqueeze(-1)
                ins_coordinate_loss = unsorted_segment_mean(
                    per_coordinate_loss, coordinate_batch, mols_t.num_graphs
                )
                coordinate_batch_mask[coordinate_batch] = True
            else:
                ins_coordinate_loss = torch.zeros(
                    mols_t.num_graphs, 1, device=self.device, dtype=x_pred.dtype
                ) + 0.0 * sum((p.sum() for p in coordinate_head.parameters()))
        move_velocity_target = getattr(mols_t, "move_velocity_target", None)
        if self.integrator.position_parameterization == "velocity":
            x_prediction = x_pred[non_del_mask] - mols_t.x[non_del_mask]
            if move_velocity_target is not None:
                x_target = move_velocity_target[non_del_mask]
            else:
                x_target = mols_1.x[non_del_mask] - mols_t.x[non_del_mask]
                remaining = (1.0 - t[mols_t.batch[non_del_mask]]).clamp_min(
                    self.velocity_target_remaining_floor
                )
                x_target = x_target / remaining.unsqueeze(-1)
            if self.periodic_position_loss:
                box = self.distributions.periodic_box_size
                x_prediction = minimum_image(x_prediction, box)
                x_target = minimum_image(x_target, box)
            x_target = self._clip_velocity_target(x_target)
            x_error = x_prediction - x_target
        else:
            x_prediction = x_pred[non_del_mask]
            if move_velocity_target is not None:
                remaining = (1.0 - t[mols_t.batch[non_del_mask]]).clamp_min(
                    self.velocity_target_remaining_floor
                )
                x_target = mols_t.x[non_del_mask] + remaining.unsqueeze(
                    -1
                ) * self._clip_velocity_target(move_velocity_target[non_del_mask])
            else:
                x_target = mols_1.x[non_del_mask]
            x_error = x_pred[non_del_mask] - x_target
            if self.periodic_position_loss:
                x_error = minimum_image(x_error, self.distributions.periodic_box_size)
        self._log_prediction_target_magnitudes("position", x_prediction, x_target)
        x_loss = x_error.square()
        x_node_batch = mols_t.batch[non_del_mask]
        x_loss = unsorted_segment_mean(x_loss, x_node_batch, mols_t.num_graphs)
        x_batch_mask = torch.zeros(
            mols_t.num_graphs, dtype=torch.bool, device=self.device
        )
        x_batch_mask[mols_t.batch[non_del_mask]] = True
        if not x_batch_mask.any():
            x_loss = (
                torch.zeros(
                    mols_t.num_graphs, 3, device=self.device, dtype=x_pred.dtype
                )
                + 0.0 * x_pred.sum()
            )
        if self.predict_lattice:
            lattice_pred = preds["lattice_head"]
            lattice_target = mols_1.lattice
            lattice_loss = F.mse_loss(
                lattice_pred, lattice_target, reduction="none"
            ).mean(dim=-1)
            lattice_batch_mask = torch.ones(
                mols_t.num_graphs, dtype=torch.bool, device=self.device
            )
        loss_masks = {"x": x_batch_mask}
        batch_losses = {"x": x_loss}
        if self._has_multi_heads:
            loss_masks.update(
                {
                    "c": c_batch_mask,
                    "ins_intensity": ins_intensity_batch_mask,
                    "reservoir_ins_intensity": reservoir_batch_mask,
                    "graph_ins_intensity": graph_ins_intensity_batch_mask,
                    "ins_head": ins_batch_mask,
                    "sub_a_class": sub_a_batch_mask,
                }
            )
            batch_losses.update(
                {
                    "do_sub_a": do_sub_a_loss,
                    "sub_a_class": sub_a_class_loss,
                    "do_del": do_del_loss,
                    "ins_intensity": ins_intensity_loss,
                    "reservoir_ins_intensity": reservoir_ins_intensity_loss,
                    "graph_ins_intensity": graph_ins_intensity_loss,
                    "ins_head": ins_head_loss,
                    "c": c_loss,
                }
            )
        if self.predict_lattice:
            loss_masks["lattice"] = lattice_batch_mask
            batch_losses["lattice"] = lattice_loss
        if self._train_insertion_cfm or self.ins_head_mode in {
            "cell_density",
            "candidate_scoring",
        }:
            loss_masks["ins_coordinate"] = coordinate_batch_mask
            batch_losses["ins_coordinate"] = ins_coordinate_loss
        self.loss_accumulator.set_batch_losses(batch_losses, t=t, masks=loss_masks)
        if self._has_multi_heads:
            self.loss_accumulator.add_stats(
                {
                    "n_ins": (mols_t.lambda_ins > 0.0).sum().detach().float(),
                    "n_del": (mols_t.lambda_del > 0.0).sum().detach().float(),
                }
            )
        loss = self.loss_accumulator.total_loss()
        if particle_number_loss is not None:
            weighted_particle_number_loss = self.particle_number_loss_weight * particle_number_loss
            loss = loss + weighted_particle_number_loss
            self.log("loss/particle_number", particle_number_loss.detach(), prog_bar=False, logger=True)
            self.log(
                "loss_weighted/particle_number",
                weighted_particle_number_loss.detach(),
                prog_bar=False,
                logger=True,
            )
        if gmm_source_nll is not None:
            weighted_gmm_nll = self.gmm_source_loss_weight * gmm_source_nll
            weighted_gmm_var = self.gmm_source_variance_reg_weight * gmm_source_var
            loss = loss + weighted_gmm_nll + weighted_gmm_var
            self.log(
                "loss/gmm_source", gmm_source_nll.detach(), prog_bar=False, logger=True
            )
            self.log(
                "loss/gmm_source_variance",
                gmm_source_var.detach(),
                prog_bar=False,
                logger=True,
            )
            self.log(
                "loss_weighted/gmm_source",
                weighted_gmm_nll.detach(),
                prog_bar=False,
                logger=True,
            )
            self.log(
                "loss_weighted/gmm_source_variance",
                weighted_gmm_var.detach(),
                prog_bar=False,
                logger=True,
            )
        self.log_dict(self.loss_accumulator.log_dict(), prog_bar=False, logger=True)
        return loss

    @staticmethod
    def _graph_batch_prefix(mol, n_graphs: int):
        """Return the first graphs without retaining the full training batch."""
        return prefix_graphs(mol, n_graphs)

    def training_step(self, batch, batch_idx):
        if self.model_ema is not None:
            self.model_ema.eval()
        loss = self.shared_step(batch, batch_idx)
        self._nonfinite_train_loss = record_nonfinite_loss(
            getattr(self, "_nonfinite_train_loss", None), loss
        )
        if self.sanitize_nonfinite_loss:
            loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
        self._maybe_log_per_loss_grad_norms()
        self.log("loss/train", loss.detach(), prog_bar=True, logger=True)
        return loss

    def _raise_if_nonfinite_train_loss(self) -> None:
        raise_if_nonfinite_loss(getattr(self, "_nonfinite_train_loss", None))

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        del outputs, batch, batch_idx
        logger = getattr(self, "logger", None)
        save = getattr(logger, "save", None)
        if callable(save):
            save()
        if (
            self.global_step > 0
            and self.global_step % _NONFINITE_LOSS_CHECK_EVERY_N_STEPS == 0
        ):
            self._raise_if_nonfinite_train_loss()

    def on_train_epoch_end(self) -> None:
        self._raise_if_nonfinite_train_loss()

    def on_train_end(self) -> None:
        self._raise_if_nonfinite_train_loss()

    def _maybe_log_per_loss_grad_norms(self) -> None:
        """Log per-loss-term gradient norms at the configured cadence.

        Runs *before* Lightning calls ``loss.backward()``, leveraging
        ``retain_graph=True`` inside ``LossAccumulator.compute_grad_norms`` so
        the autograd graph survives for the actual backward pass. The
        ``.grad`` attributes on parameters are not touched, so this is safe to
        interleave with DDP's reducer (which only fires on
        ``loss.backward()``).
        """
        every = self.log_grad_norms_every_n_steps
        if every <= 0 or self.global_step % every != 0:
            return
        norms = self.loss_accumulator.compute_grad_norms(
            self.model.parameters(),
            granularity=self.grad_norms_granularity,
            use_weighted=False,
            apply_component_weights=False,
        )
        if not norms:
            return
        component_keys = {k for keys in self.LOSS_GROUPS.values() for k in keys}
        entries: dict[str, torch.Tensor] = {}
        for key, val in norms.items():
            prefix = "grad_norm" if key in component_keys else "grad_norm_group"
            entries[f"{prefix}/{key}"] = val.detach()
        self.log_dict(
            entries, on_step=True, on_epoch=False, prog_bar=False, logger=True
        )
