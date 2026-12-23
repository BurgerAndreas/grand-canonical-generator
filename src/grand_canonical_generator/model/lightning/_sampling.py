"""Inference: prediction and trajectory sampling.

Mixin split out of :class:`grand_canonical_generator.model.lightning.base.LightningModuleRates`.
"""

import torch

from grand_canonical_generator.dataset.core.atomic_data import chembatch_from_lean
from grand_canonical_generator.dataset.core.representation import neutral_charge_index
from grand_canonical_generator.flow_matching.sampling_atomic import sample_prior_graph


class SamplingMixin:
    def _sample_factorized_prior(
        self,
        mol_t,
        model,
        chemical_potential=None,
        sampled_particle_numbers=None,
    ):
        """Replace dataloader cardinality with a particle-number-model draw.

        Evaluation datasets carry target configurations only to provide conditions
        and metrics. In fixed-count mode their node count must not leak into the
        generated source. The particle-number model is sampled on-device, and a
        fresh base-distribution graph is built for every requested condition.
        """
        particle_number_model = getattr(model, "particle_number_model", None)
        if particle_number_model is None:
            return mol_t

        beta_mu = chemical_potential
        if beta_mu is None:
            beta_mu = getattr(mol_t, "chemical_potential", None)
        if beta_mu is None:
            raise ValueError(
                "factorized generation requires chemical_potential on the base distribution "
                "or the paired target graphs"
            )
        if sampled_particle_numbers is None:
            sampled_particle_numbers = particle_number_model.sample(beta_mu)
        else:
            sampled_particle_numbers = torch.as_tensor(
                sampled_particle_numbers,
                device=beta_mu.device,
                dtype=torch.long,
            ).reshape(-1)
            if sampled_particle_numbers.numel() != int(mol_t.num_graphs):
                raise ValueError(
                    "sampled_particle_numbers must provide one particle number per input graph"
                )
            if bool((sampled_particle_numbers < 0).any()):
                raise ValueError("sampled_particle_numbers must be non-negative")

        gmm = getattr(model, "learned_gmm_source", None)
        box = getattr(self.distributions, "periodic_box_size", None)

        # Base-distribution construction uses the dataset distributions (kept on CPU), then
        # the compact batch is moved once to the active accelerator.
        beta_mu_cpu = beta_mu.detach().cpu().reshape(-1)
        particle_numbers_cpu = sampled_particle_numbers.detach().cpu().tolist()
        system_keys = tuple(mol_t.keys["system"])
        priors = []
        for graph_index, (count, mu) in enumerate(
            zip(particle_numbers_cpu, beta_mu_cpu, strict=True)
        ):
            prior = sample_prior_graph(
                self.distributions, self.vocab, n_atoms=int(count)
            )
            prior.extra["chemical_potential"] = mu.reshape(1, 1)
            for key in system_keys:
                if key == "chemical_potential":
                    continue
                value = mol_t[key]
                if isinstance(value, torch.Tensor):
                    prior.extra[key] = (
                        value[graph_index : graph_index + 1].detach().cpu()
                    )
            priors.append(prior)
        prior_system_keys = system_keys
        if any("prior_global_shift" in prior.extra for prior in priors):
            prior_system_keys = tuple(
                dict.fromkeys((*system_keys, "prior_global_shift"))
            )
        sampled = chembatch_from_lean(priors, system_extra_keys=prior_system_keys)
        sampled = sampled.to_inplace(mol_t.x.device)
        # Preserve the immutable host graph. Replacing the mobile prior must
        # not discard framework conditioning.
        framework = getattr(mol_t, "framework", None)
        if framework is not None:
            sampled.framework = framework

        # Match training: when a jointly learned GMM source is configured,
        # overwrite the default coordinates with GMM draws.
        # Citation: Blessing et al., ICLR 2025, arXiv:2503.00524.
        if gmm is not None:
            if box is None:
                raise ValueError("learned_gmm_source requires periodic_box_size")
            with torch.no_grad():
                params = gmm.mixture_params(sampled_particle_numbers.to(mol_t.x.device))
                node_batch = sampled.batch
                node_params = {
                    "pi": params["pi"][node_batch],
                    "pi_logits": params["pi_logits"][node_batch],
                    "mu": params["mu"][node_batch],
                    "sigma": params["sigma"][node_batch],
                }
                sampled.x = gmm.sample(node_params, node_batch)
        return sampled

    def predict_step(self, batch, batch_idx):
        return_traj = bool(getattr(self, "predict_return_traj", True))

        # Optional graph-wise property override (e.g. QED delta for the
        # molecule-optimization fine-tune). When set, replaces the
        # dataset-supplied ``target_props`` on the input batch with a
        # user-chosen value broadcast across the batch.
        prop_override = getattr(self, "predict_target_props_override", None)
        if prop_override is not None:
            mol_t, mol_1 = batch
            if isinstance(prop_override, (int, float)):
                prop_override = torch.tensor(
                    [[float(prop_override)]], dtype=torch.float
                )
            elif not torch.is_tensor(prop_override):
                prop_override = torch.tensor(prop_override, dtype=torch.float)
            if prop_override.dim() == 1:
                prop_override = prop_override.unsqueeze(0)
            B = int(mol_t.num_graphs)
            if prop_override.shape[0] == 1 and B > 1:
                prop_override = prop_override.expand(B, -1).contiguous()
            mol_t.target_props = prop_override.to(
                device=mol_t.x.device, dtype=mol_t.x.dtype
            )
            batch = (mol_t, mol_1)

        gen_mols = self.sample(
            batch,
            batch_idx,
            return_traj=return_traj,
        )
        return {"samples": list(gen_mols)}

    def _integrate_step(self, mol_t, mol_1_pred, **kwargs):
        """Run one integrator step, bridging to the nvalchemi layer if configured.

        When the configured integrator is the nvalchemi-backed ``RateIntegrator``
        (annotated ``EXPECTS_ATOMIC_BATCH``), ``mol_t`` / ``mol_1_pred`` already ride
        the sampling loop as ``ChemBatch`` objects, so they are stepped directly;
        the integrator returns a ``ChemBatch`` consumed via the compat accessors.
        The flat per-node/edge prediction tensors in ``kwargs`` keep their order.
        """
        if getattr(self.integrator, "EXPECTS_ATOMIC_BATCH", False):
            return self.integrator.integrate_step_gnn(
                mol_t=mol_t, mol_1_pred=mol_1_pred, **kwargs
            )
        return self.integrator.integrate_step_gnn(
            mol_t=mol_t.clone(), mol_1_pred=mol_1_pred, **kwargs
        )

    def sample(
        self,
        batch,
        batch_idx,
        return_traj: bool = False,
        sampled_particle_numbers: torch.Tensor | None = None,
    ):
        """Inference step for flow matching.

        Args:
            batch: Tuple ``(mol_t, mol_1)`` from the dataloader.
            batch_idx: Batch index.
            return_traj: Return per-molecule trajectories instead of the final state.
            sampled_particle_numbers: Optional terminal particle number for each graph. When omitted,
                draw counts from the particle-number model.

        Returns:
            If ``return_traj`` is False: a ``MoleculeBatch`` with the final state.
            If ``return_traj`` is True: a ``List[List[MoleculeData]]`` (one per molecule).
        """
        from grand_canonical_generator.dataset.core.atomic_data import batch_from_flat  # noqa: PLC0415

        model = self._get_model()
        model.set_inference()
        if self.vocab.atom_tokens is None:
            raise ValueError(
                "vocab.atom_tokens must be set before prediction. "
                "Call set_vocab() first."
            )

        # Get batch size from the batch (assuming it's similar to training)
        mol_t, mol_1 = batch
        beta_mu = getattr(mol_t, "chemical_potential", None)
        if beta_mu is None:
            beta_mu = getattr(mol_1, "chemical_potential", None)
        mol_t = self._sample_factorized_prior(
            mol_t,
            model,
            chemical_potential=beta_mu,
            sampled_particle_numbers=sampled_particle_numbers,
        )
        batch = (mol_t, mol_1)

        batch_size = mol_t.batch_size
        if (
            getattr(self.integrator, "graph_insertion_event_model", None)
            == "conditioned_count"
        ):
            # The integrator is reused across dataloader batches. A terminal
            # count draw belongs to one trajectory only and must never leak to
            # the next call (including tail-only refinement calls).
            self.integrator._conditioned_target_counts = None

        if (
            self.remove_center_of_mass
            or getattr(self.distributions, "periodic_box_size", None) is None
        ):
            _ = mol_t.remove_com()

        step_sizes = self.integrator.get_time_steps()
        t = torch.zeros(batch_size, device=self.device)

        def _scaled_cpu_snapshot(m):
            """Scale coords back to data units and move a detached copy to CPU."""
            snap = m.clone()
            snap.x = snap.x * self.distributions.coordinate_std
            return snap.to("cpu")

        # Trajectory storage (only used when return_traj=True).
        # Frames live on CPU to avoid linear GPU growth over the integration loop.
        mol_traj = [_scaled_cpu_snapshot(mol_t)] if return_traj else None

        # Periodic materials: integrate the graph-level lattice (standardized
        # space) alongside positions. The number of graphs is constant over the
        # loop, so this (B, 6) tensor stays aligned with ``t``.
        lattice_t = None
        if self.predict_lattice and getattr(mol_t, "lattice", None) is not None:
            lattice_t = mol_t.lattice.clone()

        # Previous-step predictions are accepted for API compatibility.
        preds = None

        # Compute fixed trajectory conditioning once and reuse it at each step.
        # Models can supply this through the optional precompute_conditioning hook.
        cond_kwargs: dict = {}
        _precompute = getattr(model, "precompute_conditioning", None)
        if _precompute is not None:
            cond_kwargs = _precompute(mol_t)

        # Integration loop: integrate from t=0 to t=1
        for step_size in step_sizes:
            batch_id = mol_t.batch

            prev_preds = preds if self.use_self_conditioning else None

            preds = model(
                mol_t,
                t.view(-1, 1),
                prev_outs=prev_preds,
                **cond_kwargs,
            )
            # Release previous step's preds as soon as self-conditioning no longer needs them.
            del prev_preds

            # Extract predictions
            x1_pred = preds["pos_head"]  # (N_total, D)

            # Lattice flow (periodic materials): same Euler velocity update as
            # positions, applied at the graph level. ``lattice_head`` predicts the
            # clean lattice (lattice_1) in standardized space.
            if lattice_t is not None:
                lattice_pred = preds["lattice_head"]  # (B, 6)
                _eps = 1e-5
                move_rate = 1.0 / (1.0 - t).clamp(min=_eps, max=1.0 - _eps)  # (B,)
                lattice_t = (
                    lattice_t
                    + (lattice_pred - lattice_t) * move_rate.view(-1, 1) * step_size
                )

            if not self._has_multi_heads:
                mol_t = self.integrator.integrate_positions_gnn(
                    mol_t, x1_pred, t, step_size
                )
                del x1_pred
            else:
                ins_head_pred = preds.get("ins_head")
                T_a = 1.0
                atom_logits = (preds["atom_type_head"] / T_a).float()
                a_pred = (
                    torch.distributions.Categorical(logits=atom_logits).sample()
                    if atom_logits.shape[0] > 0
                    else torch.empty(
                        atom_logits.shape[:-1],
                        dtype=torch.long,
                        device=atom_logits.device,
                    )
                )

                T_c = 1.0
                charge_logits = (preds["charge_head"] / T_c).float()
                c_pred = (
                    torch.distributions.Categorical(logits=charge_logits).sample()
                    if charge_logits.shape[0] > 0
                    else torch.empty(
                        charge_logits.shape[:-1],
                        dtype=torch.long,
                        device=charge_logits.device,
                    )
                )

                do_sub_a_probs = torch.sigmoid(preds["do_sub_a_head"].view(-1))
                do_del_probs = torch.sigmoid(preds["do_del_head"].view(-1))
                num_ins_pred = preds["ins_intensity_head"].view(-1)
                reservoir_insertion_intensity = preds.get(
                    "reservoir_insertion_intensity"
                )
                if reservoir_insertion_intensity is None:
                    reservoir_insertion_intensity = torch.zeros(
                        batch_size, device=mol_t.x.device, dtype=num_ins_pred.dtype
                    )
                else:
                    reservoir_insertion_intensity = reservoir_insertion_intensity.view(
                        -1
                    )

                if not self.representation.requires_charges:
                    c_pred.fill_(neutral_charge_index(self.vocab))

                mol_1_pred = batch_from_flat(
                    positions=x1_pred,
                    atom_types=a_pred,
                    charge_types=c_pred,
                    batch_idx=batch_id,
                    num_graphs=batch_size,
                )

                reservoir_head = getattr(model, "reservoir_insertion_head", None)
                max_rate = (
                    getattr(reservoir_head, "max_rate", None)
                    if reservoir_head is not None
                    else None
                )
                if max_rate is not None:
                    self.integrator.max_reservoir_insertion_rate = float(max_rate)
                reservoir_insertion_intensity = torch.nan_to_num(
                    reservoir_insertion_intensity,
                    nan=0.0,
                    posinf=float(max_rate) if max_rate is not None else 1.0e6,
                    neginf=0.0,
                ).clamp_min(0.0)

                if self.n_atoms_strategy == "fixed":
                    num_ins_pred = torch.zeros_like(num_ins_pred)
                    reservoir_insertion_intensity = torch.zeros_like(
                        reservoir_insertion_intensity
                    )
                    do_del_probs = torch.zeros_like(do_del_probs)

                do_sub_a_probs, do_del_probs, num_ins_pred = (
                    self._apply_inference_edit_masks(
                        mol_t,
                        do_sub_a_probs,
                        do_del_probs,
                        num_ins_pred,
                    )
                )

                force_charge_idx = (
                    None
                    if self.representation.requires_charges
                    else neutral_charge_index(self.vocab)
                )
                h_latent = preds["h_latent"]
                insertion_location_head = getattr(
                    model, "insertion_location_head", None
                )
                graph_h = preds.get("graph_h")

                mol_t = self._integrate_step(
                    mol_t=mol_t,
                    mol_1_pred=mol_1_pred,
                    do_sub_a_probs=do_sub_a_probs,
                    do_del_probs=do_del_probs,
                    num_ins_pred=num_ins_pred,
                    reservoir_insertion_intensity=reservoir_insertion_intensity,
                    ins_head_preds=ins_head_pred,
                    t=t,
                    dt=step_size,
                    h_latent=h_latent,
                    insertion_location_head=insertion_location_head,
                    graph_h=graph_h,
                    force_charge_idx=force_charge_idx,
                )
                del (
                    mol_1_pred,
                    x1_pred,
                    a_pred,
                    c_pred,
                    ins_head_pred,
                    do_sub_a_probs,
                    do_del_probs,
                    num_ins_pred,
                    reservoir_insertion_intensity,
                    h_latent,
                    graph_h,
                )

            # Cartesian molecules use the zero-CoM gauge. The explicit flag
            # permits the corresponding periodic-fluid ablation.
            if (
                self.remove_center_of_mass
                or getattr(self.distributions, "periodic_box_size", None) is None
            ):
                _ = mol_t.remove_com()

            # Update time forward
            # Number of graphs stays constant (batch_size)
            t = t + step_size

            # Save state to trajectory on CPU; non-traj path only keeps the final frame.
            if return_traj:
                mol_traj.append(_scaled_cpu_snapshot(mol_t))

        del preds

        if return_traj:
            # rectify the trajectory such that we get a traj for each molecule
            traj_lists = [mol_traj_i.to_data_list() for mol_traj_i in mol_traj]

            traj_per_mol = [[] for _ in range(batch_size)]
            for i in range(batch_size):
                for mol_traj_i in traj_lists:
                    traj_per_mol[i].append(mol_traj_i[i])

            # Return results
            return traj_per_mol

        else:
            # Scale coordinates once for the final frame.
            mol_last = mol_t.clone()
            mol_last.x = mol_last.x * self.distributions.coordinate_std
            # De-standardize the integrated lattice back to physical cell params.
            if lattice_t is not None:
                mean = self.distributions.lattice_mean.to(lattice_t.device).view(1, -1)
                std = self.distributions.lattice_std.to(lattice_t.device).view(1, -1)
                mol_last.lattice = lattice_t * std + mean
            return mol_last
