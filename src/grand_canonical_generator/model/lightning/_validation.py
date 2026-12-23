"""Validation: per-batch and epoch-end metrics.

Mixin split out of :class:`grand_canonical_generator.model.lightning.base.LightningModuleRates`.
"""

import torch
from contextlib import ExitStack
from grand_canonical_generator.utils.metrics import build_marginal_plots


class ValidationMixin:
    def on_validation_epoch_start(self):
        # Tensor-style collections accumulate raw counts/histograms across the
        # epoch so the reported metric is computed from the full epoch's atoms
        # (not a per-batch rate averaged with the wrong weighting).
        if self.distribution_metrics is not None:
            self.distribution_metrics.reset()
        if self.batch_metrics is not None:
            self.batch_metrics.reset()
        if self.stability_metrics is not None:
            self.stability_metrics.reset()
        self.atom_count_transition_diagnostics.reset()

    def validation_step(self, batch, batch_idx):
        if self.model_ema is not None:
            self.model_ema.eval()
        batched_mols = self.sample(batch, batch_idx, return_traj=False)

        # ``batch[0]`` is the sampled base distribution/source graph. Pairing its count with
        # the generated graph directly measures reservoir insertion at N=0.
        self.atom_count_transition_diagnostics.update(batch[0], batched_mols)

        # Tensor / distribution metrics consume the batch directly and work in
        # every representation, so they always run — no early return. Only the
        # RDKit-mol chemistry metrics below require real topology.
        if self.batch_metrics is not None and len(self.batch_metrics) > 0:
            self.batch_metrics.update(batched_mols)
        if self.distribution_metrics is not None and len(self.distribution_metrics) > 0:
            self.distribution_metrics.update(batched_mols)

        # Periodic materials: log lattice MAE (physical cell params) of the
        # generated vs target cell as a coarse diagnostic.
        if self.predict_lattice and getattr(batched_mols, "lattice", None) is not None:
            mol_1 = batch[1]
            mean = self.distributions.lattice_mean.to(self.device).view(1, -1)
            std = self.distributions.lattice_std.to(self.device).view(1, -1)
            target_phys = mol_1.lattice.to(self.device) * std + mean
            lattice_mae = (
                (batched_mols.lattice.to(self.device) - target_phys).abs().mean()
            )
            self.log(
                "val/lattice_mae",
                lattice_mae,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                batch_size=batched_mols.lattice.shape[0],
            )

        del batched_mols

    def _extra_validation_epoch_end(self):
        """No-op hook. Subclasses override to compute / log / reset any
        task-specific epoch metrics. Called at the end of validation.
        """
        return None

    def on_validation_epoch_end(self):
        transition_results = self.atom_count_transition_diagnostics.compute()
        self.log_dict(
            {
                f"val/count_transition/{key}": value.detach()
                for key, value in transition_results.items()
            },
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=False,
        )
        self.atom_count_transition_diagnostics.reset()

        # RDKit per-atom stability — accumulated across the full epoch in
        # validation_step; compute the atom-weighted rate once here.
        if self.stability_metrics is not None and len(self.stability_metrics) > 0:
            try:
                stab_results = self.stability_metrics.compute()
                self.log_dict(
                    {
                        f"val/{k}": (v.detach() if isinstance(v, torch.Tensor) else v)
                        for k, v in stab_results.items()
                    },
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    logger=True,
                    sync_dist=False,
                )
            except Exception as e:
                print(f"Error in stability-metric epoch-end logging: {e}")
            finally:
                self.stability_metrics.reset()

        # Tensor-based metrics run in every representation; logged here so the
        # values land in the same wandb step as everything else.
        gen_metrics: dict[str, float] = {}
        if self.batch_metrics is not None and len(self.batch_metrics) > 0:
            try:
                batch_results = self.batch_metrics.compute()
                self.log_dict(
                    {
                        f"val/batch/{key}": (
                            v.detach() if isinstance(v, torch.Tensor) else v
                        )
                        for key, v in batch_results.items()
                    },
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    logger=True,
                    sync_dist=False,
                )
                if "pair_displacement_uniformity_tv" in batch_results:
                    pair_tv = batch_results["pair_displacement_uniformity_tv"]
                    gen_metrics["pair_displacement_tv"] = float(
                        pair_tv.detach().cpu()
                    )

                # GT-vs-generated marginal plots. `sync_context()` is DDP-collective:
                # *all* ranks must enter the block so each metric's local state is
                # gathered across processes; only rank 0 then reads the synced
                # histograms and logs (mirrors the RDKit-marginal pattern above).
                with ExitStack() as stack:
                    for m in self.batch_metrics.values():
                        stack.enter_context(m.sync_context())

                    if "pair_radial_stats" in self.batch_metrics:
                        radial = self.batch_metrics[
                            "pair_radial_stats"
                        ].radial_summary()
                        for key, value in radial.items():
                            gen_metrics[key] = float(value.detach().cpu())

                    if self.trainer.is_global_zero and hasattr(
                        self.logger, "log_image"
                    ):
                        from grand_canonical_generator.utils.metrics.plotting import (
                            build_batch_marginal_plots,
                        )

                        figs = build_batch_marginal_plots(
                            self.batch_metrics,
                            atom_tokens=list(self.vocab.atom_tokens),
                        )
                        for name, fig in figs.items():
                            try:
                                self.logger.log_image(key=name, images=[fig])
                            except Exception as e:
                                print(f"Error logging {name}: {e}")
                        if figs:
                            import matplotlib.pyplot as plt

                            for fig in figs.values():
                                plt.close(fig)
            except Exception as e:
                print(f"Error in batch-metric epoch-end logging: {e}")
            finally:
                self.batch_metrics.reset()

        # Distribution KLs are tensor-native and accumulate in every
        # representation; edge/charge KLs are only registered when meaningful
        # (see init_metrics), so an empty/absent collection just no-ops.
        if self.distribution_metrics is None or len(self.distribution_metrics) == 0:
            self._log_generative_validation_metrics(gen_metrics)
            self._extra_validation_epoch_end()
            return

        try:
            # Pooled (epoch-level) KL scalars. `compute()` handles the DDP
            # cross-process reduction internally and restores local state on exit.
            dist_results = self.distribution_metrics.compute()
            self.log_dict(
                {
                    f"val/{key}": (v.detach() if isinstance(v, torch.Tensor) else v)
                    for key, v in dist_results.items()
                },
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=False,
            )

            # Marginal plots. `sync_context()` is DDP-collective so *all* ranks
            # must enter the block, but only rank 0 reads the synced histograms
            # and pushes the figures through the logger (which handles step
            # alignment with the scalars logged above).
            with ExitStack() as stack:
                for m in self.distribution_metrics.values():
                    stack.enter_context(m.sync_context())

                if "atom_count_dist_kl" in self.distribution_metrics:
                    atom_count_metric = self.distribution_metrics[
                        "atom_count_dist_kl"
                    ]
                    count_summary = atom_count_metric.distribution_summary()
                    self.log_dict(
                        {
                            f"val/count/{key}": value.detach()
                            for key, value in count_summary.items()
                        },
                        on_step=False,
                        on_epoch=True,
                        prog_bar=False,
                        logger=True,
                        sync_dist=False,
                    )
                    for key in (
                        "count_deficit",
                        "count_tv",
                        "atom_count_mean",
                        "atom_count_target_mean",
                    ):
                        if key in count_summary:
                            gen_metrics[key] = float(
                                count_summary[key].detach().cpu()
                            )

                if self.trainer.is_global_zero and hasattr(self.logger, "log_image"):
                    figures = build_marginal_plots(self.distribution_metrics)
                    for name, fig in figures.items():
                        self.logger.log_image(key=f"val/marginals/{name}", images=[fig])
                    if figures:
                        import matplotlib.pyplot as plt

                        for fig in figures.values():
                            plt.close(fig)
        except Exception as e:
            print(f"Error in validation-epoch-end distribution logging: {e}")
        finally:
            self.distribution_metrics.reset()

        self._log_generative_validation_metrics(gen_metrics)

        # Run the optional validation hook supplied by a subclass.
        self._extra_validation_epoch_end()

    def _log_generative_validation_metrics(self, gen_metrics: dict[str, float]) -> None:
        """Log offline-eval aliases and persist them after the final epoch."""
        if not gen_metrics:
            return
        self.log_dict(
            {f"val/gen/{key}": value for key, value in gen_metrics.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=False,
        )
        is_final = (self.current_epoch + 1) >= int(self.trainer.max_epochs)
        if not (is_final and self.trainer.is_global_zero):
            return
        try:
            import json
            from pathlib import Path

            payload = {
                "epoch": int(self.current_epoch),
                "global_step": int(self.global_step),
                "num_integration_steps": int(
                    getattr(self.integrator, "num_integration_steps", -1)
                ),
                "insertion_schedule_integration": str(
                    getattr(
                        self.integrator, "insertion_schedule_integration", None
                    )
                ),
                "graph_insertion_event_model": str(
                    getattr(self.integrator, "graph_insertion_event_model", None)
                ),
                "metrics": gen_metrics,
            }
            out_dir = Path(self.trainer.default_root_dir)
            out_path = out_dir / "final_generative_metrics.json"
            out_path.write_text(json.dumps(payload, indent=2))
            print(f"Wrote final generative metrics to {out_path}")
        except Exception as e:
            print(f"Error writing final_generative_metrics.json: {e}")
