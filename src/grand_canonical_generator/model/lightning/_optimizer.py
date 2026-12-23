"""Optimisation: optimizer config and grad-norm logging.

Mixin split out of :class:`grand_canonical_generator.model.lightning.base.LightningModuleRates`.
"""

import hydra
import torch
from lightning.pytorch.utilities import grad_norm
from omegaconf import OmegaConf


class OptimizerMixin:
    def configure_optimizers(self):
        # Collect trainable parameters for the optimizer (skip frozen ones so a
        # frozen backbone never lands in a weight-decaying optimizer group).
        params = [p for p in self.model.parameters() if p.requires_grad]

        # Add learnable loss weight parameters if enabled
        if (
            self.loss_weight_wrapper.use_learnable
            and self.loss_weight_wrapper.learnable_wrapper is not None
        ):
            params.extend(list(self.loss_weight_wrapper.learnable_wrapper.parameters()))

        # Instantiate optimizer from config
        optimizer_cfg = dict(
            OmegaConf.to_container(self.optimizer_config.optimizer, resolve=True)
        )
        optimizer_cfg["params"] = params
        optimizer = hydra.utils.instantiate(optimizer_cfg)

        # Instantiate scheduler from config
        scheduler_cfg = dict(
            OmegaConf.to_container(self.optimizer_config.scheduler, resolve=True)
        )
        scheduler_cfg["optimizer"] = optimizer
        max_steps = int(self.trainer.max_steps)
        if max_steps < 1:
            raise ValueError(
                "trainer.max_steps must be positive when configuring the LR scheduler"
            )
        scheduler_cfg["total_steps"] = max_steps
        warmup_fraction = float(scheduler_cfg.pop("warmup_fraction", 0.1))
        if not 0.0 <= warmup_fraction < 1.0:
            raise ValueError("scheduler.warmup_fraction must lie in [0, 1)")
        scheduler_cfg["warmup_steps"] = max(1, int(warmup_fraction * max_steps))
        scheduler = hydra.utils.instantiate(scheduler_cfg)

        # Single param group — label it so per-group grad-norm logging
        # (on_before_optimizer_step) has a stable name. Subclasses with multiple
        # groups (e.g. Muon + AdamW) override this list to match their order.
        self._optimizer_group_names = ["all"]

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": self.optimizer_config.interval,
                "monitor": self.optimizer_config.monitor,
            },
            "monitor": self.optimizer_config.monitor,
        }

    def on_before_optimizer_step(self, optimizer):
        # Grad-norm *logging* only. Gradient clipping (gradient_clip_val) is
        # applied separately by the precision plugin and is unaffected by this
        # early return. Skip the two full per-parameter .norm() passes
        # (grad_norm(self) + _log_param_group_grad_norms) except every
        # ``grad_norm_log_interval`` steps. global_step is DDP-synchronized, so
        # every rank returns on the same steps -> identical logged key set
        # (required; see the NOTE below).
        every = self.grad_norm_log_interval
        if every <= 0 or (self.global_step % every) != 0:
            return
        # Log one total norm because ranks can have different active parameters.
        # Distributed logging requires the same metric keys on every rank.
        # Mixed-precision gradients are already unscaled here.
        norms = grad_norm(self, norm_type=2)
        total = norms.get("grad_2.0_norm_total")
        if total is not None:
            self.log("grad_2.0_norm_total", total, on_step=True, on_epoch=False)
        # Per-parameter-group unclipped grad norm (e.g. Muon vs AdamW groups).
        # Lets you see whether gradient_clip_val is disproportionately hitting
        # one group — if so, the fix is that group's LR, not the loss weights.
        self._log_param_group_grad_norms(optimizer)

    def configure_gradient_clipping(
        self,
        optimizer,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Assert a finite gradient norm before clipping.

        Lightning calls this hook after AMP unscaling and before the optimizer
        step. CUDA uses an asynchronous assertion, so normal steps avoid a
        device-to-host synchronization.
        """
        if gradient_clip_val is None:
            return

        parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        if not parameters:
            return

        algorithm = str(gradient_clip_algorithm or "norm").lower()
        if algorithm != "norm":
            super().configure_gradient_clipping(
                optimizer,
                gradient_clip_val,
                gradient_clip_algorithm,
            )
            return

        gradients = [parameter.grad for parameter in parameters]
        total_norm = torch.nn.utils.get_total_norm(gradients, foreach=True)
        if total_norm.is_cuda:
            torch._assert_async(
                torch.isfinite(total_norm),
                "Non-finite gradient norm detected before clipping",
            )
        elif not bool(torch.isfinite(total_norm)):
            raise RuntimeError("Non-finite gradient norm detected before clipping")
        torch.nn.utils.clip_grads_with_norm_(
            gradients,
            float(gradient_clip_val),
            total_norm,
            foreach=True,
        )

    def _log_param_group_grad_norms(self, optimizer):
        """Log the unclipped L2 grad-norm of each optimizer param group under
        ``grad_2.0_norm_pg/<name>``.

        Names come from ``self._optimizer_group_names`` (set in
        ``configure_optimizers``), aligned with ``optimizer.param_groups`` order;
        falls back to positional ``group{i}`` labels if absent.
        """
        group_names = getattr(self, "_optimizer_group_names", None)
        entries: dict[str, torch.Tensor] = {}
        for i, group in enumerate(optimizer.param_groups):
            if group_names is not None and i < len(group_names):
                name = group_names[i]
            else:
                name = f"group{i}"
            sq_sum: torch.Tensor | None = None
            for p in group["params"]:
                if p.grad is None:
                    continue
                g_sq = p.grad.detach().norm(2) ** 2
                sq_sum = g_sq if sq_sum is None else sq_sum + g_sq
            # Always emit this group's key (0.0 if no grads), so the logged key
            # set is identical across ranks — a missing key on one rank would
            # deadlock the DDP metric sync (see on_before_optimizer_step).
            if sq_sum is None:
                entries[f"grad_2.0_norm_pg/{name}"] = torch.zeros(
                    (), device=self.device
                )
            else:
                entries[f"grad_2.0_norm_pg/{name}"] = sq_sum.sqrt()
        if entries:
            self.log_dict(entries, on_step=True, on_epoch=False)

    def optimizer_step(
        self,
        epoch,
        batch_idx,
        optimizer,
        optimizer_closure,
        on_tpu=False,
        using_native_amp=False,
        using_lbfgs=False,
    ):
        # Pass the closure into step() so the precision plugin runs AMP
        # unscaling and calls the finite-gradient clipping hook. Calling the
        # closure and a bare step() separately skips unscaling under fp16.
        every = self.optimizer_update_log_interval
        record_update = every > 0 and (self.global_step % every) == 0
        before = None
        if record_update:
            before = [
                [p.detach().clone() for p in group["params"]]
                for group in optimizer.param_groups
            ]
        optimizer.step(closure=optimizer_closure)
        if before is not None:
            names = getattr(self, "_optimizer_group_names", None)
            entries = {}
            with torch.no_grad():
                for index, (group, old_values) in enumerate(
                    zip(optimizer.param_groups, before, strict=True)
                ):
                    name = names[index] if names and index < len(names) else f"group{index}"
                    update_sq = torch.zeros((), device=self.device)
                    parameter_sq = torch.zeros((), device=self.device)
                    for parameter, old in zip(group["params"], old_values, strict=True):
                        update_sq += (parameter.detach() - old).float().square().sum()
                        parameter_sq += old.float().square().sum()
                    update_norm = update_sq.sqrt()
                    entries[f"update_2.0_norm_pg/{name}"] = update_norm
                    entries[f"update_relative_2.0_norm_pg/{name}"] = (
                        update_norm / parameter_sq.sqrt().clamp_min(1e-12)
                    )
            self.log_dict(entries, on_step=True, on_epoch=False)
        self._update_ema()
