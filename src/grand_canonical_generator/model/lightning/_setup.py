"""Model setup: compile, EMA, forward.

Mixin split out of :class:`grand_canonical_generator.model.lightning.base.LightningModuleRates`.
"""

import torch


def _foreach_ema_update(ema_parameters, model_parameters, decay: float):
    grouped: dict[tuple[torch.device, torch.dtype], tuple[list, list]] = {}
    for p_ema, p in zip(ema_parameters, model_parameters):
        key = (p_ema.device, p_ema.dtype)
        ema_group, model_group = grouped.setdefault(key, ([], []))
        ema_group.append(p_ema)
        model_group.append(p.detach())
    for ema_group, model_group in grouped.values():
        torch._foreach_mul_(ema_group, decay)
        torch._foreach_add_(ema_group, model_group, alpha=1.0 - decay)


class SetupMixin:
    def on_fit_start(self):
        """Publish complete checkpoints before the resume logic can find them."""
        from pytorch_lightning.plugins.io import TorchCheckpointIO
        from grand_canonical_generator.utils.atomic_checkpoint_io import (
            AtomicTorchCheckpointIO,
        )

        super().on_fit_start()
        if type(self.trainer.strategy.checkpoint_io) is TorchCheckpointIO:
            self.trainer.strategy.checkpoint_io = AtomicTorchCheckpointIO()

    def compile(self):
        """Compile the model using torch.compile."""
        if self.is_compiled:
            return
        print("Compiling model...")
        # Per-loss grad-norm logging calls torch.autograd.grad(..., retain_graph=True)
        # before the main backward. torch.compile's donated-buffer optimization frees
        # activations after the first backward and rejects any subsequent one, so
        # disable it when grad-norm tracking is active.
        if self.log_grad_norms_every_n_steps > 0:
            import torch._functorch.config as _functorch_config

            _functorch_config.donated_buffer = False
        self.model = torch.compile(self.model, dynamic=True)
        self.is_compiled = True

    def _get_model(self):
        """Return model or model_ema for inference based on use_ema_for_eval."""
        if self.use_ema_for_eval and self.model_ema is not None:
            return self.model_ema
        return self.model

    def _update_ema(self):
        """Update EMA parameters: ema = decay * ema + (1 - decay) * model."""
        if not self.enable_ema or self.model_ema is None:
            return
        # Morph V2 keeps EMA exactly synchronized while the online model changes
        # fastest, then starts the configured exponential average.
        if self.global_step < self.ema_warmup_steps:
            ema_decay = 0.0
        elif self.ema_decay_scheduler is not None:
            ema_decay = self.ema_decay_scheduler.get_decay(
                current_epoch=self.current_epoch,
            )
        else:
            ema_decay = float(self.ema_decay)
        with torch.no_grad():
            _foreach_ema_update(
                self.model_ema.parameters(), self.model.parameters(), ema_decay
            )

        self.log(
            "ema/decay",
            ema_decay,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
        )

    def forward(self, x):
        pass
