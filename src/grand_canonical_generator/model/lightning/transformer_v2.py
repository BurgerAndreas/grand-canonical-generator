"""Morph V2 optimizer routing for DiT training."""

from __future__ import annotations

import hydra
import torch.distributed as dist
from omegaconf import OmegaConf

from external_code.muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
from grand_canonical_generator.model.lightning.transformer import (
    LightningModuleRatesTransformer,
)


class LightningModuleRatesTransformerV2(LightningModuleRatesTransformer):
    """Route only Transformer-body matrices through Muon.

    Morph V2 sends embeddings, prediction heads, and its coordinate readout to
    auxiliary AdamW. The adapted equivariant coordinate readout follows the
    same rule.
    """

    _COORDINATE_READOUT_PREFIXES = (
        "backbone.pos_out.",
        "backbone.pos_pair_weight.",
    )

    @classmethod
    def _use_muon(cls, name, parameter) -> bool:
        """Return whether a named parameter belongs in the Muon group."""
        name = name.removeprefix("_orig_mod.")
        return (
            parameter.ndim >= 2
            and name.startswith("backbone.")
            and not name.startswith(cls._COORDINATE_READOUT_PREFIXES)
        )

    def configure_optimizers(self):
        opt_cfg = self.optimizer_config.optimizer
        params = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        learnable_loss_parameters = []
        if (
            self.loss_weight_wrapper.use_learnable
            and self.loss_weight_wrapper.learnable_wrapper is not None
        ):
            learnable_loss_parameters = list(
                self.loss_weight_wrapper.learnable_wrapper.parameters()
            )
            params.extend(learnable_loss_parameters)

        if "_target_" in opt_cfg:
            optimizer = hydra.utils.instantiate(opt_cfg, params=params)
            self._optimizer_group_names = ["all"]
        else:
            muon_params, adam_params = [], []
            for name, parameter in self.model.named_parameters():
                if not parameter.requires_grad:
                    continue
                target = (
                    muon_params
                    if self._use_muon(name, parameter)
                    else adam_params
                )
                target.append(parameter)
            adam_params.extend(learnable_loss_parameters)

            aux_cfg = self.optimizer_config.aux_optimizer
            named_groups = [
                (
                    "adam_aux",
                    dict(
                        params=adam_params,
                        lr=aux_cfg.lr,
                        betas=tuple(aux_cfg.betas),
                        eps=aux_cfg.get("eps", 1e-10),
                        weight_decay=aux_cfg.weight_decay,
                        use_muon=False,
                    ),
                ),
                (
                    "muon",
                    dict(
                        params=muon_params,
                        lr=opt_cfg.lr,
                        momentum=opt_cfg.momentum,
                        weight_decay=opt_cfg.weight_decay,
                        use_muon=True,
                    ),
                ),
            ]
            named_groups = [
                (name, group) for name, group in named_groups if group["params"]
            ]
            parameter_groups = [group for _, group in named_groups]
            optimizer = (
                MuonWithAuxAdam(parameter_groups)
                if dist.is_initialized()
                else SingleDeviceMuonWithAuxAdam(parameter_groups)
            )
            self._optimizer_group_names = [name for name, _ in named_groups]

        scheduler_config = dict(
            OmegaConf.to_container(self.optimizer_config.scheduler, resolve=True)
        )
        scheduler_config["optimizer"] = optimizer
        max_steps = int(self.trainer.max_steps)
        if max_steps < 1:
            raise ValueError(
                "trainer.max_steps must be positive when configuring the LR scheduler"
            )
        scheduler_config["total_steps"] = max_steps
        warmup_fraction = float(scheduler_config.pop("warmup_fraction", 0.1))
        if not 0.0 <= warmup_fraction < 1.0:
            raise ValueError("scheduler.warmup_fraction must lie in [0, 1)")
        scheduler_config["warmup_steps"] = max(1, int(warmup_fraction * max_steps))
        scheduler = hydra.utils.instantiate(scheduler_config)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": self.optimizer_config.interval,
                "monitor": self.optimizer_config.monitor,
            },
            "monitor": self.optimizer_config.monitor,
        }
