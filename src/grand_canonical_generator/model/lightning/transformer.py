import torch.distributed as dist

from grand_canonical_generator.model.lightning.base import LightningModuleRates
from external_code.muon import (
    MuonWithAuxAdam,
    SingleDeviceMuonWithAuxAdam,
)
import os
from omegaconf import OmegaConf
import hydra


class LightningModuleRatesTransformer(LightningModuleRates):
    """Train DiT models with the configured optimizer and learning-rate schedule."""

    def configure_optimizers(self):
        opt_cfg = self.optimizer_config.optimizer

        # Collect all trainable parameters. Filter out frozen params: the Muon
        # path below forces a zero grad for any param whose .grad is None and
        # then applies decoupled weight decay (p *= 1 - lr*wd), so a frozen
        # backbone left in the optimizer would slowly decay despite never
        # receiving a real gradient.
        params = [p for p in self.model.parameters() if p.requires_grad]
        if (
            self.loss_weight_wrapper.use_learnable
            and self.loss_weight_wrapper.learnable_wrapper is not None
        ):
            params.extend(list(self.loss_weight_wrapper.learnable_wrapper.parameters()))

        if "_target_" in opt_cfg:
            # Standard optimizer — instantiate directly via Hydra (e.g. torch.optim.AdamW)
            optimizer = hydra.utils.instantiate(opt_cfg, params=params)
            # Single group — label for per-group grad-norm logging.
            self._optimizer_group_names = ["all"]
        else:
            # Muon path: param groups routed by parameter shape and origin.
            # When ``intensity_optimizer`` is present, isolate the reservoir
            # intensity head so it can use a lower peak LR than other heads.
            # Otherwise, route parameters to the standard three groups.
            backbone_param_ids = {id(p) for p in self.model.backbone.parameters()}
            intensity_cfg = getattr(
                self.optimizer_config, "intensity_optimizer", None
            )
            intensity_param_ids = set()
            if intensity_cfg is not None:
                reservoir_head = getattr(self.model, "reservoir_insertion_head", None)
                if reservoir_head is not None:
                    intensity_param_ids = {
                        id(p) for p in reservoir_head.parameters() if p.requires_grad
                    }
            particle_number_cfg = getattr(
                self.optimizer_config, "particle_number_optimizer", None
            )
            particle_number_param_ids = set()
            if particle_number_cfg is not None:
                particle_number_model = getattr(
                    self.model, "particle_number_model", None
                )
                if particle_number_model is not None:
                    particle_number_param_ids = {
                        id(p)
                        for p in particle_number_model.parameters()
                        if p.requires_grad
                    }
            muon_params = []
            high_lr_params = []
            intensity_params = []
            particle_number_params = []
            adam_params = []
            for p in self.model.parameters():
                if not p.requires_grad:
                    continue  # never route frozen params into an optimizer group
                if id(p) in intensity_param_ids:
                    intensity_params.append(p)
                elif id(p) in particle_number_param_ids:
                    particle_number_params.append(p)
                elif id(p) in backbone_param_ids and p.ndim >= 2:
                    muon_params.append(p)
                elif id(p) not in backbone_param_ids and p.ndim >= 2:
                    high_lr_params.append(p)
                else:
                    adam_params.append(p)

            print(
                f"Muon params: {len(muon_params)}, High LR params: {len(high_lr_params)}, "
                f"Intensity params: {len(intensity_params)}, "
                f"Particle-number params: {len(particle_number_params)}, "
                f"Adam params: {len(adam_params)}"
            )

            if (
                self.loss_weight_wrapper.use_learnable
                and self.loss_weight_wrapper.learnable_wrapper is not None
            ):
                adam_params.extend(
                    list(self.loss_weight_wrapper.learnable_wrapper.parameters())
                )
            aux_cfg = self.optimizer_config.aux_optimizer
            emb_cfg = self.optimizer_config.emb_optimizer
            param_groups = [
                dict(
                    params=adam_params,
                    lr=aux_cfg.lr,
                    betas=tuple(aux_cfg.betas),
                    eps=aux_cfg.get("eps", 1e-10),
                    weight_decay=aux_cfg.weight_decay,
                    use_muon=False,
                ),
                dict(
                    params=high_lr_params,
                    lr=emb_cfg.lr,
                    betas=tuple(aux_cfg.betas),
                    eps=aux_cfg.get("eps", 1e-10),
                    weight_decay=aux_cfg.weight_decay,
                    use_muon=False,
                ),
                dict(
                    params=muon_params,
                    lr=opt_cfg.lr,
                    momentum=opt_cfg.momentum,
                    weight_decay=opt_cfg.weight_decay,
                    use_muon=True,
                ),
            ]
            group_names = ["adam_aux", "high_lr", "muon"]
            if intensity_params:
                param_groups.insert(
                    2,
                    dict(
                        params=intensity_params,
                        lr=intensity_cfg.lr,
                        betas=tuple(aux_cfg.betas),
                        eps=aux_cfg.get("eps", 1e-10),
                        weight_decay=aux_cfg.weight_decay,
                        use_muon=False,
                    ),
                )
                group_names.insert(2, "intensity")
            if particle_number_params:
                param_groups.insert(
                    2,
                    dict(
                        params=particle_number_params,
                        lr=particle_number_cfg.lr,
                        betas=tuple(particle_number_cfg.get("betas", aux_cfg.betas)),
                        eps=particle_number_cfg.get("eps", aux_cfg.get("eps", 1e-10)),
                        weight_decay=particle_number_cfg.get("weight_decay", 0.0),
                        use_muon=False,
                    ),
                )
                group_names.insert(2, "particle_number")
            if dist.is_initialized():
                optimizer = MuonWithAuxAdam(param_groups)
            else:
                optimizer = SingleDeviceMuonWithAuxAdam(param_groups)
            # Names aligned with param_groups order above, for per-group
            # grad-norm logging (grad_2.0_norm_pg/<name>). The AdamW-style aux /
            # embedding-matrix groups clip independently of the orthogonalized
            # Muon group, so watch these to see which group clipping hits.
            self._optimizer_group_names = group_names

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

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": self.optimizer_config.interval,
                "monitor": self.optimizer_config.monitor,
            },
            "monitor": self.optimizer_config.monitor,
        }
