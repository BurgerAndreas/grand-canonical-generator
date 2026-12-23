import hydra
from hydra.core.hydra_config import HydraConfig
import omegaconf
import os
import torch
from copy import deepcopy

# Set GRAND_CANONICAL_GENERATOR_STALL_DUMP to the interval in seconds for thread stack dumps.
if os.environ.get("GRAND_CANONICAL_GENERATOR_STALL_DUMP"):
    import faulthandler
    import sys

    faulthandler.dump_traceback_later(
        int(os.environ["GRAND_CANONICAL_GENERATOR_STALL_DUMP"]), repeat=True, file=sys.stderr
    )
    # Report thread stacks on fatal signals.
    faulthandler.enable(file=sys.stderr, all_threads=True)

# Set GRAND_CANONICAL_GENERATOR_FORCE_MATH_SDP=1 to use the PyTorch math attention backend.
if os.environ.get("GRAND_CANONICAL_GENERATOR_FORCE_MATH_SDP"):
    import torch as _torch

    _torch.backends.cuda.enable_flash_sdp(False)
    _torch.backends.cuda.enable_mem_efficient_sdp(False)
    _torch.backends.cuda.enable_math_sdp(True)

import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.callbacks import LearningRateMonitor
from omegaconf import DictConfig
from omegaconf import OmegaConf
from pytorch_lightning.strategies import DDPStrategy

from grand_canonical_generator.utils.env import load_repo_env
from grand_canonical_generator.utils.loss_weight_calibration import calibrate_loss_weights
from grand_canonical_generator.utils.lr_tuning import tune_learning_rates
from grand_canonical_generator.utils.run_config import (
    apply_midfit_validation_policy,
    bootstrap_run_id,
    build_callbacks,
    install_walltime_signal_handler,
)
from grand_canonical_generator.utils.vocab_utils import init_uniform_prior
from grand_canonical_generator.checkpointing import (
    attach_checkpoint_metadata,
    config_for_checkpoint_training_resume,
)
from grand_canonical_generator.dataset.core.representation import (
    Representation,
    project_distributions_to_representation,
    validate_representation,
)
from grand_canonical_generator.dataset.core.vocab import setup_token_weights
from grand_canonical_generator.model.lightning.base import LightningModuleRates
from grand_canonical_generator.utils.metrics import init_metrics

# resolvers for more complex config expressions
OmegaConf.register_new_resolver("oc.eval", eval)
OmegaConf.register_new_resolver("len", lambda x: len(x))
OmegaConf.register_new_resolver("if", lambda cond, t, f: t if cond else f)
OmegaConf.register_new_resolver("eq", lambda x, y: x == y)

torch.set_float32_matmul_precision(
    os.environ.get("GRAND_CANONICAL_GENERATOR_MATMUL_PRECISION", "high")
)

pl.seed_everything(0)


def setup(cfg: DictConfig, extra_callbacks=None, compile_model: bool = True):
    OmegaConf.set_struct(cfg, False)

    # Model families can opt into fixed-order graph aggregation independently
    # of their attention backend. MFI enables this for training because it is
    # both reproducible and faster; LJ leaves it disabled during training.
    deterministic_graph_reductions = cfg.model.get(
        "deterministic_graph_reductions"
    )
    if deterministic_graph_reductions is not None:
        from grand_canonical_generator.model.backbones import dit as dit_backend

        dit_backend.DETERMINISTIC_GRAPH_REDUCTIONS = bool(
            deterministic_graph_reductions
        )

    # Validate the run's representation against the chosen dataset's class-level
    # CAPABILITIES before doing any data work. Imports the class only — no
    # instantiation, no I/O.
    representation = Representation(cfg.representation)
    dataset_cls = hydra.utils.get_class(cfg.data.datamodule.datasets.train._target_)
    validate_representation(dataset_cls.CAPABILITIES, representation)

    # Instantiate preprocessing to compute distributions from training dataset
    hydra.utils.log.info("Instantiating preprocessing...")
    preprocessing = hydra.utils.instantiate(cfg.data.preprocessing)

    # Extract tokens and distributions from preprocessing
    vocab = preprocessing.vocab
    distributions = preprocessing.distributions

    # Channel A — canonical real frequencies, for loss weighting + metrics.
    loss_weight_distributions = deepcopy(distributions)

    # Channel B supplies atom and charge priors to sampling and interpolation.
    token_prior_distribution = init_uniform_prior(distributions)
    token_prior_distribution = project_distributions_to_representation(
        token_prior_distribution, vocab, representation
    )

    cfg.data.vocab = vocab

    hydra.utils.log.info(
        f"Preprocessing complete.\n"
        f"Found {len(vocab.atom_tokens)} atom tokens: {vocab.atom_tokens}\n"
        f"Found {len(vocab.charge_tokens)} charge tokens: {vocab.charge_tokens}"
    )

    hydra.utils.log.info("Distributions computed from training dataset.")

    # Instantiate datamodule
    hydra.utils.log.info(f"Instantiating <{cfg.data.datamodule._target_}>")
    datamodule: pl.LightningDataModule = hydra.utils.instantiate(
        cfg.data.datamodule,
        _recursive_=False,
        vocab=vocab,
        distributions=token_prior_distribution,
    )
    # Call setup to create datasets with tokens and distributions
    datamodule.setup()

    # Compute token weights for loss weighting (using training-frequency distributions)
    tw = cfg.model.token_weighting
    atom_type_weights, charge_token_weights = setup_token_weights(
        vocab=vocab,
        distributions=loss_weight_distributions,
        weight_alpha=tw.weight_alpha,
        type_loss_token_weights=tw.type_loss_token_weights,
    )

    # Charged molecules are invalid unless the dataset configuration allows them.
    allow_charged = bool(cfg.data.get("allow_charged", False))

    # Use training SMILES for molecular metrics when the dataset supplies them.
    base_dataset = datamodule.train_dataset.base_dataset
    train_smiles = (
        base_dataset.get_all_smiles()
        if hasattr(base_dataset, "get_all_smiles")
        else None
    )
    metrics, stability_metrics, distribution_metrics, batch_metrics = init_metrics(
        train_smiles=train_smiles,
        target_n_atoms_distribution=loss_weight_distributions.n_atoms_distribution,
        atom_type_distribution=loss_weight_distributions.atom_type_distribution,
        charge_type_distribution=loss_weight_distributions.charge_type_distribution,
        atom_tokens=list(vocab.atom_tokens),
        charge_tokens=list(vocab.charge_tokens),
        allow_charged=allow_charged,
        distributions=loss_weight_distributions,
        representation=representation,
    )

    # Instantiate module
    hydra.utils.log.info(f"Instantiating <{cfg.model.module._target_}>")
    module: pl.LightningModule = hydra.utils.instantiate(
        cfg.model.module,
        _recursive_=False,
        distributions=token_prior_distribution,
        loss_weight_distributions=loss_weight_distributions,
        atom_type_weights=atom_type_weights,
        charge_token_weights=charge_token_weights,
        metrics=metrics,
        stability_metrics=stability_metrics,
        distribution_metrics=distribution_metrics,
        batch_metrics=batch_metrics,
        allow_charged=allow_charged,
        # Read from cfg so calibration runs can flip this on by setting
        # `cal_cfg.model.module.log_grad_norms_every_n_steps = 1`. Defaults
        # to 0 (disabled) when the model config doesn't set it.
        log_grad_norms_every_n_steps=cfg.model.module.get(
            "log_grad_norms_every_n_steps", 0
        ),
        representation=representation.value,
    )
    attach_checkpoint_metadata(module, cfg)

    if compile_model:
        module.compile()

    # W&B is explicitly opt-in. By default retain a lightweight local CSV log,
    # so losses, learning rates, and validation metrics remain easy to inspect
    # without starting an external experiment-tracker run.
    logger = False
    if cfg.trainer.do_train:
        logging_cfg = OmegaConf.to_container(cfg.logging, resolve=True)
        wandb_enabled = bool(logging_cfg.pop("enabled", False))
        if wandb_enabled:
            logger = WandbLogger(**logging_cfg)
        else:
            # Hydra does not chdir by default, so resolve its output directory
            # explicitly. Give each Slurm continuation its own CSV directory to
            # prevent CSVLogger from replacing a previous slice's metrics.
            try:
                output_dir = HydraConfig.get().runtime.output_dir
            except ValueError:  # setup() can also be called directly in tests.
                output_dir = "."
            slurm_job_id = os.environ.get("SLURM_JOB_ID")
            logger = CSVLogger(
                save_dir=output_dir,
                name="metrics",
                version=f"job_{slurm_job_id}" if slurm_job_id else None,
            )
    callbacks = build_callbacks(cfg)
    # LearningRateMonitor refuses to run when there is no logger.
    if logger:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    # Instantiate trainer. Multi-GPU: swap the string ``ddp*`` preset for an
    # explicit DDPStrategy so we can drop per-step buffer broadcasts (every
    # registered buffer -- rotary freqs, RBF centres, loss weights -- is an
    # init-time constant, identical across ranks) and use bucket-view gradients.
    # Both cut DDP comm at zero correctness cost.
    trainer_kwargs = OmegaConf.to_container(cfg.trainer.trainer, resolve=True)
    trainer_kwargs = apply_midfit_validation_policy(trainer_kwargs, cfg)

    # Opt-in CUDA timeline for short performance investigations.  Keeping this
    # out of the config preserves the normal training path and avoids creating
    # profiler traces for production jobs.  The schedule intentionally skips
    # startup/first-batch compilation and records a small steady-state window.
    profile_dir = os.environ.get("GRAND_CANONICAL_GENERATOR_PROFILE_DIR")
    if profile_dir:
        from pytorch_lightning.profilers import PyTorchProfiler

        os.makedirs(profile_dir, exist_ok=True)
        trainer_kwargs["profiler"] = PyTorchProfiler(
            dirpath=profile_dir,
            filename="lj_model",
            schedule=torch.profiler.schedule(wait=2, warmup=2, active=6),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(profile_dir),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and str(trainer_kwargs.get("strategy", "")).startswith("ddp"):
        trainer_kwargs["strategy"] = DDPStrategy(
            find_unused_parameters=False,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    trainer = pl.Trainer(
        logger=logger,
        callbacks=callbacks,
        **trainer_kwargs,
    )
    install_walltime_signal_handler()

    return module, datamodule, trainer


def train(module, datamodule, trainer, ckpt_path=None):
    trainer.fit(
        module,
        datamodule=datamodule,
        ckpt_path=ckpt_path,
    )


def validate(module, datamodule, trainer, ckpt_path=None):
    trainer.validate(
        module,
        dataloaders=datamodule.val_dataloader(),
        ckpt_path=ckpt_path,
    )


def predict(module, datamodule, trainer, ckpt_path=None):
    predictions = trainer.predict(
        module,
        dataloaders=datamodule.test_dataloader(),
        ckpt_path=ckpt_path,
    )

    samples = []
    for batch_output in predictions:
        samples.extend(batch_output["samples"])
    torch.save(samples, "samples.pt")


@hydra.main(
    config_path="configs",
    config_name="default",
    version_base="1.1",
)
def main(cfg: omegaconf.DictConfig):
    requested_checkpoint = cfg.trainer.get("checkpoint_path")
    if requested_checkpoint:
        try:
            task_overrides = tuple(HydraConfig.get().overrides.task)
        except ValueError:
            task_overrides = ()
        cfg, config_source, applied, ignored = (
            config_for_checkpoint_training_resume(
                requested_checkpoint,
                task_overrides=task_overrides,
            )
        )
        hydra.utils.log.info(
            f"Resuming from {config_source} checkpoint configuration. "
            f"Applied {len(applied)} runtime overrides."
        )
        if ignored:
            ignored_keys = sorted(
                {token.partition("=")[0].lstrip("+") for token in ignored}
            )
            hydra.utils.log.info(
                "Ignored non-runtime resume overrides: "
                + ", ".join(ignored_keys)
            )

    # Re-seed after Hydra composition so experiments can select independent,
    # reproducible seeds with ``seed=<int>``. The import-time seed above remains
    # a safe default for code paths that call setup() directly.
    pl.seed_everything(int(cfg.get("seed", 0)))

    # Calibration short-circuits the rest of the run: it instantiates its
    # own trainer (with W&B disabled) so the regular setup below is skipped.
    if cfg.trainer.get("do_calibrate_loss_weights", False):
        calibrate_loss_weights(cfg, setup_fn=setup)
        return

    # LR tuning short-circuits the run too: it runs its own short trials (W&B
    # disabled). Run this AFTER freezing calibrated loss weights — an LR found
    # against different weighting is invalid.
    if cfg.trainer.get("do_tune_lr", False):
        tune_learning_rates(cfg, setup_fn=setup)
        return

    ckpt_path = cfg.trainer.checkpoint_path
    weights_path = cfg.trainer.get("weights_path")
    if ckpt_path and weights_path:
        raise ValueError(
            "trainer.checkpoint_path and trainer.weights_path are mutually exclusive"
        )

    # Compile is a *net loss* for the DiT backbone: measured 2.25x slower per step.
    # Data-dependent ops (bincount for node counts, to_dense_batch) shatter the
    # forward into ~24 graph-break fragments; the per-step dynamo/guard overhead at
    # those boundaries swamps the faster in-fragment kernels (not recompiles --
    # dynamic=True avoids those). Default to eager; opt in with GRAND_CANONICAL_GENERATOR_COMPILE=1 only
    # if a backbone is ever shown to benefit. Complements the TORCH_COMPILE_DISABLE
    # convention so a run can't silently land on the slow compiled path.
    compile_model = os.environ.get("GRAND_CANONICAL_GENERATOR_COMPILE", "0") == "1"
    module, datamodule, trainer = setup(cfg, compile_model=compile_model)
    if weights_path:
        from grand_canonical_generator.sampling import load_checkpoint

        load_checkpoint(module, weights_path)

    if cfg.trainer.do_train:
        train(module, datamodule, trainer, ckpt_path)
    if cfg.trainer.do_validate:
        validate(module, datamodule, trainer, ckpt_path)
    if cfg.trainer.do_predict:
        predict(module, datamodule, trainer, ckpt_path)


if __name__ == "__main__":
    load_repo_env()
    bootstrap_run_id()
    main()
