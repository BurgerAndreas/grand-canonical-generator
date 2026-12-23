import copy
import hydra
import pytorch_lightning as pl
import torch
from grand_canonical_generator.dataset.core.representation import Representation
from grand_canonical_generator.dataset.core.vocab import (
    Distributions,
    Vocab,
    mean_n_atoms_from_pmf,
)
from grand_canonical_generator.flow_matching.assignment import canonicalize_coupling
from grand_canonical_generator.model.insertion_naming import (
    GRAPH,
    PARENT_FREE_HEAD_MODES,
    resolve_head_mode,
    resolve_intensity_mode,
)
from grand_canonical_generator.model.losses.learnable import UnifiedWeightedLoss
from grand_canonical_generator.utils.loss_accumulation import LossAccumulator
from grand_canonical_generator.utils.loss_weighing import (
    ConstantTimeLossWeighting,
    InverseSquaredTimeLossWeighting,
)
from grand_canonical_generator.utils.lr_schedulers import EMADecayScheduler
from grand_canonical_generator.utils.metrics import (
    AtomCountTransitionDiagnostics,
    MetricCollection,
)
from omegaconf import DictConfig
from grand_canonical_generator.model.lightning._setup import SetupMixin
from grand_canonical_generator.model.lightning._training import TrainingMixin
from grand_canonical_generator.model.lightning._validation import ValidationMixin
from grand_canonical_generator.model.lightning._sampling import SamplingMixin
from grand_canonical_generator.model.lightning._optimizer import OptimizerMixin


class LightningModuleRates(
    SetupMixin,
    TrainingMixin,
    ValidationMixin,
    SamplingMixin,
    OptimizerMixin,
    pl.LightningModule,
):
    """Train and sample factorized GCG, joint GCG, and morph models.

    Factorized GCG learns a particle-count distribution and a coordinate flow
    at fixed count. Sampling draws the count before integrating coordinates.
    Joint GCG and morph also use insertion, deletion, and substitution heads
    when the configuration enables them.

    The module combines setup, training, validation, sampling, and optimizer
    mixins. The configured backbone supplies predictions for the active losses.
    Learned insertion heads predict intensities. Schedule rates describe the
    known interpolation hazards.
    """

    LOSS_GROUPS: dict[str, list[str]] = {
        "sub": ["do_sub_a", "sub_a_class"],
        "del": ["do_del"],
        "ins": [
            "ins_intensity",
            "reservoir_ins_intensity",
            "graph_ins_intensity",
            "ins_head",
            "ins_coordinate",
        ],
        "x": ["x"],
        "c": ["c"],
        "lattice": ["lattice"],
        "particle_number": ["particle_number"],
        "gmm_source": ["gmm_source", "gmm_source_variance"],
    }

    def __init__(
        self,
        model: DictConfig,
        integrator: DictConfig,
        loss_weights: DictConfig,
        optimizer_config: DictConfig,
        insertion_params: DictConfig,
        vocab: Vocab,
        distributions: Distributions,
        loss_weight_distributions: Distributions,
        atom_type_weights: torch.Tensor,
        charge_token_weights: torch.Tensor,
        time_dist: DictConfig,
        metrics: MetricCollection,
        stability_metrics: MetricCollection,
        distribution_metrics: MetricCollection | None = None,
        batch_metrics: MetricCollection | None = None,
        n_atoms_strategy: str = "fixed",
        ins_noise_scale: float = 0.25,
        use_learnable_loss_weights: bool = False,
        ema_decay: float = 0.999,
        ema_warmup_steps: int = 0,
        ema_decay_scheduler: EMADecayScheduler | DictConfig | None = None,
        enable_ema: bool = False,
        use_ema_for_eval: bool = False,
        use_self_conditioning: bool = False,
        use_time_weights: bool = False,
        allow_charged: bool = False,
        log_grad_norms_every_n_steps: int = 100,
        grad_norm_log_interval: int = 500,
        magnitude_log_interval: int = 0,
        optimizer_update_log_interval: int = 0,
        grad_norms_granularity: str = "component",
        representation: str | Representation = Representation.POINTCLOUD,
        periodic_position_loss: bool | None = None,
        remove_center_of_mass: bool = False,
        position_loss_time_weighting: str = "auto",
        position_loss_time_weight_clamp_max: float | None = 100.0,
        velocity_target_remaining_floor: float = 1e-05,
        velocity_target_max_norm: float | None = None,
        sanitize_nonfinite_loss: bool = False,
        particle_number_model: DictConfig | None = None,
        particle_number_loss_weight: float = 1.0,
        initialize_graph_intensity_from_mean_count: bool = False,
        learned_gmm_source: DictConfig | None = None,
        gmm_source_loss_weight: float = 0.1,
        gmm_source_variance_reg_weight: float = 0.01,
        gmm_source_coupling: str = "periodic_ot",
    ):
        super().__init__()
        if not 0.0 < velocity_target_remaining_floor <= 1.0:
            raise ValueError(
                f"velocity_target_remaining_floor must lie in (0, 1], got {velocity_target_remaining_floor}"
            )
        self.velocity_target_remaining_floor = float(velocity_target_remaining_floor)
        if velocity_target_max_norm is not None and velocity_target_max_norm <= 0.0:
            raise ValueError(
                f"velocity_target_max_norm must be positive or None, got {velocity_target_max_norm}"
            )
        self.velocity_target_max_norm = (
            None
            if velocity_target_max_norm is None
            else float(velocity_target_max_norm)
        )
        self.sanitize_nonfinite_loss = bool(sanitize_nonfinite_loss)
        self.remove_center_of_mass = bool(remove_center_of_mass)
        self.model = hydra.utils.instantiate(model)
        self.model.particle_number_model = (
            hydra.utils.instantiate(particle_number_model)
            if particle_number_model is not None
            else None
        )
        if particle_number_loss_weight < 0.0:
            raise ValueError("particle_number_loss_weight must be non-negative")
        self.particle_number_loss_weight = float(particle_number_loss_weight)
        box = getattr(distributions, "periodic_box_size", None)
        if learned_gmm_source is not None:
            if box is None:
                raise ValueError(
                    "learned_gmm_source requires distributions.periodic_box_size"
                )
            self.model.learned_gmm_source = hydra.utils.instantiate(
                learned_gmm_source, periodic_box_size=float(box)
            )
        else:
            self.model.learned_gmm_source = None
        if gmm_source_loss_weight < 0.0:
            raise ValueError("gmm_source_loss_weight must be non-negative")
        if gmm_source_variance_reg_weight < 0.0:
            raise ValueError("gmm_source_variance_reg_weight must be non-negative")
        self.gmm_source_loss_weight = float(gmm_source_loss_weight)
        self.gmm_source_variance_reg_weight = float(gmm_source_variance_reg_weight)
        self.gmm_source_coupling = str(gmm_source_coupling)
        if self.gmm_source_coupling not in {"periodic_ot", "independent"}:
            raise ValueError(
                "gmm_source_coupling must be 'periodic_ot' or 'independent'"
            )
        self.vocab = vocab
        self.distributions = distributions
        has_periodic_box = getattr(distributions, "periodic_box_size", None) is not None
        self.periodic_position_loss = (
            has_periodic_box
            if periodic_position_loss is None
            else bool(periodic_position_loss)
        )
        if self.periodic_position_loss and (not has_periodic_box):
            raise ValueError(
                "periodic_position_loss requires distributions.periodic_box_size"
            )
        self.loss_weight_distributions = loss_weight_distributions
        self.ins_noise_scale = ins_noise_scale
        self.allow_charged = allow_charged
        self.representation = Representation(representation)
        self.predict_lattice = self.representation.requires_lattice
        self.enable_ema = bool(enable_ema)
        self.ema_decay = float(ema_decay)
        self.ema_warmup_steps = max(0, int(ema_warmup_steps))
        if isinstance(ema_decay_scheduler, DictConfig):
            ema_decay_scheduler = hydra.utils.instantiate(ema_decay_scheduler)
        self.ema_decay_scheduler = ema_decay_scheduler
        self.use_ema_for_eval = bool(use_ema_for_eval)
        self.use_self_conditioning = bool(use_self_conditioning)
        self.insertion_params = insertion_params
        self.ins_head_mode = resolve_head_mode(insertion_params, default="gmm")
        self._has_ins_head = getattr(self.model, "ins_head", None) is not None
        self._has_multi_heads = getattr(self.model, "heads", None) is not None
        self._has_reservoir_head = (
            getattr(self.model, "reservoir_insertion_head", None) is not None
        )
        self._has_insertion_location_head = (
            getattr(self.model, "insertion_location_head", None) is not None
        )
        self._train_insertion_cfm = (
            self.ins_head_mode == "insertion_cfm" and self._has_insertion_location_head
        )
        self.insertion_coordinate_coupling = canonicalize_coupling(
            insertion_params.get("coordinate_coupling", "independent")
        )
        if self.insertion_coordinate_coupling == "equivariant_ot":
            raise ValueError(
                "insertion coordinate coupling must be 'independent' or 'periodic_ot'"
            )
        if self.insertion_coordinate_coupling == "periodic_ot" and insertion_params.get(
            "sequential_sibling_conditioning", False
        ):
            raise ValueError(
                "periodic insertion coordinate coupling is incompatible with sequential sibling conditioning"
            )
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
        if initialize_graph_intensity_from_mean_count:
            if self.insertion_intensity_mode != GRAPH:
                raise ValueError(
                    "initialize_graph_intensity_from_mean_count requires insertion_intensity_mode='graph'"
                )
            reservoir_head = getattr(self.model, "reservoir_insertion_head", None)
            if reservoir_head is None:
                raise ValueError(
                    "graph-intensity initialization requires a reservoir insertion head"
                )
            pmf = getattr(distributions, "n_atoms_distribution", None)
            if pmf is None:
                raise ValueError(
                    "graph-intensity initialization requires distributions.n_atoms_distribution"
                )
            mean_count = mean_n_atoms_from_pmf(pmf)
            reservoir_head.initialize_unconditional_rate(mean_count)
            print(f"Initialized graph insertion intensity to E[N]={mean_count:.4f}")
        self.coordinate_parametrization = (
            insertion_params.get("coordinate_parametrization", "velocity")
            if hasattr(insertion_params, "get")
            else getattr(insertion_params, "coordinate_parametrization", "velocity")
        )
        if self.coordinate_parametrization not in {"velocity", "endpoint"}:
            raise ValueError(
                "coordinate_parametrization must be 'velocity' or 'endpoint'"
            )
        if (
            self.insertion_intensity_mode == GRAPH
            and self.representation is not Representation.POINTCLOUD
        ):
            raise ValueError(
                "graph insertion intensities currently support single-species point clouds; heterogeneous or bonded systems require graph-level categorical and topology attributes"
            )
        self.n_atoms_strategy = n_atoms_strategy
        if not self._has_multi_heads:
            if self.n_atoms_strategy != "fixed":
                raise ValueError(
                    "omitting MultiHeadModule requires n_atoms_strategy='fixed'"
                )
            if self.representation.requires_charges:
                raise ValueError(
                    "omitting MultiHeadModule requires a pointcloud representation"
                )
        if (
            self.model.particle_number_model is not None
            and self.n_atoms_strategy != "fixed"
        ):
            raise ValueError(
                "particle_number_model requires n_atoms_strategy='fixed'; sample the terminal factorized, then run fixed-count geometry"
            )
        if (
            self.model.learned_gmm_source is not None
            and self.n_atoms_strategy != "fixed"
        ):
            raise ValueError(
                "learned_gmm_source currently supports factorized / fixed-N geometry only (n_atoms_strategy='fixed')"
            )
        self.time_dist = hydra.utils.instantiate(time_dist)
        self.integrator = hydra.utils.instantiate(
            integrator, distributions=self.distributions
        )
        self.register_buffer("atom_type_weights", atom_type_weights)
        self.register_buffer("charge_token_weights", charge_token_weights)
        self.metrics = metrics
        self.stability_metrics = stability_metrics
        self.distribution_metrics = distribution_metrics
        self.atom_count_transition_diagnostics = AtomCountTransitionDiagnostics()
        self.batch_metrics = batch_metrics
        self.model_ema = None
        if self.enable_ema or self.use_ema_for_eval:
            self.model_ema = copy.deepcopy(self.model)
            for p in self.model_ema.parameters():
                p.requires_grad = False
            self.model_ema.eval()
        loss_weight_values = {k: float(v) for k, v in loss_weights.items()}
        self.loss_weight_wrapper = UnifiedWeightedLoss(
            manual_weights=loss_weight_values,
            component_keys=list(loss_weight_values.keys()),
            use_learnable=use_learnable_loss_weights,
        )
        position_loss_time_weighting = str(position_loss_time_weighting)
        if position_loss_time_weighting == "auto":
            position_loss_time_weighting = (
                "constant"
                if self.integrator.position_parameterization == "velocity"
                else "inverse_squared"
            )
        if position_loss_time_weighting == "constant":
            position_time_weight = ConstantTimeLossWeighting()
        elif position_loss_time_weighting == "inverse_squared":
            position_time_weight = InverseSquaredTimeLossWeighting(
                clamp_max=position_loss_time_weight_clamp_max
            )
        else:
            raise ValueError(
                "position_loss_time_weighting must be 'auto', 'constant', or 'inverse_squared'"
            )
        if use_time_weights:
            time_weights = {
                "x": position_time_weight,
                "c": lambda t: self.integrator.sub_schedule.rate(t).clamp(max=100.0),
                "ins": lambda t: self.integrator.ins_schedule.rate(t).clamp(max=100.0),
                "del": lambda t: self.integrator.del_schedule.rate(t).clamp(max=100.0),
                "sub": lambda t: self.integrator.sub_schedule.rate(t).clamp(max=100.0),
            }
        else:
            time_weights = {
                "x": position_time_weight,
                "c": lambda t: self.integrator.sub_schedule.rate(t).clamp(max=100.0),
            }
        if self.predict_lattice:
            time_weights["lattice"] = InverseSquaredTimeLossWeighting(clamp_max=100.0)
        self.loss_accumulator = LossAccumulator(
            self.loss_weight_wrapper, self.LOSS_GROUPS, self.device, time_weights
        )
        self.optimizer_config = optimizer_config
        self.log_grad_norms_every_n_steps = int(log_grad_norms_every_n_steps)
        self.grad_norm_log_interval = int(grad_norm_log_interval)
        self.magnitude_log_interval = int(magnitude_log_interval)
        self.optimizer_update_log_interval = int(optimizer_update_log_interval)
        if grad_norms_granularity not in {"component", "group", "both"}:
            raise ValueError(
                f"grad_norms_granularity must be one of component/group/both, got {grad_norms_granularity!r}"
            )
        self.grad_norms_granularity = grad_norms_granularity
        self.is_compiled = False
        self.save_hyperparameters(
            ignore=[
                "ema_decay_scheduler",
                "metrics",
                "stability_metrics",
                "distribution_metrics",
                "batch_metrics",
                "particle_number_model",
            ]
        )

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Embed the versioned resolved configuration and provenance."""
        from grand_canonical_generator.checkpointing import embed_checkpoint_metadata

        embed_checkpoint_metadata(self, checkpoint)


if __name__ == "__main__":
    model = LightningModuleRates()
    trainer = pl.Trainer()
    trainer.fit(model)
