"""Every advertised preset and particle-number-head choice must construct a real model."""

from pathlib import Path
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from grand_canonical_generator.dataset.core.vocab import Vocab
from grand_canonical_generator.sampling import _register_resolvers

EXPERIMENTS = [
    "mfi_factorized",
    "lj_factorized",
    "lj_factorized_ideal_gas_reference",
    "lj_factorized_unconstrained",
    "lj_joint",
    "lj_morph",
    "ideal_gas_factorized",
    "ideal_gas_joint",
    "ideal_gas_morph",
]


def configuration(experiment, overrides=()):
    _register_resolvers()
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
        version_base=None,
    ):
        cfg = compose(
            config_name="default", overrides=[f"experiment={experiment}", *overrides]
        )
    OmegaConf.set_struct(cfg, False)
    cfg.data.vocab = Vocab(
        atom_tokens=["CH4", "Si", "O"] if experiment.startswith("mfi") else ["X"],
        charge_tokens=["0"],
    )
    cfg.model.backbone.d_model = 32
    cfg.model.backbone.out_node_nf = 16
    cfg.model.backbone.num_layers = 1
    cfg.model.backbone.nhead = 4
    return cfg


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_supported_model_constructs(experiment):
    cfg = configuration(experiment)
    model = instantiate(cfg.model.module.model, _recursive_=False)
    assert sum(p.numel() for p in model.parameters()) > 0
    if cfg.model.module.particle_number_model is not None:
        particle_number_model = instantiate(cfg.model.module.particle_number_model)
        assert particle_number_model.min_particle_number == 0
        assert particle_number_model.max_particle_number == cfg.data.max_particles


@pytest.mark.parametrize(
    "head", ["mlp_factorial", "mlp_no_factorial", "mlp_unconstrained"]
)
def test_supported_particle_number_head_constructs(head):
    cfg = configuration("mfi_factorized", [f"particle_number={head}"])
    model = instantiate(cfg.model.module.particle_number_model)
    if head != "mlp_unconstrained":
        assert model.include_factorial == (head == "mlp_factorial")
    assert model.max_particle_number == cfg.data.max_particles


def test_lj_ideal_gas_reference_matches_physical_volume():
    import math
    import torch

    cfg = configuration("lj_factorized_ideal_gas_reference")
    model = instantiate(cfg.model.module.particle_number_model)
    assert model.include_factorial
    assert model.reference_log_volume == pytest.approx(math.log(cfg.data.box_length ** 3))
    beta_mu = torch.tensor([-3.5, -2.5])
    reference = torch.distributions.Poisson(
        torch.exp(beta_mu[:, None] + math.log(cfg.data.box_length ** 3))
    ).log_prob(model.particle_numbers)
    reference = reference - torch.logsumexp(reference, dim=1, keepdim=True)
    torch.testing.assert_close(torch.log_softmax(model.logits(beta_mu), dim=1), reference)
