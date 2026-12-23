"""Dependency-free regression checks for chemical-potential conditioning."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from grand_canonical_generator.dataset.core.atomic_data import chembatch_from_lean, make_lean_atomic
from grand_canonical_generator.dataset.core.flow_matching_wrapper import eval_collate_fn
from grand_canonical_generator.dataset.unconditional.ideal_gas import (
    ContinuousActivityIdealGasDataset,
    IdealGasPreprocessing,
    MixedActivityIdealGasDataset,
    PeriodicIdealGasDataset,
    poisson_pmf,
)
from grand_canonical_generator.model.backbones.dit import DiTEmbedding

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def cfg(target, **kwargs):
    return OmegaConf.create({"_target_": target, **kwargs})


def embedding():
    common = dict(embedding_dim=4, out_dim=4)
    return DiTEmbedding(
        atom_type_embedding_args=cfg(
            "grand_canonical_generator.model.layers.embedding.Embedding",
            num_embeddings=1,
            **common,
        ),
        time_embedding_args=cfg(
            "grand_canonical_generator.model.layers.embedding.TimeEmbedding", **common
        ),
        node_count_embedding_args=cfg(
            "grand_canonical_generator.model.layers.embedding.ExtrapolatableCountEmbedding",
            min_period=8.0,
            max_period=16.0,
            max_count=8.0,
            **common,
        ),
        chemical_potential_embedding_args=cfg(
            "grand_canonical_generator.model.layers.embedding.ExtrapolatableScalarEmbedding",
            min_period=8.0,
            max_period=16.0,
            value_min=-1.0,
            value_max=3.0,
            **common,
        ),
    )


def graph(mu):
    return make_lean_atomic(
        x=torch.zeros(1, 3),
        a=torch.zeros(1, dtype=torch.long),
        chemical_potential=torch.tensor([[mu]]),
    )


def main():
    activities = (1.0, 4.0, 8.0)
    prep = IdealGasPreprocessing(activities=activities, max_particles=24)
    expected = torch.stack([poisson_pmf(value, 24) for value in activities]).mean(0)
    assert torch.allclose(prep.distributions.n_atoms_distribution, expected)

    single = PeriodicIdealGasDataset(
        prep.vocab,
        prep.distributions,
        num_samples=1,
        activity=8.0,
        max_particles=24,
        require_archive=False,
    )[0]
    assert torch.allclose(
        single.extra["chemical_potential"], torch.tensor([[math.log(8.0)]])
    )
    continuous = ContinuousActivityIdealGasDataset(
        prep.vocab,
        prep.distributions,
        num_samples=2,
        log_activity_min=0.0,
        log_activity_max=math.log(16.0),
        max_particles=48,
    )
    continuous_a = continuous[1]
    continuous_b = continuous[1]
    assert torch.equal(continuous_a.x, continuous_b.x)
    assert torch.equal(
        continuous_a.extra["chemical_potential"],
        continuous_b.extra["chemical_potential"],
    )
    continuous_mu = float(continuous_a.extra["chemical_potential"].item())
    assert 0.0 <= continuous_mu <= math.log(16.0)

    mixed = MixedActivityIdealGasDataset(
        prep.vocab,
        prep.distributions,
        num_samples=3,
        activities=activities,
        max_particles_by_activity=(16, 16, 24),
        require_archive=False,
    )
    observed = torch.cat(
        [mixed[index].extra["chemical_potential"] for index in range(3)]
    ).flatten()
    assert torch.allclose(observed, torch.log(torch.tensor(activities)))

    batch = chembatch_from_lean(
        [graph(0.0), graph(math.log(8.0))],
        system_extra_keys=("chemical_potential",),
    )
    _, condition = embedding()(batch, torch.tensor([[0.2], [0.7]]))
    assert condition.shape == (2, 12)
    assert not torch.allclose(condition[0, -4:], condition[1, -4:])

    # The evaluation prior uses pydantic graph objects; custom thermodynamic
    # controls must survive that batching path as well as the lean train path.
    eval_graphs = [graph(0.0).to_chem_atomic(), graph(math.log(8.0)).to_chem_atomic()]
    eval_batch, _ = eval_collate_fn([(g, g) for g in eval_graphs])
    assert torch.allclose(
        eval_batch.chemical_potential.flatten(),
        torch.tensor([0.0, math.log(8.0)]),
    )

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.1"):
        composed = compose(
            config_name="default",
            overrides=["experiment=ideal_gas_joint"],
        )
    assert composed.integrator.integrator.position_parameterization == "velocity"
    assert composed.integrator.integrator.graph_insertion_event_model == "poisson"
    assert composed.model.module.model.chemical_potential_embedding_args is not None
    assert composed.task.n_atoms_strategy == "uniform"
    assert composed.data.source_uniform_min == 0
    assert composed.data.source_uniform_max == 16
    assert composed.model.module.model.ideal_gas_mu_intensity_skip is False
    assert composed.heads.reservoir_insertion_head.rate_parameterization == "softplus"
    assert composed.data.datamodule.datasets.train._target_.endswith(
        "ContinuousActivityIdealGasDataset"
    )

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.1"):
        interpolation = compose(
            config_name="default",
            overrides=[
                "experiment=ideal_gas_joint",
                "system=ideal_gas_mu_interpolation",
            ],
        )
        extrapolation = compose(
            config_name="default",
            overrides=[
                "experiment=ideal_gas_joint",
                "system=ideal_gas_mu_extrapolation",
            ],
        )
        continuous_cfg = compose(
            config_name="default",
            overrides=["experiment=ideal_gas_joint"],
        )
    training_activities = [1.0, 2.0, 4.0, 8.0, 16.0]
    assert interpolation.data.activities == training_activities
    assert extrapolation.data.activities == training_activities
    assert interpolation.data.heldout_activities == [6.0, 12.0]
    assert extrapolation.data.heldout_activities == [24.0, 32.0]
    assert interpolation.data.max_particles == 48
    assert extrapolation.data.max_particles == 80
    assert interpolation.embeddings.node_count_embedding.max_count == 128.0
    assert continuous_cfg.data.datamodule.datasets.train._target_.endswith(
        "ContinuousActivityIdealGasDataset"
    )
    assert continuous_cfg.model.module.model.ideal_gas_mu_intensity_skip is False
    assert continuous_cfg.task.n_atoms_strategy == "uniform"
    assert interpolation.data.datamodule.datasets.val[0]._target_.endswith(
        "MixedActivityIdealGasDataset"
    )
    assert interpolation.data.datamodule.datasets.test[0]._target_.endswith(
        "MixedActivityIdealGasDataset"
    )
    print("chemical-potential conditioning validation passed")


if __name__ == "__main__":
    main()
