import pytest
import torch
from omegaconf import OmegaConf

from grand_canonical_generator.dataset.core.atomic_data import (
    chembatch_from_lean,
    make_lean_atomic,
)
from grand_canonical_generator.model.backbones.dit import DiTEmbedding


def embedding_config(target, **kwargs):
    return OmegaConf.create({"_target_": target, **kwargs})


def build_embedding():
    return DiTEmbedding(
        atom_type_embedding_args=embedding_config(
            "grand_canonical_generator.model.layers.embedding.Embedding",
            num_embeddings=1,
            embedding_dim=4,
            out_dim=4,
        ),
        time_embedding_args=embedding_config(
            "grand_canonical_generator.model.layers.embedding.TimeEmbedding",
            embedding_dim=4,
            out_dim=4,
        ),
        node_count_embedding_args=embedding_config(
            "grand_canonical_generator.model.layers.embedding.ExtrapolatableCountEmbedding",
            embedding_dim=4,
            out_dim=4,
            min_period=8.0,
            max_period=16.0,
            max_count=8.0,
        ),
        chemical_potential_embedding_args=embedding_config(
            "grand_canonical_generator.model.layers.embedding.ExtrapolatableScalarEmbedding",
            embedding_dim=4,
            out_dim=4,
            min_period=8.0,
            max_period=16.0,
            value_min=-1.0,
            value_max=3.0,
        ),
    )


def graph(mu=None):
    conditions = {}
    if mu is not None:
        conditions["chemical_potential"] = torch.tensor([[mu]])
    return make_lean_atomic(
        x=torch.zeros(1, 3),
        a=torch.zeros(1, dtype=torch.long),
        **conditions,
    )


def test_dit_conditioning_contains_one_mu_embedding_per_graph():
    batch = chembatch_from_lean(
        [graph(0.0), graph(torch.log(torch.tensor(8.0)).item())],
        system_extra_keys=("chemical_potential",),
    )
    _, conditioning = build_embedding()(batch, torch.tensor([[0.2], [0.7]]))
    assert conditioning.shape == (2, 12)
    assert not torch.allclose(conditioning[0, -4:], conditioning[1, -4:])


def test_conditioned_dit_rejects_missing_mu():
    batch = chembatch_from_lean([graph()], system_extra_keys=())
    with pytest.raises(ValueError, match="chemical_potential"):
        build_embedding()(batch, torch.tensor([[0.5]]))
