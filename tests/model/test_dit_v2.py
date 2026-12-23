"""PBC-adapted Morph modern DiT v2 architecture and config tests."""

import torch
from omegaconf import OmegaConf

from grand_canonical_generator.model.backbones.dit_v2 import (
    ModernDiTBackboneV2,
    ResidualCoordinateReadout,
)


def _rbf_config():
    return OmegaConf.create(
        {
            "_target_": (
                "grand_canonical_generator.model.layers.embedding.RBFEmbedding"
            ),
            "num_rbf": 8,
            "rbf_dmax": 3.5,
            "out_dim": 4,
            "dropout": 0.0,
            "trainable": False,
        }
    )


def test_residual_coordinate_readout_starts_at_zero():
    readout = ResidualCoordinateReadout(16, 32, output_init_std=0.0)
    output = readout(torch.randn(7, 16))
    assert torch.equal(output, torch.zeros_like(output))


def test_backbone_supports_pbc_and_empty_graph_reservoir():
    model = ModernDiTBackboneV2(
        d_input=4,
        d_cond=6,
        d_model=32,
        out_node_nf=16,
        num_layers=2,
        nhead=4,
        ffn_multiple_of=8,
        periodic_box_size=3.4641016151377544,
        use_absolute_position_embedding=True,
        position_output_mode="displacement",
        use_geometry_attention_bias=True,
        num_radius_graph_updates=0,
        rbf_embedding_args=_rbf_config(),
        fuse_adaln_projections=True,
    )
    atom_embedding = torch.randn(3, 4)
    positions = torch.randn(3, 3)
    batch = torch.zeros(3, dtype=torch.long)
    conditioning = torch.randn(2, 6)

    node_h, predicted, reservoir_h = model(
        atom_embedding,
        positions,
        conditioning,
        batch,
        max_seqlen=3,
    )

    assert node_h.shape == (3, 16)
    assert predicted.shape == (3, 3)
    assert reservoir_h.shape == (2, 16)
    torch.testing.assert_close(predicted, positions)
    assert model.geometry_attention_bias_block_mask == (True, False)
