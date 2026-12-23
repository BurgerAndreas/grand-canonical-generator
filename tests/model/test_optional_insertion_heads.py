from omegaconf import OmegaConf
import torch
import torch.nn as nn

from grand_canonical_generator.model.layers.heads import MultiHeadModule
from grand_canonical_generator.model.losses.functional import rate_loss
from grand_canonical_generator.model.lightning._training import (
    _unused_module_dummy_loss,
)


def test_unused_module_dummy_loss_keeps_parameters_in_graph():
    linear = nn.Linear(2, 2)
    loss = _unused_module_dummy_loss(linear)
    loss.backward()
    assert linear.weight.grad is not None
    assert torch.count_nonzero(linear.weight.grad) == 0


def test_insertion_intensity_is_positive_float32_under_amp():
    config = OmegaConf.create(
        {
            "node_heads": {
                "ins_intensity_head": {
                    "input_dim": 4,
                    "output_dim": 1,
                    "hidden_dim": 4,
                },
                "do_del_head": {
                    "input_dim": 4,
                    "output_dim": 1,
                    "hidden_dim": 4,
                },
            }
        }
    )
    heads = MultiHeadModule(config, fuse_parallel_heads=True)
    with torch.no_grad():
        heads.heads["ins_intensity_head"].mlp[-1].bias.fill_(-100.0)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        intensity = heads(torch.zeros(2, 4), None)["ins_intensity_head"]

    assert intensity.dtype == torch.float32
    assert torch.isfinite(intensity).all()
    assert (intensity > 0).all()


def test_rate_loss_floors_zero_rate_before_poisson_nll():
    loss, mask = rate_loss(
        torch.zeros(2),
        torch.tensor([0.0, 1.0]),
        torch.tensor([0, 0]),
        num_graphs=1,
    )

    assert torch.isfinite(loss)
    assert mask.tolist() == [[True]]
