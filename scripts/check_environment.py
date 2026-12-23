"""Check the installed runtime, periodic graph operations, and DiT gradients."""

import argparse
import importlib.metadata
import json
import platform
import sys

import torch
import torch_geometric

from grand_canonical_generator.model.backbones.dit import DiTBackbone
from grand_canonical_generator.utils.periodic import periodic_radius_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this allocation")
    try:
        importlib.metadata.version("torch-cluster")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError("Remove the unused torch-cluster package: uv sync --locked --group dev")

    torch.manual_seed(19)
    device = torch.device(args.device)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], device=device, requires_grad=True
    )
    batch = torch.zeros(2, dtype=torch.long, device=device)
    rows, columns, displacement = periodic_radius_graph(positions, batch, 4.0, 0.5)
    assert rows.numel() == columns.numel() == 2
    assert bool((rows != columns).all())
    displacement.square().sum().backward()
    assert positions.grad is not None and bool(torch.isfinite(positions.grad).all())

    model = DiTBackbone(
        d_input=8, d_cond=8, d_model=32, out_node_nf=16, num_layers=1,
        nhead=4, periodic_box_size=4.0, use_absolute_position_embedding=False,
        rbf_embedding_args={
            "_target_": "grand_canonical_generator.model.layers.embedding.RBFEmbedding",
            "num_rbf": 8, "rbf_dmax": 4.0, "out_dim": 8, "trainable": False,
        },
        position_output_mode="equivariant_displacement", equivariant_output_pairs="all_pairs",
        use_geometry_attention_bias=False, radius_graph_cutoff=None,
        num_radius_graph_updates=0, allow_geometry_blind_attention=True,
    ).to(device)
    features = torch.randn(2, 8, device=device, requires_grad=True)
    condition = torch.randn(1, 8, device=device)
    outputs = model(features, positions.detach(), condition, batch, 2)
    loss = sum(value.square().mean() for value in outputs if value is not None)
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert features.grad is not None and bool(torch.isfinite(features.grad).all())
    if args.device == "cuda":
        torch.cuda.synchronize()
    print(json.dumps({
        "python": sys.version.split()[0], "glibc": platform.libc_ver(),
        "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
        "cuda": torch.version.cuda, "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "periodic_graph_and_dit_gradients": "passed", "torch_cluster": "not installed",
    }, indent=2))


if __name__ == "__main__":
    main()
