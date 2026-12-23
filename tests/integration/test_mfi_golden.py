"""Fixed predictions from the archived paper implementation, with real geometry."""

import json
from pathlib import Path

import hydra
import torch

from omegaconf import OmegaConf
from grand_canonical_generator.dataset.core.atomic_data import (
    chembatch_from_graphs,
    make_lean_atomic,
)
from grand_canonical_generator.sampling import _register_resolvers

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def build_reference_model(fixture):
    _register_resolvers()
    torch.manual_seed(fixture.get("seed", 0))
    config = OmegaConf.create(fixture["model_config"])
    return hydra.utils.instantiate(config, _recursive_=False).eval()


def compare_predictions(fixture, model):
    framework = chembatch_from_graphs(
        [
            make_lean_atomic(
                x=torch.tensor(fixture["framework_positions"]),
                a=torch.tensor(fixture["framework_types"], dtype=torch.long),
            )
        ]
    )
    for case in fixture["cases"]:
        n = len(case["positions"])
        graph = make_lean_atomic(
            x=torch.tensor(case["positions"]).reshape(n, 3),
            a=torch.zeros(n, dtype=torch.long),
            state_condition=torch.tensor([case["state_condition"]]),
            chemical_potential=torch.zeros(1, 1),
        )
        batch = chembatch_from_graphs(
            [graph], system_extra_keys=("state_condition", "chemical_potential")
        )
        batch.framework = framework
        with torch.no_grad():
            actual = model(batch, torch.tensor([case["time"]]))["pos_head"]
        expected = torch.tensor(case["expected"]).reshape(n, 3)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def test_paper_architecture_matches_archived_predictions():
    fixture = json.loads((FIXTURES / "mfi_architecture_golden.json").read_text())
    compare_predictions(fixture, build_reference_model(fixture))


def test_mfi_empty_graph_has_finite_outputs():
    fixture = json.loads((FIXTURES / "mfi_architecture_golden.json").read_text())
    model = build_reference_model(fixture)
    framework = chembatch_from_graphs(
        [
            make_lean_atomic(
                x=torch.tensor(fixture["framework_positions"]),
                a=torch.tensor(fixture["framework_types"], dtype=torch.long),
            )
        ]
    )
    empty = make_lean_atomic(
        x=torch.empty(0, 3),
        a=torch.empty(0, dtype=torch.long),
        state_condition=torch.tensor([[-2.3, 0.0]]),
        chemical_potential=torch.zeros(1, 1),
    )
    batch = chembatch_from_graphs(
        [empty], system_extra_keys=("state_condition", "chemical_potential")
    )
    batch.framework = framework
    with torch.no_grad():
        outputs = model(batch, torch.tensor([0.5]))
    assert outputs["pos_head"].shape == (0, 3)
    assert all(torch.isfinite(v).all() for v in outputs.values() if torch.is_tensor(v))
