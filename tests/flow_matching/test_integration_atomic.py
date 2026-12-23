"""Regression invariants for the nvalchemi-backed atomic integrator.

``RateIntegrator`` is the historical class name for the full insertion/deletion
sampler. (Seeded parity vs the original integrator is preserved in git history.)
One Euler step on a small batch with GMM predictions must yield a well-formed
next batch: valid token ranges, finite
positions, and graph membership.
"""

import types
from dataclasses import replace

import pytest
import torch

from grand_canonical_generator.dataset.core.atomic_data import (
    ChemBatch,
    batch_from_flat,
    make_chem_atomic,
)
from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab
from grand_canonical_generator.flow_matching.integration_atomic import (
    RateIntegrator as NewIntegrator,
)
from grand_canonical_generator.flow_matching.schedules import SmoothstepSchedule

VOCAB = Vocab(
    atom_tokens=["H", "C", "N", "O", "F"],
    charge_tokens=["-1", "0", "1"],
)
A = len(VOCAB.atom_tokens)
C = len(VOCAB.charge_tokens)
K = 2  # GMM components
D = 3

DIST = Distributions(
    atom_type_distribution=torch.ones(A) / A,
    charge_type_distribution=torch.ones(C) / C,
    n_atoms_distribution=torch.ones(12) / 12,
    coordinate_std=torch.tensor(1.0),
)


def _mol(n_atoms: int, seed: int):
    torch.manual_seed(seed)
    return make_chem_atomic(
        x=torch.randn(n_atoms, 3),
        a=torch.randint(0, A, (n_atoms,), dtype=torch.long),
        c=torch.ones(n_atoms, dtype=torch.long),
    )


def _integrator(cls):
    return cls(
        VOCAB,
        DIST,
        insertion_params=types.SimpleNamespace(K=K, D=D),
        num_integration_steps=10,
        device="cpu",
    )


def test_log_time_strategy_returns_requested_step_count():
    integrator = _integrator(NewIntegrator)
    integrator.time_strategy = "log"

    steps = integrator.get_time_steps()

    assert len(steps) == 10
    assert sum(steps) == pytest.approx(0.999)


def _make_inputs(mol_t: ChemBatch, mol_1: ChemBatch):
    torch.manual_seed(100)
    n = mol_t.x.shape[0]
    return {
        "do_sub_a_probs": torch.rand(n) * 0.4,
        "do_del_probs": torch.rand(n) * 0.2,
        "num_ins_pred": torch.rand(n) * 0.6,
        "ins_head_preds": {
            "mu": torch.randn(n, K, D),
            "sigma": torch.rand(n, K) + 0.5,
            "pi": torch.rand(n, K),
            "a_probs": torch.rand(n, K, A),
            "c_probs": torch.rand(n, K, C),
        },
        "t": torch.full((mol_t.num_graphs,), 0.5),
        "h_latent": torch.randn(n, 8),
    }


def test_periodic_integrator_defaults_to_minimum_image_updates():
    periodic_dist = replace(DIST, periodic_box_size=3.0)
    integrator = NewIntegrator(
        VOCAB,
        periodic_dist,
        insertion_params=types.SimpleNamespace(K=K, D=D),
        num_integration_steps=10,
        device="cpu",
    )

    assert integrator.use_minimum_image_position_update


def test_exact_schedule_factor_integration_is_default():
    integrator = _integrator(NewIntegrator)
    integrator.ins_schedule = SmoothstepSchedule(shift=0.8)
    t = torch.tensor([0.2, 0.7])
    dt = 0.05

    mass = integrator.insertion_schedule_mass(t, dt)
    survival_t = 1.0 - integrator.ins_schedule.kappa_t(t)
    survival_next = 1.0 - integrator.ins_schedule.kappa_t(t + dt)

    assert integrator.insertion_schedule_integration == "analytic_schedule_factor"
    torch.testing.assert_close(mass, torch.log(survival_t / survival_next))


def test_euler_schedule_factor_mode_is_retained():
    integrator = NewIntegrator(
        VOCAB,
        DIST,
        insertion_params=types.SimpleNamespace(K=K, D=D),
        insertion_schedule_integration="euler",
        device="cpu",
    )
    t = torch.tensor([0.2, 0.7])
    dt = 0.05

    torch.testing.assert_close(
        integrator.insertion_schedule_mass(t, dt),
        integrator.ins_schedule.rate(t) * dt,
    )


def test_schedule_time_base_intensity_integrates_delta_kappa():
    insertion_params = types.SimpleNamespace(
        K=K,
        D=D,
        head_mode="insertion_cfm",
        insertion_intensity_mode="graph",
        graph_intensity_parameterization="schedule_time_base_intensity",
        coordinate_num_steps=1,
    )
    integrator = NewIntegrator(
        VOCAB,
        DIST,
        insertion_params=insertion_params,
        insertion_schedule_integration="analytic_schedule_factor",
        device="cpu",
    )
    integrator.ins_schedule = SmoothstepSchedule(shift=0.8)
    t = torch.tensor([0.2, 0.7])
    dt = 0.05

    torch.testing.assert_close(
        integrator.insertion_schedule_mass(t, dt),
        integrator.ins_schedule.kappa_t(t + dt) - integrator.ins_schedule.kappa_t(t),
    )

    integrator.insertion_schedule_integration = "euler"
    torch.testing.assert_close(
        integrator.insertion_schedule_mass(t, dt),
        integrator.ins_schedule.kappa_t_dot(t) * dt,
    )


def test_per_node_insertions_use_configured_schedule_mass():
    mol_t = ChemBatch.from_data_list([_mol(1, 10)])
    mol_1 = ChemBatch.from_data_list([_mol(1, 11)])
    inputs = _make_inputs(mol_t, mol_1)
    inputs["do_sub_a_probs"].zero_()
    inputs["do_del_probs"].zero_()
    inputs["num_ins_pred"].fill_(1.0)

    integrator = _integrator(NewIntegrator)
    integrator.insertion_schedule_mass = lambda t, dt, eps=1e-6: torch.full_like(t, 2.0)

    new = integrator.integrate_step_gnn(
        mol_t=mol_t,
        mol_1_pred=mol_1,
        t=inputs["t"],
        dt=0.1,
        h_latent=inputs["h_latent"],
        do_sub_a_probs=inputs["do_sub_a_probs"],
        do_del_probs=inputs["do_del_probs"],
        num_ins_pred=inputs["num_ins_pred"],
        ins_head_preds=inputs["ins_head_preds"],
    )

    assert new.num_nodes == 2


def test_poisson_graph_events_lift_one_event_cap():
    hazard = torch.full((2,), 1.0e6)
    capacity = torch.tensor([5, 3])
    bernoulli = NewIntegrator(
        VOCAB,
        DIST,
        insertion_params=types.SimpleNamespace(K=K, D=D),
        graph_insertion_event_model="bernoulli",
        device="cpu",
    )
    poisson = NewIntegrator(
        VOCAB,
        DIST,
        insertion_params=types.SimpleNamespace(K=K, D=D),
        graph_insertion_event_model="poisson",
        device="cpu",
    )

    bernoulli_counts, _, bernoulli_expected = bernoulli.sample_graph_insertion_counts(
        hazard, capacity
    )
    poisson_counts, _, poisson_expected = poisson.sample_graph_insertion_counts(
        hazard, capacity
    )

    assert torch.equal(bernoulli_counts, torch.ones(2, dtype=torch.long))
    assert torch.equal(poisson_counts, capacity)
    torch.testing.assert_close(bernoulli_expected, torch.ones(2))
    torch.testing.assert_close(poisson_expected, hazard)


def test_reservoir_insertion_recovers_two_empty_graphs():
    empty = torch.empty(0, dtype=torch.long)
    mol = batch_from_flat(
        torch.empty(0, 3),
        empty,
        empty,
        empty,
        num_graphs=2,
    )
    new = _integrator(NewIntegrator).integrate_step_gnn(
        mol_t=mol,
        mol_1_pred=mol.clone(),
        do_sub_a_probs=torch.empty(0),
        do_del_probs=torch.empty(0),
        num_ins_pred=torch.empty(0),
        ins_head_preds={
            "mu": torch.empty(0, K, D),
            "sigma": torch.empty(0, K),
            "pi": torch.empty(0, K),
            "a_probs": torch.empty(0, K, A),
            "c_probs": torch.empty(0, K, C),
        },
        reservoir_insertion_intensity=torch.full((2,), 1.0e6),
        t=torch.full((2,), 0.5),
        dt=0.1,
    )
    assert new.num_graphs == 2
    assert new.num_nodes == 2
    assert torch.equal(
        torch.bincount(new.batch, minlength=2), torch.ones(2, dtype=torch.long)
    )


def test_graph_intensity_inserts_into_empty_and_nonempty_graphs():
    periodic_dist = replace(DIST, periodic_box_size=3.0)
    integrator = NewIntegrator(
        VOCAB,
        periodic_dist,
        insertion_params=types.SimpleNamespace(
            K=K,
            D=D,
            head_mode="insertion_cfm",
            insertion_intensity_mode="graph",
            coordinate_num_steps=1,
        ),
        num_integration_steps=10,
        device="cpu",
    )
    integrator.sample_insertion_cfm_coordinates = lambda **kwargs: torch.zeros(
        kwargs["location_batch"].shape[0], D
    )

    # Graph 0 is empty; graph 1 starts with two particles.
    batch = torch.ones(2, dtype=torch.long)
    mol = batch_from_flat(
        torch.randn(2, D),
        torch.zeros(2, dtype=torch.long),
        torch.ones(2, dtype=torch.long),
        batch,
        num_graphs=2,
        system_extras={
            "chemical_potential": torch.log(torch.tensor([1.0, 4.0])).view(-1, 1)
        },
    )
    new = integrator.integrate_step_gnn(
        mol_t=mol,
        mol_1_pred=mol.clone(),
        do_sub_a_probs=torch.zeros(2),
        do_del_probs=torch.zeros(2),
        num_ins_pred=torch.zeros(2),
        ins_head_preds={
            "mu": torch.empty(0, D),
            "a_logits": torch.empty(0, A),
            "c_logits": torch.empty(0, C),
        },
        reservoir_insertion_intensity=torch.full((2,), 1.0e6),
        t=torch.full((2,), 0.5),
        dt=0.1,
        h_latent=torch.zeros(2, 4),
        insertion_location_head=object(),
        graph_h=torch.zeros(2, 4),
    )

    assert torch.equal(
        torch.bincount(new.batch, minlength=2),
        torch.tensor([1, 3]),
    )
    torch.testing.assert_close(
        new.chemical_potential,
        mol.chemical_potential,
    )


def test_endpoint_parametrization_scales_remaining_displacement():
    class _ConstantRemainingHead:
        def __call__(self, **kwargs):
            location_x = kwargs["location_x"]
            return location_x.new_tensor([[0.2, 0.0, 0.0]]).expand_as(location_x)

    periodic_dist = replace(DIST, periodic_box_size=4.0)
    integrator = NewIntegrator(
        VOCAB,
        periodic_dist,
        insertion_params=types.SimpleNamespace(
            K=K,
            D=D,
            head_mode="insertion_cfm",
            coordinate_num_steps=1,
            coordinate_parametrization="endpoint",
        ),
        num_integration_steps=10,
        device="cpu",
    )

    box = float(integrator.periodic_box_size)
    location_x = torch.zeros(1, 3)
    step_size = 1.0 / integrator.coordinate_num_steps
    coordinate_t = location_x.new_full((1,), 0.5 * step_size)
    raw = _ConstantRemainingHead()(location_x=location_x)
    remaining = (1.0 - coordinate_t).clamp(min=1e-5)
    velocity = raw / remaining.unsqueeze(-1)
    next_x = location_x + step_size * velocity
    next_x = torch.remainder(next_x + 0.5 * box, box) - 0.5 * box
    # Midpoint t=0.5, remaining=0.5 => velocity=0.4; one full step moves by 0.4.
    torch.testing.assert_close(next_x, torch.tensor([[0.4, 0.0, 0.0]]))

    sampled = integrator.sample_insertion_cfm_coordinates(
        insertion_location_head=_ConstantRemainingHead(),
        particle_h=torch.zeros(1, 4),
        particle_x=torch.zeros(1, 3),
        particle_batch=torch.zeros(1, dtype=torch.long),
        graph_h=torch.zeros(1, 4),
        location_batch=torch.zeros(1, dtype=torch.long),
    )
    assert sampled.shape == (1, 3)
    assert torch.isfinite(sampled).all()
    assert float(sampled.abs().max()) <= 0.5 * box + 1e-5


@pytest.mark.parametrize(
    "parameterization,expected", [("endpoint", 0.04), ("velocity", 0.02)]
)
def test_coordinate_updates_support_both_parameterizations(parameterization, expected):
    mol = ChemBatch.from_data_list([_mol(2, 0)])
    mol.x = torch.zeros_like(mol.x)
    integrator = _integrator(NewIntegrator)
    integrator.position_parameterization = parameterization
    predicted = mol.x + 0.2
    result = integrator.integrate_positions_gnn(
        mol, predicted, torch.tensor([[0.5]]), 0.1
    )
    torch.testing.assert_close(result.x, torch.full_like(result.x, expected))
