"""Regression invariants for the nvalchemi-backed interpolation.

(The seeded parity vs the original ``Interpolator`` is preserved in git history.)
These guard the now-canonical atomic interpolation: well-formed interpolated /
target / insertion states, sane rate targets, recovery of the target at t=1, and
the scaffold-locked path running with ``scaffold_pairs``.
"""

import torch

from grand_canonical_generator.dataset.core.atomic_data import (
    ChemBatch,
    make_chem_atomic,
)
from grand_canonical_generator.dataset.core.vocab import Distributions, Vocab
from grand_canonical_generator.flow_matching.interpolation_atomic import Interpolator

VOCAB = Vocab(
    atom_tokens=["H", "C", "N", "O", "F"],
    charge_tokens=["-1", "0", "1"],
)
A = len(VOCAB.atom_tokens)
C = len(VOCAB.charge_tokens)

DIST = Distributions(
    atom_type_distribution=torch.ones(A) / A,
    charge_type_distribution=torch.ones(C) / C,
    n_atoms_distribution=torch.ones(10) / 10,
    coordinate_std=torch.tensor(1.0),
)


def _make_mol(n_atoms: int, seed: int):
    torch.manual_seed(seed)
    return make_chem_atomic(
        x=torch.randn(n_atoms, 3),
        a=torch.randint(0, A, (n_atoms,), dtype=torch.long),
        c=torch.ones(n_atoms, dtype=torch.long),
    )


def _atomic(mol):
    return mol


def _atomic_batch(mols):
    return ChemBatch.from_data_list([_atomic(m) for m in mols])


def _empty_mol():
    return make_chem_atomic(
        x=torch.empty(0, 3),
        a=torch.empty(0, dtype=torch.long),
        c=torch.empty(0, dtype=torch.long),
    )


def _check_graph(state):
    n = state.positions.shape[0]
    assert torch.isfinite(state.positions).all()
    assert ((state.atom_types >= 0) & (state.atom_types < A)).all()
    assert ((state.charge_types >= 0) & (state.charge_types < C)).all()
    return n


def test_interpolate_at_t1_recovers_target():
    interp_atomic = Interpolator(VOCAB, DIST)
    torch.manual_seed(3)
    interp, target_state, _ = interp_atomic.interpolate_single(
        _atomic(_make_mol(4, 0)), _atomic(_make_mol(4, 1)), 1.0
    )
    # Both the discrete mix and the smooth coordinate bridge reach the target.
    assert torch.equal(interp.atom_types, target_state.atom_types)
    assert torch.equal(interp.charge_types, target_state.charge_types)
    assert torch.allclose(interp.positions, target_state.positions)


def test_fixed_n_interpolant_omits_edit_rate_fields():
    interp_atomic = Interpolator(
        VOCAB, DIST, n_atoms_strategy="fixed", move_noise_scale=0.0
    )
    torch.manual_seed(4)
    interp, target_state = interp_atomic.interpolate_single_fixed_n(
        _atomic(_make_mol(4, 0)), _atomic(_make_mol(4, 1)), 0.5
    )
    assert interp.num_nodes == 4
    assert target_state.num_nodes == 4
    assert "lambda_del" not in interp.extra
    assert "lambda_ins" not in interp.extra
    assert interp.positions.shape == (4, 3)


def test_fixed_n_interpolant_rejects_unequal_counts():
    interp_atomic = Interpolator(VOCAB, DIST, n_atoms_strategy="fixed")
    try:
        interp_atomic.interpolate_single_fixed_n(
            _atomic(_make_mol(3, 0)), _atomic(_make_mol(5, 1)), 0.5
        )
    except RuntimeError as exc:
        assert "equal source and target counts" in str(exc)
    else:
        raise AssertionError("expected unequal-count RuntimeError")


def test_move_noise_bridge_velocity_matches_path_derivative():
    x0 = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
    x1 = torch.tensor([[1.0, 3.0, 2.0], [4.0, 0.0, 1.0]])
    t = torch.tensor(0.37)
    dt = torch.tensor(1e-4)

    for schedule in (
        "brownian_bridge",
        "constant",
        "frontloaded_peak",
        "quadratic_peak",
    ):
        interp_atomic = Interpolator(
            VOCAB,
            DIST,
            move_noise_scale=0.2,
            move_noise_schedule=schedule,
        )
        torch.manual_seed(11)
        _, velocity = interp_atomic.interpolate_continuous_bridge(x0, x1, t)
        torch.manual_seed(11)
        x_minus, _ = interp_atomic.interpolate_continuous_bridge(x0, x1, t - dt)
        torch.manual_seed(11)
        x_plus, _ = interp_atomic.interpolate_continuous_bridge(x0, x1, t + dt)

        finite_difference = (x_plus - x_minus) / (2.0 * dt)
        assert torch.allclose(velocity, finite_difference, atol=2e-3, rtol=2e-3)


def test_constant_move_noise_matches_morph_endpoint_target():
    x0 = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
    x1 = torch.tensor([[1.0, 3.0, 2.0], [4.0, 0.0, 1.0]])
    t = torch.tensor(0.37)
    scale = 0.2
    interp_atomic = Interpolator(
        VOCAB,
        DIST,
        move_noise_scale=scale,
        move_noise_schedule="constant",
        move_velocity_parameterization="denoiser",
    )

    torch.manual_seed(13)
    x_t, velocity = interp_atomic.interpolate_continuous_bridge(x0, x1, t)
    torch.manual_seed(13)
    noise = torch.randn_like(x0)
    expected_x_t = (1.0 - t) * x0 + t * x1 + scale * noise
    expected_velocity = (x1 - expected_x_t) / (1.0 - t)

    assert torch.equal(x_t, expected_x_t)
    assert torch.allclose(velocity, expected_velocity)


def test_constant_morph_bridge_uses_clean_endpoint_training_target():
    interp_atomic = Interpolator(
        VOCAB,
        DIST,
        n_atoms_strategy="fixed",
        move_noise_scale=0.2,
        move_noise_schedule="constant",
        move_velocity_parameterization="denoiser",
    )
    interp, _ = interp_atomic.interpolate_single_fixed_n(
        _atomic(_make_mol(4, 21)), _atomic(_make_mol(4, 22)), 0.37
    )

    assert "move_velocity_target" not in interp.extra


def test_move_noise_bridge_preserves_both_endpoints():
    x0 = torch.randn(4, 3)
    x1 = torch.randn(4, 3)

    for schedule in ("brownian_bridge", "frontloaded_peak", "quadratic_peak"):
        interp_atomic = Interpolator(
            VOCAB,
            DIST,
            move_noise_scale=0.2,
            move_noise_schedule=schedule,
        )
        x_at_0, _ = interp_atomic.interpolate_continuous_bridge(
            x0, x1, torch.tensor(0.0)
        )
        x_at_1, _ = interp_atomic.interpolate_continuous_bridge(
            x0, x1, torch.tensor(1.0)
        )

        assert torch.equal(x_at_0, x0)
        assert torch.equal(x_at_1, x1)


def test_frontloaded_bridge_reaches_configured_peak_noise():
    x0 = torch.zeros(4, 3)
    x1 = torch.zeros(4, 3)
    peak = 0.25
    scale = 0.2
    interp_atomic = Interpolator(
        VOCAB,
        DIST,
        move_noise_scale=scale,
        move_noise_schedule="frontloaded_peak",
        move_noise_peak_time=peak,
        move_noise_rise_power=2.0,
    )

    torch.manual_seed(17)
    x_at_peak, velocity = interp_atomic.interpolate_continuous_bridge(
        x0, x1, torch.tensor(peak)
    )
    torch.manual_seed(17)
    noise = torch.randn_like(x0)

    assert torch.allclose(x_at_peak, scale * noise)
    assert torch.allclose(velocity, torch.zeros_like(velocity), atol=1e-6)


def test_empty_reservoir_target_is_pending_count():
    target = _make_mol(5, 17)
    interpolator = Interpolator(VOCAB, DIST)
    state, _, _ = interpolator.interpolate_single(_empty_mol(), target, 0.0)
    assert state.num_nodes == 0
    assert state.reservoir_n_ins.item() == 5.0
