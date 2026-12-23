"""Regression invariants for the nvalchemi-backed partial-optimal-transport.

(Seeded parity vs the original ``assignment.py`` wrappers is preserved in git
history; those MoleculeData-level wrappers have since been removed.) These guard
the canonical atomic alignment: source/target aligned to a common padded size,
auxiliary padding accounting, preserved real-atom counts, and a well-formed
scaffold-locked path.
"""

import numpy as np
import torch

from grand_canonical_generator.dataset.core.atomic_data import (
    ChemBatch,
    make_chem_atomic,
)
from grand_canonical_generator.dataset.core.vocab import Vocab
from grand_canonical_generator.flow_matching import assignment as new

VOCAB = Vocab(
    atom_tokens=["H", "C", "N", "O", "F"],
    charge_tokens=["-1", "0", "1"],
)
A = len(VOCAB.atom_tokens)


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


def _check_aug(state):
    n = state.positions.shape[0]
    assert torch.isfinite(state.positions).all()
    assert ((state.atom_types >= 0) & (state.atom_types < A)).all()
    assert state.is_auxiliary.shape[0] == n
    return n


def _real(state):
    return int((~state.is_auxiliary.bool().view(-1)).sum())


def test_pot_single_pads_smaller_to_larger():
    n_s, n_t = new.partial_optimal_transport_single(
        _atomic(_make_mol(3, 0)), _atomic(_make_mol(5, 1))
    )
    # both aligned to a common (max) size
    assert _check_aug(n_s) == _check_aug(n_t) == 5
    # real atoms preserved; padding makes up the difference
    assert _real(n_s) == 3 and _real(n_t) == 5
    assert int(n_s.is_auxiliary.sum()) + int(n_t.is_auxiliary.sum()) == 2


def test_pot_single_equal_sizes_no_padding():
    n_s, n_t = new.partial_optimal_transport_single(
        _atomic(_make_mol(4, 3)), _atomic(_make_mol(4, 4))
    )
    assert _check_aug(n_s) == _check_aug(n_t) == 4
    assert int(n_s.is_auxiliary.sum()) == 0
    assert int(n_t.is_auxiliary.sum()) == 0


def test_independent_assignment_preserves_augmented_particle_counts():
    torch.manual_seed(17)
    n_s, n_t = new.partial_optimal_transport_single(
        _atomic(_make_mol(3, 20)),
        _atomic(_make_mol(6, 21)),
        optimal_transport="independent",
        periodic_box_size=4.0,
    )
    assert _check_aug(n_s) == _check_aug(n_t) == 6
    assert _real(n_s) == 3 and _real(n_t) == 6
    assert int(n_s.is_auxiliary.sum()) == 3
    assert int(n_t.is_auxiliary.sum()) == 0


def test_pairwise_cost_supports_orthorhombic_periodic_box():
    source = np.asarray([[1.9, 1.4, 0.9]], dtype=np.float32)
    target = np.asarray([[-1.9, -1.4, -0.9]], dtype=np.float32)
    cost = new._pairwise_cost(
        source,
        target,
        periodic_box_size=[4.0, 3.0, 2.0],
    )
    assert np.allclose(cost, [[np.sqrt(0.2**2 + 0.2**2 + 0.2**2)]])


def test_batched_periodic_squared_cost_matches_pairwise_reference():
    source = torch.tensor(
        [[[1.9, 1.4, 0.9], [0.0, 0.0, 0.0]], [[0.2, 0.4, 0.6], [1.0, 1.0, 1.0]]]
    )
    target = torch.tensor(
        [[[-1.9, -1.4, -0.9], [0.1, 0.2, 0.3]], [[0.4, 0.5, 0.6], [1.1, 1.2, 1.3]]]
    )
    actual = new.batched_periodic_squared_cost(source, target, [4.0, 3.0, 2.0])
    expected = torch.stack(
        [
            torch.from_numpy(
                new._pairwise_cost(
                    source[i].numpy(),
                    target[i].numpy(),
                    squared=True,
                    periodic_box_size=[4.0, 3.0, 2.0],
                )
            )
            for i in range(source.shape[0])
        ]
    )
    torch.testing.assert_close(actual, expected)


def test_pot_batch():
    sample_mols = [_make_mol(3, 10), _make_mol(4, 11)]
    target_mols = [_make_mol(5, 12), _make_mol(3, 13)]
    pairs = new.partial_optimal_transport(
        _atomic_batch(sample_mols), _atomic_batch(target_mols)
    )
    assert len(pairs) == 2
    for n_s, n_t in pairs:
        assert _check_aug(n_s) == _check_aug(n_t)
