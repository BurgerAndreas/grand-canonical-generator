"""Point-cloud insertion data and batch concatenation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from nvalchemi.data import Batch

from grand_canonical_generator.dataset.core.atomic_data import batch_from_flat


@dataclass
class InsertedAtoms:
    """Flat features of newly inserted atoms."""

    x: torch.Tensor
    a: torch.Tensor
    c: torch.Tensor
    batch: torch.Tensor | None = None

    def __getitem__(self, idx) -> InsertedAtoms:
        return InsertedAtoms(
            self.x[idx],
            self.a[idx],
            self.c[idx],
            None if self.batch is None else self.batch[idx],
        )


def join_with_atoms(mol_batch: Batch, atoms_batch: Batch) -> Batch:
    """Append point-cloud atoms to each graph without storing pair data."""
    device = mol_batch["positions"].device
    num_graphs = mol_batch.num_graphs
    positions = torch.cat([mol_batch["positions"], atoms_batch["positions"]])
    atom_types = torch.cat([mol_batch["atom_types"], atoms_batch["atom_types"]])
    charge_types = None
    if "charge_types" in mol_batch and "charge_types" in atoms_batch:
        charge_types = torch.cat(
            [mol_batch["charge_types"], atoms_batch["charge_types"]]
        )
    batch_idx = torch.cat(
        [mol_batch.batch_idx.long(), atoms_batch.batch_idx.long()]
    )

    node_extras: dict[str, torch.Tensor] = {}
    if "scaffold_mask" in mol_batch:
        scaffold_mask = mol_batch["scaffold_mask"]
        node_extras["scaffold_mask"] = torch.cat(
            [
                scaffold_mask,
                torch.zeros(
                    atoms_batch.num_nodes,
                    dtype=scaffold_mask.dtype,
                    device=device,
                ),
            ]
        )
    system_extras = {
        key: mol_batch[key] for key in mol_batch.keys["system"]
    }
    return batch_from_flat(
        positions,
        atom_types,
        charge_types,
        batch_idx,
        num_graphs=num_graphs,
        node_extras=node_extras,
        system_extras=system_extras,
    )
