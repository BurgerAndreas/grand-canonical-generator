import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from grand_canonical_generator.dataset.core.atomic_data import (
    LeanAtomic,
    chembatch_from_lean,
)
from grand_canonical_generator.dataset.core.representation import (
    Representation,
    project_data_to_representation,
    validate_representation,
)
from grand_canonical_generator.dataset.core.vocab import Vocab


_AUGMENTATION_MODES = {
    "none",
    "so3",
    "cubic",
    "translation",
    "cubic_translation",
}


def sample_cubic_rotation(*, dtype: torch.dtype, device=None) -> torch.Tensor:
    """Sample one of the 24 orientation-preserving symmetries of a cube."""
    permutation = torch.randperm(3, device=device)
    signs = torch.where(
        torch.rand(3, device=device) < 0.5,
        torch.full((3,), -1.0, dtype=dtype, device=device),
        torch.ones(3, dtype=dtype, device=device),
    )
    rotation = torch.zeros((3, 3), dtype=dtype, device=device)
    rotation[torch.arange(3, device=device), permutation] = signs
    if torch.linalg.det(rotation) < 0:
        rotation[0] = -rotation[0]
    return rotation


class FlowMatchingDatasetWrapper(Dataset):
    """Wraps a molecule dataset to move base-distribution sampling and interpolation into
    ``__getitem__``, enabling parallel processing across DataLoader workers.

    For **training**, each call to ``__getitem__`` returns a fully-processed
    tuple ready for batching. Transdimensional runs return
    ``(mol_t, mol_1, ins_targets, t)``. Fixed-N factorized runs return
    ``(mol_t, mol_1, t)``. When ``n_augmentations > 1`` (training only),
    ``__getitem__`` instead returns a list of ``n_augmentations`` such tuples.

    For **validation / test**, it returns ``(sample, target)`` with the base distribution
    sample already drawn.
    """

    def __init__(
        self,
        base_dataset,
        distributions,
        interpolator,
        vocab: Vocab,
        representation: str | Representation = Representation.POINTCLOUD,
        n_atoms_strategy="flexible",
        time_dist=None,
        stage="train",
        rotate: bool = False,
        n_augmentations: int = 1,
        augmentation_mode: str | None = None,
        return_clean_target: bool = False,
        prior_coupling: str = "sampled",
    ):
        self.representation = Representation(representation)
        caps = getattr(type(base_dataset), "CAPABILITIES", None)
        if caps is None:
            raise ValueError(
                f"Dataset {type(base_dataset).__name__} must declare a "
                f"CAPABILITIES attribute to be used with a representation."
            )
        validate_representation(caps, self.representation)

        self.base_dataset = base_dataset
        self.distributions = distributions
        self.interpolator = interpolator
        self.vocab = vocab
        self.n_atoms_strategy = n_atoms_strategy
        self.time_dist = time_dist
        self.stage = stage
        # ``rotate`` is retained for older configs. Explicit augmentation_mode
        # takes precedence and makes periodic symmetry ablations unambiguous.
        self.augmentation_mode = (
            ("so3" if rotate else "none")
            if augmentation_mode is None
            else str(augmentation_mode)
        )
        if self.augmentation_mode not in _AUGMENTATION_MODES:
            raise ValueError(
                f"Unknown augmentation_mode={self.augmentation_mode!r}; expected "
                f"one of {sorted(_AUGMENTATION_MODES)}"
            )
        self.rotate = self.augmentation_mode in {"so3", "cubic", "cubic_translation"}
        self.n_augmentations = max(1, int(n_augmentations))
        self.return_clean_target = bool(return_clean_target)
        self.prior_coupling = str(prior_coupling)
        if self.prior_coupling not in {"sampled", "identity"}:
            raise ValueError(
                "prior_coupling must be 'sampled' or 'identity', got "
                f"{self.prior_coupling!r}"
            )
        if self.prior_coupling == "identity" and self.n_atoms_strategy != "fixed":
            raise ValueError(
                "identity prior coupling requires n_atoms_strategy='fixed'"
            )
        if self.n_augmentations > 1 and self.augmentation_mode == "none":
            raise ValueError("n_augmentations > 1 requires a nontrivial augmentation")
        self.augmentation_box_size = getattr(distributions, "prior_box_size", None)
        if self.augmentation_box_size is None:
            self.augmentation_box_size = getattr(
                distributions, "periodic_box_size", None
            )
        if (
            self.augmentation_mode in {"translation", "cubic_translation"}
            and self.augmentation_box_size is None
        ):
            raise ValueError(
                f"augmentation_mode={self.augmentation_mode!r} requires a finite "
                "prior_box_size or periodic_box_size"
            )
        # ``interpolator`` is the nvalchemi-backed Interpolator (see config);
        # base-distribution sampling + interpolation run through the atomic layer and the
        # results are converted back to the MoleculeData / AugmentedMoleculeData
        # the collate + model consume.

        if self.n_atoms_strategy == "median":
            n_atoms_dist = self.distributions.n_atoms_distribution
            n_atoms_cumsum = torch.cumsum(n_atoms_dist, dim=0)
            self._median_n_atoms = int(
                (n_atoms_cumsum >= 0.5).nonzero(as_tuple=True)[0][0].item()
            )

        if self.n_atoms_strategy == "empirical":
            self._source_n_atoms = torch.distributions.Categorical(
                probs=self.distributions.n_atoms_distribution,
                validate_args=False,
            )

        if self.n_atoms_strategy == "uniform":
            uniform_min = getattr(distributions, "source_uniform_min", None)
            uniform_max = getattr(distributions, "source_uniform_max", None)
            if (uniform_min is None) != (uniform_max is None):
                raise ValueError(
                    "source_uniform_min and source_uniform_max must be set together"
                )
            if uniform_min is None:
                n_atoms_dist = self.distributions.n_atoms_distribution
                nonzero_idx = (n_atoms_dist > 0).nonzero(as_tuple=True)[0]
                self._n_atoms_min = max(int(nonzero_idx[0].item()) - 5, 3)
                self._n_atoms_max = int(nonzero_idx[-1].item()) + 5
            else:
                self._n_atoms_min = int(uniform_min)
                self._n_atoms_max = int(uniform_max)
                if not 0 <= self._n_atoms_min <= self._n_atoms_max:
                    raise ValueError(
                        "uniform base distribution-count bounds must satisfy 0 <= min <= max"
                    )

        if self.n_atoms_strategy == "empty_fixed_mixture":
            p_empty = getattr(distributions, "source_empty_probability", None)
            fixed_n = getattr(distributions, "source_fixed_n", None)
            if p_empty is None or fixed_n is None:
                raise ValueError(
                    "empty_fixed_mixture requires source_empty_probability and "
                    "source_fixed_n in Distributions"
                )
            self._source_empty_probability = float(p_empty)
            self._source_fixed_n = int(fixed_n)

    def _get_n_atoms(self, target):
        if self.n_atoms_strategy == "fixed":
            return target.num_nodes
        elif self.n_atoms_strategy == "approx":
            n = target.num_nodes + int((torch.randn(1) * 2).round().item())
            return max(3, n)
        elif self.n_atoms_strategy == "median":
            return self._median_n_atoms
        elif self.n_atoms_strategy == "empty":
            return 0
        elif self.n_atoms_strategy == "empirical":
            return int(self._source_n_atoms.sample().item())
        elif self.n_atoms_strategy == "uniform":
            return int(
                torch.randint(self._n_atoms_min, self._n_atoms_max + 1, (1,)).item()
            )
        elif self.n_atoms_strategy == "empty_fixed_mixture":
            if float(torch.rand(())) < self._source_empty_probability:
                return 0
            return self._source_fixed_n
        else:
            return None

    @staticmethod
    def _apply_rotation_inplace(mol, R):
        """Rotate coordinates in place. ``R`` is a (3, 3) tensor matching the dtype.

        Handles both atomic objects (write ``positions``; ``.x`` is read-only)
        and PyG ``MoleculeData`` (write ``.x``).
        """
        if hasattr(mol, "positions"):
            if mol.positions is not None and mol.positions.numel() > 0:
                mol.positions = mol.positions @ R
        elif mol.x is not None and mol.x.numel() > 0:
            mol.x = mol.x @ R

    @staticmethod
    def _apply_periodic_translation_inplace(mol, shift, box_size):
        """Translate and wrap coordinates in the centered periodic box."""
        if hasattr(mol, "positions"):
            positions = mol.positions
            if positions is not None and positions.numel() > 0:
                mol.positions = (
                    torch.remainder(positions + shift + 0.5 * box_size, box_size)
                    - 0.5 * box_size
                )
        elif mol.x is not None and mol.x.numel() > 0:
            mol.x = (
                torch.remainder(mol.x + shift + 0.5 * box_size, box_size)
                - 0.5 * box_size
            )

    def _augment(self, mol_t, mol_1, t, ins_targets=None, clean_target=None):
        """Apply one joint symmetry transform to state and insertion targets."""
        aug_mol_t = mol_t.clone()
        aug_mol_1 = mol_1.clone()
        aug_ins_targets = None if ins_targets is None else ins_targets.clone()
        aug_clean_target = None if clean_target is None else clean_target.clone()

        if self.augmentation_mode == "so3":
            # This is Grand-Canonical Generator's existing molecular augmentation. It is retained as
            # an ablation, but arbitrary SO(3) is not an exact symmetry of a
            # fixed cubic torus.
            R = torch.from_numpy(Rotation.random(1).as_matrix()[0]).to(
                dtype=aug_mol_t.x.dtype, device=aug_mol_t.x.device
            )
            self._apply_rotation_inplace(aug_mol_t, R)
            self._apply_rotation_inplace(aug_mol_1, R)
            if aug_ins_targets is not None:
                self._apply_rotation_inplace(aug_ins_targets, R)
            if aug_clean_target is not None:
                self._apply_rotation_inplace(aug_clean_target, R)
        elif self.augmentation_mode in {"cubic", "cubic_translation"}:
            R = sample_cubic_rotation(
                dtype=aug_mol_t.x.dtype, device=aug_mol_t.x.device
            )
            self._apply_rotation_inplace(aug_mol_t, R)
            self._apply_rotation_inplace(aug_mol_1, R)
            if aug_ins_targets is not None:
                self._apply_rotation_inplace(aug_ins_targets, R)
            if aug_clean_target is not None:
                self._apply_rotation_inplace(aug_clean_target, R)

        if self.augmentation_mode in {"translation", "cubic_translation"}:
            box = torch.as_tensor(
                self.augmentation_box_size,
                dtype=aug_mol_t.x.dtype,
                device=aug_mol_t.x.device,
            )
            shift = (torch.rand(3, device=aug_mol_t.x.device) - 0.5) * box
            self._apply_periodic_translation_inplace(aug_mol_t, shift, box)
            self._apply_periodic_translation_inplace(aug_mol_1, shift, box)
            if aug_ins_targets is not None:
                self._apply_periodic_translation_inplace(aug_ins_targets, shift, box)
            if aug_clean_target is not None:
                self._apply_periodic_translation_inplace(aug_clean_target, shift, box)

        if aug_ins_targets is None:
            result = (aug_mol_t, aug_mol_1, t.clone())
        else:
            result = (aug_mol_t, aug_mol_1, aug_ins_targets, t.clone())
        if aug_clean_target is not None:
            result = (*result, aug_clean_target)
        return result

    def _to_atomic(self, mol):
        """Identity: the base datasets now emit ``ChemAtomicData`` directly."""
        return mol

    def _sample_prior_atomic(self, n_atoms):
        """Draw a base distribution graph directly as ChemAtomicData."""
        from grand_canonical_generator.flow_matching.sampling_atomic import (  # noqa: PLC0415
            sample_prior_graph as sample_prior_graph_atomic,
        )

        return sample_prior_graph_atomic(
            self.distributions, self.vocab, n_atoms=n_atoms
        )

    def _interpolate_train_atomic(
        self, source_atomic, target, t, scaffold_pairs=None, scaffold_substituents=None
    ):
        """Train interpolation via the nvalchemi layer.

        Returns the interpolated state and target state as *atomic* objects
        (``InterpolatedChemAtomicData`` / ``ChemAtomicData``) -- the base wrapper
        batches them straight into a ``ChemBatch`` -- and the insertion targets
        as a PyG ``AugmentedMoleculeData`` whose loose index fields the collate
        offsets. ``source_atomic`` is the base distribution / scaffold source already as
        ``ChemAtomicData``; optional scaffold args go to the atomic interpolator.
        Fixed-N factorized interpolation returns ``ins=None``.
        """
        if self.n_atoms_strategy == "fixed":
            interp, target_state = self.interpolator.interpolate_single_fixed_n(
                source_atomic,
                self._to_atomic(target),
                t.item(),
            )
            return interp, target_state, None

        from grand_canonical_generator.flow_matching.interpolation_atomic import (  # noqa: PLC0415
            insertion_targets_to_chem_atomic,
        )

        interp, target_state, ins = self.interpolator.interpolate_single(
            source_atomic,
            self._to_atomic(target),
            t.item(),
            scaffold_pairs=scaffold_pairs,
            scaffold_substituents=scaffold_substituents,
        )
        return interp, target_state, insertion_targets_to_chem_atomic(ins)

    def __getitem__(self, index):
        target = self.base_dataset[index]
        # Read graph-level conditioning before projection.  Representation
        # projection is allowed to replace the concrete AtomicData type, while
        # the conditioning value belongs to the sampled thermodynamic state and
        # must survive unchanged.
        chemical_potential = getattr(target, "chemical_potential", None)
        if chemical_potential is None and hasattr(target, "extra"):
            chemical_potential = target.extra.get("chemical_potential")
        target = project_data_to_representation(
            target,
            self.vocab,
            self.representation,
        )

        n_atoms = self._get_n_atoms(target)

        if self.stage == "train":
            t = self.time_dist.sample((1,)).squeeze(0)
            t = torch.clamp(t, min=0.0, max=1 - 1e-8)

            source = (
                target.clone()
                if self.prior_coupling == "identity"
                else self._sample_prior_atomic(n_atoms)
            )
            mol_t, mol_1, ins_targets = self._interpolate_train_atomic(
                source, target, t
            )

            # mol_t / mol_1 are atomic; carry conditioning as nvalchemi system
            # properties (so it batches) and SMILES as a plain attribute (the
            # collate gathers the per-graph strings into a list on the batch).
            if hasattr(target, "y") and target.y is not None:
                mol_t.add_system_property("y", target.y)

            if chemical_potential is not None:
                mol_t.add_system_property("chemical_potential", chemical_potential)
                mol_1.add_system_property("chemical_potential", chemical_potential)

            if hasattr(target, "smiles"):
                mol_1.smiles = target.smiles
                mol_t.smiles = target.smiles

            if self.n_augmentations <= 1:
                if self.augmentation_mode != "none":
                    return self._augment(
                        mol_t,
                        mol_1,
                        t,
                        ins_targets=ins_targets,
                        clean_target=target if self.return_clean_target else None,
                    )
                if ins_targets is None:
                    result = (mol_t, mol_1, t)
                else:
                    result = (mol_t, mol_1, ins_targets, t)
                if self.return_clean_target:
                    result = (*result, target)
                return result

            # Same processed sample, N independent rotations.
            return [
                self._augment(
                    mol_t,
                    mol_1,
                    t,
                    ins_targets=ins_targets,
                    clean_target=target if self.return_clean_target else None,
                )
                for _ in range(self.n_augmentations)
            ]

        # eval / test: base-distribution sample and target, both atomic. The base distribution is the
        # ChemBatch ``sample()`` integrates on; the target rides along as a
        # ChemBatch too (read only for the lattice diagnostic, through the
        # compat accessors).
        sample = self._sample_prior_atomic(n_atoms)
        if chemical_potential is not None:
            sample.add_system_property("chemical_potential", chemical_potential)
        return sample, self._to_atomic(target)

    def __len__(self):
        return len(self.base_dataset)


def _add_offset_extra_(g, name, offset):
    """In-place add ``offset`` to the lean graph's ``extra[name]`` tensor."""
    value = g.extra.get(name)
    if isinstance(value, torch.Tensor) and value.numel() > 0:
        value.add_(offset)


def _is_factorized_train_item(item) -> bool:
    """Return whether a train sample omits insertion-supervision tables."""
    if len(item) == 3:
        return True
    if len(item) == 4 and torch.is_tensor(item[2]):
        return True
    return False


def train_collate_fn(batch):
    """Collate pre-processed training samples into batched ChemBatches.

    Per-sample states are lean ``LeanAtomic`` graphs; this builds the three
    batched ``ChemBatch`` objects the model consumes **directly** from their flat
    tensors (``chembatch_from_lean``) -- the only pydantic objects created in the
    train path are these three per-batch, not ~3 per sample. Offsets the local
    insertion metadata so indices are valid in the batched node spaces.
    """
    # When ``n_augmentations > 1`` the wrapper returns a list of tuples per
    # __getitem__ call (same molecule, different rotations). Flatten uniformly.
    flat_batch = []
    for item in batch:
        if isinstance(item, list):
            flat_batch.extend(item)
        else:
            flat_batch.append(item)
    batch = flat_batch

    from grand_canonical_generator.dataset.core.atomic_data import chembatch_from_lean  # noqa: PLC0415
    from grand_canonical_generator.flow_matching.interpolation_atomic import (  # noqa: PLC0415
        FACTORIZED_MOL_T_NODE_EXTRA_KEYS,
        FACTORIZED_MOL_T_SYSTEM_EXTRA_KEYS,
        INSERTION_FIELDS,
        INSERTION_INS_INDEX_FIELDS,
        INSERTION_MOL_T_INDEX_FIELDS,
        MOL_1_SYSTEM_EXTRA_KEYS,
        MOL_T_NODE_EXTRA_KEYS,
        MOL_T_SYSTEM_EXTRA_KEYS,
    )

    factorized = _is_factorized_train_item(batch[0])
    if any(_is_factorized_train_item(item) != factorized for item in batch):
        raise ValueError("mixed factorized and transdimensional training batch")

    if factorized:
        has_clean_target = len(batch[0]) == 4
        if any((len(item) == 4) != has_clean_target for item in batch):
            raise ValueError("mixed clean-target training batch")
        mol_t_list, mol_1_list, t_list, clean_list = [], [], [], []
        for item in batch:
            mol_t, mol_1, t = item[:3]
            mol_t_list.append(mol_t)
            mol_1_list.append(mol_1)
            t_list.append(t)
            if has_clean_target:
                clean_list.append(item[3])
        mol_t_batch = chembatch_from_lean(
            mol_t_list,
            node_extra_keys=FACTORIZED_MOL_T_NODE_EXTRA_KEYS,
            system_extra_keys=FACTORIZED_MOL_T_SYSTEM_EXTRA_KEYS,
        )
        mol_1_batch = chembatch_from_lean(
            mol_1_list, system_extra_keys=MOL_1_SYSTEM_EXTRA_KEYS
        )
        t_batch = torch.stack(t_list)
        for batch_obj, items in ((mol_t_batch, mol_t_list), (mol_1_batch, mol_1_list)):
            smiles = [m.smiles for m in items]
            if any(s is not None for s in smiles):
                batch_obj.smiles = smiles
        result = (mol_t_batch, mol_1_batch, t_batch)
        if has_clean_target:
            result = (
                *result,
                chembatch_from_lean(
                    clean_list, system_extra_keys=MOL_1_SYSTEM_EXTRA_KEYS
                ),
            )
        return result

    has_clean_target = len(batch[0]) == 5
    if any((len(item) == 5) != has_clean_target for item in batch):
        raise ValueError("mixed clean-target training batch")
    mol_t_list, mol_1_list, ins_list, t_list, clean_list = [], [], [], [], []
    offset = 0
    ins_offset = 0
    for item in batch:
        mol_t, mol_1, ins_targets, t = item[:4]
        for name in INSERTION_MOL_T_INDEX_FIELDS:
            _add_offset_extra_(ins_targets, name, offset)
        for name in INSERTION_INS_INDEX_FIELDS:
            _add_offset_extra_(ins_targets, name, ins_offset)
        mol_t_list.append(mol_t)
        mol_1_list.append(mol_1)
        ins_list.append(ins_targets)
        t_list.append(t)
        if has_clean_target:
            clean_list.append(item[4])
        offset += mol_t.num_nodes
        ins_offset += ins_targets.num_nodes

    mol_t_batch = chembatch_from_lean(
        mol_t_list,
        node_extra_keys=MOL_T_NODE_EXTRA_KEYS,
        system_extra_keys=MOL_T_SYSTEM_EXTRA_KEYS,
    )
    mol_1_batch = chembatch_from_lean(
        mol_1_list, system_extra_keys=MOL_1_SYSTEM_EXTRA_KEYS
    )
    ins_targets_batch = chembatch_from_lean(ins_list)
    # The loose insertion-supervision tensors are not a batching level -- they
    # were offset above; concatenate and attach as the model reads them by name.
    for name in INSERTION_FIELDS:
        parts = [
            ins.extra[name]
            for ins in ins_list
            if isinstance(ins.extra.get(name), torch.Tensor)
            and ins.extra[name].numel() > 0
        ]
        value = torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)
        object.__setattr__(ins_targets_batch, name, value)

    t_batch = torch.stack(t_list)

    for batch_obj, items in ((mol_t_batch, mol_t_list), (mol_1_batch, mol_1_list)):
        smiles = [m.smiles for m in items]
        if any(s is not None for s in smiles):
            batch_obj.smiles = smiles

    result = (mol_t_batch, mol_1_batch, ins_targets_batch, t_batch)
    if has_clean_target:
        result = (
            *result,
            chembatch_from_lean(clean_list, system_extra_keys=MOL_1_SYSTEM_EXTRA_KEYS),
        )
    return result


# Superset of system conditioning the eval base distribution/target may carry; chembatch_from_lean
# only gathers keys present on every graph, so passing extras is safe.
_EVAL_SYSTEM_EXTRA_KEYS = (
    "y",
    "lattice",
    "target_props",
    "qed",
    "logp",
    "chemical_potential",
    "state_condition",
    "pressure_bar",
    "temperature_K",
    "prior_global_shift",
)


def eval_collate_fn(batch):
    """Collate (prior, target) into batched ChemBatches, lean (0 per-sample pydantic).

    attach_smiles=False matches the old from_data_list: it never propagated the
    loose SMILES attr and nothing in sampling reads it off these batches.
    """
    samples, targets = zip(*batch)

    def _batch_with_conditions(graphs):
        # The pydantic Batch constructor filters dynamically registered fields.
        # Route named controls through the explicit lean collate, which records
        # their system level in the resulting ChemBatch schema.
        lean_graphs = []
        for graph in graphs:
            if isinstance(graph, LeanAtomic):
                lean_graphs.append(graph)
                continue
            lean = LeanAtomic.from_atomic(graph, clone=False)
            is_auxiliary = getattr(graph, "is_auxiliary", None)
            if isinstance(is_auxiliary, torch.Tensor):
                lean.is_auxiliary = is_auxiliary
            for key in _EVAL_SYSTEM_EXTRA_KEYS:
                value = getattr(graph, key, None)
                if isinstance(value, torch.Tensor):
                    lean.extra[key] = value
            lean_graphs.append(lean)
        return chembatch_from_lean(
            lean_graphs, system_extra_keys=_EVAL_SYSTEM_EXTRA_KEYS
        )

    return _batch_with_conditions(samples), _batch_with_conditions(targets)


def worker_init_fn(worker_id):
    """Seed numpy per worker so scipy/numpy randomness diverges across workers."""
    info = torch.utils.data.get_worker_info()
    seed = info.seed % (2**32)
    np.random.seed(seed)
