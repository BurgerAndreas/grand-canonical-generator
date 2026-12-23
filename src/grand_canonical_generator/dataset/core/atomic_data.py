"""Point-cloud atomic data layer backed by nvalchemi.

This module re-implements grand-canonical-generator's molecular data container on top of NVIDIA's
``nvalchemi-toolkit``. It standardizes the molecular representation by
subclassing :class:`nvalchemi.data.AtomicData` (a Pydantic model) and reuses
nvalchemi's :class:`nvalchemi.data.Batch` for batching.

Discrete atom and charge fields are token indices into a
:class:`~grand_canonical_generator.dataset.core.vocab.Vocab`, not one-hot vectors. Pair geometry is
not stored in samples or batches; each model builds it from coordinates.

The existing ``MoleculeData`` / ``MoleculeBatch`` / ``AugmentedMoleculeData``
classes are left untouched; the lossless converters in this module let the two
representations be phased in at integration boundaries.

:class:`AugmentedChemAtomicData` carries auxiliary insertion/deletion nodes used
to align samples and targets during flow matching.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, ClassVar

import torch
from nvalchemi.data import AtomicData, Batch
from rdkit import Chem
from nvalchemi.data.level_storage import (
    LevelSchema,
    MultiLevelStorage,
    SegmentedLevelStorage,
    UniformLevelStorage,
)
from pydantic import ConfigDict, model_validator
from grand_canonical_generator.utils.repr import tensors_to_rdkit_mol
from grand_canonical_generator.utils.vocab_utils import index_to_token
from grand_canonical_generator.utils.scatter import unsorted_segment_mean

if TYPE_CHECKING:
    from grand_canonical_generator.dataset.core.vocab import Vocab



# Set GRAND_CANONICAL_GENERATOR_TRUSTED_CONSTRUCT=1 to skip validation for trusted tensors.
# This path uses model_construct and supplies default atomic numbers and masses.
# Use it only after the source graph has passed validation.
_TRUSTED_CONSTRUCT = os.environ.get("GRAND_CANONICAL_GENERATOR_TRUSTED_CONSTRUCT", "0") == "1"


def _cache_pydantic_factory_introspection() -> None:
    """Cache whether each Pydantic field factory accepts validated data.

    Trusted construction enables this process-wide cache. If Pydantic changes
    its internal interface, this function leaves the original behavior intact.
    """
    try:
        from pydantic._internal import _fields as _pf

        fn = getattr(_pf, "takes_validated_data_argument", None)
        if fn is None or getattr(fn, "_morph_cached", False):
            return
        _cache: dict = {}
        _MISS = object()

        def cached(factory):
            r = _cache.get(factory, _MISS)
            if r is _MISS:
                r = fn(factory)
                _cache[factory] = r
            return r

        cached._morph_cached = True
        _pf.takes_validated_data_argument = cached
    except Exception:
        pass


if _TRUSTED_CONSTRUCT:
    _cache_pydantic_factory_introspection()


def build_chem_atomic(cls, payload: dict):
    """Construct a single ChemAtomicData, skipping validation when trusted."""
    if not _TRUSTED_CONSTRUCT:
        return cls(**payload)
    at = payload.get("atom_types")
    if at is not None:
        payload.setdefault("atomic_numbers", at)
        if payload.get("atomic_masses") is None:
            payload["atomic_masses"] = torch.zeros(int(at.shape[0]))
    return cls.model_construct(**payload)


def rdkit_to_token_payload(mol, vocab: Vocab, sanitize: bool = False) -> dict:
    """RDKit mol -> grand-canonical-generator's token tensors (inverse of ``to_rdkit``).

    Atom and charge tokens follow the dataset vocabularies. A conformer supplies
    the 3D coordinates.
    """
    if sanitize:
        mol = Chem.Mol(mol)
        Chem.SanitizeMol(mol)
    if mol.GetNumConformers() == 0:
        raise ValueError("from_rdkit requires a mol with a 3D conformer")

    atoms = list(mol.GetAtoms())
    atom_types = torch.tensor(
        [vocab.atom_tokens.index(a.GetSymbol()) for a in atoms], dtype=torch.long
    )
    charge_types = torch.tensor(
        [vocab.charge_tokens.index(str(a.GetFormalCharge())) for a in atoms],
        dtype=torch.long,
    )
    positions = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)

    return {
        "positions": positions,
        "atom_types": atom_types,
        "charge_types": charge_types,
    }



class ChemAtomicData(AtomicData):
    """nvalchemi ``AtomicData`` extended with grand-canonical-generator's typed, tokenized fields.

    Custom fields (token-index encoded, kept as int64 so nvalchemi's
    float-dtype validator never touches them):
        atom_types: ``[V]`` atom-type token indices (``vocab.atom_tokens``).
        charge_types: ``[V]`` charge token indices (``vocab.charge_tokens``).
        lattice: ``[1, 6]`` standardized cell parameters (a, b, c, alpha, beta, gamma).

    The required nvalchemi fields ``positions`` ``[V, 3]`` and
    ``atomic_numbers`` ``[V]`` (real ``Z``) carry the geometry and element.
    """

    # Under GRAND_CANONICAL_GENERATOR_TRUSTED_CONSTRUCT, drop pydantic per-assignment re-validation.
    # Every ``setattr`` / ``add_*_property`` otherwise re-runs all
    # ``@model_validator(mode="after")`` hooks (each iterating ``model_dump()``)
    # -- ~half of dataloader CPU in profiling -- even though the tensors are
    # trusted (indexed out of already-validated graphs / model outputs). This is
    # the assignment-time analogue of the construction bypass in
    # ``build_chem_atomic``; both are gated on the same flag.
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        validate_assignment=not _TRUSTED_CONSTRUCT,
        extra="allow",
    )

    atom_types: torch.Tensor | None = None
    charge_types: torch.Tensor | None = None
    lattice: torch.Tensor | None = None

    _default_node_keys: ClassVar = AtomicData._default_node_keys | {
        "atom_types",
        "charge_types",
    }
    _default_system_keys: ClassVar = AtomicData._default_system_keys | {"lattice"}

    @model_validator(mode="before")
    @classmethod
    def _tokens_as_atomic_numbers(cls, data):
        """Work natively on the atom-type tokens; never touch ``periodictable``.

        nvalchemi requires ``atomic_numbers`` and, on every construction, fills
        ``atomic_masses`` from ``periodictable`` (a per-atom Python loop).
        grand-canonical-generator is token-indexed and uses neither real Z nor masses, so default
        ``atomic_numbers`` to the tokens and pre-set a zero ``atomic_masses`` so
        the parent ``use_default_masses`` validator short-circuits. This removes
        the token->Z lookup and the per-construction mass population (which the
        per-step sampling re-collation paid for every graph, every step).
        """
        if isinstance(data, dict):
            atom_types = data.get("atom_types")
            if atom_types is not None:
                data.setdefault("atomic_numbers", atom_types)
                if data.get("atomic_masses") is None:
                    data["atomic_masses"] = torch.zeros(int(atom_types.shape[0]))
        return data

    # ------------------------------------------------------------------
    # Copy-on-write level-key sets
    # ------------------------------------------------------------------
    # nvalchemi's ``model_post_init`` rebuilds three per-instance *mutable* key
    # sets on EVERY construction (~23% of construction cost in profiling) purely
    # so ``add_*_property`` can ``.add()`` to them. The dataloader builds ~15
    # graphs/sample and almost never mutates these, so point at the frozen class
    # defaults (O(1)) and copy lazily on the rare add. nvalchemi's own readers
    # already fall back to ``_default_*_keys`` (``__dict__.get(..., default)``),
    # so a frozenset here is safe. The merge-existing branch is only reachable on
    # re-validation / round-trips, which the trusted construct path never hits.
    # Gated on GRAND_CANONICAL_GENERATOR_TRUSTED_CONSTRUCT: only the trusted path runs with
    # ``validate_assignment=False``, where the CoW is safe. With validation on
    # (dev), pydantic re-runs ``model_post_init`` on every ``setattr`` and the
    # in-place ``.add`` of nvalchemi's original is required to keep custom keys
    # across re-validation -- so defer to the parent there.
    def model_post_init(self, __context) -> None:  # noqa: D401
        if not _TRUSTED_CONSTRUCT:
            return super().model_post_init(__context)
        for attr, default in (
            ("__node_keys__", self._default_node_keys),
            ("__edge_keys__", self._default_edge_keys),
            ("__system_keys__", self._default_system_keys),
        ):
            existing = self.__dict__.get(attr)
            object.__setattr__(
                self, attr, (set(default) | set(existing)) if existing else default
            )

    def add_node_property(self, key: str, value, node_dim: int = 0) -> None:
        if not _TRUSTED_CONSTRUCT:
            return super().add_node_property(key, value, node_dim)
        setattr(self, key, value)
        object.__setattr__(self, "__node_keys__", set(self.__node_keys__) | {key})

    def add_edge_property(self, key: str, value) -> None:
        if not _TRUSTED_CONSTRUCT:
            return super().add_edge_property(key, value)
        setattr(self, key, value)
        object.__setattr__(self, "__edge_keys__", set(self.__edge_keys__) | {key})

    def add_system_property(self, key: str, value) -> None:
        if not _TRUSTED_CONSTRUCT:
            return super().add_system_property(key, value)
        setattr(self, key, value)
        object.__setattr__(self, "__system_keys__", set(self.__system_keys__) | {key})

    # ------------------------------------------------------------------
    # PyG / MoleculeData compatibility accessors (migration shim)
    # ------------------------------------------------------------------
    # Let model and loss code keep reading the short node-field names.
    @property
    def x(self) -> torch.Tensor | None:
        return self.positions

    @property
    def a(self) -> torch.Tensor | None:
        return self.atom_types

    @property
    def c(self) -> torch.Tensor | None:
        return self.charge_types

    # ------------------------------------------------------------------
    # Consolidated operations (mirror MoleculeData; reuse grand-canonical-generator utils)
    # ------------------------------------------------------------------
    def unpack(self):
        """Unpack positions and atom/charge token indices."""
        return self.positions, self.atom_types, self.charge_types

    @property
    def get_dims(self):
        """Dimensions ``(D, M, C)``: coords dim, #atom types, #charge types.

        Ported verbatim from ``MoleculeData.get_dims`` to stay behavior
        identical. NOTE: the ``- 1`` on the last axis assumes the discrete
        fields carry a trailing class dimension; for 1-D token tensors this is
        a latent quirk inherited from ``MoleculeData`` and intentionally not
        "fixed" here.
        """
        D = self.positions.shape[-1]
        M = self.atom_types.shape[-1] - 1
        C = self.charge_types.shape[-1] - 1
        return D, M, C

    def to_rdkit_mol(
        self,
        atom_tokens: list[str],
        charge_tokens: list[str],
        sanitize: bool = True,
    ):
        """Convert to an RDKit molecule. Ported from ``MoleculeData.to_rdkit_mol``."""
        a = self.atom_types.clone().detach().cpu().numpy()
        x = self.positions.clone().detach().cpu().numpy()
        c = self.charge_types.clone().detach().cpu().numpy()

        atom_tokens = [index_to_token(atom_tokens, int(index)) for index in a]
        charge_tokens = [int(index_to_token(charge_tokens, int(index))) for index in c]

        if self.num_nodes == 0:
            return None

        mol = tensors_to_rdkit_mol(atom_tokens, x, charge_tokens)

        return mol

    def to_rdkit(self, vocab: Vocab, sanitize: bool = True):
        """Convert to an RDKit mol given a :class:`Vocab` (wraps ``to_rdkit_mol``)."""
        return self.to_rdkit_mol(
            vocab.atom_tokens, vocab.charge_tokens, sanitize=sanitize
        )

    @classmethod
    def from_rdkit(
        cls, mol, vocab: Vocab, sanitize: bool = False
    ) -> ChemAtomicData:
        """Build from an RDKit mol, inverting :meth:`to_rdkit` (dataset encoding)."""
        return build_chem_atomic(cls, rdkit_to_token_payload(mol, vocab, sanitize))

    def filter_nodes(self, mask: torch.Tensor) -> ChemAtomicData:
        """Keep only nodes where ``mask`` is ``True``.

        Node tensors are indexed by ``mask`` and system tensors are unchanged.
        """
        mask = mask.to(torch.bool).view(-1)
        payload: dict[str, torch.Tensor] = {}

        # getattr (not __dict__) is required: qed/logp/target_props/scaffold_mask
        # are stored in nvalchemi's storage layer, not the instance __dict__.
        for key in self.__node_keys__:
            value = getattr(self, key, None)
            if isinstance(value, torch.Tensor):
                payload[key] = value[mask]
        for key in self.__system_keys__:
            value = getattr(self, key, None)
            if isinstance(value, torch.Tensor):
                payload[key] = value

        return build_chem_atomic(self.__class__, payload)


class AugmentedChemAtomicData(ChemAtomicData):
    """``AugmentedMoleculeData`` ported onto :class:`ChemAtomicData`.

    Adds auxiliary ("insertion / deletion") nodes used to align a sample and a target
    of differing sizes during flow matching. Custom fields:
        is_auxiliary: ``[V, 1]`` bool node mask -- ``True`` for inserted /
            padding nodes that have no real element.
        spawn_node_idx: optional ``[K]`` long tensor mapping inserted nodes to
            their parent node. NOTE: not registered at any batching level, so it
            is carried on single graphs but dropped by ``Batch.from_data_list``
            (insertion-metadata offsetting is deferred -- see module docstring).

    ``pad`` and ``permute_nodes`` mutate **in place** (matching the original's
    ``sample.pad(M).permute_nodes(idx)`` usage). Because nvalchemi's model has
    ``validate_assignment=True``, intermediate per-field assignments would trip
    the node/edge consistency validators; we therefore write through
    ``__dict__`` (the same escape hatch nvalchemi uses internally) so the object
    is only observed in a consistent state.
    """

    is_auxiliary: torch.Tensor | None = None
    spawn_node_idx: torch.Tensor | None = None

    _default_node_keys: ClassVar = ChemAtomicData._default_node_keys | {"is_auxiliary"}

    @classmethod
    def from_atomic(cls, data: ChemAtomicData) -> AugmentedChemAtomicData:
        """Wrap a :class:`ChemAtomicData` as augmented, all nodes real.

        Mirrors ``AugmentedMoleculeData.from_molecule``: clones the chemistry /
        geometry fields and adds an all-``False`` ``is_auxiliary`` mask.
        """
        keys = (
            "positions",
            "atomic_numbers",
            "atom_types",
            "charge_types",
            "lattice",
        )
        payload = {
            k: getattr(data, k).clone()
            for k in keys
            if getattr(data, k, None) is not None
        }
        n = data.num_nodes
        payload["is_auxiliary"] = torch.zeros(
            (n, 1), dtype=torch.bool, device=data.positions.device
        )
        return build_chem_atomic(cls, payload)

    def pad(self, num_auxiliary: int) -> AugmentedChemAtomicData:
        """Append ``num_auxiliary`` zero-initialized auxiliary nodes (in place).

        Every set node-level tensor is zero-padded to keep the graph internally
        consistent (positions, atom/charge types, ...). The new nodes are flagged
        ``is_auxiliary=True``.
        """
        if num_auxiliary <= 0:
            return self

        n = self.num_nodes
        device = self.positions.device
        for key in self.__node_keys__:
            value = getattr(self, key, None)
            if isinstance(value, torch.Tensor):
                block = torch.zeros(
                    (num_auxiliary, *value.shape[1:]),
                    dtype=value.dtype,
                    device=device,
                )
                self.__dict__[key] = torch.cat([value, block], dim=0)
        self.__dict__["is_auxiliary"][n:] = True
        return self

    def permute_nodes(
        self, indices: torch.Tensor | list[int]
    ) -> AugmentedChemAtomicData:
        """Reorder nodes by ``indices`` in place."""
        device = self.positions.device
        perm = torch.as_tensor(indices, device=device, dtype=torch.long)

        for key in self.__node_keys__:
            value = getattr(self, key, None)
            if isinstance(value, torch.Tensor):
                self.__dict__[key] = value[perm]
        return self


class LeanAtomic:
    """Non-pydantic single-graph container for the per-sample dataloader path.

    The flow-matching interpolation / OT pipeline builds ~10 graphs per sample
    (``from_atomic`` x2, ``pad``, ``permute``, ``filter_nodes`` x5, interp/target
    full). Each pydantic :class:`ChemAtomicData` construction costs ~3x a plain
    object (``model_construct`` + 30 field-default fills + ``model_post_init``).
    This holds the same tensors in ``__slots__`` and supports the same ops, then
    converts to a pydantic object exactly once -- at the end of
    ``interpolate_single`` (:meth:`to_chem_atomic`) -- so the collate and
    everything the model sees stay byte-identical.

    Carries only the fields the pipeline manipulates; the nvalchemi placeholders
    ``atomic_numbers`` / ``atomic_masses`` are re-derived at conversion by
    :func:`build_chem_atomic` (atomic_numbers <- atom_types, masses <- zeros),
    exactly as the pydantic path did. ``lattice`` / ``lambda_*`` ride in
    ``extra`` and are forwarded into the conversion payload.
    """

    __slots__ = (
        "positions",
        "atom_types",
        "charge_types",
        "is_auxiliary",
        "extra",
        "smiles",
    )
    # node-level fields padded / permuted / masked together (mirrors the pydantic
    # node-key set minus the re-derived atomic_numbers/atomic_masses placeholders).
    _NODE_ATTRS = ("positions", "atom_types", "charge_types", "is_auxiliary")

    def __init__(
        self,
        positions,
        atom_types,
        charge_types=None,
        is_auxiliary=None,
        extra=None,
    ):
        self.positions = positions
        self.atom_types = atom_types
        self.charge_types = charge_types
        self.is_auxiliary = is_auxiliary
        self.extra = extra if extra is not None else {}
        self.smiles = None

    # Store extra conditioning attributes outside the fixed slots.
    def __setattr__(self, name, value):
        if name in LeanAtomic.__slots__:
            object.__setattr__(self, name, value)
        else:
            self.extra[name] = value

    def __getattr__(self, name):
        if name.startswith("__") or name == "extra":
            raise AttributeError(name)
        try:
            return object.__getattribute__(self, "extra")[name]
        except (KeyError, AttributeError):
            raise AttributeError(name) from None

    def __delattr__(self, name):
        if name in LeanAtomic.__slots__:
            object.__delattr__(self, name)
        elif name in self.extra:
            del self.extra[name]
        else:
            raise AttributeError(name)

    @property
    def num_nodes(self) -> int:
        return self.positions.shape[0]

    # PyG / MoleculeData compat accessors (mirror ChemAtomicData) so code that
    # reads ``.x`` / ``.a`` / ``.c`` / ``.e`` (e.g. the rotate augmentation) works.
    @property
    def x(self):
        return self.positions

    @property
    def a(self):
        return self.atom_types

    @property
    def c(self):
        return self.charge_types

    @classmethod
    def from_atomic(cls, data, clone: bool = True) -> LeanAtomic:
        """Wrap a :class:`ChemAtomicData`/:class:`LeanAtomic` as augmented (all
        nodes real), adding an all-``False`` ``is_auxiliary``.

        ``clone=False`` aliases the source tensors instead of copying -- safe only
        when ``data`` is single-use: the alignment that follows (pad/permute/filter)
        only reassigns slots to fresh tensors, never mutating the source in place.
        """
        lattice = getattr(data, "lattice", None)
        n = data.num_nodes

        def _c(v):
            return v.clone() if (clone and v is not None) else v

        return cls(
            positions=_c(data.positions),
            atom_types=_c(data.atom_types),
            charge_types=_c(data.charge_types),
            is_auxiliary=torch.zeros(
                (n, 1), dtype=torch.bool, device=data.positions.device
            ),
            extra={} if lattice is None else {"lattice": _c(lattice)},
        )

    @classmethod
    def from_rdkit(cls, mol, vocab: Vocab, sanitize: bool = False) -> LeanAtomic:
        """Build a :class:`LeanAtomic` from an RDKit mol (dataset encoding)."""
        p = rdkit_to_token_payload(mol, vocab, sanitize)
        return cls(
            positions=p["positions"],
            atom_types=p["atom_types"],
            charge_types=p["charge_types"],
        )

    def to_rdkit(self, vocab: Vocab, sanitize: bool = True):
        """Convert to an RDKit mol (via a one-off :meth:`to_chem_atomic`)."""
        return self.to_chem_atomic().to_rdkit(vocab, sanitize=sanitize)

    def filter_nodes(self, mask) -> LeanAtomic:
        """Keep nodes where ``mask`` is true."""
        mask = mask.to(torch.bool).view(-1)
        return LeanAtomic(
            positions=self.positions[mask],
            atom_types=self.atom_types[mask],
            charge_types=None if self.charge_types is None else self.charge_types[mask],
            is_auxiliary=None if self.is_auxiliary is None else self.is_auxiliary[mask],
        )

    def pad(self, num_auxiliary: int) -> LeanAtomic:
        """Append ``num_auxiliary`` zero-padded auxiliary nodes (in place)."""
        if num_auxiliary <= 0:
            return self
        n = self.num_nodes
        device = self.positions.device
        for attr in self._NODE_ATTRS:
            v = getattr(self, attr)
            if isinstance(v, torch.Tensor):
                block = torch.zeros(
                    (num_auxiliary, *v.shape[1:]), dtype=v.dtype, device=device
                )
                setattr(self, attr, torch.cat([v, block], dim=0))
        self.is_auxiliary[n:] = True
        return self

    def permute_nodes(self, indices) -> LeanAtomic:
        """Reorder nodes by ``indices`` in place."""
        device = self.positions.device
        perm = torch.as_tensor(indices, device=device, dtype=torch.long)
        for attr in self._NODE_ATTRS:
            v = getattr(self, attr)
            if isinstance(v, torch.Tensor):
                setattr(self, attr, v[perm])
        return self

    def to_chem_atomic(self, cls=ChemAtomicData):
        """Convert to a pydantic ``cls`` (the single per-sample construction)."""
        payload = {"positions": self.positions, "atom_types": self.atom_types}
        if self.charge_types is not None:
            payload["charge_types"] = self.charge_types
        if self.is_auxiliary is not None:
            payload["is_auxiliary"] = self.is_auxiliary
        # Re-register loose conditioning via add_*_property: a bare payload extra
        # is stored but not tracked as a level property, so from_data_list drops it.
        extra = dict(self.extra)
        if "lattice" in extra:
            payload["lattice"] = extra.pop("lattice")
        out = build_chem_atomic(cls, payload)
        for key, value in extra.items():
            if key in _NODE_CONDITION_KEYS:
                out.add_node_property(key, value)
            elif key in _SYSTEM_CONDITION_KEYS:
                out.add_system_property(key, value)
            else:
                setattr(out, key, value)
        if self.smiles is not None:
            out.smiles = self.smiles
        return out

    # Loose-property setters used by the dataset wrapper (store in ``extra``; the
    # lean collate routes each key to the right batching level).
    def add_system_property(self, key: str, value) -> None:
        self.extra[key] = value

    def add_node_property(self, key: str, value, node_dim: int = 0) -> None:
        self.extra[key] = value

    def clone(self) -> LeanAtomic:
        def _c(v):
            return v.clone() if isinstance(v, torch.Tensor) else v

        new = LeanAtomic(
            positions=_c(self.positions),
            atom_types=_c(self.atom_types),
            charge_types=_c(self.charge_types),
            is_auxiliary=_c(self.is_auxiliary),
            extra={k: _c(v) for k, v in self.extra.items()},
        )
        new.smiles = self.smiles
        return new


# ----------------------------------------------------------------------
# Batch-level helpers (Batch reconstructs the subclass, so no Batch subclass)
# ----------------------------------------------------------------------
def batch_unpack(batch: Batch):
    """Unpack a batched :class:`Batch` of :class:`ChemAtomicData`.

    Returns ``(positions, atom_types, charge_types, batch_idx)``.
    """
    # nvalchemi ``Batch`` supports ``in`` but not ``.get`` (SIM401 N/A here).
    charge_types = batch["charge_types"] if "charge_types" in batch else None  # noqa: SIM401
    return (
        batch["positions"],
        batch["atom_types"],
        charge_types,
        batch.batch_idx,
    )


def batch_remove_com(batch: Batch, x_mean: torch.Tensor | None = None) -> torch.Tensor:
    """Remove the per-graph center of mass from ``positions`` in place.

    Mirrors ``MoleculeBatch.remove_com``; reuses ``unsorted_segment_mean`` over
    ``batch.batch_idx``. Returns the per-graph mean used.
    """
    positions = batch["positions"]
    if x_mean is None:
        x_mean = unsorted_segment_mean(positions, batch.batch_idx, batch.num_graphs)
    else:
        assert x_mean.shape == (batch.num_graphs, positions.shape[-1]), (
            "x_mean must have the same shape as the coordinates"
        )
    batch["positions"] = positions - x_mean[batch.batch_idx]
    return x_mean


def _is_clonable(value) -> bool:
    """True for things ChemBatch carries as extras that need clone / device move.

    A nvalchemi batch (``_storage``), a PyG ``Data``/``Batch`` (``stores``), or a
    tensor. Everything else (e.g. the per-graph ``smiles`` list) is copied by
    reference.
    """
    return (
        hasattr(value, "_storage")
        or hasattr(value, "stores")
        or isinstance(value, torch.Tensor)
    )


class ChemBatch(Batch):
    """nvalchemi batch with point-cloud accessors.

    ``.batch`` aliases ``batch_idx`` and ``.max_seqlen`` aliases
    ``max_num_nodes``.

    ``from_data_list`` already returns the subclass (its ``_construct`` uses
    ``cls``); ``clone`` is overridden so ``clone`` / ``to`` / ``cpu`` keep the
    subclass (and thus these accessors) too.
    """

    # ---- field aliases ------------------------------------------------
    # Getters are plain properties. Assignment (``batch.x = ...``,
    # node position assignment in the sampler is intercepted in
    # ``__setattr__`` below, because ``Batch.__setattr__`` routes every
    # assignment to storage and would otherwise bypass property setters.
    def __setattr__(self, name: str, value) -> None:
        if name == "x":
            self["positions"] = value
        elif name in ("batch", "max_seqlen"):
            # Both are derived properties (batch_idx / max_num_nodes). PyG-era
            # code assigns them (``batch = batch.contiguous()``,
            # ``max_seqlen = max_num_nodes``); those are no-ops on a ChemBatch.
            pass
        else:
            super().__setattr__(name, value)

    @property
    def x(self) -> torch.Tensor:
        return self.positions

    @property
    def a(self) -> torch.Tensor:
        return self.atom_types

    @property
    def c(self) -> torch.Tensor:
        return self.charge_types

    @property
    def batch(self) -> torch.Tensor:
        # nvalchemi stores batch_idx as int32; PyG/scatter ops expect int64.
        # Memoize on ``batch_idx`` identity.
        bidx = self.batch_idx
        cached = self.__dict__.get("_batch_cache")
        if cached is not None and cached[0] is bidx:
            return cached[1]
        b = bidx.long()
        object.__setattr__(self, "_batch_cache", (bidx, b))
        return b

    @property
    def max_seqlen(self) -> int:
        # ``max_num_nodes`` does ``max(num_nodes_list)``, which materialises the
        # per-graph segment lengths to Python (a device sync). The node-count
        # structure is invariant for a given batch object (filter / insert
        # produce *new* objects), so memoize once per object.
        cached = self.__dict__.get("_max_seqlen_cache")
        if cached is not None:
            return cached
        v = self.max_num_nodes
        object.__setattr__(self, "_max_seqlen_cache", v)
        return v

    # ---- methods mirrored from MoleculeBatch --------------------------
    def unpack(self):
        """Return positions, atom types, charge types, and graph membership."""
        return (
            self.positions,
            self.atom_types,
            self.charge_types,
            self.batch,
        )

    def remove_com(self, x_mean: torch.Tensor | None = None) -> torch.Tensor:
        return batch_remove_com(self, x_mean)

    # Instance ``__dict__`` keys that belong to the construction machinery; all
    # others are caller-attached extras (the per-graph ``smiles`` list, nested
    # ``start_mol`` / ``invalid_mol`` batches) that must survive clone / device
    # transfer -- nvalchemi storage only holds tensors, so these live here.
    _CONSTRUCT_ATTRS = ("_storage", "_data_class", "device", "keys")
    # Per-step derived-tensor caches. Excluded
    # from extras so they are never cloned / device-transferred: a fresh object
    # recomputes lazily off its own (new-identity) source tensors.
    _CACHE_ATTRS = ("_batch_cache", "_max_seqlen_cache")

    def _extra_attrs(self) -> dict:
        skip = self._CONSTRUCT_ATTRS + self._CACHE_ATTRS
        return {k: v for k, v in self.__dict__.items() if k not in skip}

    def clone(self) -> ChemBatch:
        # Base ``clone`` hardcodes ``Batch._construct`` (drops the subclass);
        # rebuild via ``type(self)`` so ``clone`` / ``to`` / ``cpu`` stay ChemBatch,
        # and carry the non-storage extras (deep-cloning nested batches).
        new = type(self)._construct(
            device=self.device,
            keys={k: v.copy() for k, v in self.keys.items()} if self.keys else None,
            storage=self._storage.clone(),
            data_class=self._data_class,
        )
        for key, value in self._extra_attrs().items():
            # Deep-clone batch extras (nested ChemBatch start_mol via ``_storage``,
            # PyG invalid_mol via ``stores``) and loose tensors (insertion
            # metadata); copy anything else (the smiles list) by reference.
            if _is_clonable(value):
                object.__setattr__(new, key, value.clone())
            else:
                object.__setattr__(new, key, value)
        return new

    def to(self, device, dtype=None, non_blocking=False) -> ChemBatch:
        # Base ``to`` moves only the main storage (via ``clone``); also move the
        # batch extras (start_mol / invalid_mol) and loose tensor extras
        # (insertion metadata) onto the target device.
        new = super().to(device, dtype, non_blocking)
        for key, value in new._extra_attrs().items():
            if _is_clonable(value):
                object.__setattr__(new, key, value.to(device, non_blocking=non_blocking))
        return new

    @staticmethod
    def _pin_nested(value):
        """Pin tensors nested in nvalchemi storage or loose batch extras."""
        if isinstance(value, torch.Tensor):
            return value.pin_memory()
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = ChemBatch._pin_nested(item)
            return value
        if isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = ChemBatch._pin_nested(item)
            return value
        if isinstance(value, tuple):
            return tuple(ChemBatch._pin_nested(item) for item in value)

        pin_method = getattr(value, "pin_memory", None)
        if callable(pin_method):
            try:
                return pin_method()
            except (AttributeError, NotImplementedError, TypeError):
                pass

        attrs = getattr(value, "__dict__", None)
        if attrs is not None:
            for key, item in attrs.items():
                try:
                    object.__setattr__(value, key, ChemBatch._pin_nested(item))
                except (AttributeError, TypeError):
                    pass
        return value

    def pin_memory(self) -> ChemBatch:
        """Recursively pin storage and loose tensors for async CUDA copies."""
        self._pin_nested(self._storage)
        for key, value in self._extra_attrs().items():
            object.__setattr__(self, key, self._pin_nested(value))
        return self

    def to_inplace(self, device, non_blocking=False) -> ChemBatch:
        """In-place device move, *no* defensive clone -- for single-use batches
        (the dataloader output, discarded right after the step).

        ``Batch.to`` deep-clones the whole batch on CPU before moving; that copy
        is pure waste when the source is disposable (and, unlike PyG's ``.to``,
        is a per-step CPU cost the nvalchemi path introduced). ``to_device`` is
        already in-place, so we move storage + extras directly. Mutates ``self``;
        never call on a shared/retained batch.
        """
        device = torch.device(device) if isinstance(device, str) else device
        self._storage.to_device(device)
        object.__setattr__(self, "device", device)
        for key, value in self._extra_attrs().items():
            if isinstance(value, ChemBatch):
                value.to_inplace(device, non_blocking=non_blocking)
            elif _is_clonable(value):
                object.__setattr__(
                    self, key, value.to(device, non_blocking=non_blocking)
                )
        # The batch cache refers to the old device tensor; max_seqlen is portable.
        self.__dict__.pop("_batch_cache", None)
        return self


# ----------------------------------------------------------------------
# Conditioning / scaffold attributes
# ----------------------------------------------------------------------
# These ride alongside the core graph (CFG signals, scaffold inpainting,
# property-conditioned finetuning). Tensor attributes are carried as nvalchemi
# node / system properties (which batch and round-trip); ``smiles`` is a string,
# so it travels as a plain attribute (single graphs) or a per-graph list (batches).
_NODE_CONDITION_KEYS = ("scaffold_mask", "fragment_mask", "linker_mask", "anchors")
_SYSTEM_CONDITION_KEYS = (
    "y",
    "qed",
    "logp",
    "target_props",
    "chemical_potential",
    "state_condition",
    "pressure_bar",
    "temperature_K",
)
_STRING_CONDITION_KEYS = ("smiles",)
_CONDITION_KEYS = (
    *_NODE_CONDITION_KEYS,
    *_SYSTEM_CONDITION_KEYS,
    *_STRING_CONDITION_KEYS,
)


def make_chem_atomic(
    x: torch.Tensor,
    a: torch.Tensor,
    c: torch.Tensor | None = None,
    lattice: torch.Tensor | None = None,
    **conditions,
) -> ChemAtomicData:
    """Build a :class:`ChemAtomicData` directly from canonical token tensors.

    The dataset-facing entry point: datasets construct this instead of a
    ``MoleculeData``. Optional node fields are left unset. Conditioning kwargs:
    ``scaffold_mask`` -> node property, ``y``/``qed``/``logp``/``target_props``
    -> system property, ``smiles`` -> plain attribute.
    """
    fields: dict[str, torch.Tensor] = {"positions": x, "atom_types": a.long()}
    if c is not None:
        fields["charge_types"] = c.long()
    if lattice is not None:
        fields["lattice"] = lattice
    # Trusted bypass (model_construct) when GRAND_CANONICAL_GENERATOR_TRUSTED_CONSTRUCT=1 -- the
    # per-sample dataset-facing constructor was the one remaining full-validation
    # construction on the hot path.
    data = build_chem_atomic(ChemAtomicData, fields)
    for key, value in conditions.items():
        if value is None:
            continue
        if key in _NODE_CONDITION_KEYS:
            data.add_node_property(key, value)
        elif key in _SYSTEM_CONDITION_KEYS:
            data.add_system_property(key, value)
        else:
            setattr(data, key, value)
    return data


def make_lean_atomic(
    x: torch.Tensor,
    a: torch.Tensor,
    c: torch.Tensor | None = None,
    lattice: torch.Tensor | None = None,
    **conditions,
) -> LeanAtomic:
    """Non-pydantic twin of :func:`make_chem_atomic` (0 per-sample pydantic).

    Same conditioning routing, so the lean collate keys pick the extras up.
    """
    g = LeanAtomic(
        positions=x,
        atom_types=a.long(),
        charge_types=None if c is None else c.long(),
    )
    if lattice is not None:
        g.extra["lattice"] = lattice
    for key, value in conditions.items():
        if value is None:
            continue
        if key in _NODE_CONDITION_KEYS:
            g.add_node_property(key, value)
        elif key in _SYSTEM_CONDITION_KEYS:
            g.add_system_property(key, value)
        else:
            setattr(g, key, value)
    return g


# ----------------------------------------------------------------------
# Graph operations: filtering, sorting, index offsetting
# ----------------------------------------------------------------------
def filter_nodes(
    data: ChemAtomicData | Batch, mask: torch.Tensor
) -> ChemAtomicData | Batch:
    """Keep only nodes where ``mask`` is true.

    Dispatches on the input:
      * a single :class:`ChemAtomicData` -> its :meth:`ChemAtomicData.filter_nodes`.
      * a :class:`Batch` -> node fields are masked and graph segments rebuilt.
    """
    if isinstance(data, ChemAtomicData):
        return data.filter_nodes(mask)

    mask = mask.to(torch.bool).view(-1)
    device = data["positions"].device
    num_graphs = data.num_graphs
    batch_idx = data.batch_idx.long()  # graph-contiguous; base Batch attribute

    # Masking preserves graph order, so segments stay contiguous (no re-sort).
    # Counts stay on-device (Tensor segment_lengths) to avoid a per-delete sync.
    new_batch_idx = batch_idx[mask]
    node_counts = torch.bincount(new_batch_idx, minlength=num_graphs)

    atoms_data = {key: data[key][mask] for key in data.keys["node"]}
    system_data = {key: data[key] for key in data.keys["system"]}

    return _chembatch_from_level_data(
        atoms_data=atoms_data,
        system_data=system_data,
        node_counts=node_counts,
        device=device,
        node_batch_idx=new_batch_idx,
    )


def prefix_graphs(data: Batch, n_graphs: int) -> Batch:
    """Return the first ``n_graphs`` graphs, including system properties.

    Unlike ``to_data_list`` / ``from_data_list``, this keeps registered system
    tensors such as ``chemical_potential``. The input is returned unchanged
    when ``n_graphs`` equals the batch size.
    """
    num_graphs = int(data.num_graphs)
    if n_graphs < 1:
        raise ValueError("n_graphs must be positive")
    if n_graphs > num_graphs:
        raise ValueError(
            f"n_graphs={n_graphs} exceeds batch size {num_graphs}"
        )
    if n_graphs == num_graphs:
        return data

    device = data["positions"].device
    batch_idx = data.batch_idx.long()
    node_mask = batch_idx < n_graphs

    new_batch_idx = batch_idx[node_mask]
    node_counts = torch.bincount(new_batch_idx, minlength=n_graphs)
    atoms_data = {key: data[key][node_mask] for key in data.keys["node"]}
    system_data = {key: data[key][:n_graphs] for key in data.keys["system"]}
    return _chembatch_from_level_data(
        atoms_data=atoms_data,
        system_data=system_data,
        node_counts=node_counts,
        device=device,
        node_batch_idx=new_batch_idx,
    )


def sort_nodes_by_batch(batch: Batch) -> Batch:
    """Return a batch whose nodes are grouped by graph (identity for nvalchemi).

    The PyG version existed because manually building a ``MoleculeBatch`` with an
    arbitrary ``batch`` vector could leave nodes interleaved. An nvalchemi
    :class:`Batch` stores each level segmented by per-graph counts, so
    ``batch_idx`` is non-decreasing *by construction* and there is nothing to
    sort. Kept for API parity; asserts the invariant rather than reordering.
    """
    batch_idx = batch.batch_idx
    assert bool((batch_idx[1:] >= batch_idx[:-1]).all()), (
        "nvalchemi Batch is expected to be graph-contiguous by construction"
    )
    return batch


def cumulative_node_offsets(data_list: list[ChemAtomicData]) -> list[int]:
    """Exclusive prefix sum of per-graph node counts.

    ``offsets[i]`` is the index at which graph ``i``'s nodes start once the list
    is concatenated -- the offset to add to that graph's local node indices.
    """
    offsets: list[int] = []
    acc = 0
    for data in data_list:
        offsets.append(acc)
        acc += data.num_nodes
    return offsets


def offset_index_fields(
    data_list: list[ChemAtomicData], field_names: list[str]
) -> dict[str, torch.Tensor]:
    """Concatenate per-graph node-index tensors with cumulative node offsets.

    Generic port of the insertion-metadata offsetting done in
    ``flow_matching_wrapper`` collate: ``field_names`` are attributes holding
    LOCAL node indices on each graph (e.g. ``spawn_node_idx``); each is shifted
    into the batched node space by that graph's offset and concatenated. Fields
    absent or empty on a graph contribute nothing.
    """
    offsets = cumulative_node_offsets(data_list)
    collected: dict[str, list[torch.Tensor]] = {name: [] for name in field_names}
    for data, offset in zip(data_list, offsets, strict=True):
        for name in field_names:
            value = getattr(data, name, None)
            if isinstance(value, torch.Tensor) and value.numel() > 0:
                collected[name].append(value + offset)
    return {
        name: (torch.cat(parts) if parts else torch.empty(0, dtype=torch.long))
        for name, parts in collected.items()
    }


def batch_from_flat(
    positions: torch.Tensor,
    atom_types: torch.Tensor,
    charge_types: torch.Tensor | None,
    batch_idx: torch.Tensor,
    *,
    num_graphs: int | None = None,
    node_extras: dict[str, torch.Tensor] | None = None,
    system_extras: dict[str, torch.Tensor] | None = None,
) -> Batch:
    """Build a :class:`ChemBatch` from flat tensors and a ``batch_idx``.

    The batch is assembled into nvalchemi's level storage directly, without ever
    materialising per-graph :class:`ChemAtomicData` objects. Nodes are stably
    sorted by ``batch_idx`` so each level's segments line up. This is the hot
    path during integration; the old per-graph round-trip ran Pydantic
    validation thousands of times per sampling step.

    Optional ``node_extras`` / ``system_extras`` (name -> flat tensor) ride along
    as node / system properties. ``atomic_numbers`` mirrors ``atom_types`` and
    ``atomic_masses`` is a zero placeholder (token-native; never read as real Z).
    """
    device = positions.device
    if num_graphs is None:
        num_graphs = int(batch_idx.max().item()) + 1 if batch_idx.numel() else 0
    node_extras = node_extras or {}
    system_extras = system_extras or {}

    # Stable node ordering by graph gives contiguous per-graph segments.
    order = torch.argsort(batch_idx, stable=True)
    # Tensor-native counts: ``SegmentedLevelStorage`` accepts a Tensor for
    # ``segment_lengths`` and builds ``batch_ptr`` via ``cumsum`` on-device, so
    # keep these on the GPU instead of ``.tolist()``-ing (a per-step device sync).
    node_counts = torch.bincount(batch_idx, minlength=num_graphs)

    atoms_data: dict[str, torch.Tensor] = {
        "positions": positions[order],
        "atom_types": atom_types[order],
        # token-native: Z mirrors the atom-type token, masses are a placeholder.
        "atomic_numbers": atom_types[order],
        "atomic_masses": torch.zeros(order.numel(), device=device),
    }
    if charge_types is not None:
        atoms_data["charge_types"] = charge_types[order]
    for name, value in node_extras.items():
        atoms_data[name] = value[order]

    return _chembatch_from_level_data(
        atoms_data=atoms_data,
        system_data={name: value for name, value in system_extras.items()},
        node_counts=node_counts,
        device=device,
        node_batch_idx=batch_idx[order],
    )


_LEAN_SLOTS = frozenset(
    ("positions", "atom_types", "charge_types", "is_auxiliary", "smiles")
)


def _lean_get(g: "LeanAtomic", key: str):
    return getattr(g, key) if key in _LEAN_SLOTS else g.extra.get(key)


def chembatch_from_lean(
    graphs: list,
    *,
    node_extra_keys: tuple = (),
    system_extra_keys: tuple = (),
) -> Batch:
    """Build a :class:`ChemBatch` directly from a list of :class:`LeanAtomic`
    graphs -- no per-sample pydantic object. Concatenates each level's tensors in
    graph order (so the result matches ``from_data_list``) and routes the named
    extras to node or system level via :func:`batch_from_flat`. An extra key
    is included only when *every* graph provides it (matches the pydantic field
    semantics where an unset field is dropped at the level).
    """
    device = graphs[0].positions.device
    positions = torch.cat([g.positions for g in graphs])
    atom_types = torch.cat([g.atom_types for g in graphs])
    charge_types = (
        torch.cat([g.charge_types for g in graphs])
        if graphs[0].charge_types is not None
        else None
    )
    batch_parts: list = []
    for i, g in enumerate(graphs):
        batch_parts.append(
            torch.full((g.num_nodes,), i, dtype=torch.long, device=device)
        )
    batch_idx = torch.cat(batch_parts)

    def _gather(keys):
        out = {}
        for k in keys:
            vals = [_lean_get(g, k) for g in graphs]
            if all(isinstance(v, torch.Tensor) for v in vals):
                out[k] = torch.cat(vals)
        return out

    return batch_from_flat(
        positions,
        atom_types,
        charge_types,
        batch_idx,
        num_graphs=len(graphs),
        node_extras=_gather(node_extra_keys),
        system_extras=_gather(system_extra_keys),
    )


def as_chem_atomic(g):
    """Upcast a :class:`LeanAtomic` to pydantic (identity if already pydantic).

    Lets the aux conditioning collates keep batching nested graphs via
    ``from_data_list`` now that the readers emit lean.
    """
    return g.to_chem_atomic() if isinstance(g, LeanAtomic) else g


def chembatch_from_graphs(
    graphs: list,
    *,
    node_extra_keys: tuple = (),
    system_extra_keys: tuple = (),
    attach_smiles: bool = False,
) -> Batch:
    """Batch per-sample graphs into a ``ChemBatch``, dispatching on type: all-lean
    -> :func:`chembatch_from_lean`; pydantic or a lean/pydantic mix -> upcast +
    ``from_data_list``.
    """
    graphs = list(graphs)
    if graphs and all(isinstance(g, LeanAtomic) for g in graphs):
        cb = chembatch_from_lean(
            graphs,
            node_extra_keys=node_extra_keys,
            system_extra_keys=system_extra_keys,
        )
        if attach_smiles:
            smiles = [g.smiles for g in graphs]
            if any(s is not None for s in smiles):
                cb.smiles = smiles
        return cb
    return ChemBatch.from_data_list(
        [g.to_chem_atomic() if isinstance(g, LeanAtomic) else g for g in graphs]
    )


def _chembatch_from_level_data(
    *,
    atoms_data: dict[str, torch.Tensor],
    system_data: dict[str, torch.Tensor],
    node_counts: list[int] | torch.Tensor,
    device: torch.device,
    node_batch_idx: torch.Tensor | None = None,
) -> ChemBatch:
    """Assemble a :class:`ChemBatch` directly from already-concatenated level data.

    Mirrors the tail of nvalchemi ``Batch.from_data_list`` (build the level
    storages, then ``_construct``) but skips the per-graph object construction and
    its Pydantic or jaxtyping validation.

    ``node_batch_idx`` (the per-node graph id, in storage order) is the value
    nvalchemi would otherwise derive lazily via ``repeat_interleave`` on first
    ``batch_idx`` access; passing it in pre-seeds that cache, so the hot sampling
    loop never recomputes it.
    """
    attr_map = LevelSchema()
    groups: dict[str, SegmentedLevelStorage | UniformLevelStorage] = {}
    if atoms_data:
        groups["atoms"] = SegmentedLevelStorage(
            data=atoms_data,
            device=device,
            segment_lengths=node_counts,
            batch_idx=node_batch_idx,
            validate=False,
            attr_map=attr_map,
        )
    if system_data:
        groups["system"] = UniformLevelStorage(
            data=system_data, device=device, validate=False, attr_map=attr_map
        )
    storage = MultiLevelStorage(groups=groups, attr_map=attr_map, validate=False)
    tracked_keys = {
        "node": set(atoms_data),
        "edge": set(),
        "system": set(system_data),
    }
    batch = ChemBatch._construct(
        device=device, keys=tracked_keys, storage=storage, data_class=ChemAtomicData
    )
    return batch._make_contiguous()
