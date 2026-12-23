"""Canonical insertion terminology helpers.

Insertion heads predict locations and particle types.
Intensity modes select per-node or graph-level insertion intensity.
"""

from __future__ import annotations

from typing import Any

PER_NODE = "per_node"
GRAPH = "graph"

PARENT_FREE_HEAD_MODES = frozenset({"insertion_cfm"})
DIRECT_INSERTION_HEAD_MODES = frozenset({"unimodal", "gmm"})
_ALLOWED_INTENSITY_MODES = frozenset({PER_NODE, GRAPH})


def canonicalize_head_mode(head_mode: str) -> str:
    if head_mode == "cell_density":
        raise ValueError(
            f"insertion head mode {head_mode!r} was removed; use 'insertion_cfm'"
        )
    return head_mode


def canonicalize_intensity_mode(intensity_mode: str) -> str:
    if intensity_mode not in _ALLOWED_INTENSITY_MODES:
        raise ValueError(
            "insertion_intensity_mode must be 'per_node' or 'graph'"
        )
    return intensity_mode


def _get_raw(params: Any, key: str, default: Any = None) -> Any:
    if params is None:
        return default
    if hasattr(params, "get"):
        return params.get(key, default)
    return getattr(params, key, default)


def get_insertion_param(params: Any, key: str, default: Any = None) -> Any:
    """Read an insertion-params key with a default when absent."""
    value = _get_raw(params, key, default=None)
    return default if value is None else value


def resolve_head_mode(params: Any, default: str = "gmm") -> str:
    return canonicalize_head_mode(str(_get_raw(params, "head_mode", default)))


def resolve_intensity_mode(params: Any, default: str = PER_NODE) -> str:
    raw = _get_raw(params, "insertion_intensity_mode", default)
    return canonicalize_intensity_mode(str(raw))
