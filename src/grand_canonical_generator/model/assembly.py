from typing import Any, Dict
from omegaconf import DictConfig
import torch
import torch.nn as nn
import hydra


def instantiate_optional_module(cfg: DictConfig | None):
    """Instantiate a Hydra module config, or return ``None`` when omitted."""
    if cfg is None:
        return None
    return hydra.utils.instantiate(cfg)


def apply_optional_heads(
    heads: nn.Module | None,
    h: torch.Tensor,
    batch: torch.Tensor,
) -> Dict[str, Any]:
    """Run ``MultiHeadModule`` when it exists; otherwise return an empty dict."""
    if heads is None:
        return {}
    return heads(h, batch)