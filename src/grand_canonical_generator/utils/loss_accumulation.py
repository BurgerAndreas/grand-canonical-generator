import torch


class LossAccumulator:
    """Per-step helper that collects raw losses, applies time and component weights,
    and builds a uniform log dict separating pure losses from fully weighted losses.

    Args:
        weight_module: ``UnifiedWeightedLoss`` instance that owns the component weights.
        groups: Mapping from group name to list of component keys.
        device: Device for fallback zero tensors.
        time_weight_modules: Mapping from GROUP NAME to a time-weighting callable.
    """

    def __init__(
        self,
        weight_module,
        groups: dict[str, list[str]],
        device: torch.device,
        time_weight_modules: dict[str, callable] | None = None,
    ):
        self._weight_module = weight_module
        self._groups = groups
        self._device = device
        self._time_weight_modules = time_weight_modules or {}

        # Reverse mapping: component_key -> group_name for fast lookups
        self._key_to_group = {
            key: group for group, keys in groups.items() for key in keys
        }

        # Track pure and time-weighted losses separately
        self._raw_losses: dict[str, torch.Tensor] = {}
        self._tw_losses: dict[str, torch.Tensor] = {}

        self._stats: dict[str, torch.Tensor | float] = {}
        self._current_time_weights: dict[str, torch.Tensor | float] = {}

    # ── Population ───────────────────────────────────────────────────

    def set_batch_losses(
        self,
        batch_losses: dict[str, torch.Tensor],
        t: torch.Tensor | None = None,
        masks: dict[str, torch.Tensor] | None = None,
    ):
        """Processes unreduced batch losses, applies time-weights, applies masks, and reduces.

        Args:
            batch_losses: Dict of loss tensors, shape [num_graphs, ...]
            t: Time steps, shape [num_graphs]
            masks: Optional dict mapping loss keys to boolean tensors of shape [num_graphs].
                   True means the graph should be included in the mean.
        """
        self._raw_losses.clear()
        self._tw_losses.clear()
        self._current_time_weights.clear()
        masks = masks or {}

        # Precompute time-weight tensors
        group_tw_tensors = {}
        if t is not None:
            for group, tw_module in self._time_weight_modules.items():
                tw = tw_module(t)
                group_tw_tensors[group] = tw
                # Keep on-device (detach only); .item() would force a per-step
                # GPU->CPU sync. Lightning offloads it lazily at log time.
                self._current_time_weights[group] = tw.mean().detach()

        for key, loss_b in batch_losses.items():
            # 1. Apply time-weights to create a weighted copy
            if t is not None:
                group = self._key_to_group.get(key)
                if group is not None and group in group_tw_tensors:
                    tw = group_tw_tensors[group]
                    target_shape = [-1] + [1] * (loss_b.ndim - 1)
                    loss_tw_b = loss_b * tw.view(*target_shape)
                else:
                    loss_tw_b = loss_b
            else:
                loss_tw_b = loss_b

            # 2. Apply masking if provided
            mask = masks.get(key)
            if mask is not None:
                # Some optional losses can be scalar placeholders (e.g. zeroed dummy
                # losses when no supervised edges exist). Those are not indexable with
                # per-graph masks, so treat them as already reduced values.
                if loss_b.ndim == 0:
                    if mask.any():
                        self._raw_losses[key] = loss_b
                        self._tw_losses[key] = loss_tw_b
                    else:
                        zero_loss = (loss_b * 0.0).sum()
                        self._raw_losses[key] = zero_loss
                        self._tw_losses[key] = zero_loss
                    continue

                mask_f = mask.reshape(-1, *([1] * (loss_b.ndim - 1))).to(loss_b.dtype)
                per_row = loss_b.numel() // loss_b.shape[0]
                denom = (mask.sum() * per_row).clamp(min=1)
                self._raw_losses[key] = (loss_b * mask_f).sum() / denom
                self._tw_losses[key] = (loss_tw_b * mask_f).sum() / denom
            else:
                self._raw_losses[key] = loss_b.mean()
                self._tw_losses[key] = loss_tw_b.mean()

    def set_losses(self, losses: dict[str, torch.Tensor]):
        """Fallback for pre-reduced scalar losses."""
        self._raw_losses = losses
        self._tw_losses = losses.copy()
        self._current_time_weights.clear()

    def add_stat(self, key: str, value):
        self._stats[key] = value

    def add_stats(self, stats: dict):
        self._stats.update(stats)

    # ── Gradient diagnostics ─────────────────────────────────────────

    def compute_grad_norms(
        self,
        parameters,
        *,
        granularity: str = "component",
        norm_type: float = 2.0,
        use_weighted: bool = False,
        apply_component_weights: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Per-loss-term gradient norms w.r.t. ``parameters``.

        For each loss term (or group), computes ``torch.autograd.grad`` against
        ``parameters`` with ``retain_graph=True`` so the graph remains intact
        for the subsequent ``loss.backward()`` call. The ``.grad`` attribute of
        each parameter is *not* mutated.

        Cost scales linearly with the number of terms reported (one extra
        backward each), so callers should rate-limit invocation.

        Args:
            parameters: Iterable of parameters to differentiate against.
            granularity: ``"component"`` for per-key norms, ``"group"`` for
                per-group sums of raw losses, or ``"both"``.
            norm_type: p-norm used to reduce gradient tensors (default L2).
            use_weighted: If ``True``, differentiate the time-weighted loss
                ``self._tw_losses[k]``; otherwise use the raw loss
                ``self._raw_losses[k]``.
            apply_component_weights: If ``True``, multiply each term by its
                current component weight (matches what ``total_loss`` actually
                backprops). Useful to gauge effective gradient contribution.

        Returns:
            Mapping ``{key_or_group: scalar grad-norm tensor}``. Keys for
            losses that don't depend on any parameter (or whose graph was
            detached) report ``0.0``.
        """
        if granularity not in {"component", "group", "both"}:
            raise ValueError(
                f"granularity must be one of component/group/both, got {granularity!r}"
            )

        params = [p for p in parameters if p.requires_grad]
        losses = self._tw_losses if use_weighted else self._raw_losses

        if apply_component_weights:
            current_weights = self._weight_module.get_weight_tensors(self._device)
            losses = {
                k: float(current_weights.get(k, 1.0)) * v for k, v in losses.items()
            }

        terms: dict[str, torch.Tensor] = {}
        if granularity in ("component", "both"):
            for key, loss in losses.items():
                terms[key] = loss
        if granularity in ("group", "both"):
            for group, keys in self._groups.items():
                summands = [losses[k] for k in keys if k in losses]
                if not summands:
                    continue
                terms[f"__group__{group}"] = sum(summands)

        norms: dict[str, torch.Tensor] = {}
        if not params or not terms:
            return norms

        zero = torch.zeros((), device=self._device)
        for key, loss in terms.items():
            out_key = (
                key.removeprefix("__group__") if key.startswith("__group__") else key
            )
            if not (isinstance(loss, torch.Tensor) and loss.requires_grad):
                norms[out_key] = zero
                continue
            grads = torch.autograd.grad(
                loss,
                params,
                retain_graph=True,
                allow_unused=True,
                create_graph=False,
            )
            present = [g.detach() for g in grads if g is not None]
            if not present:
                norms[out_key] = zero
                continue
            stacked = torch.stack([g.norm(norm_type) ** norm_type for g in present])
            norms[out_key] = stacked.sum() ** (1.0 / norm_type)

        return norms

    # ── Outputs ──────────────────────────────────────────────────────

    def total_loss(self) -> torch.Tensor:
        """Compute final loss for backprop: applies component weights to the time-weighted losses."""
        return self._weight_module(self._tw_losses)

    def log_dict(self) -> dict[str, torch.Tensor | float]:
        """Builds a uniform log dict separating pure and fully weighted losses."""
        entries: dict[str, torch.Tensor | float] = {}

        current_weights = self._weight_module.get_weight_tensors(self._device)

        total_pure = 0.0
        total_fully_weighted = 0.0

        # Keep values on-device (detach only); Lightning offloads/reduces them
        # lazily. A per-step .cpu() here forces a blocking D2H sync per component.
        # 1. Log individual components
        for key in self._raw_losses.keys():
            pure_val = self._raw_losses[key].detach()

            # Use current_weights here
            weight_k = current_weights.get(key, 1.0)
            fully_weighted_val = (weight_k * self._tw_losses[key]).detach()

            entries[f"loss/{key}"] = pure_val
            entries[f"loss_weighted/{key}"] = fully_weighted_val

            total_pure += pure_val
            total_fully_weighted += fully_weighted_val

        # 2. Log group sums
        for group, keys in self._groups.items():
            pure_terms = [
                self._raw_losses[k].detach() for k in keys if k in self._raw_losses
            ]
            weighted_terms = [
                (current_weights.get(k, 1.0) * self._tw_losses[k]).detach()
                for k in keys
                if k in self._tw_losses
            ]

            if pure_terms:
                entries[f"loss/{group}"] = sum(pure_terms)
            if weighted_terms:
                entries[f"loss_weighted/{group}"] = sum(weighted_terms)

        # 3. Log totals
        entries["loss/total"] = total_pure
        entries["loss_weighted/total"] = total_fully_weighted

        # 4. Log stats, weights, and time-weights
        for key, val in self._stats.items():
            entries[f"stats/{key}"] = val

        if getattr(self._weight_module, "use_learnable", False):
            for k, w in current_weights.items():
                entries[f"weight/{k}"] = w

        for group, tw_val in self._current_time_weights.items():
            entries[f"time_weight/{group}"] = tw_val

        return entries
