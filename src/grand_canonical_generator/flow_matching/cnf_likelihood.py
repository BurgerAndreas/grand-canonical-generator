"""Sampler-matched likelihoods for factorized Euler geometry.

The public factorized sampler is discrete Euler with wrap, not a black-box
ODE. Likelihoods here differentiate that map: exact autograd Jacobian of the
velocity, then either ``-dt * div v`` (continuous CNF on the Euler grid) or
``-log|det(I + dt Dv)|`` (change of variables of the Euler step). Wrap is
treated as measure-preserving. ``prev_outs`` is left unused by DiT, and
self-conditioning would make the map non-Markov in ``x``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from grand_canonical_generator.flow_matching.periodic_sources import UniformPeriodicSource
from grand_canonical_generator.utils.periodic import minimum_image, wrap_centered


def exact_jacobian(fn, coordinates: torch.Tensor) -> torch.Tensor:
    """Return the ``(3N, 3N)`` Jacobian of ``fn: (N, 3) -> (N, 3)``."""
    if coordinates.ndim != 2 or coordinates.shape[-1] != 3:
        raise ValueError(f"expected (N, 3) coordinates, got {tuple(coordinates.shape)}")
    n_flat = int(coordinates.numel())
    if n_flat == 0:
        return coordinates.new_zeros((0, 0))
    leaf = coordinates.detach().reshape(-1).requires_grad_(True)
    outputs = fn(leaf.view_as(coordinates)).reshape(-1)
    if outputs.shape != leaf.shape:
        raise ValueError("velocity function must return the same shape as coordinates")
    if not outputs.requires_grad:
        return coordinates.new_zeros((n_flat, n_flat))
    rows = []
    for index in range(n_flat):
        gradient, = torch.autograd.grad(
            outputs[index],
            leaf,
            retain_graph=index < n_flat - 1,
            allow_unused=True,
        )
        rows.append(torch.zeros_like(leaf) if gradient is None else gradient)
    return torch.stack(rows, dim=0)


def jacobian_divergence(jacobian: torch.Tensor) -> torch.Tensor:
    """Exact divergence as the Jacobian trace."""
    if jacobian.numel() == 0:
        return jacobian.new_zeros(())
    return torch.trace(jacobian)


def euler_discrete_logabsdet(jacobian: torch.Tensor, step_size: float) -> torch.Tensor:
    """``log|det(I + dt J)|`` for one forward-Euler coordinate step."""
    if jacobian.numel() == 0:
        return jacobian.new_zeros(())
    eye = torch.eye(jacobian.shape[0], device=jacobian.device, dtype=jacobian.dtype)
    _, logabsdet = torch.linalg.slogdet(eye + float(step_size) * jacobian)
    return logabsdet


def continuous_divergence_increment(divergence: torch.Tensor, step_size: float) -> torch.Tensor:
    """Continuous CNF increment ``-dt ∇-v`` on one Euler interval."""
    return -float(step_size) * divergence


def hutchinson_divergence(fn, coordinates: torch.Tensor, num_samples: int = 1) -> torch.Tensor:
    """Unbiased Hutchinson trace estimator; diagnostic only."""
    if coordinates.numel() == 0:
        return coordinates.new_zeros(())
    leaf = coordinates.detach().requires_grad_(True)
    velocity = fn(leaf)
    estimates = []
    for sample_idx in range(num_samples):
        noise = torch.randn_like(velocity)
        gradient, = torch.autograd.grad(
            velocity,
            leaf,
            grad_outputs=noise,
            retain_graph=sample_idx < num_samples - 1,
        )
        estimates.append((gradient * noise).sum())
    return torch.stack(estimates).mean()


def batched_hutchinson_divergence(
    fn,
    coordinates: torch.Tensor,
    node_batch: torch.Tensor,
    probes: torch.Tensor,
    num_graphs: int,
    *,
    vjp_chunk_size: int = 16,
    return_velocity: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """One Hutchinson divergence estimate per probe and graph.

    ``probes`` has shape ``(K, total_nodes, 3)`` and is held fixed throughout
    an ODE solve. The model must not couple nodes belonging to different graphs.
    """
    if probes.ndim != 3 or probes.shape[1:] != coordinates.shape:
        raise ValueError("probes must have shape (K, total_nodes, 3)")
    if node_batch.shape != coordinates.shape[:1]:
        raise ValueError("node_batch must have one entry per coordinate")
    if vjp_chunk_size < 1:
        raise ValueError("vjp_chunk_size must be positive")
    if coordinates.numel() == 0:
        divergence = coordinates.new_zeros((probes.shape[0], num_graphs))
        if return_velocity:
            return divergence, coordinates.detach()
        return divergence
    leaf = coordinates.detach().requires_grad_(True)
    with torch.enable_grad():
        velocity = fn(leaf)
        estimates = []
        for start in range(0, probes.shape[0], vjp_chunk_size):
            stop = min(start + vjp_chunk_size, probes.shape[0])
            probe_chunk = probes[start:stop]
            if probe_chunk.shape[0] == 1:
                gradient, = torch.autograd.grad(
                    velocity,
                    leaf,
                    grad_outputs=probe_chunk[0],
                    retain_graph=stop < probes.shape[0],
                )
                gradient = gradient.unsqueeze(0)
            else:
                gradient, = torch.autograd.grad(
                    velocity,
                    leaf,
                    grad_outputs=probe_chunk,
                    retain_graph=stop < probes.shape[0],
                    is_grads_batched=True,
                )
            per_node = (gradient * probe_chunk).sum(dim=-1)
            from grand_canonical_generator.model.backbones.dit import (
                deterministic_graph_reductions_enabled,
                deterministic_segment_sum,
            )

            if deterministic_graph_reductions_enabled():
                # Segment rows are nodes; features are independent probes.
                # The transpose lets the same fixed-order CSR kernel handle
                # an arbitrary probe chunk without atomics.
                per_graph = deterministic_segment_sum(
                    per_node.transpose(0, 1).contiguous(),
                    node_batch,
                    num_graphs,
                    assume_sorted=True,
                ).transpose(0, 1)
            else:
                per_graph = coordinates.new_zeros(
                    (stop - start, num_graphs)
                )
                per_graph.scatter_add_(
                    1,
                    node_batch.unsqueeze(0).expand(stop - start, -1),
                    per_node,
                )
            estimates.append(per_graph)
    divergence = torch.cat(estimates, dim=0).detach()
    if return_velocity:
        return divergence, velocity.detach()
    return divergence


def _batched_vjp(
    velocity: torch.Tensor,
    leaf: torch.Tensor,
    vectors: torch.Tensor,
    *,
    vjp_chunk_size: int,
    retain_graph_after: bool,
) -> torch.Tensor:
    """Apply the transposed velocity Jacobian to batched vectors."""
    gradients = []
    for start in range(0, vectors.shape[0], vjp_chunk_size):
        stop = min(start + vjp_chunk_size, vectors.shape[0])
        vector_chunk = vectors[start:stop]
        retain_graph = retain_graph_after or stop < vectors.shape[0]
        if vector_chunk.shape[0] == 1:
            gradient, = torch.autograd.grad(
                velocity,
                leaf,
                grad_outputs=vector_chunk[0],
                retain_graph=retain_graph,
                allow_unused=True,
            )
            if gradient is None:
                gradient = torch.zeros_like(leaf)
            gradient = gradient.unsqueeze(0)
        else:
            gradient, = torch.autograd.grad(
                velocity,
                leaf,
                grad_outputs=vector_chunk,
                retain_graph=retain_graph,
                allow_unused=True,
                is_grads_batched=True,
            )
            if gradient is None:
                gradient = torch.zeros_like(vector_chunk)
        gradients.append(gradient)
    return torch.cat(gradients, dim=0)


def _probe_quadratic_forms_by_graph(
    gradients: torch.Tensor,
    probes: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    """Return one quadratic form for each probe and graph."""
    per_node = (gradients * probes).sum(dim=-1)
    from grand_canonical_generator.model.backbones.dit import (
        deterministic_graph_reductions_enabled,
        deterministic_segment_sum,
    )

    if deterministic_graph_reductions_enabled():
        return deterministic_segment_sum(
            per_node.transpose(0, 1).contiguous(),
            node_batch,
            num_graphs,
            assume_sorted=True,
        ).transpose(0, 1)
    per_graph = gradients.new_zeros((gradients.shape[0], num_graphs))
    per_graph.scatter_add_(
        1,
        node_batch.unsqueeze(0).expand(gradients.shape[0], -1),
        per_node,
    )
    return per_graph


def batched_hutchpp_divergence(
    fn,
    coordinates: torch.Tensor,
    node_batch: torch.Tensor,
    range_probes: torch.Tensor,
    residual_probes: torch.Tensor,
    num_graphs: int,
    *,
    vjp_chunk_size: int = 16,
    return_velocity: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Estimate each graph trace with Hutch++ on a graph-major fixed-N batch."""
    if range_probes.ndim != 3 or range_probes.shape[1:] != coordinates.shape:
        raise ValueError("range_probes must have shape (rank, total_nodes, 3)")
    if residual_probes.ndim != 3 or residual_probes.shape[1:] != coordinates.shape:
        raise ValueError(
            "residual_probes must have shape (samples, total_nodes, 3)"
        )
    if range_probes.shape[0] < 1 or residual_probes.shape[0] < 1:
        raise ValueError("Hutch++ needs positive range and residual probe counts")
    if node_batch.shape != coordinates.shape[:1]:
        raise ValueError("node_batch must have one entry per coordinate")
    if vjp_chunk_size < 1:
        raise ValueError("vjp_chunk_size must be positive")
    if num_graphs < 1:
        raise ValueError("num_graphs must be positive")
    if coordinates.shape[0] % num_graphs:
        raise ValueError("Hutch++ requires equal graph sizes")
    nodes_per_graph = coordinates.shape[0] // num_graphs
    if coordinates.numel() == 0:
        divergence = coordinates.new_zeros(num_graphs)
        if return_velocity:
            return divergence, coordinates.detach()
        return divergence

    leaf = coordinates.detach().requires_grad_(True)
    with torch.enable_grad():
        velocity = fn(leaf)
        if velocity.shape != coordinates.shape:
            raise ValueError("velocity function must return the coordinate shape")
        if not velocity.requires_grad:
            divergence = coordinates.new_zeros(num_graphs)
            if return_velocity:
                return divergence, velocity.detach()
            return divergence

        range_images = _batched_vjp(
            velocity,
            leaf,
            range_probes,
            vjp_chunk_size=vjp_chunk_size,
            retain_graph_after=True,
        )
        rank = range_probes.shape[0]
        graph_dimension = nodes_per_graph * coordinates.shape[-1]
        range_matrices = (
            range_images.reshape(rank, num_graphs, graph_dimension)
            .permute(1, 2, 0)
            .contiguous()
        )
        local_q, _ = torch.linalg.qr(range_matrices, mode="reduced")
        q_probes = (
            local_q.permute(2, 0, 1)
            .contiguous()
            .reshape(rank, *coordinates.shape)
        )

        q_images = _batched_vjp(
            velocity,
            leaf,
            q_probes,
            vjp_chunk_size=vjp_chunk_size,
            retain_graph_after=True,
        )
        low_rank_trace = _probe_quadratic_forms_by_graph(
            q_images,
            q_probes,
            node_batch,
            num_graphs,
        ).sum(dim=0)

        residual_count = residual_probes.shape[0]
        local_residuals = (
            residual_probes.reshape(
                residual_count, num_graphs, graph_dimension
            )
            .permute(1, 0, 2)
            .contiguous()
        )
        coefficients = torch.bmm(local_residuals, local_q)
        projected_residuals = (
            local_residuals
            - torch.bmm(coefficients, local_q.transpose(1, 2))
        ).permute(1, 0, 2).contiguous().reshape(
            residual_count, *coordinates.shape
        )

        residual_images = _batched_vjp(
            velocity,
            leaf,
            projected_residuals,
            vjp_chunk_size=vjp_chunk_size,
            retain_graph_after=False,
        )
        residual_trace = _probe_quadratic_forms_by_graph(
            residual_images,
            projected_residuals,
            node_batch,
            num_graphs,
        ).mean(dim=0)
    divergence = (low_rank_trace + residual_trace).detach()
    if return_velocity:
        return divergence, velocity.detach()
    return divergence


def _batched_exact_trace_probes(
    coordinates: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    """Construct the graph-local coordinate basis used by the exact trace."""
    counts = torch.bincount(node_batch, minlength=num_graphs)
    max_count = int(counts.max())
    local_node_index = torch.empty_like(node_batch)
    for graph_index in range(num_graphs):
        graph_nodes = torch.nonzero(node_batch == graph_index).flatten()
        local_node_index[graph_nodes] = torch.arange(
            graph_nodes.numel(),
            device=node_batch.device,
            dtype=node_batch.dtype,
        )

    num_basis = 3 * max_count
    probes = coordinates.new_zeros((num_basis, *coordinates.shape))
    node_index = torch.arange(coordinates.shape[0], device=coordinates.device)
    for component in range(3):
        probes[3 * local_node_index + component, node_index, component] = 1
    return probes


def batched_exact_divergence(
    fn,
    coordinates: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    *,
    vjp_chunk_size: int = 8,
    probes: torch.Tensor | None = None,
    return_velocity: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return one exact divergence per independent graph.

    Graphs may have different node counts but must not be coupled by ``fn``.
    Local coordinate basis vectors are shared across graphs, so one vectorized
    VJP evaluates the same Jacobian diagonal entries for every graph. A caller
    evaluating the same graph layout repeatedly may cache ``probes``.
    """
    if coordinates.ndim != 2 or coordinates.shape[-1] != 3:
        raise ValueError("coordinates must have shape (total_nodes, 3)")
    if node_batch.shape != coordinates.shape[:1]:
        raise ValueError("node_batch must have one entry per coordinate")
    if num_graphs < 1:
        raise ValueError("num_graphs must be positive")
    if vjp_chunk_size < 1:
        raise ValueError("vjp_chunk_size must be positive")
    if coordinates.numel() == 0:
        divergence = coordinates.new_zeros(num_graphs)
        if return_velocity:
            return divergence, coordinates.detach()
        return divergence
    if probes is None:
        probes = _batched_exact_trace_probes(
            coordinates,
            node_batch,
            num_graphs,
        )
    elif probes.ndim != 3 or probes.shape[1:] != coordinates.shape:
        raise ValueError("probes must have shape (3 * max_nodes, total_nodes, 3)")
    num_basis = probes.shape[0]

    leaf = coordinates.detach().requires_grad_(True)
    with torch.enable_grad():
        velocity = fn(leaf)
        if velocity.shape != coordinates.shape:
            raise ValueError("velocity function must return the coordinate shape")
        if not velocity.requires_grad:
            divergence = coordinates.new_zeros(num_graphs)
            if return_velocity:
                return divergence, velocity.detach()
            return divergence

        divergence = coordinates.new_zeros(num_graphs)
        for start in range(0, num_basis, vjp_chunk_size):
            stop = min(start + vjp_chunk_size, num_basis)
            probe_chunk = probes[start:stop]
            gradient, = torch.autograd.grad(
                velocity,
                leaf,
                grad_outputs=probe_chunk,
                retain_graph=stop < num_basis,
                allow_unused=True,
                is_grads_batched=True,
            )
            if gradient is None:
                continue
            per_node = (gradient * probe_chunk).sum(dim=-1).sum(dim=0)
            from grand_canonical_generator.model.backbones.dit import (
                deterministic_graph_reductions_enabled,
                deterministic_segment_sum,
            )

            if deterministic_graph_reductions_enabled():
                divergence = divergence + deterministic_segment_sum(
                    per_node.unsqueeze(-1),
                    node_batch,
                    num_graphs,
                    assume_sorted=True,
                ).squeeze(-1)
            else:
                divergence.scatter_add_(0, node_batch, per_node)
    divergence = divergence.detach()
    if return_velocity:
        return divergence, velocity.detach()
    return divergence


def joint_uniform_log_prob(coordinates: torch.Tensor, box) -> torch.Tensor:
    """IID uniform density on the torus: ``-N log V``."""
    n_particles = int(coordinates.shape[0])
    if n_particles == 0:
        return coordinates.new_zeros(())
    per_particle = UniformPeriodicSource().log_prob(coordinates, box)
    return per_particle.sum()


@dataclass
class EulerCNFResult:
    """Likelihood terms for one factorized Euler trajectory."""

    n_particles: int
    log_q0: float
    log_q_continuous: float
    log_q_discrete: float
    sum_div_dt: float
    sum_logabsdet: float
    reverse_rms: float
    last_exact_div: float
    last_hutchinson_div: float
    times: list[float]
    step_sizes: list[float]


@dataclass
class Dopri5CNFResult:
    """Likelihood terms from one augmented adaptive CNF solve."""

    n_particles: int
    log_q0: float
    log_q: float
    reverse_rms: float
    last_exact_div: float
    last_hutchinson_div: float
    nfe: int
    reverse_nfe: int
    rtol: float
    atol: float


@dataclass
class BatchedDopri5CNFResult:
    """Batched continuous-CNF likelihoods estimated with fixed probes."""

    counts: torch.Tensor
    log_q0: torch.Tensor
    log_q: torch.Tensor
    log_q_probes: torch.Tensor
    nfe: int
    rtol: float
    atol: float
    probe_seed: int
    vjp_chunk_size: int


@dataclass
class BatchedHutchPPCNFResult:
    """Batched continuous-CNF likelihoods estimated with Hutch++."""

    counts: torch.Tensor
    log_q0: torch.Tensor
    log_q: torch.Tensor
    nfe: int
    rtol: float
    atol: float
    log_density_atol: float
    probe_seed: int
    vjp_budget: int
    range_rank: int
    residual_samples: int
    vjp_chunk_size: int


@dataclass
class BatchedExactDopri5CNFResult:
    """Batched continuous-CNF likelihoods from exact graph divergences."""

    counts: torch.Tensor
    log_q0: torch.Tensor
    log_q: torch.Tensor
    nfe: int
    rtol: float
    atol: float
    log_density_atol: float
    vjp_chunk_size: int


@dataclass
class BatchedEulerCNFResult:
    """Sampler-matched discrete Euler likelihoods for a fixed-N batch."""

    counts: torch.Tensor
    log_q0: torch.Tensor
    log_q_continuous: torch.Tensor
    log_q_discrete: torch.Tensor
    reverse_rms: torch.Tensor
    nfe: int
    vjp_chunk_size: int


def _graph_uniform_log_prob(
    coordinates: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    box,
) -> torch.Tensor:
    per_node = UniformPeriodicSource().log_prob(coordinates, box)
    per_graph = coordinates.new_zeros(num_graphs)
    from grand_canonical_generator.model.backbones.dit import (
        deterministic_graph_reductions_enabled,
        deterministic_segment_sum,
    )

    if deterministic_graph_reductions_enabled():
        per_graph = deterministic_segment_sum(
            per_node.unsqueeze(-1),
            node_batch,
            num_graphs,
            assume_sorted=True,
        ).squeeze(-1)
    else:
        per_graph.scatter_add_(0, node_batch, per_node)
    return per_graph


def _resolve_source_log_prob(
    source_log_prob: torch.Tensor | None,
    coordinates: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    box,
) -> torch.Tensor:
    """Per-graph source log-density, defaulting to the uniform torus source."""
    if source_log_prob is None:
        return _graph_uniform_log_prob(
            coordinates, node_batch, num_graphs, box
        ).detach()
    resolved = torch.as_tensor(
        source_log_prob, dtype=coordinates.dtype, device=coordinates.device
    )
    if resolved.ndim == 0:
        resolved = resolved.expand(num_graphs)
    if resolved.shape != (num_graphs,):
        raise ValueError(
            f"source_log_prob must be scalar or shape ({num_graphs},), "
            f"got {tuple(resolved.shape)}"
        )
    return resolved.detach()


def _dopri5_coordinate_norm(
    node_batch: torch.Tensor | None = None, num_graphs: int | None = None
):
    """Max over graphs of the per-graph RMS step error; ignore the log-density.

    ``_compute_error_ratio`` hands the norm ``error / (atol + rtol * max|y|)``,
    so the argument is a dimensionless tolerance ratio and not a displacement.
    It must therefore not be folded onto the torus: a fold maps every ratio
    above half a box back toward zero, which discards exactly the steps that
    have to be rejected.

    The reduction is a maximum over graphs, matching torchdiffeq's own tupled
    default. A batch-wide mean would divide one stiff pair by the whole batch
    block, so a colliding pair could not control the step.

    Selecting the coordinate block keeps the divergence estimate out of error
    control, so the trajectory stays independent of the trace estimator.
    """

    def coordinate_error_norm(state):
        ratio = state if torch.is_tensor(state) else state[0]
        squared = ratio.square().sum(dim=-1)
        if node_batch is None or num_graphs is None:
            return (squared.mean() / ratio.shape[-1]).sqrt()
        from grand_canonical_generator.model.backbones.dit import (
            deterministic_graph_reductions_enabled,
            deterministic_segment_sum,
        )

        if deterministic_graph_reductions_enabled():
            totals = deterministic_segment_sum(
                squared.unsqueeze(-1),
                node_batch,
                num_graphs,
                assume_sorted=True,
            ).squeeze(-1)
        else:
            totals = squared.new_zeros(num_graphs).index_add_(
                0, node_batch, squared
            )
        counts = torch.bincount(node_batch, minlength=num_graphs).to(squared)
        return (totals / (ratio.shape[-1] * counts.clamp(min=1.0))).sqrt().max()

    return coordinate_error_norm


def _dopri5_augmented_norm(
    node_batch: torch.Tensor, num_graphs: int
):
    """Control both trajectory and per-graph log-density integration errors.

    ``torchdiffeq`` calls this norm after dividing each tuple component by its
    own ``atol + rtol * max(abs(y0), abs(y1))`` scale. Coordinates use the
    maximum per-graph RMS error, while log densities use the maximum absolute
    error across graphs. Thus neither a stiff graph nor a sharp divergence
    contribution can be diluted by the rest of a heterogeneous batch.
    """
    coordinate_norm = _dopri5_coordinate_norm(node_batch, num_graphs)

    def augmented_error_norm(state):
        if not isinstance(state, tuple) or len(state) != 2:
            raise ValueError("augmented DOPRI5 state must be (coordinates, log_q)")
        coordinate_ratio, log_density_ratio = state
        coordinate_error = coordinate_norm(coordinate_ratio)
        log_density_error = log_density_ratio.abs().max()
        return torch.maximum(coordinate_error, log_density_error)

    return augmented_error_norm


def _dopri5_hutchinson_augmented_norm(
    node_batch: torch.Tensor, num_graphs: int
):
    """Control coordinates and the mean Hutchinson log-density estimate."""
    coordinate_norm = _dopri5_coordinate_norm(node_batch, num_graphs)

    def augmented_error_norm(state):
        if not isinstance(state, tuple) or len(state) != 2:
            raise ValueError("augmented DOPRI5 state must be (coordinates, log_q)")
        coordinate_ratio, log_density_ratio = state
        if log_density_ratio.ndim != 2:
            raise ValueError(
                "Hutchinson log-density ratios must have shape [probes, graphs]"
            )
        coordinate_error = coordinate_norm(coordinate_ratio)
        log_density_error = log_density_ratio.mean(dim=0).abs().max()
        return torch.maximum(coordinate_error, log_density_error)

    return augmented_error_norm


def _dopri5_odeint_options(
    *,
    node_batch: torch.Tensor | None = None,
    num_graphs: int | None = None,
    max_step: float | None = None,
    control_log_density: bool = False,
) -> dict:
    if control_log_density:
        if node_batch is None or num_graphs is None:
            raise ValueError(
                "node_batch and num_graphs are required for log-density control"
            )
        norm = _dopri5_augmented_norm(node_batch, num_graphs)
    else:
        norm = _dopri5_coordinate_norm(node_batch, num_graphs)
    options = {"norm": norm}
    if max_step is not None:
        if max_step <= 0.0:
            raise ValueError("max_step must be positive")
        options["max_step"] = float(max_step)
    return options


def integrate_batched_dopri5_cnf(
    x0: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    velocity_fn,
    box,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    hutchinson_samples: int = 4,
    probe_seed: int = 0,
    probe_family: str = "rademacher",
    vjp_chunk_size: int = 16,
    max_step: float | None = None,
    log_density_atol: float | None = None,
) -> tuple[torch.Tensor, BatchedDopri5CNFResult]:
    """Generate endpoints and per-graph log densities in one adaptive solve.

    Probes are sampled once and reused at every function evaluation. By
    default, a coordinate-only norm keeps endpoints probe-independent.
    ``log_density_atol`` also controls the mean probe-integrated log density.
    Coordinates remain unwrapped; ``velocity_fn`` wraps them before evaluation.
    """
    try:
        from torchdiffeq import odeint
    except ImportError as exc:
        raise ImportError(
            "dopri5 likelihood evaluation requires torchdiffeq"
        ) from exc
    if x0.ndim != 2 or x0.shape[-1] != 3:
        raise ValueError("x0 must have shape (total_nodes, 3)")
    if node_batch.shape != x0.shape[:1]:
        raise ValueError("node_batch must have one entry per node")
    if hutchinson_samples < 1:
        raise ValueError("hutchinson_samples must be positive")
    if probe_family not in {"rademacher", "orthogonal_gaussian"}:
        raise ValueError(f"unsupported Hutchinson probe family: {probe_family}")
    if vjp_chunk_size < 1:
        raise ValueError("vjp_chunk_size must be positive")
    if num_graphs < 1:
        raise ValueError("num_graphs must be positive")
    if log_density_atol is not None and log_density_atol <= 0.0:
        raise ValueError("log_density_atol must be positive")

    x_start = wrap_centered(x0.detach().to(dtype=torch.float32), box)
    counts = torch.bincount(node_batch, minlength=num_graphs)
    log_q0 = _graph_uniform_log_prob(
        x_start, node_batch, num_graphs, box
    ).detach()
    generator = torch.Generator(device=x_start.device)
    generator.manual_seed(int(probe_seed))
    if probe_family == "rademacher":
        probes = torch.randint(
            0,
            2,
            (hutchinson_samples, *x_start.shape),
            generator=generator,
            device=x_start.device,
            dtype=torch.int8,
        ).to(dtype=x_start.dtype)
        probes.mul_(2).sub_(1)
    else:
        unique_counts = torch.unique(counts)
        if unique_counts.numel() != 1:
            raise ValueError(
                "orthogonal Gaussian probes require equal graph sizes"
            )
        graph_dimension = int(unique_counts.item()) * x_start.shape[-1]
        effective_samples = min(hutchinson_samples, graph_dimension)
        probes = x_start.new_zeros((effective_samples, *x_start.shape))
        scale = math.sqrt(graph_dimension)
        for graph_index in range(num_graphs):
            graph_mask = node_batch == graph_index
            gaussian = torch.randn(
                (graph_dimension, graph_dimension),
                generator=generator,
                device=x_start.device,
                dtype=x_start.dtype,
            )
            orthogonal, _ = torch.linalg.qr(gaussian)
            probes[:, graph_mask, :] = (
                scale
                * orthogonal[:, :effective_samples].T.reshape(
                    effective_samples, -1, x_start.shape[-1]
                )
            )
        hutchinson_samples = effective_samples
    delta0 = x_start.new_zeros((hutchinson_samples, num_graphs))
    evaluation_count = 0

    def augmented_rhs(time, state):
        nonlocal evaluation_count
        coordinates, _delta_log_q = state

        def _fn(local_coordinates):
            return velocity_fn(local_coordinates, time)

        divergence, velocity = batched_hutchinson_divergence(
            _fn,
            coordinates,
            node_batch,
            probes,
            num_graphs,
            vjp_chunk_size=vjp_chunk_size,
            return_velocity=True,
        )
        evaluation_count += 1
        return velocity, -divergence

    integration_times = x_start.new_tensor([0.0, 1.0])
    if log_density_atol is None:
        solver_rtol = float(rtol)
        solver_atol = float(atol)
        solver_options = _dopri5_odeint_options(
            node_batch=node_batch, num_graphs=num_graphs, max_step=max_step
        )
    else:
        solver_rtol = (float(rtol), float(rtol))
        solver_atol = (float(atol), float(log_density_atol))
        solver_options = {
            "norm": _dopri5_hutchinson_augmented_norm(
                node_batch, num_graphs
            )
        }
        if max_step is not None:
            solver_options["max_step"] = float(max_step)
    x_trajectory, delta_trajectory = odeint(
        augmented_rhs,
        (x_start, delta0),
        integration_times,
        method="dopri5",
        rtol=solver_rtol,
        atol=solver_atol,
        options=solver_options,
    )
    x1 = wrap_centered(x_trajectory[-1].detach(), box)
    log_q_probes = log_q0.unsqueeze(0) + delta_trajectory[-1].detach()
    result = BatchedDopri5CNFResult(
        counts=counts.detach().cpu(),
        log_q0=log_q0.detach().cpu().to(torch.float64),
        log_q=log_q_probes.mean(dim=0).detach().cpu().to(torch.float64),
        log_q_probes=log_q_probes.detach().cpu().to(torch.float64),
        nfe=evaluation_count,
        rtol=float(rtol),
        atol=float(atol),
        probe_seed=int(probe_seed),
        vjp_chunk_size=int(vjp_chunk_size),
    )
    return x1, result


def integrate_batched_dopri5_hutchpp_cnf(
    x0: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    velocity_fn,
    box,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    log_density_atol: float = 1e-3,
    vjp_budget: int = 32,
    probe_seed: int = 0,
    vjp_chunk_size: int = 16,
    max_step: float | None = None,
    source_log_prob: torch.Tensor | None = None,
) -> tuple[torch.Tensor, BatchedHutchPPCNFResult]:
    """Generate endpoints and log densities with a fixed-budget Hutch++ trace."""
    try:
        from torchdiffeq import odeint
    except ImportError as exc:
        raise ImportError(
            "DOPRI5 likelihood evaluation requires torchdiffeq"
        ) from exc
    if x0.ndim != 2 or x0.shape[-1] != 3:
        raise ValueError("x0 must have shape (total_nodes, 3)")
    if node_batch.shape != x0.shape[:1]:
        raise ValueError("node_batch must have one entry per node")
    if num_graphs < 1:
        raise ValueError("num_graphs must be positive")
    if vjp_budget < 3:
        raise ValueError("vjp_budget must be at least three")
    if vjp_chunk_size < 1:
        raise ValueError("vjp_chunk_size must be positive")
    if log_density_atol <= 0.0:
        raise ValueError("log_density_atol must be positive")
    if max_step is not None and max_step <= 0.0:
        raise ValueError("max_step must be positive")

    x_start = wrap_centered(x0.detach().to(dtype=torch.float32), box)
    counts = torch.bincount(node_batch, minlength=num_graphs)
    if torch.unique(counts).numel() != 1:
        raise ValueError("Hutch++ requires equal graph sizes")
    expected_batch = torch.arange(
        num_graphs, device=node_batch.device
    ).repeat_interleave(int(counts[0]))
    if not torch.equal(node_batch, expected_batch):
        raise ValueError("Hutch++ requires graph-major node ordering")
    graph_dimension = int(counts[0]) * x_start.shape[-1]
    range_rank = min(vjp_budget // 3, graph_dimension)
    residual_samples = vjp_budget - 2 * range_rank
    if residual_samples < 1:
        raise ValueError("vjp_budget leaves no residual Hutch++ samples")
    log_q0 = _resolve_source_log_prob(
        source_log_prob, x_start, node_batch, num_graphs, box
    )
    generator = torch.Generator(device=x_start.device)
    generator.manual_seed(int(probe_seed))
    range_probes = torch.randn(
        (range_rank, *x_start.shape),
        generator=generator,
        device=x_start.device,
        dtype=x_start.dtype,
    )
    residual_probes = torch.randn(
        (residual_samples, *x_start.shape),
        generator=generator,
        device=x_start.device,
        dtype=x_start.dtype,
    )
    delta0 = x_start.new_zeros(num_graphs)
    evaluation_count = 0

    def augmented_rhs(time, state):
        nonlocal evaluation_count
        coordinates, _delta_log_q = state

        def _fn(local_coordinates):
            return velocity_fn(local_coordinates, time)

        divergence, velocity = batched_hutchpp_divergence(
            _fn,
            coordinates,
            node_batch,
            range_probes,
            residual_probes,
            num_graphs,
            vjp_chunk_size=vjp_chunk_size,
            return_velocity=True,
        )
        evaluation_count += 1
        return velocity, -divergence

    solver_options = _dopri5_odeint_options(
        node_batch=node_batch,
        num_graphs=num_graphs,
        max_step=max_step,
        control_log_density=True,
    )
    integration_times = x_start.new_tensor([0.0, 1.0])
    x_trajectory, delta_trajectory = odeint(
        augmented_rhs,
        (x_start, delta0),
        integration_times,
        method="dopri5",
        rtol=(float(rtol), float(rtol)),
        atol=(float(atol), float(log_density_atol)),
        options=solver_options,
    )
    x1 = wrap_centered(x_trajectory[-1].detach(), box)
    result = BatchedHutchPPCNFResult(
        counts=counts.detach().cpu(),
        log_q0=log_q0.detach().cpu().to(torch.float64),
        log_q=(log_q0 + delta_trajectory[-1].detach())
        .cpu()
        .to(torch.float64),
        nfe=evaluation_count,
        rtol=float(rtol),
        atol=float(atol),
        log_density_atol=float(log_density_atol),
        probe_seed=int(probe_seed),
        vjp_budget=int(vjp_budget),
        range_rank=int(range_rank),
        residual_samples=int(residual_samples),
        vjp_chunk_size=int(vjp_chunk_size),
    )
    return x1, result


def integrate_batched_dopri5_coordinates(
    x0: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    velocity_fn,
    box,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    max_step: float | None = None,
) -> tuple[torch.Tensor, int]:
    """Generate endpoints with coordinate-only adaptive DOPRI5.

    This is the regular-sampling counterpart of the CNF routines above. It uses
    the same corrected per-graph coordinate error norm but does not evaluate a
    divergence, because matching metrics do not require a likelihood.
    """
    try:
        from torchdiffeq import odeint
    except ImportError as exc:
        raise ImportError("dopri5 sampling requires torchdiffeq") from exc
    if x0.ndim != 2 or x0.shape[-1] != 3:
        raise ValueError("x0 must have shape (total_nodes, 3)")
    if node_batch.shape != x0.shape[:1]:
        raise ValueError("node_batch must have one entry per node")
    if num_graphs < 1:
        raise ValueError("num_graphs must be positive")

    x_start = wrap_centered(x0.detach().to(dtype=torch.float32), box)
    evaluation_count = 0

    def rhs(time, coordinates):
        nonlocal evaluation_count
        evaluation_count += 1
        return velocity_fn(coordinates, time)

    integration_times = x_start.new_tensor([0.0, 1.0])
    with torch.no_grad():
        trajectory = odeint(
            rhs,
            x_start,
            integration_times,
            method="dopri5",
            rtol=float(rtol),
            atol=float(atol),
            options=_dopri5_odeint_options(
                node_batch=node_batch,
                num_graphs=num_graphs,
                max_step=max_step,
            ),
        )
    return wrap_centered(trajectory[-1], box), evaluation_count


def integrate_batched_heun_coordinates(
    x0: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    velocity_fn,
    box,
    *,
    num_steps: int = 100,
) -> tuple[torch.Tensor, int]:
    """Generate endpoints with fixed-step explicit trapezoidal integration."""
    if x0.ndim != 2 or x0.shape[-1] != 3:
        raise ValueError("x0 must have shape (total_nodes, 3)")
    if node_batch.shape != x0.shape[:1]:
        raise ValueError("node_batch must have one entry per node")
    if num_graphs < 1:
        raise ValueError("num_graphs must be positive")
    if num_steps < 1:
        raise ValueError("num_steps must be positive")

    x = wrap_centered(x0.detach().to(dtype=torch.float32), box)
    step_size = 1.0 / float(num_steps)
    with torch.no_grad():
        for step_index in range(num_steps):
            time = step_index * step_size
            start_velocity = velocity_fn(x, time)
            predicted = wrap_centered(x + step_size * start_velocity, box)
            end_velocity = velocity_fn(predicted, time + step_size)
            x = wrap_centered(
                x + 0.5 * step_size * (start_velocity + end_velocity),
                box,
            )
    return x, 2 * num_steps


def integrate_batched_dopri5_exact_cnf(
    x0: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    velocity_fn,
    box,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    log_density_atol: float = 1e-3,
    vjp_chunk_size: int = 8,
    method: str = "dopri5",
    step_size: float | None = None,
    max_step: float | None = None,
    source_log_prob: torch.Tensor | None = None,
) -> tuple[torch.Tensor, BatchedExactDopri5CNFResult]:
    """Integrate batched coordinates with exact per-graph divergences.

    Adaptive error control uses the maximum of the per-graph coordinate RMS
    error and per-graph absolute log-density error. The latter has its own
    absolute tolerance, measured in nats.
    """
    try:
        from torchdiffeq import odeint
    except ImportError as exc:
        raise ImportError(
            "dopri5 likelihood evaluation requires torchdiffeq"
        ) from exc
    if x0.ndim != 2 or x0.shape[-1] != 3:
        raise ValueError("x0 must have shape (total_nodes, 3)")
    if node_batch.shape != x0.shape[:1]:
        raise ValueError("node_batch must have one entry per node")
    if num_graphs < 1:
        raise ValueError("num_graphs must be positive")
    if vjp_chunk_size < 1:
        raise ValueError("vjp_chunk_size must be positive")
    if method not in {"dopri5", "rk4"}:
        raise ValueError(f"unsupported exact CNF solver: {method}")
    if method == "rk4" and (step_size is None or step_size <= 0.0):
        raise ValueError("rk4 requires a positive step_size")
    if log_density_atol <= 0.0:
        raise ValueError("log_density_atol must be positive")

    x_start = wrap_centered(x0.detach().to(dtype=torch.float32), box)
    counts = torch.bincount(node_batch, minlength=num_graphs)
    log_q0 = _resolve_source_log_prob(
        source_log_prob, x_start, node_batch, num_graphs, box
    )
    delta0 = x_start.new_zeros(num_graphs)
    exact_probes = _batched_exact_trace_probes(
        x_start,
        node_batch,
        num_graphs,
    )
    evaluation_count = 0

    def augmented_rhs(time, state):
        nonlocal evaluation_count
        coordinates, _delta_log_q = state

        def _fn(local_coordinates):
            return velocity_fn(local_coordinates, time)

        divergence, velocity = batched_exact_divergence(
            _fn,
            coordinates,
            node_batch,
            num_graphs,
            vjp_chunk_size=vjp_chunk_size,
            probes=exact_probes,
            return_velocity=True,
        )
        evaluation_count += 1
        return velocity, -divergence

    integration_times = x_start.new_tensor([0.0, 1.0])
    options = (
        _dopri5_odeint_options(
            node_batch=node_batch,
            num_graphs=num_graphs,
            max_step=max_step,
            control_log_density=True,
        )
        if method == "dopri5"
        else {"step_size": float(step_size)}
    )
    x_trajectory, delta_trajectory = odeint(
        augmented_rhs,
        (x_start, delta0),
        integration_times,
        method=method,
        rtol=(float(rtol), float(rtol)),
        atol=(float(atol), float(log_density_atol)),
        options=options,
    )
    x1 = wrap_centered(x_trajectory[-1].detach(), box)
    result = BatchedExactDopri5CNFResult(
        counts=counts.detach().cpu(),
        log_q0=log_q0.detach().cpu().to(torch.float64),
        log_q=(log_q0 + delta_trajectory[-1].detach())
        .cpu()
        .to(torch.float64),
        nfe=evaluation_count,
        rtol=float(rtol),
        atol=float(atol),
        log_density_atol=float(log_density_atol),
        vjp_chunk_size=int(vjp_chunk_size),
    )
    return x1, result


def integrate_batched_euler_cnf(
    x0: torch.Tensor,
    node_batch: torch.Tensor,
    num_graphs: int,
    velocity_fn,
    box,
    *,
    num_steps: int = 100,
    step_sizes: list[float] | None = None,
    vjp_chunk_size: int = 8,
    source_log_prob: torch.Tensor | None = None,
) -> tuple[torch.Tensor, BatchedEulerCNFResult]:
    """Integrate a fixed-N batch with exact discrete Euler Jacobians.

    ``velocity_fn`` must not couple graphs in ``node_batch``. The returned
    discrete likelihood is the change-of-variables likelihood of the same
    wrapped Euler map used by the public sampler.
    """
    if x0.ndim != 2 or x0.shape[-1] != 3:
        raise ValueError("x0 must have shape (total_nodes, 3)")
    if node_batch.shape != x0.shape[:1]:
        raise ValueError("node_batch must have one entry per node")
    if num_graphs < 1 or vjp_chunk_size < 1:
        raise ValueError("num_graphs and vjp_chunk_size must be positive")
    if step_sizes is None:
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        deltas = [1.0 / float(num_steps)] * int(num_steps)
    else:
        deltas = [float(step) for step in step_sizes]
        if not deltas or any(step <= 0.0 for step in deltas):
            raise ValueError("step_sizes must be positive")

    x_start = wrap_centered(x0.detach().to(dtype=torch.float32), box)
    counts = torch.bincount(node_batch, minlength=num_graphs)
    if counts.numel() != num_graphs or counts.min() != counts.max():
        raise ValueError("batched Euler likelihood requires equal graph sizes")
    n_particles = int(counts[0])
    dimension = 3 * n_particles
    log_q0 = _resolve_source_log_prob(
        source_log_prob, x_start, node_batch, num_graphs, box
    )
    probes = _batched_exact_trace_probes(x_start, node_batch, num_graphs)
    times = [0.0]
    for delta in deltas:
        times.append(times[-1] + delta)
    sum_div_dt = x_start.new_zeros(num_graphs)
    sum_logabsdet = x_start.new_zeros(num_graphs)
    x = x_start
    nfe = 0

    for step_index, step_size in enumerate(deltas):
        time = times[step_index]
        leaf = x.detach().requires_grad_(True)

        def _fn(local_coordinates):
            return velocity_fn(local_coordinates, time)

        with torch.enable_grad():
            velocity = _fn(leaf)
            if velocity.shape != leaf.shape:
                raise ValueError("velocity function must return the coordinate shape")
            if not velocity.requires_grad:
                jacobians = x.new_zeros((num_graphs, dimension, dimension))
            else:
                jacobians = x.new_zeros((num_graphs, dimension, dimension))
                for start in range(0, dimension, vjp_chunk_size):
                    stop = min(start + vjp_chunk_size, dimension)
                    gradient, = torch.autograd.grad(
                        velocity,
                        leaf,
                        grad_outputs=probes[start:stop],
                        retain_graph=stop < dimension,
                        allow_unused=True,
                        is_grads_batched=True,
                    )
                    if gradient is None:
                        continue
                    for graph_index in range(num_graphs):
                        graph_nodes = node_batch == graph_index
                        jacobians[graph_index, start:stop] = gradient[
                            :, graph_nodes, :
                        ].reshape(stop - start, dimension)
            divergence = jacobians.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            identity = torch.eye(
                dimension, device=x.device, dtype=x.dtype
            ).expand(num_graphs, -1, -1)
            _, logabsdet = torch.linalg.slogdet(identity + step_size * jacobians)
            sum_div_dt = sum_div_dt - step_size * divergence
            sum_logabsdet = sum_logabsdet + logabsdet
            velocity_value = velocity.detach()
        x = wrap_centered(x + step_size * velocity_value, box)
        nfe += 1

    reverse = x.detach()
    for step_index in reversed(range(len(deltas))):
        time = times[step_index]
        step_size = deltas[step_index]
        with torch.no_grad():
            reverse = wrap_centered(
                reverse - step_size * velocity_fn(reverse, time), box
            )
    residual = minimum_image(reverse - x_start, box)
    reverse_rms = residual.reshape(num_graphs, dimension).square().mean(dim=-1).sqrt()
    result = BatchedEulerCNFResult(
        counts=counts.detach().cpu(),
        log_q0=log_q0.cpu().to(torch.float64),
        log_q_continuous=(log_q0 + sum_div_dt).detach().cpu().to(torch.float64),
        log_q_discrete=(log_q0 - sum_logabsdet).detach().cpu().to(torch.float64),
        reverse_rms=reverse_rms.detach().cpu().to(torch.float64),
        nfe=nfe,
        vjp_chunk_size=int(vjp_chunk_size),
    )
    return x.detach(), result


def integrate_euler_cnf(
    x0: torch.Tensor,
    step_sizes: list[float],
    velocity_fn,
    box,
    *,
    hutchinson_samples: int = 1,
) -> tuple[torch.Tensor, EulerCNFResult]:
    """Integrate Euler while accumulating exact CNF / discrete-CoV likelihoods.

    ``velocity_fn(x, t)`` must be differentiable in ``x`` and match the
    sampler's velocity (MIC displacement, velocity vs endpoint parameterization).
    """
    x = wrap_centered(x0.detach().to(dtype=torch.float32), box)
    log_q0 = joint_uniform_log_prob(x, box)
    sum_div_dt = x.new_zeros(())
    sum_logabsdet = x.new_zeros(())
    last_exact_div = x.new_zeros(())
    last_hutchinson_div = x.new_zeros(())
    t = 0.0
    times = [t]
    for step_index, step_size in enumerate(step_sizes):
        time = t

        def _fn(coordinates, *, time=time):
            return velocity_fn(coordinates, time)

        jacobian = exact_jacobian(_fn, x)
        divergence = jacobian_divergence(jacobian)
        sum_div_dt = sum_div_dt + continuous_divergence_increment(divergence, step_size)
        sum_logabsdet = sum_logabsdet + euler_discrete_logabsdet(jacobian, step_size)
        last_exact_div = divergence.detach()
        if step_index == len(step_sizes) - 1 and hutchinson_samples > 0:
            last_hutchinson_div = hutchinson_divergence(
                _fn, x, num_samples=hutchinson_samples
            ).detach()
        with torch.no_grad():
            velocity = velocity_fn(x, t)
            x = wrap_centered(x + float(step_size) * velocity, box)
        t = t + float(step_size)
        times.append(t)

    x1 = x.detach()
    reverse = x1.clone()
    t = 1.0
    with torch.no_grad():
        for step_size in reversed(step_sizes):
            t = t - float(step_size)
            velocity = velocity_fn(reverse, t)
            reverse = wrap_centered(reverse - float(step_size) * velocity, box)
    residual = minimum_image(reverse - wrap_centered(x0.detach(), box), box)
    reverse_rms = residual.square().mean().sqrt()
    result = EulerCNFResult(
        n_particles=int(x0.shape[0]),
        log_q0=float(log_q0),
        log_q_continuous=float(log_q0 + sum_div_dt),
        log_q_discrete=float(log_q0 - sum_logabsdet),
        sum_div_dt=float(sum_div_dt),
        sum_logabsdet=float(sum_logabsdet),
        reverse_rms=float(reverse_rms),
        last_exact_div=float(last_exact_div),
        last_hutchinson_div=float(last_hutchinson_div),
        times=times,
        step_sizes=[float(step) for step in step_sizes],
    )
    return x1, result


def integrate_dopri5_cnf(
    x0: torch.Tensor,
    velocity_fn,
    box,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    hutchinson_samples: int = 1,
    max_step: float | None = None,
) -> tuple[torch.Tensor, Dopri5CNFResult]:
    """Jointly integrate coordinates and continuous-time log density."""
    try:
        from torchdiffeq import odeint
    except ImportError as exc:
        raise ImportError(
            "dopri5 likelihood evaluation requires torchdiffeq"
        ) from exc

    x_start = wrap_centered(x0.detach().to(dtype=torch.float32), box)
    log_q0 = joint_uniform_log_prob(x_start, box)
    delta_log_q0 = x_start.new_zeros(())
    evaluation_count = 0

    def augmented_rhs(time, state):
        nonlocal evaluation_count
        coordinates, _delta_log_q = state
        scalar_time = float(time)

        def _fn(local_coordinates):
            return velocity_fn(local_coordinates, scalar_time)

        jacobian = exact_jacobian(_fn, coordinates)
        divergence = jacobian_divergence(jacobian).detach()
        with torch.no_grad():
            velocity = velocity_fn(coordinates, scalar_time)
        evaluation_count += 1
        return velocity, -divergence

    integration_times = x_start.new_tensor([0.0, 1.0])
    # Single-graph path: no node_batch, so the per-graph reduction is the whole
    # state and the maximum is trivial.
    dopri_options = _dopri5_odeint_options(max_step=max_step)
    x_trajectory, delta_log_q_trajectory = odeint(
        augmented_rhs,
        (x_start, delta_log_q0),
        integration_times,
        method="dopri5",
        rtol=float(rtol),
        atol=float(atol),
        options=dopri_options,
    )
    x1_unwrapped = x_trajectory[-1].detach()
    x1 = wrap_centered(x1_unwrapped, box)
    log_q = log_q0 + delta_log_q_trajectory[-1].detach()

    reverse_evaluation_count = 0

    def reverse_rhs(time, coordinates):
        nonlocal reverse_evaluation_count
        reverse_evaluation_count += 1
        with torch.no_grad():
            return velocity_fn(coordinates, float(time))

    reverse_times = x_start.new_tensor([1.0, 0.0])
    reverse_trajectory = odeint(
        reverse_rhs,
        x1_unwrapped,
        reverse_times,
        method="dopri5",
        rtol=float(rtol),
        atol=float(atol),
        options=dopri_options,
    )
    residual = minimum_image(reverse_trajectory[-1] - x_start, box)
    reverse_rms = residual.square().mean().sqrt()

    def _endpoint_fn(coordinates):
        return velocity_fn(coordinates, 1.0)

    last_exact_div = jacobian_divergence(
        exact_jacobian(_endpoint_fn, x1_unwrapped)
    ).detach()
    last_hutchinson_div = x_start.new_zeros(())
    if hutchinson_samples > 0:
        last_hutchinson_div = hutchinson_divergence(
            _endpoint_fn,
            x1_unwrapped,
            num_samples=hutchinson_samples,
        ).detach()

    result = Dopri5CNFResult(
        n_particles=int(x_start.shape[0]),
        log_q0=float(log_q0),
        log_q=float(log_q),
        reverse_rms=float(reverse_rms),
        last_exact_div=float(last_exact_div),
        last_hutchinson_div=float(last_hutchinson_div),
        nfe=evaluation_count,
        reverse_nfe=reverse_evaluation_count,
        rtol=float(rtol),
        atol=float(atol),
    )
    return x1, result


def _assign_differentiable_positions(mol_t, coordinates: torch.Tensor):
    """Write ``coordinates`` into the batch and require identity (no copy)."""
    mol_t.x = coordinates
    stored = mol_t.x
    if stored.data_ptr() != coordinates.data_ptr():
        raise RuntimeError(
            "ChemBatch position assignment copied the tensor; the Euler CNF "
            "Jacobian cannot track coordinates"
        )
    return mol_t


def factorized_euler_velocity(module, mol_t, coordinates: torch.Tensor, time: float):
    """Velocity used by factorized Euler: ``MIC(pos_head - x)`` (or endpoint)."""
    graph = mol_t.clone()
    _assign_differentiable_positions(graph, coordinates)
    model = module._get_model()
    time_tensor = coordinates.new_full((graph.num_graphs, 1), float(time))
    # The DiT model ignores these compatibility kwargs.
    preds = model(
        graph,
        time_tensor,
        prev_outs=None,
        is_random_self_conditioning=False,
    )
    displacement = preds["pos_head"] - coordinates
    box = module.integrator.periodic_box_size
    if getattr(module.integrator, "use_minimum_image_position_update", False):
        displacement = minimum_image(displacement, box)
    if module.integrator.position_parameterization == "endpoint":
        eps = 1e-6
        move_rate = 1.0 / max(min(1.0 - float(time), 1.0 - eps), eps)
        displacement = displacement * move_rate
    elif module.integrator.position_parameterization != "velocity":
        raise ValueError(
            "unsupported position_parameterization "
            f"{module.integrator.position_parameterization!r}"
        )
    return displacement


def sample_one_graph_factorized_cnf(
    module,
    mol_t,
    *,
    fixed_n: int | None = None,
    hutchinson_samples: int = 1,
):
    """Draw one factorized base-distribution graph and return Euler CNF likelihood terms."""
    if int(mol_t.num_graphs) != 1:
        raise ValueError("sample_one_graph_factorized_cnf expects a single graph")
    if fixed_n is not None and fixed_n < 0:
        raise ValueError("fixed_n must be non-negative")
    model = module._get_model()
    model.set_inference()
    sampled_particle_numbers = None
    if fixed_n is not None:
        sampled_particle_numbers = torch.tensor([fixed_n], device=mol_t.x.device)
    mol_t = module._sample_factorized_prior(
        mol_t,
        model,
        sampled_particle_numbers=sampled_particle_numbers,
    )
    n_particles = int(mol_t.x.shape[0])
    box = module.integrator.periodic_box_size
    step_sizes = [float(step) for step in module.integrator.get_time_steps()]
    if n_particles == 0:
        empty = EulerCNFResult(
            n_particles=0,
            log_q0=0.0,
            log_q_continuous=0.0,
            log_q_discrete=0.0,
            sum_div_dt=0.0,
            sum_logabsdet=0.0,
            reverse_rms=0.0,
            last_exact_div=0.0,
            last_hutchinson_div=0.0,
            times=[0.0, 1.0],
            step_sizes=step_sizes,
        )
        return mol_t.x.detach(), empty, mol_t

    def velocity_fn(coordinates, time):
        return factorized_euler_velocity(module, mol_t, coordinates, time)

    x1, result = integrate_euler_cnf(
        mol_t.x,
        step_sizes,
        velocity_fn,
        box,
        hutchinson_samples=hutchinson_samples,
    )
    return x1, result, mol_t


def sample_one_graph_factorized_dopri5(
    module,
    mol_t,
    *,
    fixed_n: int | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    hutchinson_samples: int = 1,
):
    """Draw a factorized base distribution and jointly solve dopri5 coordinates and log q."""
    if int(mol_t.num_graphs) != 1:
        raise ValueError(
            "sample_one_graph_factorized_dopri5 expects a single graph"
        )
    if fixed_n is not None and fixed_n < 0:
        raise ValueError("fixed_n must be non-negative")
    model = module._get_model()
    model.set_inference()
    sampled_particle_numbers = None
    if fixed_n is not None:
        sampled_particle_numbers = torch.tensor([fixed_n], device=mol_t.x.device)
    mol_t = module._sample_factorized_prior(
        mol_t,
        model,
        sampled_particle_numbers=sampled_particle_numbers,
    )
    n_particles = int(mol_t.x.shape[0])
    box = module.integrator.periodic_box_size
    if n_particles == 0:
        result = Dopri5CNFResult(
            n_particles=0,
            log_q0=0.0,
            log_q=0.0,
            reverse_rms=0.0,
            last_exact_div=0.0,
            last_hutchinson_div=0.0,
            nfe=0,
            reverse_nfe=0,
            rtol=float(rtol),
            atol=float(atol),
        )
        return mol_t.x.detach(), result, mol_t

    def velocity_fn(coordinates, time):
        periodic_coordinates = wrap_centered(coordinates, box)
        return factorized_euler_velocity(
            module,
            mol_t,
            periodic_coordinates,
            time,
        )

    x1, result = integrate_dopri5_cnf(
        mol_t.x,
        velocity_fn,
        box,
        rtol=rtol,
        atol=atol,
        hutchinson_samples=hutchinson_samples,
    )
    return x1, result, mol_t
