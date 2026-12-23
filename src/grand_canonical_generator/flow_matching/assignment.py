"""Partial-optimal-transport alignment for flow matching.

Two layers in one module:
  * the data-structure-agnostic assignment maths (cost matrices, Hungarian
    solving, MCS / substituent constraints) in pure ``numpy`` / ``scipy``;
  * thin wrappers operating on :class:`~grand_canonical_generator.dataset.core.atomic_data.ChemAtomicData`
    / :class:`~grand_canonical_generator.dataset.core.atomic_data.LeanAtomic`.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from grand_canonical_generator.dataset.core.atomic_data import (
    ChemAtomicData,
    LeanAtomic,
)
from grand_canonical_generator.utils.periodic import minimum_image, numpy_box
from grand_canonical_generator.utils.graph_math import rigid_alignment


_COUPLINGS = frozenset({"independent", "periodic_ot", "equivariant_ot"})


def canonicalize_coupling(name: str) -> str:
    """Validate and return an explicit coupling name."""
    name = str(name)
    if name not in _COUPLINGS:
        raise ValueError(
            f"unknown coupling {name!r}; expected 'independent', "
            "'periodic_ot', or 'equivariant_ot'"
        )
    return name


def _pairwise_cost(x0, x1, squared=False, periodic_box_size=None):
    """Pairwise ground cost between two point sets.

    Euclidean distance (W1 ground cost) by default; squared Euclidean (W2 ground
    cost) when ``squared=True``. The W2 cost is consistent with both the
    flow-matching straight-line interpolant and the Kabsch (RMSD) alignment, so
    the permutation and the rotation then descend the same energy.
    """
    diff = x0[:, np.newaxis] - x1[np.newaxis, :]
    if periodic_box_size is not None:
        box = numpy_box(periodic_box_size, dtype=diff.dtype)
        diff = diff - box * np.round(diff / box)
    if squared:
        return np.einsum("ijd,ijd->ij", diff, diff)
    return np.linalg.norm(diff, axis=2)


def batched_periodic_squared_cost(
    x0: torch.Tensor,
    x1: torch.Tensor,
    periodic_box_size: float | torch.Tensor,
) -> torch.Tensor:
    """Build fixed-size periodic W2 cost matrices in one device operation.

    Args:
        x0: Source positions with shape ``(batch, n_source, 3)``.
        x1: Target positions with shape ``(batch, n_target, 3)``.
        periodic_box_size: Scalar or length-3 box edge on the same device.

    Returns:
        Squared minimum-image distances with shape
        ``(batch, n_source, n_target)``.

    This primitive deliberately does not solve the assignment. It permits a
    later batched GPU OT implementation while keeping the exact Hungarian
    solver available for validation.
    """
    if x0.ndim != 3 or x1.ndim != 3 or x0.shape[0] != x1.shape[0]:
        raise ValueError("x0 and x1 must be batched position tensors")
    if x0.shape[-1] != 3 or x1.shape[-1] != 3:
        raise ValueError("position tensors must have final dimension 3")
    box = torch.as_tensor(periodic_box_size, device=x0.device, dtype=x0.dtype)
    if box.ndim == 0:
        box = box.reshape(1)
    if box.numel() != 1 and box.numel() != 3:
        raise ValueError("periodic_box_size must be scalar or length 3")
    delta = x0[:, :, None, :] - x1[:, None, :, :]
    delta = delta - box.reshape(1, 1, 1, -1) * torch.round(
        delta / box.reshape(1, 1, 1, -1)
    )
    return delta.square().sum(dim=-1)


def distance_based_assignment(x0, x1, squared=False):
    """
    Assign targets from x1 to x0 using the Hungarian algorithm.

    Args:
        x0 (np.ndarray): Shape (N_x0, D)
        x1 (np.ndarray): Shape (N_x1, D)
        squared (bool): Use squared-Euclidean (W2) ground cost instead of
            Euclidean (W1).

    Returns:
        tuple: A tuple of two arrays:
        - row_ind (np.ndarray): Shape (N_x0,)
        - col_ind (np.ndarray): Shape (N_x1,)
    """
    # Calculate the cost matrix *only* for valid items
    # (N_valid, 1, D) - (1, M_valid, D) => (N_valid, M_valid, D)
    cost_matrix_b = _pairwise_cost(x0, x1, squared=squared)
    # cost_matrix_b shape is (N_x0, N_x1)

    # Perform the assignment
    # row_ind and col_ind are indices *into* x0 and x1
    row_ind, col_ind = linear_sum_assignment(cost_matrix_b)
    # K_b = len(row_ind)

    return row_ind, col_ind


def pre_align_positions(x0, x1, num_iterations=5, squared=False):
    """
    Pre-align the positions of x0 and x1 iterating linear sum assignment and the Kabsch algorithm.

    This is the equivariant-OT inner loop (Klein et al. 2023): alternating the
    assignment and the rigid (Kabsch) alignment jointly optimizes permutation
    *and* rotation. With ``squared=True`` both steps minimize the same energy
    (sum of matched squared distances), so the alternation is well-posed.
    """
    for _ in range(num_iterations):
        row_ind, col_ind = distance_based_assignment(x0, x1, squared=squared)
        R, t = rigid_alignment(torch.tensor(x0[row_ind]), torch.tensor(x1[col_ind]))
        x0 = (torch.tensor(x0) @ R.T) + t
        x0 = x0.numpy()

    return x0, x1


def distance_and_class_based_assignment(
    x0,
    x1,
    a0,
    a1,
    c_move=1.0,
    c_sub=10.0,
    c_ins=5.0,
    c_del=10.0,
    squared=False,
    periodic_box_size=None,
):
    """
    Assign targets from x1 to x0 using the Hungarian algorithm,
    handling batches with flexible graph sizes using batch_id.

    Special cases:
    1) Distance-based assignment
    c_move=const, c_sub=0, c_ins>>c_move

    2) Class-based assignment.
    Note: This will not be useful for our application!
    c_move=0, c_sub=const, c_ins>>c_sub

    3) Pure insertion-deletion assignment - no move.
    c_move>>c_ins, c_sub=const, c_ins=const

    Args:
        x0 (np.ndarray): Shape (N_x0, D)
        x1 (np.ndarray): Shape (N_x1, D)
        a0 (np.ndarray): Shape (N_x0, C)
        a1 (np.ndarray): Shape (N_x1, C)
        c_move (float): Distance cost weight
        c_sub (float): Class cost weight
        c_ins (float): Insertion cost weight

    Returns:
        tuple: A tuple of two arrays:
        - row_ind (np.ndarray): Shape (N_x0,)
        - col_ind (np.ndarray): Shape (N_x1,)
    """
    N = x0.shape[0]
    M = x1.shape[0]

    if N == 0 or M == 0:
        # The alignment operates in the augmented N+M node space. If one side
        # is empty, the identity permutation pairs every real node on the other
        # side with its padded auxiliary counterpart (pure insertion/deletion).
        # Returning empty permutations would incorrectly discard the non-empty
        # side while leaving its edge indices behind.
        identity = np.arange(N + M, dtype=int)
        return identity, identity.copy()

    # 1. Calculate Real Costs. With ``squared`` the move term is squared-Euclidean
    #    (W2); c_ins/c_del are then in squared-distance units (so c_ins + c_del is
    #    the squared move-distance horizon beyond which del+ins beats a move).
    dist_matrix = _pairwise_cost(
        x0, x1, squared=squared, periodic_box_size=periodic_box_size
    )
    class_diff_matrix = (a0[:, np.newaxis] != a1[np.newaxis, :]).astype(float)
    cost_real = (c_move * dist_matrix) + (c_sub * class_diff_matrix)

    # 2. Construct Augmented Cost Matrix (N+M, N+M)
    total_size = N + M
    aug_cost = np.zeros((total_size, total_size))

    # [Top-Left] Real matches (N x M)
    aug_cost[:N, :M] = cost_real

    # [Top-Right] Deletion Cost (N x N)
    # A real point x0[i] matches a dummy target.
    # We use a very high value for off-diagonals so each point has its own dummy.
    del_block = np.full((N, N), fill_value=1e8)
    np.fill_diagonal(del_block, c_del)
    aug_cost[:N, M:] = del_block

    # [Bottom-Left] Insertion Cost (M x M)
    # A real point x1[j] matches a dummy source.
    ins_block = np.full((M, M), fill_value=1e8)
    np.fill_diagonal(ins_block, c_ins)
    aug_cost[N:, :M] = ins_block

    # [Bottom-Right] Unused Dummies (M x N)
    # This block must be 0.0 to allow dummies to pair with each other for "free"
    aug_cost[N:, M:] = 0.0

    # 3. Solve
    row_ind, col_ind = linear_sum_assignment(aug_cost)

    return row_ind, col_ind


def match_branches(
    i_s: int,
    i_t: int,
    src_branches: list[list[int]],
    tgt_branches: list[list[int]],
    x0: np.ndarray,
    x1: np.ndarray,
    squared: bool = False,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match substituent branches by spatial direction (post-Kabsch).

    Cost between branches is the (optionally squared) Euclidean distance of their
    root atoms. Returns ``(matched, unmatched_src, unmatched_tgt)``.
    """
    n_s = len(src_branches)
    n_t = len(tgt_branches)

    if n_s == 0 and n_t == 0:
        return [], [], []
    if n_s == 0:
        return [], [], list(range(n_t))
    if n_t == 0:
        return [], list(range(n_s)), []

    cost = np.zeros((n_s, n_t), dtype=float)
    for bi, branch_s in enumerate(src_branches):
        for bj, branch_t in enumerate(tgt_branches):
            d = np.linalg.norm(x0[branch_s[0]] - x1[branch_t[0]])
            cost[bi, bj] = d * d if squared else d

    row_ind, col_ind = linear_sum_assignment(cost)
    matched = list(zip(row_ind.tolist(), col_ind.tolist()))
    matched_src = set(row_ind.tolist())
    matched_tgt = set(col_ind.tolist())
    unmatched_src = [i for i in range(n_s) if i not in matched_src]
    unmatched_tgt = [j for j in range(n_t) if j not in matched_tgt]
    return matched, unmatched_src, unmatched_tgt


def substituent_constrained_assignment(
    x0,
    x1,
    a0,
    a1,
    scaffold_pairs: list[tuple[int, int]],
    src_subs: dict[int, list[list[int]]],
    tgt_subs: dict[int, list[list[int]]],
    c_move=1.0,
    c_sub=10.0,
    c_ins=5.0,
    c_del=10.0,
    squared=False,
):
    """Run per-scaffold-position OT on substituent branches with fixed scaffold pairs.

    For each scaffold atom pair, runs independent partial OT on the
    corresponding substituent groups. Non-scaffold atoms not in any
    substituent group are processed as an unconstrained partial OT fallback.
    """
    N = x0.shape[0]
    M = x1.shape[0]

    valid_pairs = []
    used_src = set()
    used_tgt = set()
    for i_s, i_t in scaffold_pairs:
        if not (0 <= i_s < N and 0 <= i_t < M):
            continue
        if i_s in used_src or i_t in used_tgt:
            continue
        valid_pairs.append((i_s, i_t))
        used_src.add(i_s)
        used_tgt.add(i_t)

    global_pairs: list[tuple[int, int]] = []

    for i_s, i_t in valid_pairs:
        global_pairs.append((i_s, i_t))
    for i_s, i_t in valid_pairs:
        global_pairs.append((N + i_t, M + i_s))

    def _ot_branch(sub0, sub1):
        n_u, m_u = len(sub0), len(sub1)
        if n_u == 0 and m_u == 0:
            return
        if n_u == 0:
            global_pairs.extend((N + j, j) for j in sub1)
            return
        if m_u == 0:
            global_pairs.extend((i, M + i) for i in sub0)
            return
        row_u, col_u = distance_and_class_based_assignment(
            x0[np.array(sub0)],
            x1[np.array(sub1)],
            a0[np.array(sub0)],
            a1[np.array(sub1)],
            c_move=c_move,
            c_sub=c_sub,
            c_ins=c_ins,
            c_del=c_del,
            squared=squared,
        )
        for r_loc, c_loc in zip(row_u.tolist(), col_u.tolist(), strict=True):
            r_glob = sub0[r_loc] if r_loc < n_u else N + sub1[r_loc - n_u]
            c_glob = sub1[c_loc] if c_loc < m_u else M + sub0[c_loc - m_u]
            global_pairs.append((r_glob, c_glob))

    for i_s, i_t in valid_pairs:
        src_branches = src_subs.get(i_s, [])
        tgt_branches = tgt_subs.get(i_t, [])

        matched, unmatched_src_b, unmatched_tgt_b = match_branches(
            i_s, i_t, src_branches, tgt_branches, x0, x1, squared=squared
        )

        for bi_s, bi_t in matched:
            sub0 = [a for a in src_branches[bi_s] if a not in used_src]
            sub1 = [b for b in tgt_branches[bi_t] if b not in used_tgt]
            used_src.update(sub0)
            used_tgt.update(sub1)
            _ot_branch(sub0, sub1)

        for bi_s in unmatched_src_b:
            sub0 = [a for a in src_branches[bi_s] if a not in used_src]
            used_src.update(sub0)
            global_pairs.extend((a, M + a) for a in sub0)

        for bi_t in unmatched_tgt_b:
            sub1 = [b for b in tgt_branches[bi_t] if b not in used_tgt]
            used_tgt.update(sub1)
            global_pairs.extend((N + b, b) for b in sub1)

    unowned_src = [i for i in range(N) if i not in used_src]
    unowned_tgt = [j for j in range(M) if j not in used_tgt]
    n_u = len(unowned_src)
    m_u = len(unowned_tgt)

    if n_u > 0 and m_u > 0:
        row_u, col_u = distance_and_class_based_assignment(
            x0[np.array(unowned_src)],
            x1[np.array(unowned_tgt)],
            a0[np.array(unowned_src)],
            a1[np.array(unowned_tgt)],
            c_move=c_move,
            c_sub=c_sub,
            c_ins=c_ins,
            c_del=c_del,
            squared=squared,
        )
        for r_loc, c_loc in zip(row_u.tolist(), col_u.tolist(), strict=True):
            r_glob = (
                unowned_src[r_loc] if r_loc < n_u else N + unowned_tgt[r_loc - n_u]
            )
            c_glob = (
                unowned_tgt[c_loc] if c_loc < m_u else M + unowned_src[c_loc - m_u]
            )
            global_pairs.append((r_glob, c_glob))
    elif n_u == 0 and m_u > 0:
        global_pairs.extend((N + j, j) for j in unowned_tgt)
    elif n_u > 0 and m_u == 0:
        global_pairs.extend((i, M + i) for i in unowned_src)

    if len(global_pairs) != N + M:
        raise ValueError(
            "Substituent-constrained assignment did not produce a complete matching "
            f"(got {len(global_pairs)}, expected {N + M})."
        )

    row_ind = np.array([p[0] for p in global_pairs], dtype=int)
    col_ind = np.array([p[1] for p in global_pairs], dtype=int)
    if len(np.unique(row_ind)) != (N + M) or len(np.unique(col_ind)) != (N + M):
        raise ValueError("Substituent-constrained assignment produced duplicate indices.")
    return row_ind, col_ind


def mcs_constrained_assignment(
    x0,
    x1,
    a0,
    a1,
    mcs_pairs: list[tuple[int, int]],
    c_move=1.0,
    c_sub=10.0,
    c_ins=5.0,
    c_del=10.0,
    squared=False,
):
    """Run OT on non-MCS atoms and merge with fixed MCS pairs.

    This enforces backbone matches from ``mcs_pairs`` and computes all
    remaining assignments with the same partial OT routine used elsewhere.
    """
    N = x0.shape[0]
    M = x1.shape[0]

    # Keep only valid, one-to-one MCS pairs.
    valid_pairs = []
    used_src = set()
    used_tgt = set()
    for i_s, i_t in mcs_pairs:
        if not (0 <= i_s < N and 0 <= i_t < M):
            continue
        if i_s in used_src or i_t in used_tgt:
            continue
        valid_pairs.append((i_s, i_t))
        used_src.add(i_s)
        used_tgt.add(i_t)

    unmatched_src = [i for i in range(N) if i not in used_src]
    unmatched_tgt = [j for j in range(M) if j not in used_tgt]
    n_u = len(unmatched_src)
    m_u = len(unmatched_tgt)

    # Pair list in the augmented global index spaces:
    # source indices in [0, N+M), target indices in [0, M+N)
    global_pairs: list[tuple[int, int]] = []

    # 1) Force MCS real-real pairs.
    for i_s, i_t in valid_pairs:
        global_pairs.append((i_s, i_t))

    # 2) Pair corresponding MCS dummies with each other.
    #    source dummy for target i_t is N + i_t
    #    target dummy for source i_s is M + i_s
    for i_s, i_t in valid_pairs:
        global_pairs.append((N + i_t, M + i_s))

    # 3) Solve the reduced OT for non-MCS atoms only.
    if n_u > 0 and m_u > 0:
        row_u, col_u = distance_and_class_based_assignment(
            x0[np.array(unmatched_src)],
            x1[np.array(unmatched_tgt)],
            a0[np.array(unmatched_src)],
            a1[np.array(unmatched_tgt)],
            c_move=c_move,
            c_sub=c_sub,
            c_ins=c_ins,
            c_del=c_del,
            squared=squared,
        )

        for r_loc, c_loc in zip(row_u.tolist(), col_u.tolist(), strict=True):
            # Map reduced augmented indices to full augmented indices.
            if r_loc < n_u:
                r_glob = unmatched_src[r_loc]
            else:
                r_glob = N + unmatched_tgt[r_loc - n_u]

            if c_loc < m_u:
                c_glob = unmatched_tgt[c_loc]
            else:
                c_glob = M + unmatched_src[c_loc - m_u]

            global_pairs.append((r_glob, c_glob))
    elif n_u == 0 and m_u > 0:
        # Only insertions remain (all unmatched targets).
        global_pairs.extend((N + j, j) for j in unmatched_tgt)
    elif n_u > 0 and m_u == 0:
        # Only deletions remain (all unmatched sources).
        global_pairs.extend((i, M + i) for i in unmatched_src)

    if len(global_pairs) != N + M:
        raise ValueError(
            "MCS-constrained assignment did not produce a complete matching "
            f"(got {len(global_pairs)}, expected {N + M})."
        )

    row_ind = np.array([p[0] for p in global_pairs], dtype=int)
    col_ind = np.array([p[1] for p in global_pairs], dtype=int)

    # Safety checks: augmented assignment must be a permutation on both sides.
    if len(np.unique(row_ind)) != (N + M) or len(np.unique(col_ind)) != (N + M):
        raise ValueError("MCS-constrained assignment produced duplicate indices.")

    return row_ind, col_ind


# ----------------------------------------------------------------------
# ChemAtomicData-coupled wrappers
# ----------------------------------------------------------------------
def _independent_augmented_assignment(
    num_source: int,
    num_target: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly couple real particles, independently of their coordinates.

    The returned permutation uses the same augmented ``N + M`` index spaces as
    the partial-OT solver: unmatched real source particles pair with target
    auxiliaries, unmatched real targets pair with source auxiliaries, and the
    remaining auxiliary pairs are discarded by :func:`_align_and_filter`.
    """
    n, m = int(num_source), int(num_target)
    k = min(n, m)
    source_real = torch.randperm(n, device=device).tolist()
    target_real = torch.randperm(m, device=device).tolist()
    source_aux = list(range(n, n + m))
    target_aux = list(range(m, m + n))

    pairs: list[tuple[int, int]] = []
    pairs.extend(zip(source_real[:k], target_real[:k], strict=True))
    pairs.extend(zip(source_real[k:], target_aux[: n - k], strict=True))
    pairs.extend(zip(source_aux[: m - k], target_real[k:], strict=True))
    pairs.extend(zip(source_aux[m - k :], target_aux[n - k :], strict=True))
    if len(pairs) != n + m:
        raise RuntimeError("independent augmented assignment is incomplete")
    return (
        np.asarray([row for row, _ in pairs], dtype=np.int64),
        np.asarray([column for _, column in pairs], dtype=np.int64),
    )


def _align_and_filter(
    sample: LeanAtomic,
    target: LeanAtomic,
    row_ind,
    col_ind,
    optimal_transport: str,
    periodic_box_size: float | None = None,
) -> tuple[LeanAtomic, LeanAtomic]:
    """Shared tail of every alignment routine.

    Pads each side with the other's atom count, applies the assignment
    permutation, (optionally) re-aligns matched real atoms with a rigid
    transform, and drops the auxiliary-auxiliary pairs. Mutates ``sample`` /
    ``target`` in place (pad / permute) and returns the filtered copies.
    """
    optimal_transport = canonicalize_coupling(optimal_transport)
    n, m = sample.num_nodes, target.num_nodes
    sample.pad(num_auxiliary=m).permute_nodes(row_ind)
    target.pad(num_auxiliary=n).permute_nodes(col_ind)

    sample_is_aux = sample.is_auxiliary.squeeze(-1)
    target_is_aux = target.is_auxiliary.squeeze(-1)
    valid_mask = ~(sample_is_aux & target_is_aux)

    if periodic_box_size is not None:
        # Unwrap every real-real target to the nearest periodic image of its
        # matched source. Straight interpolation now follows the minimum-image
        # displacement and remains continuous across a box boundary.
        match_mask = (~sample_is_aux) & (~target_is_aux)
        if match_mask.any():
            delta = target.positions[match_mask] - sample.positions[match_mask]
            delta = minimum_image(delta, periodic_box_size)
            target.positions[match_mask] = sample.positions[match_mask] + delta
    elif optimal_transport == "equivariant_ot":
        match_mask = (~sample_is_aux) & (~target_is_aux)
        if match_mask.sum() > 0:
            rot, trans = rigid_alignment(
                sample.positions[match_mask], target.positions[match_mask]
            )
            sample.positions = sample.positions @ rot.T + trans

    sample = sample.filter_nodes(valid_mask)
    target = target.filter_nodes(valid_mask)
    return sample, target


def _align_equal_size_without_padding(
    sample: LeanAtomic,
    target: LeanAtomic,
    row_ind,
    col_ind,
    optimal_transport: str,
    periodic_box_size: float | None = None,
) -> tuple[LeanAtomic, LeanAtomic]:
    """Apply a full real-node assignment without synthetic aux-node rebuilds."""
    n = sample.num_nodes
    row_ind = np.asarray(row_ind)
    col_ind = np.asarray(col_ind)
    if (
        n != target.num_nodes
        or row_ind.shape != (n,)
        or col_ind.shape != (n,)
        or not np.array_equal(np.sort(row_ind), np.arange(n))
        or not np.array_equal(np.sort(col_ind), np.arange(n))
    ):
        return _align_and_filter(
            sample, target, row_ind, col_ind, optimal_transport, periodic_box_size
        )

    sample.permute_nodes(row_ind)
    target.permute_nodes(col_ind)
    match_mask = torch.ones(n, dtype=torch.bool, device=sample.positions.device)
    if periodic_box_size is not None:
        delta = target.positions[match_mask] - sample.positions[match_mask]
        target.positions[match_mask] = sample.positions[match_mask] + minimum_image(
            delta, periodic_box_size
        )
    elif optimal_transport == "equivariant_ot":
        rot, trans = rigid_alignment(
            sample.positions[match_mask], target.positions[match_mask]
        )
        sample.positions = sample.positions @ rot.T + trans
    return sample, target


def partial_optimal_transport_single(
    sample_data: ChemAtomicData,
    target_data: ChemAtomicData,
    c_move: float = 1.0,
    c_sub: float = 10.0,
    c_ins: float = 5.0,
    c_del: float = 10.0,
    optimal_transport: str = "equivariant_ot",
    pre_align: bool = False,
    squared: bool = False,
    pre_align_iters: int = 0,
    periodic_box_size: float | None = None,
) -> tuple[LeanAtomic, LeanAtomic]:
    """Single-pair partial optimal transport alignment.

    ``squared`` selects the W2 (squared-Euclidean) ground cost. ``pre_align_iters``
    > 0 runs the equivariant-OT inner loop (alternating Hungarian + Kabsch) for
    that many iterations before the final class-aware assignment; it supersedes
    the legacy ``pre_align`` boolean (which maps to 3 iterations).
    """
    optimal_transport = canonicalize_coupling(optimal_transport)
    sample = LeanAtomic.from_atomic(sample_data, clone=False)
    target = LeanAtomic.from_atomic(target_data, clone=False)

    x0 = sample.positions.detach().cpu().numpy()
    x1 = target.positions.detach().cpu().numpy()
    a0 = sample.atom_types.detach().cpu().numpy()
    a1 = target.atom_types.detach().cpu().numpy()

    iters = pre_align_iters if pre_align_iters > 0 else (3 if pre_align else 0)
    if iters > 0 and periodic_box_size is None:
        x0, x1 = pre_align_positions(x0, x1, num_iterations=iters, squared=squared)

    if optimal_transport == "independent":
        row_ind, col_ind = _independent_augmented_assignment(
            sample.num_nodes, target.num_nodes, sample.positions.device
        )
    else:
        row_ind, col_ind = distance_and_class_based_assignment(
            x0, x1, a0, a1, c_move, c_sub, c_ins, c_del, squared=squared,
            periodic_box_size=periodic_box_size,
        )
    if sample.num_nodes == target.num_nodes:
        real_pairs = (row_ind < sample.num_nodes) & (col_ind < target.num_nodes)
        if int(real_pairs.sum()) == sample.num_nodes:
            row_ind, col_ind = row_ind[real_pairs], col_ind[real_pairs]
    return _align_equal_size_without_padding(
        sample, target, row_ind, col_ind, optimal_transport, periodic_box_size
    )


def scaffold_based_assignment_single(
    sample_data: ChemAtomicData,
    target_data: ChemAtomicData,
    scaffold_pairs: list[tuple[int, int]],
    src_subs: dict[int, list[list[int]]] | None = None,
    tgt_subs: dict[int, list[list[int]]] | None = None,
    c_move: float = 1.0,
    c_sub: float = 10.0,
    c_ins: float = 5.0,
    c_del: float = 10.0,
    optimal_transport: str = "equivariant_ot",
    squared: bool = False,
) -> tuple[LeanAtomic, LeanAtomic]:
    """Scaffold-aware partial OT alignment.

    Locks ``scaffold_pairs`` and runs OT on the rest -- substituent-aware when
    ``src_subs`` / ``tgt_subs`` are given, otherwise via MCS-constrained OT.
    """
    sample = LeanAtomic.from_atomic(sample_data, clone=False)
    target = LeanAtomic.from_atomic(target_data, clone=False)

    x0 = sample.positions.detach().cpu().numpy()
    x1 = target.positions.detach().cpu().numpy()
    a0 = sample.atom_types.detach().cpu().numpy()
    a1 = target.atom_types.detach().cpu().numpy()

    # Kabsch pre-alignment using the scaffold anchors.
    if len(scaffold_pairs) >= 3:
        s_idxs = [p[0] for p in scaffold_pairs]
        t_idxs = [p[1] for p in scaffold_pairs]
        rot, trans = rigid_alignment(
            torch.tensor(x0[s_idxs], dtype=torch.float32),
            torch.tensor(x1[t_idxs], dtype=torch.float32),
        )
        x0 = (torch.tensor(x0, dtype=torch.float32) @ rot.T + trans).numpy()
        sample.positions = torch.tensor(
            x0, dtype=sample.positions.dtype, device=sample.positions.device
        )

    if src_subs is not None and tgt_subs is not None:
        row_ind, col_ind = substituent_constrained_assignment(
            x0, x1, a0, a1, scaffold_pairs, src_subs, tgt_subs,
            c_move, c_sub, c_ins, c_del, squared=squared,
        )
    else:
        row_ind, col_ind = mcs_constrained_assignment(
            x0, x1, a0, a1, scaffold_pairs, c_move, c_sub, c_ins, c_del,
            squared=squared,
        )
    return _align_and_filter(sample, target, row_ind, col_ind, optimal_transport)


def partial_optimal_transport(
    samples_batched,
    targets_batched,
    c_move: float = 1.0,
    c_sub: float = 10.0,
    c_ins: float = 5.0,
    c_del: float = 10.0,
    optimal_transport: str = "equivariant_ot",
    pre_align: bool = False,
    squared: bool = False,
    pre_align_iters: int = 0,
) -> list[tuple[LeanAtomic, LeanAtomic]]:
    """Batch wrapper around :func:`partial_optimal_transport_single`.

    ``samples_batched`` / ``targets_batched`` are nvalchemi ``Batch`` objects;
    indexing yields per-graph :class:`ChemAtomicData`.
    """
    num_graphs = targets_batched.num_graphs
    return [
        partial_optimal_transport_single(
            samples_batched[b],
            targets_batched[b],
            c_move=c_move,
            c_sub=c_sub,
            c_ins=c_ins,
            c_del=c_del,
            optimal_transport=optimal_transport,
            pre_align=pre_align,
            squared=squared,
            pre_align_iters=pre_align_iters,
        )
        for b in range(num_graphs)
    ]
