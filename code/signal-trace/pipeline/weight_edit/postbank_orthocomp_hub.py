"""Phase VI-B Pure-Computation Orthogonal-Complement Multi-Domain Receiver Rotations
and Vocabulary-Free Operational-Axis Contrast (`postbank-rotational-hub/2`).

Derived from kernel-audited `spec/lean/OrthogonalComplementReceiverRotations.lean`
(`Theorems o1..o7`, `0 sorry`, `0 import`). Imports `postbank_receiver_hub` read-only so
completed Phase VI `declaration.json` SHA-256 bindings remain untouched.
Zero vocabulary vectors, zero token-ID scanning, zero answer-text parsing, zero DTW,
and zero arbitrary pass limits.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.weight_edit.a2 import from_bf16, to_bf16
from pipeline.weight_edit import postbank_receiver_hub as hub


def active_rotation_basis(rotation: np.ndarray, tol: float | None = None) -> np.ndarray:
    """Extract thin orthonormal basis `U_1 in R^{d x k_1}` (`k_1` even) of `im(R_1 - I_d)`.

    For every proper orthogonal `R_1 in SO(d)`, `||(R_1 - I) x|| == ||(R_1^T - I) x||`, so
    `ker(R_1 - I) == ker(R_1^T - I)` and `im(R_1 - I) == im(R_1^T - I)` has even dimension
    `k_1` (`det(R_1) == +1`). Verifies `U_1^T U_1 == I_{k_1}` and that `R_1` acts as exact
    identity on `U_1^perp` (`||(R_1 - I)(I - U_1 U_1^T)||_F <= 1e-9`).
    """
    r = np.asarray(rotation, dtype=float)
    hub.finite(r)
    if r.ndim != 2 or r.shape[0] != r.shape[1]:
        raise ValueError("square rotation matrix required")
    d = r.shape[0]
    hub.check_so(r, d)
    diff = r - np.eye(d, dtype=float)
    u, sv, _ = np.linalg.svd(diff, full_matrices=False)
    thresh = (max(d, 1) * 1e-11) if tol is None else float(tol)
    if not math.isfinite(thresh) or thresh < 0.0:
        raise ValueError("non-negative finite tolerance required")
    raw_k = int(np.count_nonzero(sv > thresh))
    k_even = min(d, raw_k + (raw_k % 2))
    if k_even == 0:
        return np.zeros((d, 0), dtype=float)
    basis, _ = np.linalg.qr(u[:, :k_even], mode="reduced")
    if not np.allclose(basis.T @ basis, np.eye(k_even), rtol=0.0, atol=1e-10):
        raise ValueError("active rotation basis failed orthonormality")
    p_perp = np.eye(d, dtype=float) - basis @ basis.T
    rem_right = float(np.linalg.norm(diff @ p_perp))
    rem_left = float(np.linalg.norm(p_perp @ diff))
    check_tol = max(1e-8, 10.0 * thresh * math.sqrt(max(d, 1)))
    if rem_right > check_tol or rem_left > check_tol:
        raise ValueError(f"active basis missed nontrivial rotation action: right={rem_right}, left={rem_left}")
    return basis


def complement_orthonormal_basis(locked_basis: np.ndarray, d: int) -> np.ndarray:
    """Construct thin orthonormal basis `Q_perp in R^{d x (d - k_1)}` spanning `U_1^perp`.

    Satisfies `Q_perp^T Q_perp == I_{d - k_1}` and `U_1^T Q_perp == 0` (`Theorem o2`).
    """
    u1 = validate_locked_basis(locked_basis, d)
    k1 = u1.shape[1]
    if k1 == 0:
        return np.eye(d, dtype=float)
    if k1 >= d:
        return np.zeros((d, 0), dtype=float)
    # Complete `U_1` to a full orthonormal basis of `R^d` via SVD of `I - U_1 U_1^T`:
    p_perp = np.eye(d, dtype=float) - u1 @ u1.T
    p_perp = 0.5 * (p_perp + p_perp.T)
    u_all, sv, _ = np.linalg.svd(p_perp, full_matrices=True)
    n_free = d - k1
    if int(np.count_nonzero(sv > 0.5)) != n_free:
        raise ValueError("invalid orthogonal-complement rank")
    q_perp = u_all[:, :n_free]
    # Re-project and QR once more to eliminate FP64 roundoff against `U_1`:
    q_perp = q_perp - u1 @ (u1.T @ q_perp)
    q_perp, _ = np.linalg.qr(q_perp, mode="reduced")
    if (not np.allclose(q_perp.T @ q_perp, np.eye(n_free), rtol=0.0, atol=1e-11)
            or float(np.linalg.norm(u1.T @ q_perp)) > 1e-12):
        raise ValueError("complement basis orthogonality check failed")
    return q_perp


def validate_locked_basis(locked_basis: np.ndarray | None, d: int) -> np.ndarray:
    """Validate an orthonormal locked basis `U_1 in R^{d x k_1}` (`0 <= k_1 <= d`)."""
    if locked_basis is None:
        return np.zeros((d, 0), dtype=float)
    u1 = np.asarray(locked_basis, dtype=float)
    hub.finite(u1)
    if u1.ndim != 2 or u1.shape[0] != d or u1.shape[1] > d:
        raise ValueError("invalid locked_basis shape")
    k1 = u1.shape[1]
    if k1 == 0:
        return np.zeros((d, 0), dtype=float)
    if not np.allclose(u1.T @ u1, np.eye(k1), rtol=0.0, atol=1e-9):
        raise ValueError("locked_basis columns must be orthonormal")
    q1, _ = np.linalg.qr(u1, mode="reduced")
    return q1


def project_skew_orthogonal_complement(skew: np.ndarray, locked_basis: np.ndarray | None) -> np.ndarray:
    """Project skew generator `A in so(d)` onto `so(U_1^perp)` (`A_perp = P_perp A P_perp`, `Theorem o3`)."""
    a = np.asarray(skew, dtype=float)
    hub.finite(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.allclose(a, -a.T, rtol=0.0, atol=1e-9):
        raise ValueError("skew generator required")
    a = 0.5 * (a - a.T)
    d = len(a)
    u1 = validate_locked_basis(locked_basis, d)
    if u1.shape[1] == 0:
        return a
    q_perp = complement_orthonormal_basis(u1, d)
    if q_perp.shape[1] < 2:
        return np.zeros((d, d), dtype=float)
    sub = q_perp.T @ a @ q_perp
    sub = 0.5 * (sub - sub.T)
    a_perp = q_perp @ sub @ q_perp.T
    a_perp = 0.5 * (a_perp - a_perp.T)
    scale = max(float(np.linalg.norm(a, ord="fro")), 1.0)
    if float(np.linalg.norm(a_perp @ u1)) > 1e-12 * scale:
        raise ValueError("projected skew failed U_1 annihilation")
    return a_perp


def subspace_cayley_orthocomp(
    skew: np.ndarray,
    locked_basis: np.ndarray | None,
    top_planes: int | None = None,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Identity-extended low-rank Cayley rotation strictly inside `SO(U_1^perp)` (`Theorem o4`).

    Guarantees:
      - `R_{2,perp} in SO(d)`,
      - `active_rank = 2r <= d - k_1` (even),
      - `U_2^T U_1 == 0` (`<= 1e-12`),
      - `R_{2,perp} U_1 == U_1` (`<= 1e-12` at ANY finite dose!).
    """
    a = np.asarray(skew, dtype=float)
    hub.finite(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.allclose(a, -a.T, rtol=0.0, atol=1e-9):
        raise ValueError("skew generator required")
    d = len(a)
    if top_planes is not None and int(top_planes) < 0:
        raise ValueError("top_planes must be non-negative")
    u1 = validate_locked_basis(locked_basis, d)
    if u1.shape[1] == 0:
        return hub.subspace_cayley(a, top_planes=top_planes)
    q_perp = complement_orthonormal_basis(u1, d)
    n_free = q_perp.shape[1]
    if n_free < 2:
        return np.eye(d, dtype=float), 0, np.zeros((d, 0), dtype=float), np.zeros((0,), dtype=float)
    sub_a = 0.5 * (q_perp.T @ a @ q_perp - (q_perp.T @ a @ q_perp).T)
    rot_free, active_rank, basis_free, sv_keep = hub.subspace_cayley(sub_a, top_planes=top_planes)
    if active_rank == 0:
        return np.eye(d, dtype=float), 0, np.zeros((d, 0), dtype=float), np.zeros((0,), dtype=float)
    basis_lifted = q_perp @ basis_free
    basis_lifted = basis_lifted - u1 @ (u1.T @ basis_lifted)
    basis_lifted, _ = np.linalg.qr(basis_lifted, mode="reduced")
    sub_skew = 0.5 * (basis_lifted.T @ a @ basis_lifted - (basis_lifted.T @ a @ basis_lifted).T)
    eye_r = np.eye(active_rank, dtype=float)
    rot_r = np.linalg.solve(eye_r - sub_skew, eye_r + sub_skew)
    rotation = np.eye(d, dtype=float) + basis_lifted @ (rot_r - eye_r) @ basis_lifted.T
    hub.check_so(rotation, d)
    if float(np.linalg.norm(rotation @ u1 - u1)) > 1e-11:
        raise ValueError("orthocomp rotation drifted on locked_basis U_1")
    return rotation, active_rank, basis_lifted, sv_keep


def orthocomp_rotation_plan(
    architecture: hub.ArchitectureSpec,
    layer: int,
    head: int,
    skew: np.ndarray,
    locked_basis: np.ndarray | None,
    top_planes: int | None = None,
) -> hub.RotationPlan:
    """Build an installable per-head `SO(d_h)` plan strictly orthogonal to `locked_basis` (`U_1`)."""
    block = architecture.hub()[layer]
    if not 0 <= head < block.heads:
        raise ValueError("invalid head index")
    rotation, active_rank, _, _ = subspace_cayley_orthocomp(skew, locked_basis, top_planes=top_planes)
    if rotation.shape != (block.d, block.d):
        raise ValueError("wrong head geometry")
    return hub.RotationPlan(
        layer, head, block.d, rotation,
        active_rank=active_rank, complement_action="identity",
    )


def fit_orthocomp_bivector_cayley_gram(
    factors: Mapping[Any, tuple[np.ndarray, np.ndarray]],
    contrasts: np.ndarray,
    tasks: np.ndarray,
    targets: np.ndarray,
    train: Sequence[int] | np.ndarray,
    ridge: float,
    locked_bases: Mapping[Any, np.ndarray] | None = None,
    query_covariances: Mapping[Any, np.ndarray] | None = None,
    top_planes: int | None = None,
    dose: float = 1.0,
) -> dict[str, Any]:
    """Fold-local Clean-Fisher Cauchy-preconditioned `so(U_1^perp)` bivector solve (`Theorems o3..o5`).

    Projects `(g, q, Sigma_q)` into the intrinsic `(d_h - k_1)`-dimensional orthonormal chart
    `Q_perp` of `U_1^perp` BEFORE solving the dual Woodbury system, preventing locked `U_1`
    zero modes from diluting trace scales or stealing dual weight from free complement planes.
    Reduces identically to `hub.fit_bivector_cayley_gram` when `locked_bases` is empty/`None`.
    """
    if locked_bases is None or all(
        (name not in locked_bases or locked_bases[name] is None or np.asarray(locked_bases[name]).shape[1] == 0)
        for name in factors
    ):
        return hub.fit_bivector_cayley_gram(
            factors, contrasts, tasks, targets, train, ridge,
            query_covariances=query_covariances, top_planes=top_planes, dose=dose,
        )

    c = np.asarray(contrasts, dtype=float)
    task = np.asarray(tasks)
    y = np.asarray(targets, dtype=float)
    idx = np.asarray(train, dtype=int)
    hub.finite(c, y, ridge, dose)
    if (not factors or c.ndim != 2 or task.shape != y.shape or y.shape != (len(c),)
            or not len(idx) or len(np.unique(idx)) != len(idx)
            or idx.min() < 0 or idx.max() >= len(c) or ridge <= 0):
        raise ValueError("invalid task system")
    held = np.setdiff1d(np.arange(len(c)), idx)
    used = np.any(c[idx] != 0, axis=0)
    if np.any(c[held][:, used]) or not np.all(c.any(axis=1)):
        raise ValueError("shared observation or empty contrast")

    n_obs = c.shape[1]
    kernel = np.zeros((n_obs, n_obs), dtype=float)
    prepared: dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for name, (g, q) in factors.items():
        g_arr, q_arr = np.asarray(g, dtype=float), np.asarray(q, dtype=float)
        hub.finite(g_arr, q_arr)
        if g_arr.ndim != 2 or q_arr.ndim != 2 or g_arr.shape != q_arr.shape or len(q_arr) != n_obs:
            raise ValueError("factor shape")
        d_h = q_arr.shape[1]
        u1 = validate_locked_basis(locked_bases.get(name) if locked_bases else None, d_h)
        q_perp = complement_orthonormal_basis(u1, d_h)
        n_free = q_perp.shape[1]
        if n_free < 2:
            prepared[name] = (u1, q_perp, np.zeros((0, 0), dtype=float), np.zeros((n_obs, 0, 0), dtype=float))
            continue

        g_free = g_arr @ q_perp
        q_free = q_arr @ q_perp
        if query_covariances is not None and name in query_covariances:
            cov_full = hub._validated_psd_covariance(query_covariances[name], d_h)
            cov_free = 0.5 * (q_perp.T @ cov_full @ q_perp + (q_perp.T @ cov_full @ q_perp).T)
        else:
            cov_free = (q_free[used].T @ q_free[used]) / float(used.sum())
            cov_free = 0.5 * (cov_free + cov_free.T)

        ev, u_q = np.linalg.eigh(cov_free)
        ev = np.maximum(ev, 0.0)
        scale = float(np.mean(ev))
        if scale <= 0.0:
            raise ValueError("rank-zero complement queries")
        sig_reg = ev + ridge * scale
        cauchy = 1.0 / (sig_reg[:, None] + sig_reg[None, :])
        g_hat = g_free @ u_q
        q_hat = q_free @ u_q
        b_raw = g_hat[:, :, None] * q_hat[:, None, :] - q_hat[:, :, None] * g_hat[:, None, :]
        b_prec = b_raw * cauchy[None, :, :]
        kernel += 0.5 * (b_raw.reshape(n_obs, -1) @ b_prec.reshape(n_obs, -1).T)
        prepared[name] = (u1, q_perp @ u_q, u_q, b_prec)

    raw = c @ kernel @ c.T
    scales: dict[Any, float] = {}
    for k in np.unique(task):
        group = idx[task[idx] == k]
        if not len(group) or not (s := raw.diagonal()[group].mean()) > 0:
            raise ValueError("unsupported training task")
        scales[k] = float(s)
    d_vec = np.array([scales[k] ** -0.5 for k in task])
    balanced = (d_vec[:, None] * raw) * d_vec[None, :]
    fit = balanced[np.ix_(idx, idx)]
    alpha = np.linalg.solve(fit + ridge * fit.trace() * np.eye(len(idx)), d_vec[idx] * y[idx])
    weights = c[idx].T @ (d_vec[idx] * alpha)

    skew: dict[Any, np.ndarray] = {}
    rotation: dict[Any, np.ndarray] = {}
    active_rank: dict[Any, int] = {}
    for name, (u1, lift_basis, _, b_prec) in prepared.items():
        d_h = u1.shape[0]
        if b_prec.shape[1] == 0:
            a_h = np.zeros((d_h, d_h), dtype=float)
        else:
            a_hat = 0.5 * np.tensordot(weights[used], b_prec[used], axes=([0], [0]))
            a_hat = 0.5 * (a_hat - a_hat.T)
            a_h = lift_basis @ a_hat @ lift_basis.T
            if u1.shape[1] > 0:
                a_h = a_h - u1 @ (u1.T @ a_h) - (a_h @ u1) @ u1.T + u1 @ (u1.T @ a_h @ u1) @ u1.T
            a_h = 0.5 * (a_h - a_h.T)
        skew[name] = a_h
        rot, ar, _, _ = subspace_cayley_orthocomp(dose * a_h, u1, top_planes=top_planes)
        rotation[name] = rot
        active_rank[name] = ar
    return dict(
        skew=skew,
        rotation=rotation,
        active_rank=active_rank,
        scales=scales,
        prediction=balanced[:, idx] @ alpha / d_vec,
    )


def subspace_principal_cosines(basis_a: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """Principal-angle cosines `cos(theta_1) >= ... >= 0` between two active subspaces."""
    a = np.asarray(basis_a, dtype=float)
    b = np.asarray(basis_b, dtype=float)
    hub.finite(a, b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError("incompatible basis dimensions")
    if a.shape[1] == 0 or b.shape[1] == 0:
        return np.zeros((0,), dtype=float)
    qa, _ = np.linalg.qr(a, mode="reduced")
    qb, _ = np.linalg.qr(b, mode="reduced")
    sv = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.clip(sv, 0.0, 1.0)


def orthocomp_composition_diagnostics(
    first_plans: Sequence[hub.RotationPlan],
    second_plans: Sequence[hub.RotationPlan],
    architecture: hub.ArchitectureSpec,
    first_bits: Mapping[str, np.ndarray],
    composed_bits: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Audit active-subspace orthogonality, commutation `||R_2 R_1 - R_1 R_2||_F`, and BF16 `U_1` preservation."""
    hub_blocks = architecture.hub()
    first_map = {(p.layer, p.head): p for p in first_plans}
    second_map = {(p.layer, p.head): p for p in second_plans}
    if set(first_map.keys()) != set(second_map.keys()):
        raise ValueError("mismatched head keys between first_plans and second_plans")

    max_cos_by_layer: dict[str, list[float]] = {str(l): [] for l in sorted(hub_blocks)}
    comm_errs: list[float] = []
    pre_bf16_u1_drifts: list[float] = []
    post_bf16_u1_overwrite_pct: list[float] = []

    first_f32 = {k: from_bf16(v).astype(np.float64) for k, v in first_bits.items()}
    comp_f32 = {k: from_bf16(v).astype(np.float64) for k, v in composed_bits.items()}

    for (l, h), p1 in sorted(first_map.items()):
        p2 = second_map[(l, h)]
        d_h = hub_blocks[l].d
        u1 = active_rotation_basis(p1.rotation)
        u2 = active_rotation_basis(p2.rotation)
        pcos = subspace_principal_cosines(u1, u2)
        max_c = float(np.max(pcos)) if len(pcos) else 0.0
        max_cos_by_layer[str(l)].append(max_c)
        comm_errs.append(float(np.linalg.norm(p2.rotation @ p1.rotation - p1.rotation @ p2.rotation)))
        if u1.shape[1] > 0:
            pre_bf16_u1_drifts.append(float(np.linalg.norm(p2.rotation @ u1 - u1)))
            tname = f"blk.{l}.attn_q.weight"
            sl = slice(h * d_h, (h + 1) * d_h)
            w1_proj = u1.T @ first_f32[tname][sl]
            wc_proj = u1.T @ comp_f32[tname][sl]
            denom = max(float(np.linalg.norm(w1_proj)), 1e-12)
            post_bf16_u1_overwrite_pct.append(100.0 * float(np.linalg.norm(wc_proj - w1_proj)) / denom)

    return dict(
        mean_max_principal_cos_by_layer={
            k: round(float(np.mean(vals)), 6) if vals else 0.0 for k, vals in max_cos_by_layer.items()
        },
        global_max_principal_cos=round(float(max((max(v) for v in max_cos_by_layer.values() if v), default=0.0)), 6),
        max_commutator_fro_err=float(max(comm_errs, default=0.0)),
        max_pre_bf16_u1_drift=float(max(pre_bf16_u1_drifts, default=0.0)),
        mean_post_bf16_u1_overwrite_pct=round(float(np.mean(post_bf16_u1_overwrite_pct)) if post_bf16_u1_overwrite_pct else 0.0, 4),
        max_post_bf16_u1_overwrite_pct=round(float(max(post_bf16_u1_overwrite_pct, default=0.0)), 4),
    )


def fit_vocabulary_free_operational_axis(
    member_states: np.ndarray,
    correct_flags: Sequence[bool] | np.ndarray,
    train_indices: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Fold-local vocabulary-free equal-class operational axis & unbiased Clean LOO spread (`Theorem o6`).

    Given localized member states `z_i in R^D` (e.g. `Emergent`-weighted `z_L34` summaries, zero
    tokens/vocabulary) and binary `correct_flags` (`True` -> `+1` Clean, `False` -> `-1` Wrong)
    restricted strictly to `train_indices`:
      1. Extracts the equal-class unit operational direction `u_op = (mu_C - mu_W) / ||mu_C - mu_W||_2`
         via `hub.balanced_fit`.
      2. Computes training clean projections `m_{c,j} = <z_{c,j}, u_op>`, clean target mean `mu_clean_op`,
         and exact unbiased leave-one-out clean variance `op_loo_var = (N_c / (N_c - 1))^2 * Var_pop(m_c)`
         (`Lean e2`, zero borrowed/guessed constants) and resolution radius `r_op_loo = sqrt(op_loo_var)`.
    """
    states = np.asarray(member_states, dtype=float)
    corr = np.asarray(correct_flags, dtype=bool)
    tr = np.asarray(train_indices, dtype=int)
    hub.finite(states)
    if states.ndim != 2 or len(states) != len(corr) or not len(tr):
        raise ValueError("invalid member_states or train_indices")
    if len(np.unique(tr)) != len(tr) or tr.min() < 0 or tr.max() >= len(states):
        raise ValueError("duplicate or out-of-range train_indices")
    signs = np.where(corr, 1, -1)
    _, half_diff, _, _ = hub.balanced_fit(states, signs, tr)
    norm_hd = float(np.linalg.norm(half_diff))
    if not (math.isfinite(norm_hd) and norm_hd > 0.0):
        raise ValueError("degenerate operational axis")
    u_op = half_diff / norm_hd

    clean_tr = [int(i) for i in tr if corr[int(i)]]
    if len(clean_tr) < 2:
        raise ValueError("clean LOO spread requires at least 2 training clean members")
    clean_margins = states[clean_tr] @ u_op
    mu_clean = float(np.mean(clean_margins))
    loo_factor = (float(len(clean_tr)) / float(len(clean_tr) - 1)) ** 2
    op_loo_var = float(loo_factor * np.mean((clean_margins - mu_clean) ** 2))
    if not (math.isfinite(op_loo_var) and op_loo_var > 0.0):
        raise ValueError(f"non-positive clean operational-axis LOO variance: {op_loo_var}")
    r_op_loo = math.sqrt(op_loo_var)
    return dict(
        u_op=u_op,
        mu_clean_op=mu_clean,
        op_loo_var=op_loo_var,
        r_op_loo=r_op_loo,
        n_clean_train=len(clean_tr),
    )
