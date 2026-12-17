"""Pure-computation Clean-Whitened Multi-Rank Operational Subspace & Inductive 3-Domain
Orthogonal-Complement `SO(d_h)` Receiver Tower on Gemma 4 E2B `Hub-3` (`postbank-rotational-hub/3`).

Implements the exact operators formalized in `spec/lean/MultiRankSubspaceAndThreeDomainTower.lean`
(`Theorems c1..c7`, `0 sorry`, `0 import`):
  1. Fold-local vocabulary-free Clean-Whitened Multi-Rank Operational Subspace (`Theorems c1, c2`):
     Suppresses high-clean-variance problem-number nuisance modes via trace-floored Clean-Fisher
     whitening `M_C^{-1/2} = (Sigma_C + gamma_C I)^{-1/2}` (`gamma_C = tr(Sigma_C) / D`, zero tuned
     constants) before extracting the top-`k_op` (`k_op > 1`) orthonormal right singular directions
     `U_op in R^{D x k_op}` of `Emergent`-localized matched donor-minus-wrong calculation differences
     and exact unbiased `k_op`-dimensional matched-donor Clean LOO spread (`V_op_LOO`, `r_op_LOO`).
  2. Matched Natural-Variance Objective Evaluation (`Theorem c3`):
     Normalizes operational wrong excess and clean operational drift by `V_op_LOO`, full-sequence
     clean trajectory drift by per-coordinate clean LOO variance `V_{C,unit} = c_loo_sq / D`, and
     Four-Mate equivariance terms by their own Stock reference variance `star_ref_var` — eliminating
     the `~148x` cross-domain denominator choking isolated in Phase VI-B `R1b`.
  3. Inductive 3-Domain Orthogonal-Complement `SO(d_h)` Rotational Tower (`Theorems c4..c7`):
     Merges pairwise-orthogonal prior active bases `U_{12} = [U_1, U_2] in R^{d_h x (k_1 + k_2)}`,
     solves Domain 3 strictly inside `so((U_1 ⊕ U_2)^perp)` (`R_{3,perp(1,2)} U_1 = U_1`,
     `R_{3,perp(1,2)} U_2 = U_2`), and audits all 3 pairwise principal-angle cosines, all 3 pairwise
     commutators `||R_i R_j - R_j R_i||_F`, 3-way abelian permutation order invariance
     `R_3 R_2 R_1 == R_1 R_2 R_3 == R_2 R_3 R_1`, post-BF16 `U_1` and `U_2` preservation, and
     remaining identity complement dimension budget on `{256, 512, 256}`.

Zero GGUF vocabulary vectors, zero token decoding, zero answer-text parsing, zero DTW, zero arbitrary
pass caps, and zero protection veto gates (`purity_guard.py --strict` passes with 0 violations).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.weight_edit.a2 import from_bf16
from pipeline.weight_edit import postbank_orthocomp_hub as ohub
from pipeline.weight_edit import postbank_receiver_hub as hub


def fit_clean_whitened_multirank_operational_subspace(
    clean_donor_stack: np.ndarray,
    wrong_states: np.ndarray,
    rank_op: int = 4,
) -> dict[str, Any]:
    """Extract fold-local vocabulary-free Clean-Whitened Multi-Rank Operational Subspace (`c1, c2`).

    Parameters
    ----------
    clean_donor_stack:
        Array of shape `(N_w, N_c, D)` holding each training clean donor `j in 0..N_c-1`
        evaluated strictly at its `Emergent`-matched calculation slots for training wrong item `i`.
    wrong_states:
        Array of shape `(N_w, D)` holding each training wrong item `i`'s `Emergent`-weighted state.
    rank_op:
        Target operational subspace dimension `k_op >= 1` (clamped to `min(rank_op, N_w, D)`).
    """
    donors = np.asarray(clean_donor_stack, dtype=np.float64)
    wrong = np.asarray(wrong_states, dtype=np.float64)
    hub.finite(donors, wrong)
    if donors.ndim != 3 or wrong.ndim != 2:
        raise ValueError("clean_donor_stack must be 3D (N_w, N_c, D) and wrong_states 2D (N_w, D)")
    n_w, n_c, dim = donors.shape
    if wrong.shape != (n_w, dim) or n_w < 1 or n_c < 2 or dim < 2:
        raise ValueError(f"invalid shapes donors={donors.shape}, wrong={wrong.shape}")
    if rank_op <= 0:
        raise ValueError("rank_op must be >= 1")

    # 1. Clean nuisance covariance `Sigma_C` across training clean donors at matched moments,
    #    with parameter-free trace-average isotropic floor `gamma_C = tr(Sigma_C) / D` (`Theorem c2`):
    zc_per_donor = np.mean(donors, axis=0)  # (N_c, D)
    zc_mean = np.mean(zc_per_donor, axis=0, keepdims=True)
    xc_centered = (zc_per_donor - zc_mean) / math.sqrt(float(n_c - 1))  # Sigma_C = xc_centered^T xc_centered
    tr_sigma_c = float(np.sum(xc_centered * xc_centered))
    gamma_c = tr_sigma_c / float(dim)
    if not (math.isfinite(gamma_c) and gamma_c > 0.0):
        raise ValueError(f"non-positive clean trace floor gamma_C={gamma_c}")

    # Thin SVD of `xc_centered` (`N_c x D`) gives exact closed-form `(Sigma_C + gamma_C I)^{-1/2}`:
    _, sv_c, vt_c = np.linalg.svd(xc_centered, full_matrices=False)
    shrink_c = 1.0 - np.sqrt(gamma_c / (sv_c * sv_c + gamma_c))  # in [0, 1)

    # 2. Matched donor-minus-wrong active differences `Delta_op in R^{N_w x D}`:
    mu_donor = np.mean(donors, axis=1)  # (N_w, D)
    delta_op = mu_donor - wrong         # (N_w, D)
    raw_total_energy = float(np.sum(delta_op * delta_op))
    if not (math.isfinite(raw_total_energy) and raw_total_energy > 0.0):
        raise ValueError("zero matched donor-minus-wrong operational energy")

    # Apply `M_C^{-1/2} = gamma_C^{-1/2} (I - V_c diag(shrink_c) V_c^T)` on the right:
    proj_vc = delta_op @ vt_c.T
    delta_whitened = (delta_op - (proj_vc * shrink_c[None, :]) @ vt_c) / math.sqrt(gamma_c)
    whitened_total_energy = float(np.sum(delta_whitened * delta_whitened))
    if not (math.isfinite(whitened_total_energy) and whitened_total_energy > 0.0):
        raise ValueError("degenerate clean-whitened operational difference matrix")

    k_max = min(int(rank_op), n_w, dim)
    _, sv_op, vt_op = np.linalg.svd(delta_whitened, full_matrices=False)
    keep = [i for i in range(min(k_max, len(sv_op))) if sv_op[i] > 1e-12]
    if not keep:
        raise ValueError("rank-zero clean-whitened operational subspace")
    # Generalized Rayleigh pullback `u = M_C^{-1/2} v_whitened` maximizing `||Delta_op u||^2 / (u^T M_C u)` (`c2`):
    v_whitened = vt_op[keep]  # (k_eff, D)
    proj_v_vc = v_whitened @ vt_c.T
    u_raw = ((v_whitened - (proj_v_vc * shrink_c[None, :]) @ vt_c) / math.sqrt(gamma_c)).T  # (D, k_eff)
    u_op, _ = np.linalg.qr(u_raw, mode="reduced")
    k_eff = u_op.shape[1]

    # Deterministic orientation: align each column positively with mean operational difference:
    mean_delta = np.mean(delta_op, axis=0)
    for col_j in range(k_eff):
        dot_mean = float(np.dot(mean_delta, u_op[:, col_j]))
        if dot_mean < -1e-15 or (abs(dot_mean) <= 1e-15 and float(np.sum(u_op[:, col_j])) < 0.0):
            u_op[:, col_j] *= -1.0

    # 3. Exact unbiased `k_eff`-dimensional matched-donor Clean LOO variance (`Lean e2` + `Theorem c2`):
    loo_factor = (float(n_c) / float(n_c - 1)) ** 2
    donors_op = np.einsum("wcd,dk->wck", donors, u_op)  # (N_w, N_c, k_eff)
    mu_donor_op = np.mean(donors_op, axis=1)             # (N_w, k_eff)
    wrong_op = wrong @ u_op                              # (N_w, k_eff)

    per_item_loo_var = loo_factor * np.mean(
        np.sum((donors_op - mu_donor_op[:, None, :]) ** 2, axis=-1),
        axis=1,
    )  # (N_w,)
    op_sub_loo_var = float(np.mean(per_item_loo_var))
    if not (math.isfinite(op_sub_loo_var) and op_sub_loo_var > 0.0):
        raise ValueError(f"non-positive multi-rank operational LOO variance: {op_sub_loo_var}")
    r_op_sub_loo = math.sqrt(op_sub_loo_var)

    raw_captured = float(np.sum((delta_op @ u_op) ** 2)) / raw_total_energy
    whitened_captured = float(np.sum(sv_op[keep] ** 2)) / whitened_total_energy

    return dict(
        u_op_basis=u_op,
        rank_op=int(k_eff),
        gamma_clean=gamma_c,
        op_subspace_loo_var=op_sub_loo_var,
        r_op_subspace_loo=r_op_sub_loo,
        mu_donor_op=mu_donor_op,
        wrong_orig_op=wrong_op,
        raw_energy_captured_frac=raw_captured,
        whitened_energy_captured_frac=whitened_captured,
        singular_values_whitened=sv_op[keep].tolist(),
    )


def subspace_affinity_metrics(basis_a: np.ndarray, basis_b: np.ndarray) -> dict[str, Any]:
    """Principal-angle cosine spectrum & chordal RMS affinity between two subspaces."""
    pcos = ohub.subspace_principal_cosines(basis_a, basis_b)
    if len(pcos) == 0:
        return dict(
            principal_cosines=[],
            max_principal_cos=0.0,
            mean_principal_cos=0.0,
            min_principal_cos=0.0,
            chordal_rms_cos=0.0,
        )
    return dict(
        principal_cosines=[round(float(x), 6) for x in pcos],
        max_principal_cos=round(float(np.max(pcos)), 6),
        mean_principal_cos=round(float(np.mean(pcos)), 6),
        min_principal_cos=round(float(np.min(pcos)), 6),
        chordal_rms_cos=round(math.sqrt(float(np.mean(pcos * pcos))), 6),
    )


def matched_natural_variance_objective(
    wrong_op_excess_sq: float,
    clean_op_drift_sq: float,
    op_subspace_loo_var: float,
    clean_full_drift_sq: float,
    clean_unit_loo_var: float,
    star_leak_and_pres_sq: float = 0.0,
    star_ref_var: float = 1.0,
) -> float:
    """Dimensionless natural-variance objective (`Theorem c3`, zero guessed hyperparameters).

    Divides each physical quantity strictly by its own Stock reference variance:
      - `wrong_op_excess_sq` and `clean_op_drift_sq` by `op_subspace_loo_var`,
      - `clean_full_drift_sq` (`mean` over `D` coords) by `clean_unit_loo_var = c_loo_sq / D`,
      - `star_leak_and_pres_sq` by `star_ref_var` (when `star_leak_and_pres_sq > 0` or stars present).
    """
    hub.finite(
        wrong_op_excess_sq,
        clean_op_drift_sq,
        op_subspace_loo_var,
        clean_full_drift_sq,
        clean_unit_loo_var,
        star_leak_and_pres_sq,
        star_ref_var,
    )
    if not (op_subspace_loo_var > 0.0 and clean_unit_loo_var > 0.0 and star_ref_var > 0.0):
        raise ValueError("all natural reference variances must be strictly positive")
    if wrong_op_excess_sq < 0.0 or clean_op_drift_sq < 0.0 or clean_full_drift_sq < 0.0 or star_leak_and_pres_sq < 0.0:
        raise ValueError("squared excess/drift terms must be non-negative")
    return float(
        (wrong_op_excess_sq / op_subspace_loo_var)
        + (clean_op_drift_sq / op_subspace_loo_var)
        + (clean_full_drift_sq / clean_unit_loo_var)
        + (star_leak_and_pres_sq / star_ref_var)
    )


def merge_orthogonal_locked_bases(
    bases: Sequence[np.ndarray],
    dim: int,
    orth_tol: float = 1e-8,
) -> np.ndarray:
    """Construct exact orthonormal direct-sum locking basis `U_{1..M-1} = [U_1, ..., U_{M-1}]` (`c4`).

    Verifies pairwise orthogonality (`max principal cosine <= orth_tol`) across all non-empty prior
    domain bases before orthonormalizing `[U_1, ..., U_{M-1}]` via reduced QR.
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
    clean_bases: list[np.ndarray] = []
    for b in bases:
        arr = np.asarray(b, dtype=np.float64)
        hub.finite(arr)
        if arr.ndim != 2 or arr.shape[0] != dim:
            raise ValueError(f"invalid basis shape {arr.shape} for head dim={dim}")
        if arr.shape[1] > 0:
            q_b, _ = np.linalg.qr(arr, mode="reduced")
            clean_bases.append(q_b)

    if not clean_bases:
        return np.zeros((dim, 0), dtype=np.float64)

    for i in range(len(clean_bases)):
        for j in range(i + 1, len(clean_bases)):
            pcos = ohub.subspace_principal_cosines(clean_bases[i], clean_bases[j])
            mx = float(np.max(pcos)) if len(pcos) else 0.0
            if mx > orth_tol:
                raise ValueError(
                    f"prior domain bases {i} and {j} are not orthogonal: max principal cosine {mx} > {orth_tol}"
                )

    stacked = np.concatenate(clean_bases, axis=1)
    if stacked.shape[1] > dim:
        raise ValueError(f"combined locked rank {stacked.shape[1]} exceeds head dim {dim}")
    q_all, r_all = np.linalg.qr(stacked, mode="reduced")
    if np.any(np.abs(np.diag(r_all)) <= 1e-10):
        raise ValueError("rank-deficient direct-sum locked basis")
    return q_all


def three_domain_tower_diagnostics(
    d1_plans: Sequence[hub.RotationPlan],
    d2_step_plans: Sequence[hub.RotationPlan],
    d3_step_plans: Sequence[hub.RotationPlan],
    architecture: hub.ArchitectureSpec,
    d1_bits: Mapping[str, np.ndarray],
    d12_bits: Mapping[str, np.ndarray],
    d123_bits: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Audit 3-domain active-subspace pairwise orthogonality, abelian commutation, & BF16 preservation (`c4..c7`)."""
    hub_blocks = architecture.hub()
    m1 = {(p.layer, p.head): p for p in d1_plans}
    m2 = {(p.layer, p.head): p for p in d2_step_plans}
    m3 = {(p.layer, p.head): p for p in d3_step_plans}
    if set(m1.keys()) != set(m2.keys()) or set(m1.keys()) != set(m3.keys()):
        raise ValueError("mismatched (layer, head) keys across 3-domain plans")

    pcos_12_by_l: dict[str, list[float]] = {str(l): [] for l in sorted(hub_blocks)}
    pcos_13_by_l: dict[str, list[float]] = {str(l): [] for l in sorted(hub_blocks)}
    pcos_23_by_l: dict[str, list[float]] = {str(l): [] for l in sorted(hub_blocks)}
    free_before_d3_by_l: dict[str, list[int]] = {str(l): [] for l in sorted(hub_blocks)}
    free_after_d3_by_l: dict[str, list[int]] = {str(l): [] for l in sorted(hub_blocks)}

    comm_12, comm_13, comm_23, order_inv_errs = [], [], [], []
    pre_bf16_r2_on_u1, pre_bf16_r3_on_u1, pre_bf16_r3_on_u2 = [], [], []
    post_bf16_u1_after_d3_pct, post_bf16_u2_after_d3_pct = [], []

    f1 = {k: from_bf16(v).astype(np.float64) for k, v in d1_bits.items()}
    f12 = {k: from_bf16(v).astype(np.float64) for k, v in d12_bits.items()}
    f123 = {k: from_bf16(v).astype(np.float64) for k, v in d123_bits.items()}

    for (l, h) in sorted(m1.keys()):
        r1 = m1[(l, h)].rotation
        r2 = m2[(l, h)].rotation
        r3 = m3[(l, h)].rotation
        d_h = hub_blocks[l].d

        u1 = ohub.active_rotation_basis(r1)
        u2 = ohub.active_rotation_basis(r2)
        u3 = ohub.active_rotation_basis(r3)

        c12 = ohub.subspace_principal_cosines(u1, u2)
        c13 = ohub.subspace_principal_cosines(u1, u3)
        c23 = ohub.subspace_principal_cosines(u2, u3)
        pcos_12_by_l[str(l)].append(float(np.max(c12)) if len(c12) else 0.0)
        pcos_13_by_l[str(l)].append(float(np.max(c13)) if len(c13) else 0.0)
        pcos_23_by_l[str(l)].append(float(np.max(c23)) if len(c23) else 0.0)

        free_before_d3_by_l[str(l)].append(int(d_h - (u1.shape[1] + u2.shape[1])))
        free_after_d3_by_l[str(l)].append(int(d_h - (u1.shape[1] + u2.shape[1] + u3.shape[1])))

        comm_12.append(float(np.linalg.norm(r2 @ r1 - r1 @ r2)))
        comm_13.append(float(np.linalg.norm(r3 @ r1 - r1 @ r3)))
        comm_23.append(float(np.linalg.norm(r3 @ r2 - r2 @ r3)))

        t_321 = r3 @ r2 @ r1
        t_123 = r1 @ r2 @ r3
        t_231 = r2 @ r3 @ r1
        order_inv_errs.append(max(float(np.linalg.norm(t_321 - t_123)), float(np.linalg.norm(t_321 - t_231))))

        tname = f"blk.{l}.attn_q.weight"
        sl = slice(h * d_h, (h + 1) * d_h)
        if u1.shape[1] > 0:
            pre_bf16_r2_on_u1.append(float(np.linalg.norm(r2 @ u1 - u1)))
            pre_bf16_r3_on_u1.append(float(np.linalg.norm(r3 @ u1 - u1)))
            w1_p = u1.T @ f1[tname][sl]
            w123_p1 = u1.T @ f123[tname][sl]
            post_bf16_u1_after_d3_pct.append(
                100.0 * float(np.linalg.norm(w123_p1 - w1_p)) / max(float(np.linalg.norm(w1_p)), 1e-12)
            )
        if u2.shape[1] > 0:
            pre_bf16_r3_on_u2.append(float(np.linalg.norm(r3 @ u2 - u2)))
            w12_p2 = u2.T @ f12[tname][sl]
            w123_p2 = u2.T @ f123[tname][sl]
            post_bf16_u2_after_d3_pct.append(
                100.0 * float(np.linalg.norm(w123_p2 - w12_p2)) / max(float(np.linalg.norm(w12_p2)), 1e-12)
            )

    max_12 = float(max((max(v) for v in pcos_12_by_l.values() if v), default=0.0))
    max_13 = float(max((max(v) for v in pcos_13_by_l.values() if v), default=0.0))
    max_23 = float(max((max(v) for v in pcos_23_by_l.values() if v), default=0.0))

    return dict(
        max_principal_cos_12=round(max_12, 6),
        max_principal_cos_13=round(max_13, 6),
        max_principal_cos_23=round(max_23, 6),
        global_max_pairwise_principal_cos=round(max(max_12, max_13, max_23), 6),
        mean_principal_cos_13_by_layer={k: round(float(np.mean(v)), 6) for k, v in pcos_13_by_l.items()},
        mean_principal_cos_23_by_layer={k: round(float(np.mean(v)), 6) for k, v in pcos_23_by_l.items()},
        max_commutator_12_fro=float(max(comm_12, default=0.0)),
        max_commutator_13_fro=float(max(comm_13, default=0.0)),
        max_commutator_23_fro=float(max(comm_23, default=0.0)),
        global_max_pairwise_commutator_fro=float(max(comm_12 + comm_13 + comm_23, default=0.0)),
        max_three_way_order_invariance_fro=float(max(order_inv_errs, default=0.0)),
        max_pre_bf16_r2_on_u1_drift=float(max(pre_bf16_r2_on_u1, default=0.0)),
        max_pre_bf16_r3_on_u1_drift=float(max(pre_bf16_r3_on_u1, default=0.0)),
        max_pre_bf16_r3_on_u2_drift=float(max(pre_bf16_r3_on_u2, default=0.0)),
        mean_post_bf16_u1_overwrite_after_d3_pct=round(
            float(np.mean(post_bf16_u1_after_d3_pct)) if post_bf16_u1_after_d3_pct else 0.0, 4
        ),
        max_post_bf16_u1_overwrite_after_d3_pct=round(float(max(post_bf16_u1_after_d3_pct, default=0.0)), 4),
        mean_post_bf16_u2_overwrite_after_d3_pct=round(
            float(np.mean(post_bf16_u2_after_d3_pct)) if post_bf16_u2_after_d3_pct else 0.0, 4
        ),
        max_post_bf16_u2_overwrite_after_d3_pct=round(float(max(post_bf16_u2_after_d3_pct, default=0.0)), 4),
        min_free_complement_dim_before_d3_by_layer={k: int(min(v)) for k, v in free_before_d3_by_l.items()},
        min_free_complement_dim_after_d3_by_layer={k: int(min(v)) for k, v in free_after_d3_by_l.items()},
    )
