"""Pure-computation Same-History-Damped Multi-Rank Operational Subspace, Exact Pythagorean
3-Domain `SO(d_h)` Tower Audit, and Shared Relational Eigenplane Diagnostics on Gemma 4 E2B
`Hub-3` (`postbank-rotational-hub/4`).

Implements the exact operators formalized in
`spec/lean/SameHistoryDampedMultiRankAndRelationalTower.lean` (`Theorems d1..d7`, `0 sorry`, `0 import`):
  1. Same-History-Damped Multi-Rank Operational Objective (`Theorems d1, d2`):
     Resolves Phase VI-C `R1c`'s `136.4x` (Physics) and `638.1x` (DNA) cross-wording vs. same-history
     clean-drift denominator mismatch by normalizing operational wrong excess and operational clean
     drift by `V_op_LOO` (`op_subspace_loo_var`), while normalizing BOTH full-sequence same-history
     clean trajectory drift (`clean_drift_sq` on identical tokens) AND Four-Mate equivariance drift
     by same-history reference variance `same_history_ref_var` (`star_ref_var` / `dna_star_ref_var`).
  2. Variance Inflation Audit (`Theorem d1`):
     Quantifies `V_cross / V_same`, `V_wording = V_cross - V_same`, and the exact under-penalization
     gap `d_same * (V_cross - V_same) / (V_same * V_cross)` between same-history and cross-wording
     normalization.
  3. Exact `d`-Dimensional 3-Domain Orthogonal-Complement Pythagorean Drift Audit (`Theorem d3`):
     Verifies across all 24 mixed-width `Hub-3` heads (`{256, 512, 256}`) that pairwise-orthogonal
     active subspaces `U_1 ⊥ U_2 ⊥ U_3` linearize the nonlinear product displacement
     `(R_3 R_2 R_1 - I) == (R_1 - I) + (R_2 - I) + (R_3 - I)` with zero cross-terms and obey the
     exact Pythagorean drift law `||R_3 R_2 R_1 - I||_F^2 == ||R_1 - I||_F^2 + ||R_2 - I||_F^2 + ||R_3 - I||_F^2`.
  4. Shared Relational Eigenplane & KAR-Nullspace Cross-Domain Audit (`Theorems d4, d5`):
     Measures per-layer and global active-subspace principal-angle spectra across `Physics`, `Symbolic`,
     standalone `DNA`, and zero-Physics-answer `DNA + KAR` rotations on `Hub-3`.

Zero GGUF vocabulary vectors, zero token decoding, zero answer-text parsing, zero DTW, zero arbitrary
pass caps, and zero protection veto gates (`purity_guard.py --strict` passes with 0 violations).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.weight_edit import postbank_multirank_tower_hub as mhub
from pipeline.weight_edit import postbank_orthocomp_hub as ohub
from pipeline.weight_edit import postbank_receiver_hub as hub


def same_history_multirank_operational_objective(
    wrong_op_excess_sq: float,
    clean_op_drift_sq: float,
    op_subspace_loo_var: float,
    clean_full_drift_sq: float,
    same_history_ref_var: float,
    star_leak_and_pres_sq: float = 0.0,
    star_ref_var: float | None = None,
) -> float:
    """Dimensionless same-history-damped multi-rank operational objective (`Theorems d1, d2`).

    Normalizes:
      - `wrong_op_excess_sq` and `clean_op_drift_sq` by `op_subspace_loo_var` (`V_op_LOO`),
      - full-sequence identical-token `clean_full_drift_sq` by `same_history_ref_var` (`V_same`),
      - `star_leak_and_pres_sq` by `star_ref_var` (defaults to `same_history_ref_var`).
    """
    s_var = same_history_ref_var if star_ref_var is None else star_ref_var
    hub.finite(
        wrong_op_excess_sq,
        clean_op_drift_sq,
        op_subspace_loo_var,
        clean_full_drift_sq,
        same_history_ref_var,
        star_leak_and_pres_sq,
        s_var,
    )
    if not (op_subspace_loo_var > 0.0 and same_history_ref_var > 0.0 and s_var > 0.0):
        raise ValueError("all reference variances must be strictly positive")
    if (
        wrong_op_excess_sq < 0.0
        or clean_op_drift_sq < 0.0
        or clean_full_drift_sq < 0.0
        or star_leak_and_pres_sq < 0.0
    ):
        raise ValueError("squared excess and drift terms must be non-negative")
    return float(
        (wrong_op_excess_sq / op_subspace_loo_var)
        + (clean_op_drift_sq / op_subspace_loo_var)
        + (clean_full_drift_sq / same_history_ref_var)
        + (star_leak_and_pres_sq / s_var)
    )


def variance_inflation_audit(
    clean_full_drift_sq: float,
    clean_unit_loo_var: float,
    same_history_ref_var: float,
) -> dict[str, float]:
    """Quantify cross-wording vs. same-history variance ratio & under-penalization gap (`Theorem d1`)."""
    hub.finite(clean_full_drift_sq, clean_unit_loo_var, same_history_ref_var)
    if not (clean_unit_loo_var > 0.0 and same_history_ref_var > 0.0):
        raise ValueError("variances must be strictly positive")
    if clean_full_drift_sq < 0.0:
        raise ValueError("clean_full_drift_sq must be non-negative")
    v_wording = clean_unit_loo_var - same_history_ref_var
    same_pen = clean_full_drift_sq / same_history_ref_var
    cross_pen = clean_full_drift_sq / clean_unit_loo_var
    gap = same_pen - cross_pen
    closed_form_gap = (clean_full_drift_sq * v_wording) / (same_history_ref_var * clean_unit_loo_var)
    return dict(
        cross_over_same_variance_ratio=float(clean_unit_loo_var / same_history_ref_var),
        wording_minus_same_variance=float(v_wording),
        same_history_drift_penalty=float(same_pen),
        cross_wording_drift_penalty=float(cross_pen),
        under_penalization_gap=float(gap),
        closed_form_identity_abs_err=float(abs(gap - closed_form_gap)),
    )


def pythagorean_tower_drift_audit(
    d1_plans: Sequence[hub.RotationPlan],
    d2_step_plans: Sequence[hub.RotationPlan],
    d3_step_plans: Sequence[hub.RotationPlan],
    architecture: hub.ArchitectureSpec,
    probe_queries: Mapping[tuple[int, int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Audit exact linearization & Pythagorean drift decomposition of a 3-domain `SO(d_h)` tower (`d3`)."""
    hub_blocks = architecture.hub()
    m1 = {(p.layer, p.head): p for p in d1_plans}
    m2 = {(p.layer, p.head): p for p in d2_step_plans}
    m3 = {(p.layer, p.head): p for p in d3_step_plans}
    if set(m1.keys()) != set(m2.keys()) or set(m1.keys()) != set(m3.keys()):
        raise ValueError("mismatched (layer, head) keys across 3-domain plans")

    lin_cross_errs: list[float] = []
    pyth_fro_errs: list[float] = []
    probe_pyth_rel_errs: list[float] = []
    d1_fro_sq = 0.0
    d2_fro_sq = 0.0
    d3_fro_sq = 0.0
    tower_fro_sq = 0.0

    for key in sorted(m1.keys()):
        l, _ = key
        d_h = hub_blocks[l].d
        eye = np.eye(d_h, dtype=np.float64)
        r1 = np.asarray(m1[key].rotation, dtype=np.float64)
        r2 = np.asarray(m2[key].rotation, dtype=np.float64)
        r3 = np.asarray(m3[key].rotation, dtype=np.float64)
        hub.finite(r1, r2, r3)

        dr1 = r1 - eye
        dr2 = r2 - eye
        dr3 = r3 - eye
        dr_tower = (r3 @ r2 @ r1) - eye

        lin_err = float(np.linalg.norm(dr_tower - (dr1 + dr2 + dr3)))
        lin_cross_errs.append(lin_err)

        s1 = float(np.sum(dr1 * dr1))
        s2 = float(np.sum(dr2 * dr2))
        s3 = float(np.sum(dr3 * dr3))
        st = float(np.sum(dr_tower * dr_tower))
        pyth_fro_errs.append(abs(st - (s1 + s2 + s3)))

        d1_fro_sq += s1
        d2_fro_sq += s2
        d3_fro_sq += s3
        tower_fro_sq += st

        if probe_queries is not None and key in probe_queries:
            q_arr = np.asarray(probe_queries[key], dtype=np.float64)
            hub.finite(q_arr)
            if q_arr.ndim == 1:
                q_arr = q_arr[None, :]
            if q_arr.shape[-1] != d_h:
                raise ValueError(f"probe query width {q_arr.shape[-1]} != head dim {d_h} at {key}")
            q_d1 = float(np.sum((q_arr @ dr1.T) ** 2))
            q_d2 = float(np.sum((q_arr @ dr2.T) ** 2))
            q_d3 = float(np.sum((q_arr @ dr3.T) ** 2))
            q_dt = float(np.sum((q_arr @ dr_tower.T) ** 2))
            denom = max(q_dt, q_d1 + q_d2 + q_d3, 1e-12)
            probe_pyth_rel_errs.append(abs(q_dt - (q_d1 + q_d2 + q_d3)) / denom)

    sum_parts = d1_fro_sq + d2_fro_sq + d3_fro_sq
    out: dict[str, Any] = dict(
        heads_audited=len(m1),
        max_linearization_cross_term_fro=float(max(lin_cross_errs)) if lin_cross_errs else 0.0,
        max_pythagorean_fro_sq_abs_err=float(max(pyth_fro_errs)) if pyth_fro_errs else 0.0,
        d1_fro_sq_total=round(d1_fro_sq, 6),
        d2_fro_sq_total=round(d2_fro_sq, 6),
        d3_fro_sq_total=round(d3_fro_sq, 6),
        sum_domain_fro_sq_total=round(sum_parts, 6),
        tower_fro_sq_total=round(tower_fro_sq, 6),
        tower_over_d1_fro_sq_ratio=round(tower_fro_sq / max(d1_fro_sq, 1e-12), 6),
    )
    if probe_pyth_rel_errs:
        out["max_probe_query_pythagorean_rel_err"] = float(max(probe_pyth_rel_errs))
    return out


def shared_relational_eigenplane_audit(
    phys_plans: Sequence[hub.RotationPlan],
    sym_step_plans: Sequence[hub.RotationPlan],
    dna_plans: Sequence[hub.RotationPlan],
    dna_kar_plans: Sequence[hub.RotationPlan],
    architecture: hub.ArchitectureSpec,
) -> dict[str, Any]:
    """Audit cross-domain active query subspace principal cosines on `Hub-3` (`Theorems d4, d5`)."""
    hub_blocks = architecture.hub()
    mp = {(p.layer, p.head): p for p in phys_plans}
    ms = {(p.layer, p.head): p for p in sym_step_plans}
    md = {(p.layer, p.head): p for p in dna_plans}
    mk = {(p.layer, p.head): p for p in dna_kar_plans}
    if set(mp.keys()) != set(ms.keys()) or set(mp.keys()) != set(md.keys()) or set(mp.keys()) != set(mk.keys()):
        raise ValueError("mismatched (layer, head) keys across relational plans")

    pairs = {
        "phys_vs_dna": (mp, md),
        "sym_vs_dna": (ms, md),
        "phys_vs_dna_kar": (mp, mk),
        "sym_vs_dna_kar": (ms, mk),
        "dna_vs_dna_kar": (md, mk),
    }
    summary: dict[str, Any] = {}
    for pname, (ma, mb) in pairs.items():
        by_layer_max: dict[str, list[float]] = {str(l): [] for l in sorted(hub_blocks)}
        by_layer_chordal: dict[str, list[float]] = {str(l): [] for l in sorted(hub_blocks)}
        all_max: list[float] = []
        for key in sorted(mp.keys()):
            l, _ = key
            ua = ohub.active_rotation_basis(ma[key].rotation)
            ub = ohub.active_rotation_basis(mb[key].rotation)
            aff = mhub.subspace_affinity_metrics(ua, ub)
            by_layer_max[str(l)].append(float(aff["max_principal_cos"]))
            by_layer_chordal[str(l)].append(float(aff["chordal_rms_cos"]))
            all_max.append(float(aff["max_principal_cos"]))
        summary[pname] = dict(
            global_max_principal_cos=round(float(max(all_max)) if all_max else 0.0, 6),
            mean_max_principal_cos_by_layer={
                k: round(float(np.mean(v)), 6) for k, v in by_layer_max.items()
            },
            mean_chordal_rms_cos_by_layer={
                k: round(float(np.mean(v)), 6) for k, v in by_layer_chordal.items()
            },
        )
    return summary
