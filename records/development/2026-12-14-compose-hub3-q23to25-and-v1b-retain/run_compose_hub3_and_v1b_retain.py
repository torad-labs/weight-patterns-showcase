#!/usr/bin/env python3
"""Front A — Composing `V1b Retain` Soft Blocker Removal (`18..26 W_O`) with the
`3`-Matrix Capability Receiver Hub (`Q23..25`) & Symmetric Dual Four-Mate (`R + A`) Equivariance
(`Arms C1a, C1b, C2, C3`, December 14, 2026).

Grounded in `spec/lean/ComposeHub3AndRetainUnblocking.lean` (`Theorems w1–w4`, `0 sorry`):
  1. `Theorem w1`: Both `18..26 W_O` (`l >= 18`) and `20..26 / 23..25 W_Q` (`l >= 20`) lie
     strictly downstream of `keys_from = 15` (`Bank 13 = blk.13`, `Bank 14 = blk.14`),
     guaranteeing exact `0.0`-ULP `Bank 13` & `Bank 14` K/V invariance across all composed arms!
  2. `Theorems w2–w3`: Unblocking `18..26 W_O` (`V1b Retain`) BEFORE re-linearizing `Q23..25`
     simultaneously reduces the wrong-trace capability deficit (`d -> d - b`) AND removes
     downstream blocker attenuation (`24a..26a`) on `Q23..25 -> L34` backprop sensitivity
     (`||g_Q(unblocked)|| vs ||g_Q(stock)||`), shrinking required `||ΔW_Q||` dose while
     retaining `(I - L_O J_O) P_O` on unobserved `V`-directions (`Theorem w4`).

Evaluates 6 arms on the exact same CloudRift US `RTX 5090` (`f50940d6`) across the 150-prompt panel:
  - `samecard_stock`
  - `samecard_armV1b_Retain` (`18..26 W_O` soft blocker removal alone)
  - `armC1a_V1bRetain_then_Hub3_Q23to25_Step1` (`V1b Retain` -> re-linearized 1-step `Q23..25`)
  - `armC1b_V1bRetain_then_Hub3_Q23to25_DualStarRA` (`V1b Retain` -> re-linearized `Q23..25 + Dual R+A`, `w_def <= 18.56` stop)
  - `armC2_V1bRetain_then_PostBank_Q20to26_DualStarRA` (`V1b Retain` -> re-linearized `Q20..26 + Dual R+A`, `w_def <= 18.56` stop)
  - `armC3_S5Hub3DualRA_then_Post20_Retain` (reversed causal order: `S5 [Q23..25 + Dual R+A]` -> post-hub `20..26 W_O Retain`)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3] if (len(_HERE.parents) > 3 and (_HERE.parents[3] / "code/signal-trace").exists()) else Path("/workspace/wp")
sys.path.insert(0, str(ROOT / "code/signal-trace"))

V_PREV_DIR = (
    ROOT / "records/development/2026-12-14-v-subspace-unblocking-and-coupling"
    if (ROOT / "records/development/2026-12-14-v-subspace-unblocking-and-coupling").exists()
    else Path("/workspace/v_prev")
)
Q_PREV_DIR = (
    ROOT / "records/development/2026-12-14-postbank-q20to26-r-anchor"
    if (ROOT / "records/development/2026-12-14-postbank-q20to26-r-anchor").exists()
    else Path("/workspace/q_prev")
)
S_PREV_DIR = (
    ROOT / "records/development/2026-12-14-dual-four-mate-and-hub3"
    if (ROOT / "records/development/2026-12-14-dual-four-mate-and-hub3").exists()
    else Path("/workspace/s_prev")
)
sys.path.insert(0, str(V_PREV_DIR))
sys.path.insert(0, str(Q_PREV_DIR))
sys.path.insert(0, str(S_PREV_DIR))

from pipeline.weight_edit import gemma4_trace_graph as g4  # noqa: E402
import run_v_subspace_unblocking_and_coupling as vbase  # noqa: E402
import run_postbank_q20to26_r_anchor as qbase  # noqa: E402
import run_dual_four_mate_and_hub3 as sbase  # noqa: E402

POST_BANK_7_LAYERS = (20, 21, 22, 23, 24, 25, 26)
HUB_3_LAYERS = (23, 24, 25)


def measure_hub_query_backprop_gain(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    override_gpu: dict[str, torch.Tensor] | None,
    layers: tuple[int, ...] = HUB_3_LAYERS,
) -> dict[str, float]:
    """Direct empirical check of Theorem `w3`: measure mean `||g_Q(l)||_2` across the 15 Half-0
    Wrong pre-descent sites before (`override_gpu=None`) vs after `V1b Retain` unblocking."""
    norms_by_l: dict[int, list[float]] = {l: [] for l in layers}
    for st in half0_sites:
        if st["correct"]:
            continue
        m = fit_members[st["member_idx"]]
        seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        tr = vbase.trace_full_circuit_backprop(
            model, seq, st["pos_descent"], u_cap, out_norm_w, scale34,
            active_layers=layers, override=override_gpu, capture_jacobian_factors=True,
        )
        for l in layers:
            norms_by_l[l].append(float(np.linalg.norm(tr["g_q"][l])))
    return {f"L{l}_mean_gq_norm": round(float(np.mean(norms_by_l[l])), 6) for l in layers}


def run_query_gn_over_unblocked_base(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    bg8_docs: list[dict],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    base_wo_arrays: dict[str, np.ndarray],
    active_layers: tuple[int, ...],
    star_templates: list[dict[str, Any]],
    *,
    use_dual_star_ra: bool,
    max_gn_steps: int = 4,
    arm_tag: str = "C_arm",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Solve `W_Q` Gauss-Newton (`active_layers`) directly on top of the `V1b Retain`-unblocked
    circuit (`base_wo_arrays` on `18..26 W_O`), evaluated against the immutable Stock Half-0
    yardstick (`clean_natural_var = 18.56279`). Returns `(step1_composed, final_composed, meta)`."""
    active_specs = [(f"blk.{l}.attn_q.weight", "wq", l) for l in active_layers]
    (
        mu_clean_stock, clean_natural_var, stock_wrong_def_sq,
        clean_stock_vals, wrong_stock_vals, fric_stock_vals,
        ke_stock_vecs, req_stock_vecs,
    ) = qbase.build_stock_half0_references(model, fit_members, half0_sites, u_cap, out_norm_w, scale34)

    star_r_pairs: list[tuple[list[int], list[int], list[int], torch.Tensor]] = []
    star_a_pairs: list[tuple[list[int], list[int], list[int], torch.Tensor]] = []
    with torch.no_grad():
        for st in star_templates:
            t00r, t10r, t01r = st["00_R"], st["10_R"], st["01_R"]
            z00r = vbase.forward_terminal_normed_multi(model, t00r, [len(t00r) - 1], out_norm_w, scale34, None)[0]
            z01r = vbase.forward_terminal_normed_multi(model, t01r, [len(t01r) - 1], out_norm_w, scale34, None)[0]
            star_r_pairs.append((t00r, t10r, t01r, (z01r - z00r).detach().clone()))

            t00a, t10a, t01a = st["00_A"], st["10_A"], st["01_A"]
            z00a = vbase.forward_terminal_normed_multi(model, t00a, [len(t00a) - 1], out_norm_w, scale34, None)[0]
            z10a = vbase.forward_terminal_normed_multi(model, t10a, [len(t10a) - 1], out_norm_w, scale34, None)[0]
            star_a_pairs.append((t00a, t10a, t01a, (z10a - z00a).detach().clone()))

    # Initialize `cur_arrays` with `V1b Retain` `W_O` tensors + Stock `W_Q` tensors:
    cur_arrays: dict[str, np.ndarray] = {k: v.copy() for k, v in base_wo_arrays.items()}
    for tname, _, _ in active_specs:
        cur_arrays[tname] = model.w(tname).detach().cpu().numpy().astype(np.float32).copy()

    def _to_gpu_ovr(arrs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in arrs.items()}

    cur_eval = sbase.evaluate_half0_objective_dual_ra(
        model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
        mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
        _to_gpu_ovr(cur_arrays),
        include_r_in_joint_obj=False,
        star_r_pairs=star_r_pairs,
        star_a_pairs=star_a_pairs,
        include_dual_star_in_joint_obj=use_dual_star_ra,
    )
    cur_obj = cur_eval["joint_obj"]
    step1_arrays: dict[str, np.ndarray] | None = None
    scales = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    step_logs: list[dict[str, Any]] = []
    stop_reason = "converged"
    stock_q_np = {tname: model.w(tname).detach().cpu().numpy().astype(np.float64) for tname, _, _ in active_specs}

    for step_idx in range(1, max_gn_steps + 1):
        ovr = _to_gpu_ovr(cur_arrays)
        cov_no_r, _, _, _ = qbase.accumulate_covariances_with_and_without_r(
            model, fit_members, half0_sites, bg8_docs, layers=active_layers, override=ovr
        )
        cov_pres = cov_no_r

        wrong_traces: list[dict[str, Any]] = []
        for st in half0_sites:
            if st["correct"]:
                continue
            m = fit_members[st["member_idx"]]
            seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            tr = vbase.trace_full_circuit_backprop(
                model, seq, st["pos_descent"], u_cap, out_norm_w, scale34,
                active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
            )
            wrong_traces.append(tr)

        deficits = np.array([max(0.0, mu_clean_stock - tr["m_comp"]) for tr in wrong_traces], dtype=np.float64)

        if not use_dual_star_ra:
            deltas_unit, cv_meta = vbase.solve_block_jacobi_woodbury_step(
                wrong_traces, deficits, cov_pres, active_specs
            )
        else:
            star_r_rows: list[dict[str, Any]] = []
            star_r_targets: list[float] = []
            star_a_rows: list[dict[str, Any]] = []
            star_a_targets: list[float] = []
            star_folds: list[int] = []

            for st in star_templates:
                t00r, t10r = st["00_R"], st["10_R"]
                with torch.no_grad():
                    z00r = vbase.forward_terminal_normed_multi(model, t00r, [len(t00r) - 1], out_norm_w, scale34, ovr)[0]
                    z10r = vbase.forward_terminal_normed_multi(model, t10r, [len(t10r) - 1], out_norm_w, scale34, ovr)[0]
                    dr = (z10r - z00r).detach()
                    dr_norm = float(torch.linalg.vector_norm(dr).item())
                    u_r = (dr / max(dr_norm, 1e-12)).detach()
                tr10r = vbase.trace_full_circuit_backprop(
                    model, t10r, len(t10r) - 1, u_r, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                tr00r = vbase.trace_full_circuit_backprop(
                    model, t00r, len(t00r) - 1, u_r, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                star_r_rows.append(dict(tr10=tr10r, tr00=tr00r))
                star_r_targets.append(-dr_norm)

                t00a, t01a = st["00_A"], st["01_A"]
                with torch.no_grad():
                    z00a = vbase.forward_terminal_normed_multi(model, t00a, [len(t00a) - 1], out_norm_w, scale34, ovr)[0]
                    z01a = vbase.forward_terminal_normed_multi(model, t01a, [len(t01a) - 1], out_norm_w, scale34, ovr)[0]
                    da = (z01a - z00a).detach()
                    da_norm = float(torch.linalg.vector_norm(da).item())
                    u_a = (da / max(da_norm, 1e-12)).detach()
                tr01a = vbase.trace_full_circuit_backprop(
                    model, t01a, len(t01a) - 1, u_a, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                tr00a = vbase.trace_full_circuit_backprop(
                    model, t00a, len(t00a) - 1, u_a, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                star_a_rows.append(dict(tr01=tr01a, tr00=tr00a))
                star_a_targets.append(-da_norm)
                star_folds.append(int(st["fold"]))

            deltas_unit, cv_meta = sbase.solve_coupled_3task_dual_star_ra_woodbury(
                wrong_traces,
                deficits,
                star_r_rows,
                np.array(star_r_targets, dtype=np.float64),
                star_a_rows,
                np.array(star_a_targets, dtype=np.float64),
                np.array(star_folds, dtype=np.int64),
                cov_pres,
                active_specs,
            )

        best_step_obj = cur_obj
        best_sc = 0.0
        best_cand = cur_arrays
        best_trial_eval = cur_eval
        trials = []

        for sc in scales:
            cand = dict(cur_arrays)
            rel_norms = []
            for tname, dw in deltas_unit.items():
                w_f32 = (cur_arrays[tname].astype(np.float64) + sc * dw).astype(np.float32)
                _, dec = g4._bf16_round_u2_numpy(w_f32)
                cand[tname] = dec
                rel_norms.append(float(np.linalg.norm(dec - stock_q_np[tname]) / max(np.linalg.norm(stock_q_np[tname]), 1e-12)))
            ev = sbase.evaluate_half0_objective_dual_ra(
                model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
                mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
                _to_gpu_ovr(cand),
                include_r_in_joint_obj=False,
                star_r_pairs=star_r_pairs,
                star_a_pairs=star_a_pairs,
                include_dual_star_in_joint_obj=use_dual_star_ra,
            )
            w_flipped = sum(1 for v in ev["wrong_vals"] if v > 0.5 * (mu_clean_stock + float(np.mean(wrong_stock_vals))))
            trials.append(dict(
                scale=sc,
                cum_median_q_rel_dw_pct=round(100.0 * float(np.median(rel_norms)), 4),
                wrong_deficit_sq=round(ev["wrong_deficit_sq"], 5),
                clean_drift_sq=round(ev["clean_drift_sq"], 5),
                fric_drift_sq=round(ev["fric_drift_sq"], 5),
                ke_drift_sq=round(ev["ke_drift_sq"], 5),
                req_drift_sq=round(ev["req_drift_sq"], 5),
                star_r_drop_leak_sq=round(ev["star_r_drop_leak_sq"], 5),
                star_a_rise_leak_sq=round(ev["star_a_rise_leak_sq"], 5),
                joint_obj=round(ev["joint_obj"], 5),
                wrong_mean_m_comp=round(ev["wrong_mean_m_comp"], 4),
                wrong_past_midpoint_of_15=w_flipped,
            ))
            if ev["joint_obj"] < best_step_obj:
                best_step_obj = ev["joint_obj"]
                best_sc = sc
                best_cand = cand
                best_trial_eval = ev

        improv = cur_obj - best_step_obj
        step_logs.append(dict(
            gn_step=step_idx,
            cv=cv_meta,
            selected_scale=best_sc,
            prev_joint_obj=round(cur_obj, 5),
            new_joint_obj=round(best_step_obj, 5),
            wrong_deficit_sq=round(best_trial_eval["wrong_deficit_sq"], 5),
            clean_drift_sq=round(best_trial_eval["clean_drift_sq"], 5),
            fric_drift_sq=round(best_trial_eval["fric_drift_sq"], 5),
            ke_drift_sq=round(best_trial_eval["ke_drift_sq"], 5),
            req_drift_sq=round(best_trial_eval["req_drift_sq"], 5),
            star_r_drop_leak_sq=round(best_trial_eval["star_r_drop_leak_sq"], 5),
            star_a_rise_leak_sq=round(best_trial_eval["star_a_rise_leak_sq"], 5),
            wrong_mean_m_comp=round(best_trial_eval["wrong_mean_m_comp"], 4),
            trials=trials,
        ))
        print(
            f"  [{arm_tag} GN Step {step_idx}] lam={cv_meta['best_lam']} scale={best_sc} "
            f"joint_obj: {cur_obj:.3f} -> {best_step_obj:.3f} "
            f"(w_def={best_trial_eval['wrong_deficit_sq']:.3f}, c_dr={best_trial_eval['clean_drift_sq']:.4f}, "
            f"f_dr={best_trial_eval['fric_drift_sq']:.4f}, req_dr={best_trial_eval['req_drift_sq']:.4f}, "
            f"r_leak={best_trial_eval['star_r_drop_leak_sq']:.4f}, a_leak={best_trial_eval['star_a_rise_leak_sq']:.4f}, "
            f"w_mean={best_trial_eval['wrong_mean_m_comp']:+.3f})",
            flush=True,
        )

        if best_sc > 0.0:
            cur_arrays = best_cand
            cur_obj = best_step_obj
            cur_eval = best_trial_eval

        if step_idx == 1:
            step1_arrays = {k: v.copy() for k, v in cur_arrays.items()}

        if best_sc == 0.0 or improv < 0.005 * max(stock_wrong_def_sq, 1e-6):
            stop_reason = "bf16_nonlinear_objective_converged"
            break
        if step_idx >= max_gn_steps:
            stop_reason = f"reached_explicit_step_{max_gn_steps}_dose"
            break
        if cur_eval["wrong_deficit_sq"] <= clean_natural_var:
            stop_reason = "wrong_deficit_inside_clean_natural_spread"
            break

    assert step1_arrays is not None
    return step1_arrays, cur_arrays, dict(
        arm_tag=arm_tag,
        active_q_layers=list(active_layers),
        base_wo_tensors=sorted(base_wo_arrays.keys()),
        use_dual_star_ra=use_dual_star_ra,
        stop_reason=stop_reason,
        n_steps=len(step_logs),
        steps=step_logs,
    )


def solve_post20_retain_over_s5(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    bg8_docs: list[dict],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    s5_arrays: dict[str, np.ndarray],
    star_templates: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """`Arm C3` (Reversed Causal Order — `Theorem w3` control): Start from `Arm S5`
    (`Q23..25 + Dual R+A`) FIRST, then apply simultaneous-QR `Retain` soft blocker removal
    on post-bank `20..26 W_O` (`24a, 25a, 26a` downstream datum blockers), selecting
    `(tau, scale)` on the Dual `R+A` Half-0 objective."""
    (
        mu_clean_stock, _, _,
        clean_stock_vals, _, fric_stock_vals,
        ke_stock_vecs, req_stock_vecs,
    ) = qbase.build_stock_half0_references(model, fit_members, half0_sites, u_cap, out_norm_w, scale34)

    ovr_s5 = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in s5_arrays.items()}
    _, _, head_cov_s5, _ = qbase.accumulate_covariances_with_and_without_r(
        model, fit_members, half0_sites, bg8_docs, layers=POST_BANK_7_LAYERS, override=ovr_s5
    )

    star_r_pairs, star_a_pairs = [], []
    with torch.no_grad():
        for st in star_templates:
            t00r, t10r, t01r = st["00_R"], st["10_R"], st["01_R"]
            z00r = vbase.forward_terminal_normed_multi(model, t00r, [len(t00r) - 1], out_norm_w, scale34, None)[0]
            z01r = vbase.forward_terminal_normed_multi(model, t01r, [len(t01r) - 1], out_norm_w, scale34, None)[0]
            star_r_pairs.append((t00r, t10r, t01r, (z01r - z00r).detach().clone()))
            t00a, t10a, t01a = st["00_A"], st["10_A"], st["01_A"]
            z00a = vbase.forward_terminal_normed_multi(model, t00a, [len(t00a) - 1], out_norm_w, scale34, None)[0]
            z10a = vbase.forward_terminal_normed_multi(model, t10a, [len(t10a) - 1], out_norm_w, scale34, None)[0]
            star_a_pairs.append((t00a, t10a, t01a, (z10a - z00a).detach().clone()))

    # Identify post-20 Stock datum-blocker heads (`24a, 25a, 26a`) and measure wrong `V_W` under `ovr_s5`:
    clean_st, wrong_st, fric_st = [], [], []
    wrong_s5 = []
    for site in half0_sites:
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        tr_d = vbase.trace_full_circuit_backprop(
            model, full_seq, site["pos_descent"], u_cap, out_norm_w, scale34,
            override=None, capture_jacobian_factors=False, capture_raw_head_vecs=True,
        )
        if site["correct"]:
            clean_st.append(tr_d)
        else:
            wrong_st.append(tr_d)
            tr_s5 = vbase.trace_full_circuit_backprop(
                model, full_seq, site["pos_descent"], u_cap, out_norm_w, scale34,
                override=ovr_s5, capture_jacobian_factors=False, capture_raw_head_vecs=True,
            )
            wrong_s5.append(tr_s5)
        if site["pos_friction"] is not None:
            tr_f = vbase.trace_full_circuit_backprop(
                model, full_seq, site["pos_friction"], u_cap, out_norm_w, scale34,
                override=None, capture_jacobian_factors=False, capture_raw_head_vecs=True,
            )
            fric_st.append(tr_f)

    c_h = np.mean([t["full_head_scores"] for t in clean_st], axis=0)
    w_h = np.mean([t["full_head_scores"] for t in wrong_st], axis=0)
    f_h = np.mean([t["full_head_scores"] for t in fric_st], axis=0)
    cand_heads = []
    for l in POST_BANK_7_LAYERS:
        for hi in range(model.heads):
            wd, cd, fr = float(w_h[l, hi]), float(c_h[l, hi]), float(f_h[l, hi])
            b_score = (-wd) - max(0.0, -fr)
            if wd < -0.75 and b_score > 0.75:
                cand_heads.append(dict(layer=l, head=hi, clean_full=round(cd, 4), wrong_full=round(wd, 4), fric_full=round(fr, 4), blocker_score=round(b_score, 4)))
    cand_heads.sort(key=lambda r: r["blocker_score"], reverse=True)
    chosen_heads = cand_heads[:4]

    by_l: dict[int, list[dict[str, Any]]] = {}
    for r in chosen_heads:
        by_l.setdefault(int(r["layer"]), []).append(r)

    p_prop: dict[tuple[int, int], np.ndarray] = {}
    for l, h_list in by_l.items():
        tname = f"blk.{l}.attn_output.weight"
        wo_base = model.w(tname, None).detach().cpu().numpy().astype(np.float64)
        n_hd = model.head_width(l)
        for r in h_list:
            hi = int(r["head"])
            sl = slice(hi * n_hd, (hi + 1) * n_hd)
            mu_w_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in wrong_st], axis=0)
            mu_c_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in clean_st], axis=0)
            mu_f_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in fric_st], axis=0)
            d_raw = mu_w_v - mu_c_v
            ref_cols = [v for v in (mu_c_v, mu_f_v) if float(np.linalg.norm(v)) > 1e-12]
            if ref_cols:
                q_orth, _ = np.linalg.qr(np.column_stack(ref_cols))
                d_orth = d_raw - q_orth @ (q_orth.T @ d_raw)
            else:
                d_orth = d_raw
            dn = float(np.linalg.norm(d_orth))
            if dn > 1e-12:
                u_blk = d_orth / dn
                p_prop[(l, hi)] = -np.outer(u_blk, u_blk @ wo_base[:, sl])
            else:
                p_prop[(l, hi)] = np.zeros((model.width, n_hd), dtype=np.float64)

    base_s5_eval = sbase.evaluate_half0_objective_dual_ra(
        model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
        mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
        ovr_s5, include_r_in_joint_obj=False, star_r_pairs=star_r_pairs, star_a_pairs=star_a_pairs,
        include_dual_star_in_joint_obj=True,
    )
    best_obj = float("inf")
    best_arrays = dict(s5_arrays)
    best_cfg: dict[str, Any] = {}

    for tau in (0.02, 0.05, 0.1, 0.25):
        deltas_by_l: dict[int, np.ndarray] = {}
        for l, h_list in by_l.items():
            tname = f"blk.{l}.attn_output.weight"
            wo_base = model.w(tname, None).detach().cpu().numpy().astype(np.float64)
            dw_full = np.zeros_like(wo_base)
            n_hd = model.head_width(l)
            for r in h_list:
                hi = int(r["head"])
                sl = slice(hi * n_hd, (hi + 1) * n_hd)
                p_h = p_prop[(l, hi)]
                v_w = np.stack([t["v_heads"][(l, hi)] for t in wrong_s5], axis=0)
                sig_int = head_cov_s5[(l, hi)]
                cov_w = (v_w.T @ v_w) / float(len(v_w))
                tr_w = max(float(np.trace(cov_w)) / float(n_hd), 1e-12)
                tr_int = max(float(np.trace(sig_int)) / float(n_hd), 1e-12)
                beta_h = tr_w / tr_int
                m_h = cov_w + beta_h * sig_int + (tau * tr_w) * np.eye(n_hd, dtype=np.float64)
                rhs = p_h @ (cov_w + (tau * tr_w) * np.eye(n_hd, dtype=np.float64))
                dw_full[:, sl] = np.linalg.solve(m_h.T, rhs.T).T
            deltas_by_l[l] = dw_full

        for sc in (0.25, 0.5, 0.75, 1.0):
            cand = dict(s5_arrays)
            for l, dw_l in deltas_by_l.items():
                tname = f"blk.{l}.attn_output.weight"
                w0 = model.w(tname, None).detach().cpu().numpy().astype(np.float64)
                _, dec = g4._bf16_round_u2_numpy((w0 + sc * dw_l).astype(np.float32))
                cand[tname] = dec
            ovr_c = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in cand.items()}
            ev = sbase.evaluate_half0_objective_dual_ra(
                model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
                mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
                ovr_c, include_r_in_joint_obj=False, star_r_pairs=star_r_pairs, star_a_pairs=star_a_pairs,
                include_dual_star_in_joint_obj=True,
            )
            if ev["joint_obj"] < best_obj:
                best_obj = ev["joint_obj"]
                best_arrays = cand
                best_cfg = dict(
                    tau=tau, scale=sc,
                    s5_base_joint_obj=round(base_s5_eval["joint_obj"], 5),
                    best_joint_obj=round(ev["joint_obj"], 5),
                    wrong_deficit_sq=round(ev["wrong_deficit_sq"], 5),
                    clean_drift_sq=round(ev["clean_drift_sq"], 5),
                    fric_drift_sq=round(ev["fric_drift_sq"], 5),
                    star_r_drop_leak_sq=round(ev["star_r_drop_leak_sq"], 5),
                    star_a_rise_leak_sq=round(ev["star_a_rise_leak_sq"], 5),
                    chosen_heads=chosen_heads,
                )
    print(f"  [armC3_S5Hub3DualRA_then_Post20_Retain] {best_cfg}", flush=True)
    return best_arrays, best_cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    tensors, architecture, fit_members, unseen_h1_cases, cross90_cases, ord30_cases, bg8_docs, star_doc, star_templates = sbase.load_common_manifests()
    tok_plus, tok_minus, half0_sites = qbase.find_half0_sites_with_r(fit_members)
    tok_set = {tok_plus, tok_minus}
    for m in fit_members:
        tok_set.update(int(t) for t in m["tokens"])
        tok_set.update(int(t) for t in m["recorded"])
    for bg in bg8_docs:
        tok_set.update(int(t) for t in bg["tokens"])
        tok_set.update(int(t) for t in bg["recorded"])
    for s in star_doc["sequences"]:
        tok_set.update(int(t) for t in s["tokens"])

    print("[Step 1/4] Loading Stock Gemma 4 E2B BF16 & pre-solved V1b Retain / S5 checkpoints...", flush=True)
    model = g4.Gemma4TraceModel(vbase.ORIGINAL_MODEL, tensors, architecture, sorted(tok_set), device="cuda", resident_on_device=True)
    out_norm_arr = g4._decode_gguf_tensor(model.model_path, model.entry_by_name["output_norm.weight"])
    out_norm_w = torch.from_numpy(out_norm_arr).to(device=model.device, dtype=torch.float32)
    scale34_name = f"blk.{model.layers - 1}.layer_output_scale.weight"
    scale34 = float(g4._decode_gguf_tensor(model.model_path, model.entry_by_name[scale34_name])[0]) if scale34_name in model.entry_by_name else 1.0
    w_logit_diff = (model.rows("token_embd.weight", [tok_plus])[0] - model.rows("token_embd.weight", [tok_minus])[0]).detach().clone()
    u_cap = (w_logit_diff / torch.linalg.vector_norm(w_logit_diff).clamp_min(1e-12)).detach()

    v1b_arrays = sbase.load_npz_f32(V_PREV_DIR / "armV1b_Retain_18to26WO.npz")
    s5_arrays = sbase.load_npz_f32(S_PREV_DIR / "armS5_Hub3_Q23to25_DualStarRA.npz")
    v1b_ovr_gpu = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in v1b_arrays.items()}

    # Empirical check of Theorem w3 (`||g_Q(unblocked)|| vs ||g_Q(stock)||`):
    gq_stock = measure_hub_query_backprop_gain(model, fit_members, half0_sites, u_cap, out_norm_w, scale34, None)
    gq_unblocked = measure_hub_query_backprop_gain(model, fit_members, half0_sites, u_cap, out_norm_w, scale34, v1b_ovr_gpu)
    print(f"  [Theorem w3 Gain Audit] Stock g_Q={gq_stock} -> V1b-Unblocked g_Q={gq_unblocked}", flush=True)

    print("\n[Step 2/4] Solving Composed Arms C1a, C1b, C2, and Reversed-Order C3...", flush=True)
    # 1. C1a: V1b Retain (18..26 W_O) -> Re-linearized 1-Step Hub3 Q23..25 (no Dual R+A)
    arm_c1a_arrays, _, arm_c1a_meta = run_query_gn_over_unblocked_base(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        v1b_arrays, HUB_3_LAYERS, star_templates,
        use_dual_star_ra=False, max_gn_steps=1, arm_tag="armC1a_V1bRetain_then_Hub3_Q23to25_Step1",
    )

    # 2. C1b: V1b Retain (18..26 W_O) -> Re-linearized Hub3 Q23..25 + Symmetric Dual Four-Mate R+A (stops at <= 18.56!)
    _, arm_c1b_arrays, arm_c1b_meta = run_query_gn_over_unblocked_base(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        v1b_arrays, HUB_3_LAYERS, star_templates,
        use_dual_star_ra=True, max_gn_steps=4, arm_tag="armC1b_V1bRetain_then_Hub3_Q23to25_DualStarRA",
    )

    # 3. C2: V1b Retain (18..26 W_O) -> Re-linearized Post-Bank Q20..26 + Symmetric Dual Four-Mate R+A (stops at <= 18.56!)
    _, arm_c2_arrays, arm_c2_meta = run_query_gn_over_unblocked_base(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        v1b_arrays, POST_BANK_7_LAYERS, star_templates,
        use_dual_star_ra=True, max_gn_steps=4, arm_tag="armC2_V1bRetain_then_PostBank_Q20to26_DualStarRA",
    )

    # 4. C3: Reversed causal order — S5 (Hub3 Q23..25 + Dual R+A) FIRST -> Post-20 Retain (20..26 W_O)
    arm_c3_arrays, arm_c3_meta = solve_post20_retain_over_s5(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        s5_arrays, star_templates,
    )

    solved_map = {
        "samecard_armV1b_Retain": v1b_arrays,
        "armC1a_V1bRetain_then_Hub3_Q23to25_Step1": arm_c1a_arrays,
        "armC1b_V1bRetain_then_Hub3_Q23to25_DualStarRA": arm_c1b_arrays,
        "armC2_V1bRetain_then_PostBank_Q20to26_DualStarRA": arm_c2_arrays,
        "armC3_S5Hub3DualRA_then_Post20_Retain": arm_c3_arrays,
    }

    print("\n[Step 3/4] Verifying 0-ULP Bank 13/14 K/V Invariance (Theorem w1) & Half-0 Dual R+A Table...", flush=True)
    bank_invariance_audit: dict[str, Any] = {}
    for aname, adict in solved_map.items():
        for tn in adict:
            parts = tn.split(".")
            l_id = int(parts[1])
            assert parts[0] == "blk" and l_id >= 18 and parts[2] in ("attn_q", "attn_output"), f"Scope breach {aname}: {tn}"
        ovr_g = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in adict.items()}
        inv = qbase.verify_bank13_and_bank14_invariance(model, star_doc["sequences"], ovr_g)
        bank_invariance_audit[aname] = inv
        print(f"  [Bank 13/14 Invariance Audit] {aname}: {inv}", flush=True)
        assert inv["bank13_max_abs_key_diff"] == 0.0 and inv["bank13_max_abs_val_diff"] == 0.0
        assert inv["bank14_max_abs_key_diff"] == 0.0 and inv["bank14_max_abs_val_diff"] == 0.0

    mu_c_s, _, _, c_s_v, _, f_s_v, ke_s_v, req_s_v = qbase.build_stock_half0_references(
        model, fit_members, half0_sites, u_cap, out_norm_w, scale34
    )
    star_r_diag, star_a_diag = [], []
    with torch.no_grad():
        for st in star_templates:
            t00r, t10r, t01r = st["00_R"], st["10_R"], st["01_R"]
            z00r = vbase.forward_terminal_normed_multi(model, t00r, [len(t00r) - 1], out_norm_w, scale34, None)[0]
            z01r = vbase.forward_terminal_normed_multi(model, t01r, [len(t01r) - 1], out_norm_w, scale34, None)[0]
            star_r_diag.append((t00r, t10r, t01r, (z01r - z00r).detach().clone()))
            t00a, t10a, t01a = st["00_A"], st["10_A"], st["01_A"]
            z00a = vbase.forward_terminal_normed_multi(model, t00a, [len(t00a) - 1], out_norm_w, scale34, None)[0]
            z10a = vbase.forward_terminal_normed_multi(model, t10a, [len(t10a) - 1], out_norm_w, scale34, None)[0]
            star_a_diag.append((t00a, t10a, t01a, (z10a - z00a).detach().clone()))

    diag_candidates: list[tuple[str, dict[str, np.ndarray]]] = [("stock", {}), ("prior_armS5_Hub3_DualStarRA", s5_arrays)]
    for aname, adict in solved_map.items():
        diag_candidates.append((aname, adict))

    half0_dual_diag_table: dict[str, Any] = {}
    for aname, adict in diag_candidates:
        ovr_d = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in adict.items()} if adict else None
        ev_d = sbase.evaluate_half0_objective_dual_ra(
            model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
            mu_c_s, c_s_v, f_s_v, ke_s_v, req_s_v, ovr_d,
            include_r_in_joint_obj=True, star_r_pairs=star_r_diag, star_a_pairs=star_a_diag,
            include_dual_star_in_joint_obj=True,
        )
        half0_dual_diag_table[aname] = {k: round(v, 5) for k, v in ev_d.items() if isinstance(v, float)}
        print(f"  [Half-0 Dual R+A Diagnostic] {aname}: {half0_dual_diag_table[aname]}", flush=True)

    for aname, adict in solved_map.items():
        if aname.startswith("armC"):
            u2_dict = {k: g4._bf16_round_u2_numpy(v)[0] for k, v in adict.items()}
            np.savez_compressed(out_dir / f"{aname}.npz", **u2_dict)

    solve_summary = dict(
        solve_seconds=round(time.monotonic() - t0, 2),
        theorem_w3_hub_query_gain_audit=dict(stock=gq_stock, after_v1b_retain_unblocking=gq_unblocked),
        bank13_and_bank14_invariance_audit=bank_invariance_audit,
        half0_dual_ra_diagnostic_table=half0_dual_diag_table,
        armC1a_meta=arm_c1a_meta,
        armC1b_meta=arm_c1b_meta,
        armC2_meta=arm_c2_meta,
        armC3_reversed_order_meta=arm_c3_meta,
    )
    qbase.save(out_dir / "compose_solve_summary.json", solve_summary)

    # Free PyTorch GPU VRAM completely before launching native C++ `observe-stream` sweeps!
    del model, out_norm_w, u_cap, v1b_ovr_gpu
    torch.cuda.empty_cache()

    print("\n[Step 4/4] Running Same-GPU 150-Prompt Native Evaluations (samecard_stock, V1b, C1a, C1b, C2, C3)...", flush=True)
    vbase.run_observe_plain = sbase.make_gpu_scoped_observe_plain(0)
    entries_by_name = {e.name: e for e in g4.classify_inventory(tensors, architecture, [0])}
    shard_id = "cr_frontA"

    arm_clean60_h1: dict[str, Any] = {}
    clean60_h1_responses: dict[str, Any] = {}
    cross90_arms: dict[str, Any] = {}
    ord30_arms: dict[str, Any] = {}

    def _save_ckpt() -> None:
        qbase.save(out_dir / f"eval_{shard_id}_summary.json", dict(
            shard_id=shard_id,
            arms_requested=list(solved_map.keys()),
            elapsed_seconds=round(time.monotonic() - t0, 2),
            clean60_unseen_h1=arm_clean60_h1,
        ))
        qbase.save(out_dir / f"eval_{shard_id}_clean60_h1_responses.json", clean60_h1_responses)
        qbase.save(out_dir / f"eval_{shard_id}_cross90_responses.json", cross90_arms)
        qbase.save(out_dir / f"eval_{shard_id}_ord30_responses.json", ord30_arms)

    print(f"[{shard_id}] Evaluating samecard_stock on 150-prompt panel...", flush=True)
    h1_s, h1_txt_s, c90_s, ord_s = qbase.evaluate_gguf_on_150_panel_saving_h1(
        out_dir, vbase.ORIGINAL_MODEL, f"samecard_stock__{shard_id}", unseen_h1_cases, cross90_cases, ord30_cases
    )
    arm_clean60_h1["samecard_stock"] = h1_s
    clean60_h1_responses["samecard_stock"] = h1_txt_s
    cross90_arms["samecard_stock"] = c90_s
    ord30_arms["samecard_stock"] = ord_s
    _save_ckpt()

    scratch_gguf = Path(f"/workspace/scratch_{shard_id}.gguf")
    shutil.copy2(vbase.ORIGINAL_MODEL, scratch_gguf)
    touched: set[str] = set()
    try:
        for arm_name, arr_dict in solved_map.items():
            touched = vbase.patch_scratch_gguf(scratch_gguf, entries_by_name, arr_dict, touched)
            with vbase.ORIGINAL_MODEL.open("rb") as f0, scratch_gguf.open("rb") as f1:
                e0a = entries_by_name["blk.0.attn_output.weight"]
                f0.seek(e0a.offset_bytes)
                f1.seek(e0a.offset_bytes)
                assert f0.read(e0a.nbytes) == f1.read(e0a.nbytes), f"0a drift in {arm_name}!"
            print(f"[{shard_id}] Evaluating {arm_name} on 150-prompt panel...", flush=True)
            h1_r, h1_txt_r, c90_r, ord_r = qbase.evaluate_gguf_on_150_panel_saving_h1(
                out_dir, scratch_gguf, f"{arm_name}__{shard_id}", unseen_h1_cases, cross90_cases, ord30_cases
            )
            arm_clean60_h1[arm_name] = h1_r
            clean60_h1_responses[arm_name] = h1_txt_r
            cross90_arms[arm_name] = c90_r
            ord30_arms[arm_name] = ord_r
            _save_ckpt()
    finally:
        scratch_gguf.unlink(missing_ok=True)

    _save_ckpt()
    print(f"\n[FRONT A ALL DONE] Completed solve + 6x150 evaluations in {round(time.monotonic() - t0, 2)}s!", flush=True)


if __name__ == "__main__":
    main()
