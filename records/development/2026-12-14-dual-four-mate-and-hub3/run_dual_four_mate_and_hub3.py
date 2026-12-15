#!/usr/bin/env python3
"""Sharded Multi-GPU Solver & Same-Card 150-Prompt Evaluator for:
1-Step Dose vs Multi-Step Dose (`Q20..26` vs `3`-Matrix Hub `Q23..25`) &
Symmetric Dual Four-Mate Equivariance (`R` Drop-Invariance + `A` Rise-Invariance) (`Arms S1–S5`).

Supports parallel execution across multiple multi-GPU machines with zero cross-card confounding:
  - `--mode solve --out <DIR>`:
      Runs once (~3 min on 1 GPU) to compute `V`-covariances, solve all 6 BF16 `.npz` arms
      (`S1, S2a, S2b, S3, S4, S5`), verify 0-ULP `Bank 13 / Bank 14` K/V invariance (`Theorem u1`),
      and record the Half-0 Unified Nonlinear Post-BF16 Diagnostic Table (including both
      `star_r_drop_leak_sq` and `star_a_rise_leak_sq` across Stock, `V2`, `Q1`, `Q3`, `Q4`, `S1..S5`).
  - `--mode eval --npz-dir <DIR> --out <DIR> --shard-id <ID> --arms arm1,arm2,...`:
      Runs independently on each physical GPU (`CUDA_VISIBLE_DEVICES=k`), ALWAYS evaluating
      `samecard_stock` FIRST on that exact physical GPU before evaluating its assigned arms on
      a shard-private scratch GGUF (`/workspace/scratch_<ID>.gguf`) with `0a` byte-identity checks.

Zero tokens/vocabulary enter the Four-Mate `R` drop-invariance (`10_R - 00_R -> 0`) or
`A` rise-invariance (`01_A - 00_A -> 0`) equations (`spec/lean/DualFourMateAndThreeMatrixHub.lean` `u1–u4`).
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path("/workspace/wp") if Path("/workspace/wp").exists() else Path(__file__).resolve().parents[3]
if str(ROOT / "code/signal-trace") not in sys.path:
    sys.path.insert(0, str(ROOT / "code/signal-trace"))

V_PREV_DIR = (
    Path("/workspace/v_prev")
    if Path("/workspace/v_prev").exists()
    else ROOT / "records/development/2026-12-14-v-subspace-unblocking-and-coupling"
)
Q_PREV_DIR = (
    Path("/workspace/q_prev")
    if Path("/workspace/q_prev").exists()
    else ROOT / "records/development/2026-12-14-postbank-q20to26-r-anchor"
)
for p in (V_PREV_DIR, Q_PREV_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import io_influence_experiment as exp
import run_v_subspace_unblocking_and_coupling as vbase
import run_postbank_q20to26_r_anchor as qbase

POST_BANK_7_LAYERS = tuple(range(20, 27))  # 7 post-bank query matrices (`blk.20..26.attn_q.weight`)
HUB_3_LAYERS = (23, 24, 25)               # 3-matrix post-bank hub (`92.74%` of Q1 squared energy)

ALL_ARM_NAMES = (
    "armS1_PostBank_Q20to26_Step1",
    "armS2a_Hub3_Q23to25_Step1",
    "armS2b_Hub3_Q23to25_Spread",
    "armS3_PostBank_Q20to26_RAnchor_DualStarRA",
    "armS4_PostBank_Q20to26_NoPassiveR_DualStarRA",
    "armS5_Hub3_Q23to25_DualStarRA",
)


@torch.no_grad()
def evaluate_half0_objective_dual_ra(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    mu_clean_stock: float,
    clean_stock_vals: list[float],
    fric_stock_vals: list[float],
    ke_stock_vecs: list[torch.Tensor],
    req_stock_vecs: list[torch.Tensor],
    override_gpu: dict[str, torch.Tensor] | None,
    *,
    include_r_in_joint_obj: bool = False,
    star_r_pairs: list[tuple[list[int], list[int], list[int], torch.Tensor]] | None = None,
    star_a_pairs: list[tuple[list[int], list[int], list[int], torch.Tensor]] | None = None,
    include_dual_star_in_joint_obj: bool = False,
) -> dict[str, Any]:
    """Post-BF16 exact Half-0 evaluation including both Four-Mate `R` drop-leakage (`10_R - 00_R`)
    and symmetric Four-Mate `A` rise-leakage (`01_A - 00_A`)."""
    w_vals: list[float] = []
    c_vals: list[float] = []
    f_vals: list[float] = []
    ke_drifts_sq: list[float] = []
    req_drifts_sq: list[float] = []

    for idx_s, site in enumerate(half0_sites):
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        has_f = site["pos_friction"] is not None
        if has_f:
            pos_list = [site["pos_ke"], site["pos_descent"], site["pos_friction"], site["pos_req_formula"], site["pos_req_report"]]
        else:
            pos_list = [site["pos_ke"], site["pos_descent"], site["pos_req_formula"], site["pos_req_report"]]

        z_multi = vbase.forward_terminal_normed_multi(model, full_seq, pos_list, out_norm_w, scale34, override_gpu)
        ke_diff = z_multi[0] - ke_stock_vecs[idx_s]
        ke_drifts_sq.append(float(torch.mean(ke_diff * ke_diff).item()) * 16.0)

        val_d = float(torch.dot(z_multi[1], u_cap).item())
        if site["correct"]:
            c_vals.append(val_d)
        else:
            w_vals.append(val_d)

        if has_f:
            f_vals.append(float(torch.dot(z_multi[2], u_cap).item()))
            rf_vec, rr_vec = z_multi[3], z_multi[4]
        else:
            rf_vec, rr_vec = z_multi[2], z_multi[3]

        rf_diff = rf_vec - req_stock_vecs[idx_s][0]
        rr_diff = rr_vec - req_stock_vecs[idx_s][1]
        req_drifts_sq.append(
            0.5 * (float(torch.mean(rf_diff * rf_diff).item()) + float(torch.mean(rr_diff * rr_diff).item())) * 16.0
        )

    wrong_def_sq = float(np.mean([max(0.0, mu_clean_stock - v) ** 2 for v in w_vals]))
    clean_drift_sq = float(np.mean([(v - v0) ** 2 for v, v0 in zip(c_vals, clean_stock_vals)]))
    fric_drift_sq = float(np.mean([(v - v0) ** 2 for v, v0 in zip(f_vals, fric_stock_vals)]))
    ke_drift_sq = float(np.mean(ke_drifts_sq))
    req_drift_sq = float(np.mean(req_drifts_sq))

    star_r_drop_leak_sq = 0.0
    star_r_rise_pres_sq = 0.0
    if star_r_pairs:
        drop_leaks, rise_drifts = [], []
        for seq00, seq10, seq01, stock_rise_diff in star_r_pairs:
            z00 = vbase.forward_terminal_normed_multi(model, seq00, [len(seq00) - 1], out_norm_w, scale34, override_gpu)[0]
            z10 = vbase.forward_terminal_normed_multi(model, seq10, [len(seq10) - 1], out_norm_w, scale34, override_gpu)[0]
            z01 = vbase.forward_terminal_normed_multi(model, seq01, [len(seq01) - 1], out_norm_w, scale34, override_gpu)[0]
            d_drop = z10 - z00
            d_rise = (z01 - z00) - stock_rise_diff
            drop_leaks.append(float(torch.mean(d_drop * d_drop).item()) * 16.0)
            rise_drifts.append(float(torch.mean(d_rise * d_rise).item()) * 16.0)
        star_r_drop_leak_sq = float(np.mean(drop_leaks))
        star_r_rise_pres_sq = float(np.mean(rise_drifts))

    star_a_rise_leak_sq = 0.0
    star_a_drop_pres_sq = 0.0
    if star_a_pairs:
        rise_leaks_a, drop_drifts_a = [], []
        for seq00_a, seq10_a, seq01_a, stock_drop_diff_a in star_a_pairs:
            z00a = vbase.forward_terminal_normed_multi(model, seq00_a, [len(seq00_a) - 1], out_norm_w, scale34, override_gpu)[0]
            z10a = vbase.forward_terminal_normed_multi(model, seq10_a, [len(seq10_a) - 1], out_norm_w, scale34, override_gpu)[0]
            z01a = vbase.forward_terminal_normed_multi(model, seq01_a, [len(seq01_a) - 1], out_norm_w, scale34, override_gpu)[0]
            d_rise_a = z01a - z00a
            d_drop_a = (z10a - z00a) - stock_drop_diff_a
            rise_leaks_a.append(float(torch.mean(d_rise_a * d_rise_a).item()) * 16.0)
            drop_drifts_a.append(float(torch.mean(d_drop_a * d_drop_a).item()) * 16.0)
        star_a_rise_leak_sq = float(np.mean(rise_leaks_a))
        star_a_drop_pres_sq = float(np.mean(drop_drifts_a))

    base_obj_no_r = wrong_def_sq + clean_drift_sq + fric_drift_sq + ke_drift_sq
    joint = base_obj_no_r
    if include_r_in_joint_obj:
        joint += req_drift_sq
    if include_dual_star_in_joint_obj:
        joint += star_r_drop_leak_sq + star_r_rise_pres_sq + star_a_rise_leak_sq + star_a_drop_pres_sq

    return dict(
        wrong_deficit_sq=wrong_def_sq,
        clean_drift_sq=clean_drift_sq,
        fric_drift_sq=fric_drift_sq,
        ke_drift_sq=ke_drift_sq,
        req_drift_sq=req_drift_sq,
        star_r_drop_leak_sq=star_r_drop_leak_sq,
        star_r_rise_pres_sq=star_r_rise_pres_sq,
        star_a_rise_leak_sq=star_a_rise_leak_sq,
        star_a_drop_pres_sq=star_a_drop_pres_sq,
        base_obj_no_r=base_obj_no_r,
        joint_obj=joint,
        wrong_mean_m_comp=float(np.mean(w_vals)) if w_vals else 0.0,
        clean_mean_m_comp=float(np.mean(c_vals)) if c_vals else 0.0,
        fric_mean_m_comp=float(np.mean(f_vals)) if f_vals else 0.0,
        wrong_vals=w_vals,
    )


def solve_coupled_3task_dual_star_ra_woodbury(
    wrong_traces: list[dict[str, Any]],
    deficits_a: np.ndarray,
    star_r_diff_rows: list[dict[str, Any]],
    targets_r_drop: np.ndarray,
    star_a_diff_rows: list[dict[str, Any]],
    targets_a_rise: np.ndarray,
    star_folds: np.ndarray,
    cov_pres: dict[str, np.ndarray],
    active_specs: list[tuple[str, str, int]],
    ridge_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact `45 x 45` symmetric PSD 3-task trace-balanced Woodbury solver (`Theorem u2`):
      - Rows `0..14`  (`n_def = 15`): Half-0 Wrong capability deficits
      - Rows `15..29` (`n_r   = 15`): Half-0 Four-Mate `R` drop-invariance (`10_R - 00_R -> 0`, vocab-free)
      - Rows `30..44` (`n_a   = 15`): Half-0 Four-Mate `A` rise-invariance (`01_A - 00_A -> 0`, vocab-free)
    """
    n_def = len(wrong_traces)
    n_r = len(star_r_diff_rows)
    n_a = len(star_a_diff_rows)
    assert n_def == 15 and n_r == 15 and n_a == 15
    n_tot = n_def + n_r + n_a  # 45

    sub_traces: list[dict[str, Any]] = list(wrong_traces)
    for row in star_r_diff_rows:
        sub_traces.append(row["tr10"])
        sub_traces.append(row["tr00"])
    for row in star_a_diff_rows:
        sub_traces.append(row["tr01"])
        sub_traces.append(row["tr00"])
    n_sub = len(sub_traces)  # 15 + 30 + 30 = 75

    c_mat = np.zeros((n_tot, n_sub), dtype=np.float64)
    for i in range(n_def):
        c_mat[i, i] = 1.0
    for j in range(n_r):
        c_mat[n_def + j, n_def + 2 * j] = 1.0
        c_mat[n_def + j, n_def + 2 * j + 1] = -1.0
    off_a = n_def + 2 * n_r
    for j in range(n_a):
        c_mat[n_def + n_r + j, off_a + 2 * j] = 1.0
        c_mat[n_def + n_r + j, off_a + 2 * j + 1] = -1.0

    def_folds = np.arange(n_def, dtype=np.int64) % 2
    fold0_def = [i for i in range(n_def) if int(def_folds[i]) == 0]
    fold1_def = [i for i in range(n_def) if int(def_folds[i]) == 1]
    fold0_r = [n_def + j for j in range(n_r) if int(star_folds[j]) == 0]
    fold1_r = [n_def + j for j in range(n_r) if int(star_folds[j]) == 1]
    fold0_a = [n_def + n_r + j for j in range(n_a) if int(star_folds[j]) == 0]
    fold1_a = [n_def + n_r + j for j in range(n_a) if int(star_folds[j]) == 1]
    fold0 = fold0_def + fold0_r + fold0_a
    fold1 = fold1_def + fold1_r + fold1_a

    g_sub_by_t: dict[str, np.ndarray] = {}
    x_sub_by_t: dict[str, np.ndarray] = {}
    cov_eig: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for tname, _, lid in active_specs:
        g_sub_by_t[tname] = np.stack([tr["g_q"][lid] for tr in sub_traces], axis=0)
        x_sub_by_t[tname] = np.stack([tr["h_in"][lid] for tr in sub_traces], axis=0)
        c_sym = 0.5 * (cov_pres[tname] + cov_pres[tname].T)
        ev, qv = np.linalg.eigh(c_sym)
        ev = np.maximum(ev, 0.0)
        tr_mean = max(float(np.mean(ev)), 1e-12)
        cov_eig[tname] = (ev, qv, tr_mean)

    def _build_psd_3task_balanced(lam_rel: float) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, float, float, float]:
        k_sub = np.zeros((n_sub, n_sub), dtype=np.float64)
        x_tilde_sub: dict[str, np.ndarray] = {}
        for tname, _, _ in active_specs:
            ev, qv, tr_mean = cov_eig[tname]
            inv_e = 1.0 / (ev + lam_rel * tr_mean)
            xs = x_sub_by_t[tname]
            xt = ((xs @ qv) * inv_e[None, :]) @ qv.T
            x_tilde_sub[tname] = xt
            gs = g_sub_by_t[tname]
            k_sub += (gs @ gs.T) * (xs @ xt.T)

        k_raw = c_mat @ k_sub @ c_mat.T
        tau_def = max(float(np.trace(k_raw[:n_def, :n_def])) / float(n_def), 1e-12)
        tau_r = max(float(np.trace(k_raw[n_def:n_def + n_r, n_def:n_def + n_r])) / float(n_r), 1e-12)
        tau_a = max(float(np.trace(k_raw[n_def + n_r:, n_def + n_r:])) / float(n_a), 1e-12)
        d_inv_sqrt = np.concatenate([
            np.full(n_def, 1.0 / math.sqrt(tau_def), dtype=np.float64),
            np.full(n_r, 1.0 / math.sqrt(tau_r), dtype=np.float64),
            np.full(n_a, 1.0 / math.sqrt(tau_a), dtype=np.float64),
        ])
        k_bal = (d_inv_sqrt[:, None] * k_raw) * d_inv_sqrt[None, :]
        return k_bal, x_tilde_sub, d_inv_sqrt, tau_def, tau_r, tau_a

    y_raw = np.concatenate([deficits_a, targets_r_drop, targets_a_rise], axis=0)
    best_lam = ridge_grid[-1]
    best_cv = float("inf")
    cv_records = []

    for lam in ridge_grid:
        k_bal, _, d_inv_sqrt, tau_def, tau_r, tau_a = _build_psd_3task_balanced(lam)
        y_bal = d_inv_sqrt * y_raw
        tr_bal = max(float(np.trace(k_bal)) / float(n_tot), 1e-18)
        beta_lam = lam * tr_bal
        cv_err = 0.0
        for tr_idx, va_idx in ((fold0, fold1), (fold1, fold0)):
            n_tr = len(tr_idx)
            alpha_tr = np.linalg.solve(
                (k_bal[np.ix_(tr_idx, tr_idx)] / float(n_tr)) + beta_lam * np.eye(n_tr),
                y_bal[tr_idx] / float(n_tr),
            )
            pred_va = k_bal[np.ix_(va_idx, tr_idx)] @ alpha_tr
            cv_err += float(np.sum((pred_va - y_bal[va_idx]) ** 2))
        cv_mse = cv_err / float(n_tot)
        cv_records.append(dict(
            lam=lam,
            tau_def=round(tau_def, 4),
            tau_r_drop=round(tau_r, 4),
            tau_a_rise=round(tau_a, 4),
            cv_mse=round(cv_mse, 6),
        ))
        if cv_mse < best_cv:
            best_cv = cv_mse
            best_lam = lam

    k_best, x_tilde_best, d_inv_sqrt_best, tau_def_b, tau_r_b, tau_a_b = _build_psd_3task_balanced(best_lam)
    y_bal_best = d_inv_sqrt_best * y_raw
    tr_best = max(float(np.trace(k_best)) / float(n_tot), 1e-18)
    alpha_bal = np.linalg.solve((k_best / float(n_tot)) + (best_lam * tr_best) * np.eye(n_tot), y_bal_best / float(n_tot))
    w_sub = c_mat.T @ (d_inv_sqrt_best * alpha_bal)

    deltas_unit: dict[str, np.ndarray] = {}
    for tname, _, _ in active_specs:
        gs = g_sub_by_t[tname]
        xt = x_tilde_best[tname]
        deltas_unit[tname] = ((gs * w_sub[:, None]).T) @ xt

    return deltas_unit, dict(
        best_lam=best_lam,
        best_cv_mse=round(best_cv, 6),
        tau_def=round(tau_def_b, 4),
        tau_r_drop=round(tau_r_b, 4),
        tau_a_rise=round(tau_a_b, 4),
        cv_grid=cv_records,
    )


def run_query_gn_dual_ra_and_hub(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    bg8_docs: list[dict],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    active_layers: tuple[int, ...],
    cov_init: dict[str, np.ndarray],
    star_templates: list[dict[str, Any]],
    *,
    include_r_in_cov: bool,
    include_r_in_obj: bool,
    use_dual_star_ra: bool,
    max_gn_steps: int = 4,
    arm_tag: str = "Q_arm",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Run BF16-line-searched Gauss-Newton on `active_layers` (`W_Q` ONLY), ALWAYS stopping as soon
    as `wrong_deficit_sq <= clean_natural_var` (`18.56279`) — no `star_templates` bypass — and
    also returning the exact Step-1 BF16 arrays (`step1_arrays`) alongside `final_arrays`!"""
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

    cur_arrays: dict[str, np.ndarray] = {
        tname: model.w(tname).detach().cpu().numpy().astype(np.float32).copy()
        for tname, _, _ in active_specs
    }
    step1_arrays: dict[str, np.ndarray] | None = None

    def _to_gpu_ovr(arrs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in arrs.items()}

    cur_eval = evaluate_half0_objective_dual_ra(
        model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
        mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
        None,
        include_r_in_joint_obj=include_r_in_obj,
        star_r_pairs=star_r_pairs,
        star_a_pairs=star_a_pairs,
        include_dual_star_in_joint_obj=use_dual_star_ra,
    )
    cur_obj = cur_eval["joint_obj"]
    cov_pres = cov_init
    scales = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    step_logs: list[dict[str, Any]] = []
    stop_reason = "converged"
    stock_np = {tname: model.w(tname).detach().cpu().numpy().astype(np.float64) for tname, _, _ in active_specs}

    for step_idx in range(1, max_gn_steps + 1):
        ovr = _to_gpu_ovr(cur_arrays)
        if step_idx > 1:
            c_no_r, c_with_r, _, _ = qbase.accumulate_covariances_with_and_without_r(
                model, fit_members, half0_sites, bg8_docs, layers=active_layers, override=ovr
            )
            cov_pres = c_with_r if include_r_in_cov else c_no_r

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
                # 1. R drop-invariance (`10_R - 00_R -> 0`, 100% vocabulary-free):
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

                # 2. Symmetric A rise-invariance (`01_A - 00_A -> 0`, 100% vocabulary-free):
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

            deltas_unit, cv_meta = solve_coupled_3task_dual_star_ra_woodbury(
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
                rel_norms.append(float(np.linalg.norm(dec - stock_np[tname]) / max(np.linalg.norm(stock_np[tname]), 1e-12)))
            ev = evaluate_half0_objective_dual_ra(
                model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
                mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
                _to_gpu_ovr(cand),
                include_r_in_joint_obj=include_r_in_obj,
                star_r_pairs=star_r_pairs,
                star_a_pairs=star_a_pairs,
                include_dual_star_in_joint_obj=use_dual_star_ra,
            )
            w_flipped = sum(1 for v in ev["wrong_vals"] if v > 0.5 * (mu_clean_stock + float(np.mean(wrong_stock_vals))))
            trials.append(dict(
                scale=sc,
                cum_median_rel_dw_pct=round(100.0 * float(np.median(rel_norms)), 4),
                wrong_deficit_sq=round(ev["wrong_deficit_sq"], 5),
                clean_drift_sq=round(ev["clean_drift_sq"], 5),
                fric_drift_sq=round(ev["fric_drift_sq"], 5),
                ke_drift_sq=round(ev["ke_drift_sq"], 5),
                req_drift_sq=round(ev["req_drift_sq"], 5),
                star_r_drop_leak_sq=round(ev["star_r_drop_leak_sq"], 5),
                star_r_rise_pres_sq=round(ev["star_r_rise_pres_sq"], 5),
                star_a_rise_leak_sq=round(ev["star_a_rise_leak_sq"], 5),
                star_a_drop_pres_sq=round(ev["star_a_drop_pres_sq"], 5),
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
            f"f_dr={best_trial_eval['fric_drift_sq']:.4f}, ke_dr={best_trial_eval['ke_drift_sq']:.4f}, "
            f"req_dr={best_trial_eval['req_drift_sq']:.4f}, r_leak={best_trial_eval['star_r_drop_leak_sq']:.4f}, "
            f"a_leak={best_trial_eval['star_a_rise_leak_sq']:.4f}, w_mean={best_trial_eval['wrong_mean_m_comp']:+.3f})",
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

        # Consistent Clean natural-spread stopping across ALL arms (no star_templates bypass!):
        if cur_eval["wrong_deficit_sq"] <= clean_natural_var:
            stop_reason = "wrong_deficit_inside_clean_natural_spread"
            break

    assert step1_arrays is not None
    meta = dict(
        active_layers=list(active_layers),
        include_r_in_cov=include_r_in_cov,
        include_r_in_obj=include_r_in_obj,
        use_dual_star_ra=use_dual_star_ra,
        stock_wrong_deficit_sq=round(stock_wrong_def_sq, 5),
        clean_stock_mean_m_comp=round(mu_clean_stock, 5),
        clean_natural_var=round(clean_natural_var, 5),
        final_joint_obj=round(cur_obj, 5),
        final_wrong_deficit_sq=round(cur_eval["wrong_deficit_sq"], 5),
        final_clean_drift_sq=round(cur_eval["clean_drift_sq"], 5),
        final_fric_drift_sq=round(cur_eval["fric_drift_sq"], 5),
        final_ke_drift_sq=round(cur_eval["ke_drift_sq"], 5),
        final_req_drift_sq=round(cur_eval["req_drift_sq"], 5),
        final_star_r_drop_leak_sq=round(cur_eval["star_r_drop_leak_sq"], 5),
        final_star_r_rise_pres_sq=round(cur_eval["star_r_rise_pres_sq"], 5),
        final_star_a_rise_leak_sq=round(cur_eval["star_a_rise_leak_sq"], 5),
        final_star_a_drop_pres_sq=round(cur_eval["star_a_drop_pres_sq"], 5),
        gn_steps_executed=len(step_logs),
        stop_reason=stop_reason,
        steps=step_logs,
    )
    return step1_arrays, cur_arrays, meta


def load_common_manifests() -> tuple[dict, dict, list[dict], list[dict], list[dict], list[dict], list[dict], dict, list[dict]]:
    tensors = json.loads(vbase.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(vbase.ARCH.read_text(encoding="utf-8"))
    decl_ref = json.loads(
        (ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz/declaration.json").read_text(encoding="utf-8")
    )
    members, _ = exp.load_cohort(decl_ref)
    fit_members, unseen_members = exp.split_halves(members)

    cohort_raw = json.loads(vbase.COHORT.read_text(encoding="utf-8"))
    cohort_rows = cohort_raw["selected_60"] if isinstance(cohort_raw, dict) else cohort_raw
    cohort_by_id = {r["id"]: r for r in cohort_rows}
    unseen_h1_cases = [
        dict(
            id=m["id"],
            cohort_correct=bool(m["correct"]),
            prompt=cohort_by_id[m["id"]]["prompt"],
            max_tokens=768,
            expected={
                **cohort_by_id[m["id"]]["expected"],
                "descentGainJ": 10.0 * float(cohort_by_id[m["id"]]["parameters"]["m"]) * float(cohort_by_id[m["id"]]["parameters"]["drop"]),
            },
        )
        for m in unseen_members
    ]
    cross90_cases = json.loads((vbase.SHARED_DIR / "cross90_cases.json").read_text(encoding="utf-8"))
    ord30_cases = json.loads((vbase.SHARED_DIR / "ord30_cases.json").read_text(encoding="utf-8"))
    bg8_docs = json.loads(vbase.BG_ANCHOR_8.read_text(encoding="utf-8"))

    star_doc = json.loads(qbase.STAR_MANIFEST.read_text(encoding="utf-8"))["physics_kar_stars"]
    seq_by_id = {s["id"]: [int(t) for t in s["tokens"]] for s in star_doc["sequences"]}
    star_templates: list[dict[str, Any]] = []
    for tmpl in star_doc["templates"]:
        star_templates.append(dict(
            template_index=int(tmpl["template_index"]),
            fold=int(tmpl["fold"]),
            donor_id=tmpl["donor_id"],
            **{k: seq_by_id[tmpl["sequences"][k]] for k in ("00_R", "10_R", "01_R", "00_A", "10_A", "01_A")},
        ))
    return tensors, architecture, fit_members, unseen_h1_cases, cross90_cases, ord30_cases, bg8_docs, star_doc, star_templates


def load_npz_f32(npz_path: Path) -> dict[str, np.ndarray]:
    z = np.load(npz_path)
    out: dict[str, np.ndarray] = {}
    for k in z.files:
        u2_arr = z[k]
        out[k] = (u2_arr.astype(np.uint32) << 16).view(np.float32)
    return out


def run_solve_mode(out_dir: Path) -> None:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors, architecture, fit_members, _, _, _, bg8_docs, star_doc, star_templates = load_common_manifests()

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

    print("[Solve 1/3] Loading Stock Gemma 4 E2B BF16 & accumulating V-Covariances...", flush=True)
    model = g4.Gemma4TraceModel(vbase.ORIGINAL_MODEL, tensors, architecture, sorted(tok_set), device="cuda", resident_on_device=True)
    out_norm_arr = g4._decode_gguf_tensor(model.model_path, model.entry_by_name["output_norm.weight"])
    out_norm_w = torch.from_numpy(out_norm_arr).to(device=model.device, dtype=torch.float32)
    scale34_name = f"blk.{model.layers - 1}.layer_output_scale.weight"
    scale34 = float(g4._decode_gguf_tensor(model.model_path, model.entry_by_name[scale34_name])[0]) if scale34_name in model.entry_by_name else 1.0
    w_logit_diff = (model.rows("token_embd.weight", [tok_plus])[0] - model.rows("token_embd.weight", [tok_minus])[0]).detach().clone()
    u_cap = (w_logit_diff / torch.linalg.vector_norm(w_logit_diff).clamp_min(1e-12)).detach()

    cov_no_r, cov_with_r, _, intact_counts = qbase.accumulate_covariances_with_and_without_r(
        model, fit_members, half0_sites, bg8_docs, layers=POST_BANK_7_LAYERS, override=None
    )
    print(f"  [V-Covariance Token Counts] {intact_counts}", flush=True)

    print("\n[Solve 2/3] Solving 6 Surgical Post-Bank & 3-Matrix Hub Dual Four-Mate Arms (S1..S5)...", flush=True)
    # 1. Arm S1: 1-step Post-Bank Q20..26, No R-Anchor (isolates 1-step vs 2-step Q1!)
    arm_s1_arrays, _, arm_s1_meta = run_query_gn_dual_ra_and_hub(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        POST_BANK_7_LAYERS, cov_no_r, star_templates,
        include_r_in_cov=False, include_r_in_obj=False, use_dual_star_ra=False,
        max_gn_steps=1, arm_tag="armS1_PostBank_Q20to26_Step1",
    )

    # 2. Arms S2a (Step 1) & S2b (Natural Spread <= 18.56) on 3-Matrix Hub Q23..25!
    arm_s2a_arrays, arm_s2b_arrays, arm_s2_meta = run_query_gn_dual_ra_and_hub(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        HUB_3_LAYERS, cov_no_r, star_templates,
        include_r_in_cov=False, include_r_in_obj=False, use_dual_star_ra=False,
        max_gn_steps=4, arm_tag="armS2_Hub3_Q23to25",
    )

    # 3. Arm S3: Post-Bank Q20..26 + R-Anchor + Symmetric Dual Four-Mate R+A (stops at <= 18.56!)
    _, arm_s3_arrays, arm_s3_meta = run_query_gn_dual_ra_and_hub(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        POST_BANK_7_LAYERS, cov_with_r, star_templates,
        include_r_in_cov=True, include_r_in_obj=True, use_dual_star_ra=True,
        max_gn_steps=4, arm_tag="armS3_PostBank_Q20to26_RAnchor_DualStarRA",
    )

    # 4. Arm S4: Post-Bank Q20..26 + No Passive R-Damp + Symmetric Dual Four-Mate R+A (stops at <= 18.56!)
    _, arm_s4_arrays, arm_s4_meta = run_query_gn_dual_ra_and_hub(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        POST_BANK_7_LAYERS, cov_no_r, star_templates,
        include_r_in_cov=False, include_r_in_obj=False, use_dual_star_ra=True,
        max_gn_steps=4, arm_tag="armS4_PostBank_Q20to26_NoPassiveR_DualStarRA",
    )

    # 5. Arm S5: 3-Matrix Hub Q23..25 + Symmetric Dual Four-Mate R+A (stops at <= 18.56!)
    _, arm_s5_arrays, arm_s5_meta = run_query_gn_dual_ra_and_hub(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        HUB_3_LAYERS, cov_no_r, star_templates,
        include_r_in_cov=False, include_r_in_obj=False, use_dual_star_ra=True,
        max_gn_steps=4, arm_tag="armS5_Hub3_Q23to25_DualStarRA",
    )

    solved_map = {
        "armS1_PostBank_Q20to26_Step1": arm_s1_arrays,
        "armS2a_Hub3_Q23to25_Step1": arm_s2a_arrays,
        "armS2b_Hub3_Q23to25_Spread": arm_s2b_arrays,
        "armS3_PostBank_Q20to26_RAnchor_DualStarRA": arm_s3_arrays,
        "armS4_PostBank_Q20to26_NoPassiveR_DualStarRA": arm_s4_arrays,
        "armS5_Hub3_Q23to25_DualStarRA": arm_s5_arrays,
    }

    print("\n[Solve 3/3] Verifying 0-ULP Bank 13/14 K/V Invariance & Half-0 Dual R+A Diagnostic Table...", flush=True)
    bank_invariance_audit: dict[str, Any] = {}
    for aname, adict in solved_map.items():
        for tn in adict:
            parts = tn.split(".")
            l_id = int(parts[1])
            assert parts[0] == "blk" and l_id >= 20 and parts[2] == "attn_q", f"Scope breach {aname}: {tn}"
        ovr_g = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in adict.items()}
        inv = qbase.verify_bank13_and_bank14_invariance(model, star_doc["sequences"], ovr_g)
        bank_invariance_audit[aname] = inv
        print(f"  [Bank 13/14 Invariance Audit] {aname}: {inv}", flush=True)
        assert inv["bank13_max_abs_key_diff"] == 0.0 and inv["bank13_max_abs_val_diff"] == 0.0
        assert inv["bank14_max_abs_key_diff"] == 0.0 and inv["bank14_max_abs_val_diff"] == 0.0

    # Unified Half-0 diagnostic table comparing Stock, prior Q1/Q4 (if present), and S1..S5 on BOTH star_r_drop_leak_sq AND star_a_rise_leak_sq!
    mu_c_s, _, _, c_s_v, _, f_s_v, ke_s_v, req_s_v = qbase.build_stock_half0_references(
        model, fit_members, half0_sites, u_cap, out_norm_w, scale34
    )
    star_r_diag = []
    star_a_diag = []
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

    diag_candidates: list[tuple[str, dict[str, np.ndarray]]] = [("stock", {})]
    for ref_label, ref_path in (
        ("prior_armV2_Q13to26", V_PREV_DIR / "armV2_13to26WQ.npz"),
        ("prior_armQ1_PostBank_Step2", Q_PREV_DIR / "armQ1_PostBank_Q20to26_NoRAnchor.npz"),
        ("prior_armQ4_OneSidedStarR_Step3", Q_PREV_DIR / "armQ4_PostBank_Q20to26_RAnchor_StarRDropInv.npz"),
    ):
        if ref_path.exists():
            diag_candidates.append((ref_label, load_npz_f32(ref_path)))
    for aname, adict in solved_map.items():
        diag_candidates.append((aname, adict))

    half0_dual_diag_table: dict[str, Any] = {}
    for aname, adict in diag_candidates:
        ovr_d = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in adict.items()} if adict else None
        ev_d = evaluate_half0_objective_dual_ra(
            model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
            mu_c_s, c_s_v, f_s_v, ke_s_v, req_s_v, ovr_d,
            include_r_in_joint_obj=True, star_r_pairs=star_r_diag, star_a_pairs=star_a_diag,
            include_dual_star_in_joint_obj=True,
        )
        half0_dual_diag_table[aname] = {k: round(v, 5) for k, v in ev_d.items() if isinstance(v, float)}
        print(f"  [Half-0 Dual R+A Diagnostic] {aname}: {half0_dual_diag_table[aname]}", flush=True)

    for aname, adict in solved_map.items():
        u2_dict = {k: g4._bf16_round_u2_numpy(v)[0] for k, v in adict.items()}
        np.savez_compressed(out_dir / f"{aname}.npz", **u2_dict)

    solve_summary = dict(
        solve_seconds=round(time.monotonic() - t0, 2),
        v_covariance_token_counts=intact_counts,
        bank13_and_bank14_invariance_audit=bank_invariance_audit,
        half0_dual_ra_diagnostic_table=half0_dual_diag_table,
        armS1_meta=arm_s1_meta,
        armS2_hub3_meta=arm_s2_meta,
        armS3_dual_ra_with_r_meta=arm_s3_meta,
        armS4_dual_ra_no_passive_r_meta=arm_s4_meta,
        armS5_hub3_dual_ra_meta=arm_s5_meta,
    )
    qbase.save(out_dir / "solve_summary.json", solve_summary)
    print(f"\n[SOLVE DONE] Wrote 6 .npz files & solve_summary.json in {solve_summary['solve_seconds']}s!", flush=True)


def make_gpu_scoped_observe_plain(gpu_id: int):
    """Per-GPU `observe-stream` runner with isolated `CUDA_VISIBLE_DEVICES={gpu_id}` and `gpu{gpu_id}.lock`
    so multiple GPUs on the same host execute 100% concurrently without serializing on `gpu0.lock`!"""
    def _run_observe_plain(out_base: Path, model_path: Path, cases_payload: list[dict], tag: str) -> tuple[Path, float]:
        out_dir = out_base / f"raw-{tag}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        cases_path = out_base / f"cases-{tag}.json"
        cases_path.write_text(json.dumps(cases_payload) + "\n")
        observer = RECORDERS / "observe-stream"
        cmd = [str(observer), str(model_path), str(out_dir), str(cases_path), str(BACKENDS), "plain"]
        env = dict(
            os.environ,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=str(gpu_id),
            GGML_CUDA_DISABLE_FUSION="1",
        )
        read_through(model_path)
        lock_path = Path(f"/run/user/{os.getuid()}/gpu{gpu_id}.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            t0 = time.monotonic()
            with (out_base / f"{tag}.stdout.jsonl").open("w") as stdout, (out_base / f"{tag}.stderr.log").open("w") as stderr:
                subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True)
            elapsed = round(time.monotonic() - t0, 2)
        return out_dir, elapsed
    return _run_observe_plain


def run_eval_shard(npz_dir: Path, out_dir: Path, shard_id: str, gpu_id: int, arm_names: list[str], skip_stock: bool = False) -> None:
    t0 = time.monotonic()
    vbase.run_observe_plain = make_gpu_scoped_observe_plain(gpu_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors, architecture, _, unseen_h1_cases, cross90_cases, ord30_cases, _, _, _ = load_common_manifests()
    entries_by_name = {e.name: e for e in g4.classify_inventory(tensors, architecture, [0])}

    arm_clean60_h1: dict[str, Any] = {}
    clean60_h1_responses: dict[str, Any] = {}
    cross90_arms: dict[str, Any] = {}
    ord30_arms: dict[str, Any] = {}

    if skip_stock and (out_dir / f"eval_{shard_id}_summary.json").exists():
        arm_clean60_h1.update(json.loads((out_dir / f"eval_{shard_id}_summary.json").read_text()).get("clean60_unseen_h1", {}))
        clean60_h1_responses.update(json.loads((out_dir / f"eval_{shard_id}_clean60_h1_responses.json").read_text()))
        cross90_arms.update(json.loads((out_dir / f"eval_{shard_id}_cross90_responses.json").read_text()))
        ord30_arms.update(json.loads((out_dir / f"eval_{shard_id}_ord30_responses.json").read_text()))
        print(f"[{shard_id}] Loaded preserved samecard_stock checkpoint keys: {list(arm_clean60_h1.keys())}", flush=True)

    def _save_shard_ckpt() -> None:
        qbase.save(out_dir / f"eval_{shard_id}_summary.json", dict(
            shard_id=shard_id,
            arms_requested=arm_names,
            elapsed_seconds=round(time.monotonic() - t0, 2),
            clean60_unseen_h1=arm_clean60_h1,
        ))
        qbase.save(out_dir / f"eval_{shard_id}_clean60_h1_responses.json", clean60_h1_responses)
        qbase.save(out_dir / f"eval_{shard_id}_cross90_responses.json", cross90_arms)
        qbase.save(out_dir / f"eval_{shard_id}_ord30_responses.json", ord30_arms)

    if not skip_stock:
        print(f"[{shard_id}] Evaluating samecard_stock on 150-prompt panel...", flush=True)
        h1_s, h1_txt_s, c90_s, ord_s = qbase.evaluate_gguf_on_150_panel_saving_h1(
            out_dir, vbase.ORIGINAL_MODEL, f"samecard_stock__{shard_id}", unseen_h1_cases, cross90_cases, ord30_cases
        )
        arm_clean60_h1["samecard_stock"] = h1_s
        clean60_h1_responses["samecard_stock"] = h1_txt_s
        cross90_arms["samecard_stock"] = c90_s
        ord30_arms["samecard_stock"] = ord_s
        _save_shard_ckpt()

    if arm_names:
        scratch_gguf = Path(f"/workspace/scratch_{shard_id}.gguf")
        shutil.copy2(vbase.ORIGINAL_MODEL, scratch_gguf)
        touched: set[str] = set()
        try:
            for arm_name in arm_names:
                npz_path = npz_dir / f"{arm_name}.npz"
                # Wait up to 300s if `--mode solve` on GPU 0 is still finishing writing the .npz!
                waited = 0
                while not npz_path.exists() and waited < 300:
                    time.sleep(2)
                    waited += 2
                if not npz_path.exists():
                    raise FileNotFoundError(f"[{shard_id}] Missing {npz_path} after waiting {waited}s")
                arr_dict = load_npz_f32(npz_path)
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
                _save_shard_ckpt()
        finally:
            scratch_gguf.unlink(missing_ok=True)

    _save_shard_ckpt()
    print(f"[{shard_id} ALL DONE] Completed shard in {round(time.monotonic() - t0, 2)}s!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("solve", "eval"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz-dir", default="")
    ap.add_argument("--shard-id", default="gpu0")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--arms", default="")
    ap.add_argument("--skip-stock", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if args.mode == "solve":
        run_solve_mode(out_dir)
    else:
        npz_dir = Path(args.npz_dir) if args.npz_dir else out_dir
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        run_eval_shard(npz_dir, out_dir, args.shard_id, args.gpu_id, arms, skip_stock=args.skip_stock)


if __name__ == "__main__":
    main()
