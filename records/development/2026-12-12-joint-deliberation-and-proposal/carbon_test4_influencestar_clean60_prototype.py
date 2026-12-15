#!/usr/bin/env python3
"""Carbon Test 4 — Prototype New Computation-Only `InfluenceStar` Training on Gemma 4 E2B (`Clean-60-v2` Half 0).

Implements and tests the unified computation-only training architecture derived from our 37 Carbon experiments,
11 Challenger mechanism studies, and `spec/lean/InfluenceOrganization.lean` (`Theorems m1-m7`, `0 sorry`):

  1. Exact Relational Parameter Scope (`0` PLE, `0` 1D Norms/Scales, `0a == 0.0` untouched):
     - Freezes all `105` discrete surface-token PLE tensors (`blk.0..34.{inp_gate, proj, post_norm}` — `Theorem m3`),
       all `104` 1D RMSNorm & `layer_output_scale` gain vectors (which lack input-selective `V` and shift silent
       denominator sinks), embeddings, and `0a` (`blk.0.attn_*`).
     - Compares head-to-head from pristine Stock (`Clean-60-v2` Fit Half 0 `15W + 15C` ONLY, zero Half-1 access):
         * `influencestar_70core`: `69` post-`0a` core `attn_output + ffn_down` transformation matrices,
         * `influencestar_coadapted197`: ALL `197` post-`0a` intra-block relational transformation matrices
           `(attn_q, attn_k, attn_v, attn_output)` (`1a..14a`: 4 matrices; `15a..34a`: 2 matrices `attn_q, attn_output`)
           and `(ffn_gate, ffn_up, ffn_down)` (`0f..34f`: 3 matrices) co-adapting jointly WITHOUT PLE or norm sinks (`Theorem m4`).
  2. Target ("The Stars, Not the Computational Trajectory" — Intact-Deconfounded Relational Transition Hull):
     - At each causally localized active wrong step `r` (`gamma(r) > 0` from `io-influence-path/6`'s `localize_cohort_steps`),
       forms the intra-trajectory relational transition `Delta_rel T_k(r) = T_k(r) - mean_{s in P_i} T_k(s)` (`Theorem m5`),
       projects onto the spotless `C_clean` relational convex hull + LOO resolution dead-zone ball (`Lean j1-j3`),
       and applies Half-0's unlabeled intact-output deconfounder `P_out,k = lam_out (M_out_stay,k + lam_out I)^{-1}`
       so trace `i` keeps `100%` of its own pre-fork setup and intact operand/word channels!
  3. Invocation Selectivity (Woodbury Right-Hand Universal Carrier + Intact Quiet-Cone Reparameterization):
     - Reparameterizes every matrix update as `Delta W_m = Theta_m P_quiet,m` where
       `P_quiet,m = lam_in (M_stay,m + lam_in I)^{-1}` is computed via thin SVD of `16` unlabeled multi-context Half-0
       prefixes + Half-0 intact steps (`Theorem m1`), solved by VJP+JVP Conjugate Gradient in `Theta`-space with
       2-fold answer-isolated CV (`Fold 0 <-> Fold 1`) over **isotropic** ridge `lam_gn * h_ref * I` (`Theorem m7`,
       never `diag(H_Theta)`!) and exact nonlinear RNE-BF16 decrease line search.
  4. Open-Ended Computational Stopping (Zero `max_passes` Cap!):
     - Sweeps causally `0f -> 1a -> ... -> 34f` pass after pass until either all diverging blocks enter spotless
       clean relational LOO resolution, BF16 weights reach a fixed point, or Half-0 relational discrepancy improvement
       falls below the natural BF16 rounding floor (`rel_improvement < BF16_EPS = 2^-7 = 0.0078125`) for two checks
       (or single non-improving causal sweep).
  5. Multi- Capability Zero-Retraining Composition (`composed_influencestar_197_plus_sym_xwhite`):
     - Composes `influencestar_coadapted197` additively in BF16 with cross-whitened Symbolic `Zone II+III` (`5` matrices
       whose `V_sym` is right-whitened against `influencestar_coadapted197`'s Half-0 states — `Theorem m6`).

Evaluates strictly out-of-sample (in RAM `memfd`, `0` persistent `.gguf` writes on disk):
  (I)   Purely computational identical-token trace closure & selectivity on Unseen `Clean-60-v2` Half 1 (`15W + 15C`, `0a == 0.0`),
  (II)  Native greedy generation on Unseen `Clean-60-v2` Half 1 (`30` prompts: `15W + 15C`),
  (III) Unified 60-prompt 4-domain generation suite (`24` Symbolic Half 1 + `16` Faraday P2 + `10` DNA Indel + `10` Arith3D).
"""
from __future__ import annotations

import fcntl
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import forward_ad
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import (
    final_experiment as baseline,
    harmony_experiment as hexp,
    io_influence_experiment as exp,
    io_influence_path as core,
    layerwise_harmony_path as lhp,
)
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, gelu_exact, rms_norm

STAGE1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
STAGE4_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
STAGE5_DIR = ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
OUT_DIR = ROOT / "records/development/2026-12-12-joint-deliberation-and-proposal"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(STAGE1B_DIR))
sys.path.insert(0, str(STAGE3_DIR))
sys.path.insert(0, str(STAGE4_DIR))
sys.path.insert(0, str(STAGE5_DIR))
sys.path.insert(0, str(OUT_DIR))

from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import copy_stock_to_memfd, write_tensors_to_memfd
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from stage5b_uv_chimera_recombination import ALPHA, RECORDER, Z23_SPECS, eval_unified_60_batch, read_gguf_tensor_f32
from carbon_test3_round2a_challenges_and_stars import audit_p2_dollar_safe_and_transitions, parse_physics_dollar_safe

BF16_REL_FLOOR = 2.0 ** -7  # Exact BF16 machine epsilon `0.0078125` (`Lean Section d/h`)
ISOTROPIC_RIDGE_GRID = (0.05, 0.25, 1.00, 4.00)


class QuietRightFilter:
    """Low-memory GPU Woodbury/Wiener right-hand quiet-cone operator `P_quiet(Z) = Z - (Z V^T) w V` (`Theorem m1`)."""

    def __init__(self, X_stay: torch.Tensor, kappa_in: float):
        # `X_stay: (N_stay, D_in)` float32 on GPU
        n_rows, d_in = X_stay.shape
        Xs = X_stay / math.sqrt(max(float(n_rows), 1.0))
        _, s, vh = torch.linalg.svd(Xs, full_matrices=False)
        s2 = s.double() ** 2
        tr_m = float(s2.sum().item())
        lam = max(float(kappa_in) * tr_m / float(d_in), 1e-18)
        self.vh = vh.detach()                           # (R, D_in) float32
        self.w = (s2 / (s2 + lam)).float().detach()     # (R,) float32

    def apply_right(self, Z: torch.Tensor) -> torch.Tensor:
        """Compute `Z @ P_quiet` for `Z: (..., D_in)` (works seamlessly with autograd VJP & forward_ad duals!)."""
        proj = F.linear(Z, self.vh)                     # (..., R) computes `Z @ vh.T`
        return Z - F.linear(proj * self.w, self.vh.T)   # (..., D_in) computes `Z - (proj * w) @ vh`


def unit_turn_and_gain(h_in: torch.Tensor, h_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_in = torch.linalg.norm(h_in, dim=-1, keepdim=True).clamp_min(1e-12)
    n_out = torch.linalg.norm(h_out, dim=-1, keepdim=True).clamp_min(1e-12)
    turn = (h_out / n_out) - (h_in / n_in)
    gain = torch.log(n_out.squeeze(-1)) - torch.log(n_in.squeeze(-1))
    return turn, gain


def prepare_half0_localization_and_parameters(
    fit_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    baseline_dir: Path,
    dev: torch.device,
) -> dict[str, Any]:
    """Run strictly Half-0 computation-only step localization + parameter-free noise-ratio derivation (`0` Half 1!)."""
    correct_fit = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
    steps_total = sum(int(m["steps"]) for m in fit_members)
    q_total = sum(int(m["question"]) for m in fit_members)
    fit_counts = [int(m["steps"]) for m in fit_members]

    cv_half = np.zeros(len(fit_members), dtype=bool)
    for grp in (~correct_fit, correct_fit):
        cv_half[np.flatnonzero(grp)[::2]] = True

    t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = exp._read_turn_prefix(
            baseline_dir / f"turn-{kind_i}-{layer_i}.f32",
            steps_total,
            expected_total_rows=steps_total + q_total,
        )

    loc_full = core.localize_cohort_steps(t_h0, fit_counts, correct_fit, device=dev)
    offs = loc_full["offsets"]
    gam = loc_full["gamma"]
    donors = loc_full["donor_global_rows"]
    c_m = loc_full["c_m"]
    w_m = loc_full["w_m"]

    # Derive parameter-free `kappa_in` & `kappa_out` strictly from Half-0 spotless clean LOO variance over total turn energy!
    clean_rel_noise_ratios: list[float] = []
    for k in range(2, len(order)):
        c_means = np.stack([t_h0[offs[ci][0] : offs[ci][1], k, :].mean(axis=0) for ci in c_m], axis=0).astype(np.float64)
        tot_e = float(np.mean(np.sum(c_means ** 2, axis=1)))
        var_e = float(np.mean(np.sum((c_means - c_means.mean(axis=0, keepdims=True)) ** 2, axis=1))) / max(len(c_m) - 1, 1)
        clean_rel_noise_ratios.append(var_e / max(tot_e, 1e-12))
    kappa_in = float(np.median(clean_rel_noise_ratios))     # Derived ~0.015-0.035 from Clean-60-v2 Half-0 clean LOO SNR
    kappa_out = float(np.percentile(clean_rel_noise_ratios, 75)) * 2.0

    # Build per-wrong-member active & pre-divergence step indices (in sequence coordinates) + clean pre-fork windows
    clean_pre_ranges: list[tuple[int, int]] = []
    # Measure median fractional onset of divergence on Half-0 wrong traces to align clean pre-divergence anchor window
    onsets_frac = []
    for wi in w_m:
        sw, ew = offs[wi]
        act = np.flatnonzero(gam[sw:ew] > 0.0)
        if act.size > 0:
            onsets_frac.append(float(act[0]) / float(max(ew - sw, 1)))
    med_onset_frac = float(np.median(onsets_frac)) if onsets_frac else 0.50

    for ci in c_m:
        s_len = fit_counts[ci]
        p0 = max(2, int(0.08 * s_len))
        p1 = max(p0 + 4, min(int(med_onset_frac * s_len), s_len - 2))
        clean_pre_ranges.append((p0, p1))

    wrong_specs: list[dict[str, Any]] = []
    for w_ord, wi in enumerate(w_m):
        m = fit_members[wi]
        q_len = int(m["question"])
        s_len = int(m["steps"])
        sw, ew = offs[wi]
        gw = gam[sw:ew]
        act_steps = np.flatnonzero(gw > 0.0)
        if act_steps.size == 0:
            continue
        a0 = int(act_steps[0])
        p0 = max(2, int(0.08 * s_len))
        p1 = max(p0 + 4, min(a0, s_len - 2))
        pre_seq_pos = list(range(q_len + p0, q_len + p1, 2))
        act_seq_pos = [q_len + int(r) for r in act_steps]
        g_vals = gw[act_steps].astype(np.float32)
        g_weights = g_vals / max(float(np.sum(g_vals)), 1e-12)  # Equal total weight `1.0` per active wrong answer

        # Donor local step indices `(K_act, N_clean)` inside each clean trace `c_j`
        d_local = np.empty((len(act_steps), len(c_m)), dtype=np.int64)
        for j_loc, ci in enumerate(c_m):
            sc, ec = offs[ci]
            d_local[:, j_loc] = np.clip(donors[sw + act_steps, j_loc] - sc, 0, (ec - sc) - 1)

        wrong_specs.append({
            "w_ord": w_ord,
            "mi": wi,
            "id": str(m["id"]),
            "fold0": bool(cv_half[wi]),
            "q_len": q_len,
            "s_len": s_len,
            "pre_seq_pos": pre_seq_pos,
            "act_seq_pos": act_seq_pos,
            "gamma_weights": g_weights,
            "donor_clean_local_steps": d_local,
        })

    del t_h0
    torch.cuda.empty_cache()

    return {
        "loc_full": loc_full,
        "cv_half": cv_half,
        "c_m": c_m,
        "w_m": w_m,
        "clean_pre_ranges": clean_pre_ranges,
        "wrong_specs": wrong_specs,
        "kappa_in": kappa_in,
        "kappa_out": kappa_out,
        "parameter_provenance": {
            "tau_emerge": {
                "value": round(float(loc_full["tau_emerge"]), 6),
                "measured_from": "Clean-60-v2 Half-0 spotless C_clean peak causal z_emerge second moment",
                "derivation": "sqrt(mean_{c in C_H0} max_s max(0, z_emerge(s))^2)",
                "scales_with": "trace length and beyond-0a clean variation",
            },
            "kappa_in": {
                "value": round(kappa_in, 6),
                "measured_from": "Clean-60-v2 Half-0 spotless C_clean leave-one-out mean turn variance ratio across blocks 1..34",
                "derivation": "median_k [ Var_LOO(mean_s T_{k,c}) / E(||mean_s T_{k,c}||^2) ]",
                "scales_with": "spotless clean cohort SNR and representation dimension",
            },
            "kappa_out": {
                "value": round(kappa_out, 6),
                "measured_from": "same Clean-60-v2 Half-0 spotless C_clean LOO turn variance distribution",
                "derivation": "2.0 * Q75_k [ Var_LOO(mean_s T_{k,c}) / E(||mean_s T_{k,c}||^2) ]",
                "scales_with": "spotless clean output carrier variance share",
            },
            "bf16_rel_stop_floor": {
                "value": BF16_REL_FLOOR,
                "measured_from": "IEEE-754 BF16 format (7 mantissa bits)",
                "derivation": "2^-7 = 0.0078125",
                "scales_with": "stored weight floating-point mantissa precision",
            },
        },
    }


def solve_subblock_cg_quiet(
    param_names: list[str],
    base_weights: dict[str, torch.Tensor],
    quiet_filters: dict[str, QuietRightFilter],
    eval_residual_chunks: Any,  # `(override_dict, w_indices) -> torch.Tensor (1D float32)`
    f0_indices: list[int],
    f1_indices: list[int],
    all_indices: list[int],
    dev: torch.device,
    cg_iters: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Solve `(J_Theta^T J_Theta + lam * h_ref * I) Theta = -J_Theta^T r` via exact VJP+JVP CG in `Theta`-space
    with 2-fold answer-isolated CV (`Fold 0 <-> Fold 1`) and exact RNE-BF16 nonlinear line search (`Theorems m1, m7`).
    """
    shapes = {n: base_weights[n].shape for n in param_names}

    def _override_from_theta(theta_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {n: base_weights[n] + quiet_filters[n].apply_right(theta_dict[n]) for n in param_names}

    def _loss_subset(override_w: dict[str, torch.Tensor], subset: list[int]) -> float:
        with torch.no_grad():
            r = eval_residual_chunks(override_w, subset)
            return float((r.double() ** 2).sum().item())

    def _vjp_theta(subset: list[int]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        th_leaves = {n: torch.zeros(shapes[n], device=dev, dtype=torch.float32, requires_grad=True) for n in param_names}
        ov = _override_from_theta(th_leaves)
        r = eval_residual_chunks(ov, subset)
        loss_half = 0.5 * (r * r).sum()
        grads = torch.autograd.grad(loss_half, [th_leaves[n] for n in param_names], allow_unused=True)
        g_map = {
            n: (torch.zeros(shapes[n], device=dev, dtype=torch.float64) if gr is None else gr.detach().double())
            for n, gr in zip(param_names, grads)
        }
        return r.detach(), g_map

    def _jtj_apply(subset: list[int], p_map: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Exact Gauss-Newton matrix-vector product `J_Theta^T (J_Theta p)` using forward_ad JVP + reverse VJP!"""
        with torch.no_grad(), forward_ad.dual_level():
            duals = {
                n: forward_ad.make_dual(
                    torch.zeros(shapes[n], device=dev, dtype=torch.float32),
                    p_map[n].float(),
                )
                for n in param_names
            }
            ov_d = _override_from_theta(duals)
            r_d = eval_residual_chunks(ov_d, subset)
            _, jvp_v = forward_ad.unpack_dual(r_d)
            if jvp_v is None:
                return {n: torch.zeros(shapes[n], device=dev, dtype=torch.float64) for n in param_names}
            jvp_det = jvp_v.detach()

        th_leaves = {n: torch.zeros(shapes[n], device=dev, dtype=torch.float32, requires_grad=True) for n in param_names}
        ov = _override_from_theta(th_leaves)
        r = eval_residual_chunks(ov, subset)
        lin = (r * jvp_det).sum()
        grads = torch.autograd.grad(lin, [th_leaves[n] for n in param_names], allow_unused=True)
        return {
            n: (torch.zeros(shapes[n], device=dev, dtype=torch.float64) if gr is None else gr.detach().double())
            for n, gr in zip(param_names, grads)
        }

    def _run_cg(subset: list[int], g_map: dict[str, torch.Tensor], h_ref: float, lam: float, iters: int) -> dict[str, torch.Tensor]:
        reg = max(float(lam) * float(h_ref), 1e-10)
        x_m = {n: torch.zeros_like(g_map[n]) for n in param_names}
        r_m = {n: -g_map[n].clone() for n in param_names}
        p_m = {n: r_m[n].clone() for n in param_names}
        rs_old = sum(float((r_m[n] * r_m[n]).sum().item()) for n in param_names)
        if rs_old <= 1e-20:
            return x_m
        for _ in range(iters):
            jtj_p = _jtj_apply(subset, p_m)
            ap_m = {n: jtj_p[n] + reg * p_m[n] for n in param_names}
            p_ap = sum(float((p_m[n] * ap_m[n]).sum().item()) for n in param_names)
            if p_ap <= 1e-24:
                break
            alpha_cg = rs_old / p_ap
            for n in param_names:
                x_m[n].add_(p_m[n], alpha=alpha_cg)
                r_m[n].add_(ap_m[n], alpha=-alpha_cg)
            rs_new = sum(float((r_m[n] * r_m[n]).sum().item()) for n in param_names)
            if rs_new <= 1e-12 * rs_old:
                break
            beta_cg = rs_new / rs_old
            for n in param_names:
                p_m[n].mul_(beta_cg).add_(r_m[n])
            rs_old = rs_new
        return x_m

    base_ov = {n: base_weights[n] for n in param_names}
    loss_all_0 = _loss_subset(base_ov, all_indices)
    if loss_all_0 <= 1e-11:
        return base_ov, {"written": False, "loss_before": loss_all_0, "loss_after": loss_all_0}

    _, g_all = _vjp_theta(all_indices)
    g_norm_sq = sum(float((g_all[n] * g_all[n]).sum().item()) for n in param_names)
    if g_norm_sq <= 1e-18:
        return base_ov, {"written": False, "loss_before": loss_all_0, "loss_after": loss_all_0}

    # Estimate isotropic active reference curvature `h_ref = ||J_Theta g||^2 / ||g||^2` (1 JVP, exact Rayleigh quotient!)
    with torch.no_grad(), forward_ad.dual_level():
        duals_g = {
            n: forward_ad.make_dual(torch.zeros(shapes[n], device=dev, dtype=torch.float32), g_all[n].float())
            for n in param_names
        }
        _, jg = forward_ad.unpack_dual(eval_residual_chunks(_override_from_theta(duals_g), all_indices))
        jg_sq = float((jg.double() ** 2).sum().item()) if jg is not None else 0.0
    h_ref = max(jg_sq / max(g_norm_sq, 1e-18), 1e-6)

    # 2-fold answer-isolated CV (`Fold 0 -> Fold 1` and `Fold 1 -> Fold 0`) to pick dimensionless `lam`
    _, g_f0 = _vjp_theta(f0_indices)
    _, g_f1 = _vjp_theta(f1_indices)
    loss_f1_0 = _loss_subset(base_ov, f1_indices)
    loss_f0_0 = _loss_subset(base_ov, f0_indices)
    best_lam = ISOTROPIC_RIDGE_GRID[-1]
    best_cv_gain = -1e18

    for lam in ISOTROPIC_RIDGE_GRID:
        th_0 = _run_cg(f0_indices, g_f0, h_ref * 0.5, lam, iters=max(4, cg_iters - 3))
        th_1 = _run_cg(f1_indices, g_f1, h_ref * 0.5, lam, iters=max(4, cg_iters - 3))
        ov_0 = {
            n: core.rounded_bf16_exact(base_weights[n] + quiet_filters[n].apply_right(th_0[n].float()))
            for n in param_names
        }
        ov_1 = {
            n: core.rounded_bf16_exact(base_weights[n] + quiet_filters[n].apply_right(th_1[n].float()))
            for n in param_names
        }
        cv_gain = (loss_f1_0 - _loss_subset(ov_0, f1_indices)) + (loss_f0_0 - _loss_subset(ov_1, f0_indices))
        if cv_gain > best_cv_gain:
            best_cv_gain = cv_gain
            best_lam = lam

    # Full Half-0 CG solve at CV-selected `best_lam` + exact RNE-BF16 nonlinear decrease line search
    th_full = _run_cg(all_indices, g_all, h_ref, best_lam, iters=cg_iters)
    dW_full = {n: quiet_filters[n].apply_right(th_full[n].float()).detach() for n in param_names}

    best_ov = base_ov
    best_loss = loss_all_0
    chosen_alpha = 0.0
    for alpha in (1.0, 0.5, 0.25, 0.125):
        cand_ov = {n: core.rounded_bf16_exact(base_weights[n] + alpha * dW_full[n]) for n in param_names}
        l_cand = _loss_subset(cand_ov, all_indices)
        if l_cand < best_loss:
            best_loss = l_cand
            best_ov = cand_ov
            chosen_alpha = alpha
            break

    written = chosen_alpha > 0.0
    rel_dw = 0.0
    if written:
        num_sq = sum(float(((best_ov[n] - base_weights[n]).double() ** 2).sum().item()) for n in param_names)
        den_sq = sum(float((base_weights[n].double() ** 2).sum().item()) for n in param_names)
        rel_dw = math.sqrt(num_sq / max(den_sq, 1e-18))

    return best_ov, {
        "written": written,
        "selected_lam": best_lam,
        "cv_heldout_gain": round(best_cv_gain, 6),
        "alpha": chosen_alpha,
        "loss_before": round(loss_all_0, 6),
        "loss_after": round(best_loss, 6),
        "rel_dw_pct": round(100.0 * rel_dw, 4),
    }


def train_influencestar_clean60_half0(
    mode: str,  # `"70core"` or `"coadapted197"`
    tok: Tokenizer,
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    prep: dict[str, Any],
    lock_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Train `InfluenceStar` (`70core` or `coadapted197`) causally layer-by-layer on `Clean-60-v2` Half 0 (`0` Half 1!)."""
    t0 = time.monotonic()
    dev = torch.device("cuda:0")

    # 16 unlabeled Half-0 background prefixes (8 Symbolic Half-0 + 8 Physics Half-0) for multi-context carrier whitening
    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_h0 = [r for r in s48 if int(r["half"]) == 0 and r["scores"]["ended"]][:8]
    bg_seqs: list[list[int]] = []
    active_toks: set[int] = set()
    for r in sym_h0:
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        seq = p_toks + [int(t) for t in r["gen_toks"][:112]]
        active_toks.update(seq)
        bg_seqs.append(seq)

    c60_seqs: list[list[int]] = []
    for m in fit_members:
        seq = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(seq)
        c60_seqs.append(seq)

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=True
        )
        stock_snapshot = {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in model.weights.items()}

        c_m = prep["c_m"]
        wrong_specs = prep["wrong_specs"]
        clean_pre_ranges = prep["clean_pre_ranges"]
        kappa_in = float(prep["kappa_in"])
        kappa_out = float(prep["kappa_out"])

        f0_w_idx = [i for i, ws in enumerate(wrong_specs) if ws["fold0"]]
        f1_w_idx = [i for i, ws in enumerate(wrong_specs) if not ws["fold0"]]
        all_w_idx = list(range(len(wrong_specs)))

        # Precompute spotless Stock Clean `C_clean` relational transitions `(turn, gain)` at every block `(0..69)` ONCE!
        print(f"  [{mode}] Capturing spotless Half-0 Clean relational manifold + initial embedding stream...", flush=True)
        clean_rel_turns_by_pos: list[torch.Tensor] = [torch.empty(0) for _ in range(70)]
        clean_pre_turns_list: list[list[torch.Tensor]] = [[] for _ in range(70)]
        clean_full_turns_list: list[list[torch.Tensor]] = [[] for _ in range(70)]

        with torch.no_grad():
            for j_loc, ci in enumerate(c_m):
                toks = c60_seqs[ci]
                L = len(toks)
                q_len = int(fit_members[ci]["question"])
                s_len = int(fit_members[ci]["steps"])
                p0, p1 = clean_pre_ranges[j_loc]
                x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
                per = model.per_layer_input(x, toks)
                kc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for l in range(35):
                    if l < model.keys_from:
                        kc[l] = model.keys(l, x, L)
                    k, v = kc[model.keys_of(l)]
                    a = x + model.attention(l, x, L, k, v)
                    b = a + model.feed_forward(l, a)
                    ta, _ = unit_turn_and_gain(x[q_len : q_len + s_len], a[q_len : q_len + s_len])
                    tf, _ = unit_turn_and_gain(a[q_len : q_len + s_len], b[q_len : q_len + s_len])
                    clean_full_turns_list[2 * l].append(ta.detach().cpu())
                    clean_pre_turns_list[2 * l].append(ta[p0:p1].mean(dim=0, keepdim=True).detach().cpu())
                    clean_full_turns_list[2 * l + 1].append(tf.detach().cpu())
                    clean_pre_turns_list[2 * l + 1].append(tf[p0:p1].mean(dim=0, keepdim=True).detach().cpu())
                    c_out = b + model.third(l, b, per[:, l])
                    x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out

            # Precompute spotless clean relational LOO hull radii per block `(0..69)`!
            r_rel_hull_by_pos = np.zeros(70, dtype=np.float64)
            for pos_k in range(1, 70):
                # Sample representative clean active donor transitions across the 15 clean traces
                c_rep = torch.cat(
                    [
                        (
                            clean_full_turns_list[pos_k][j][clean_pre_ranges[j][1] : clean_pre_ranges[j][1] + 16].mean(dim=0, keepdim=True)
                            - clean_pre_turns_list[pos_k][j]
                        ).to(dev)
                        for j in range(len(c_m))
                    ],
                    dim=0,
                )  # (15, 1536)
                loo_sq = []
                for j in range(len(c_m)):
                    oth = torch.cat([c_rep[:j], c_rep[j + 1 :]], dim=0).unsqueeze(0)
                    pj = lhp.project_convex_hull_batch(oth, c_rep[j : j + 1], iters=50).float()
                    loo_sq.append(float(((c_rep[j : j + 1] - pj).double() ** 2).sum().item()))
                r_rel_hull_by_pos[pos_k] = math.sqrt(max(float(np.mean(loo_sq)), 1e-12))

        # Open-ended outer causal pass loop (`0` arbitrary `max_passes` cap — stops strictly on computational trace criteria!)
        pass_summaries: list[dict[str, Any]] = []
        prev_pass_total_loss: float | None = None
        pass_idx = 0

        while True:
            pass_idx += 1
            t_pass = time.monotonic()
            blocks_written = 0
            blocks_inside_resolution = 0
            blocks_diverging = 0
            pass_loss_before = 0.0
            pass_loss_after = 0.0
            block_logs: list[dict[str, Any]] = []

            # Initialize live stream states `x_c60[0..29]` + `per_c60[0..29]` and `x_bg[0..7]` + `per_bg[0..7]` at Layer 0!
            with torch.no_grad():
                x_c60 = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in c60_seqs]
                per_c60 = [model.per_layer_input(x0, s) for x0, s in zip(x_c60, c60_seqs)]
                x_bg = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in bg_seqs]
                per_bg = [model.per_layer_input(x0, s) for x0, s in zip(x_bg, bg_seqs)]

            kc_shared_c60: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(c60_seqs))]
            kc_shared_bg: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(bg_seqs))]

            for l in range(35):
                p = f"blk.{l}"
                n_hd = model.head_width(l)

                # ==============================================================================
                # SUB-BLOCK `l.a` (Attention of layer `l`; `0a` strictly untouched for Control C1!)
                # ==============================================================================
                if l == 0:
                    with torch.no_grad():
                        a_c60 = []
                        for i, x in enumerate(x_c60):
                            L_i = x.shape[0]
                            k0, v0 = model.keys(0, x, L_i)
                            a_c60.append(x + model.attention(0, x, L_i, k0, v0))
                        a_bg = []
                        for i, x in enumerate(x_bg):
                            L_i = x.shape[0]
                            k0, v0 = model.keys(0, x, L_i)
                            a_bg.append(x + model.attention(0, x, L_i, k0, v0))
                else:
                    pos_k = 2 * l
                    if mode == "70core":
                        pnames_a = [f"{p}.attn_output.weight"]
                    else:
                        if l < model.keys_from:
                            v_part = [f"{p}.attn_v.weight"] if f"{p}.attn_v.weight" in model.weights else []
                            pnames_a = [f"{p}.attn_q.weight", f"{p}.attn_k.weight", *v_part, f"{p}.attn_output.weight"]
                        else:
                            pnames_a = [f"{p}.attn_q.weight", f"{p}.attn_output.weight"]

                    # 1. Gather unlabeled stay inputs (`bg_seqs` + intact wrong steps + clean steps) & current turns
                    with torch.no_grad():
                        stay_an_list: list[torch.Tensor] = []
                        stay_mix_list: list[torch.Tensor] = []
                        stay_turn_out_list: list[torch.Tensor] = []

                        for i, x in enumerate(x_bg):
                            L_i = x.shape[0]
                            sub = list(range(4, L_i, 3))
                            kl, vl = model.keys(l, x, L_i) if l < model.keys_from else kc_shared_bg[i][model.keys_of(l)]
                            cos_r, sin_r = model.rotation(l, L_i)
                            h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                            qp = F.linear(h_an, model.w(f"{p}.attn_q.weight")).view(L_i, model.heads, n_hd)
                            q = apply_rope(rms_norm(qp, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                            sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                            mx = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd)
                            ao = x + rms_norm(F.linear(mx, model.w(f"{p}.attn_output.weight")), model.w(f"{p}.post_attention_norm.weight"), model.norm_eps)
                            ta_bg, _ = unit_turn_and_gain(x[sub], ao[sub])
                            stay_an_list.append(h_an[sub])
                            stay_mix_list.append(mx[sub])
                            stay_turn_out_list.append(ta_bg)

                        cur_a_c60_preview: list[torch.Tensor] = []
                        cur_mix_c60_preview: list[torch.Tensor] = []
                        for i, x in enumerate(x_c60):
                            L_i = x.shape[0]
                            q_i = int(fit_members[i]["question"])
                            s_i = int(fit_members[i]["steps"])
                            kl, vl = model.keys(l, x, L_i) if l < model.keys_from else kc_shared_c60[i][model.keys_of(l)]
                            cos_r, sin_r = model.rotation(l, L_i)
                            h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                            qp = F.linear(h_an, model.w(f"{p}.attn_q.weight")).view(L_i, model.heads, n_hd)
                            q = apply_rope(rms_norm(qp, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                            sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                            mx = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd)
                            ao = x + rms_norm(F.linear(mx, model.w(f"{p}.attn_output.weight")), model.w(f"{p}.post_attention_norm.weight"), model.norm_eps)
                            cur_a_c60_preview.append(ao)
                            cur_mix_c60_preview.append(mx)
                            sub_c = list(range(q_i, q_i + min(s_i, 120), 6))
                            if sub_c:
                                ta_c, _ = unit_turn_and_gain(x[sub_c], ao[sub_c])
                                stay_an_list.append(h_an[sub_c])
                                stay_mix_list.append(mx[sub_c])
                                stay_turn_out_list.append(ta_c)

                        X_stay_an = torch.cat(stay_an_list, dim=0)
                        X_stay_mix = torch.cat(stay_mix_list, dim=0)
                        T_stay_out = torch.cat(stay_turn_out_list, dim=0)
                        del stay_an_list, stay_mix_list, stay_turn_out_list

                        qf_mix = QuietRightFilter(X_stay_mix, kappa_in=kappa_in)
                        qfilters_a: dict[str, QuietRightFilter] = {f"{p}.attn_output.weight": qf_mix}
                        if mode != "70core":
                            qf_an = QuietRightFilter(X_stay_an, kappa_in=kappa_in)
                            for pn in pnames_a:
                                if pn != f"{p}.attn_output.weight":
                                    qfilters_a[pn] = qf_an
                        P_out_filter_a = QuietRightFilter(T_stay_out, kappa_in=kappa_out)
                        del X_stay_an, X_stay_mix, T_stay_out

                        # 2. Build Intact-Deconfounded Intra-Trajectory Relational Transition Targets (`Theorems j3 + m5`)
                        rel_targets_a: list[torch.Tensor] = []
                        outside_any_a = False
                        r_ball_a = float(r_rel_hull_by_pos[pos_k])

                        for ws in wrong_specs:
                            mi = ws["mi"]
                            xw = x_c60[mi]
                            aw = cur_a_c60_preview[mi]
                            t_pre, _ = unit_turn_and_gain(xw[ws["pre_seq_pos"]], aw[ws["pre_seq_pos"]])
                            t_act, _ = unit_turn_and_gain(xw[ws["act_seq_pos"]], aw[ws["act_seq_pos"]])
                            t_pre_mean = t_pre.mean(dim=0, keepdim=True)
                            rel_cur = t_act - t_pre_mean  # (K_act, 1536)

                            # Matched clean donor relational transitions `(K_act, 15, 1536)`
                            d_loc = ws["donor_clean_local_steps"]
                            d_stack = torch.stack(
                                [
                                    (
                                        clean_full_turns_list[pos_k][j].index_select(0, torch.tensor(d_loc[:, j]))
                                        - clean_pre_turns_list[pos_k][j]
                                    ).to(dev)
                                    for j in range(len(c_m))
                                ],
                                dim=1,
                            )
                            p_hull = lhp.project_convex_hull_batch(d_stack, rel_cur, iters=60).float()
                            diff = rel_cur - p_hull
                            dist = torch.linalg.norm(diff, dim=-1, keepdim=True).clamp_min(1e-12)
                            outside = (dist.squeeze(-1) > r_ball_a)
                            if bool(outside.any().item()):
                                outside_any_a = True
                            tube_rel = torch.where(
                                dist <= r_ball_a,
                                rel_cur,
                                p_hull + (r_ball_a / dist) * diff,
                            )
                            # Intact-deconfounded target shift (`Theorem m5`): only pull emergent quiet-output component!
                            deconf_shift = P_out_filter_a.apply_right(tube_rel - rel_cur)
                            rel_targets_a.append((rel_cur + deconf_shift).detach())

                        del cur_a_c60_preview

                    blocks_diverging += 1
                    if not outside_any_a:
                        blocks_inside_resolution += 1

                    # 3. Solve sub-block `l.a` via Quiet-Cone CG + 2-Fold CV + BF16 Line Search
                    pre_act_pos_tensors = [
                        (
                            torch.tensor(ws["pre_seq_pos"], device=dev, dtype=torch.long),
                            torch.tensor(ws["act_seq_pos"], device=dev, dtype=torch.long),
                            torch.tensor(ws["pre_seq_pos"] + ws["act_seq_pos"], device=dev, dtype=torch.long),
                            torch.tensor(ws["gamma_weights"], device=dev, dtype=torch.float32).sqrt().unsqueeze(-1),
                        )
                        for ws in wrong_specs
                    ]

                    def _eval_res_a(ov_w: dict[str, torch.Tensor], sub_w: list[int]) -> torch.Tensor:
                        chunks: list[torch.Tensor] = []
                        for idx_w in sub_w:
                            ws = wrong_specs[idx_w]
                            mi = ws["mi"]
                            xw = x_c60[mi]
                            L_i = xw.shape[0]
                            p_idx, a_idx, u_idx, sqrt_gw = pre_act_pos_tensors[idx_w]
                            n_pre = p_idx.shape[0]

                            if mode == "70core":
                                mx_u = cur_mix_c60_preview[mi].index_select(0, u_idx)
                                x_u = xw.index_select(0, u_idx)
                                a_u = x_u + rms_norm(
                                    F.linear(mx_u, ov_w[f"{p}.attn_output.weight"]),
                                    model.w(f"{p}.post_attention_norm.weight"),
                                    model.norm_eps,
                                )
                            elif l >= model.keys_from:
                                kl, vl = kc_shared_c60[mi][model.keys_of(l)]
                                x_u = xw.index_select(0, u_idx)
                                a_u = x_u + model.attention_at_positions(l, x_u, u_idx, L_i, kl, vl, override=ov_w)
                            else:
                                kl, vl = model.keys(l, xw, L_i, override=ov_w)
                                x_u = xw.index_select(0, u_idx)
                                a_u = x_u + model.attention_at_positions(l, x_u, u_idx, L_i, kl, vl, override=ov_w)

                            t_u, _ = unit_turn_and_gain(x_u, a_u)
                            t_pre_m = t_u[:n_pre].mean(dim=0, keepdim=True)
                            rel_u = t_u[n_pre:] - t_pre_m
                            res_w = sqrt_gw * (rel_u - rel_targets_a[idx_w])
                            chunks.append(res_w.reshape(-1))
                        return torch.cat(chunks, dim=0)

                    base_w_a = {n: model.w(n).detach().clone() for n in pnames_a}
                    best_ov_a, info_a = solve_subblock_cg_quiet(
                        pnames_a, base_w_a, qfilters_a, _eval_res_a, f0_w_idx, f1_w_idx, all_w_idx, dev, cg_iters=7
                    )
                    del cur_mix_c60_preview, rel_targets_a, qfilters_a, P_out_filter_a

                    if info_a["written"]:
                        blocks_written += 1
                        with torch.no_grad():
                            for n, val in best_ov_a.items():
                                model.weights[n].copy_(val.to(dtype=model.weights[n].dtype))
                    pass_loss_before += float(info_a["loss_before"])
                    pass_loss_after += float(info_a["loss_after"])
                    block_logs.append({"block": f"{l}a", **info_a})

                    # Causal propagation of installed BF16 weights of `l.a` into `a_c60` and `a_bg` (`Lean Theorem i1`)!
                    with torch.no_grad():
                        a_c60 = []
                        for i, x in enumerate(x_c60):
                            L_i = x.shape[0]
                            if l < model.keys_from:
                                kl, vl = model.keys(l, x, L_i)
                                if l in (13, 14):
                                    kc_shared_c60[i][l] = (kl, vl)
                            else:
                                kl, vl = kc_shared_c60[i][model.keys_of(l)]
                            a_c60.append(x + model.attention(l, x, L_i, kl, vl))
                        a_bg = []
                        for i, x in enumerate(x_bg):
                            L_i = x.shape[0]
                            if l < model.keys_from:
                                kl, vl = model.keys(l, x, L_i)
                                if l in (13, 14):
                                    kc_shared_bg[i][l] = (kl, vl)
                            else:
                                kl, vl = kc_shared_bg[i][model.keys_of(l)]
                            a_bg.append(x + model.attention(l, x, L_i, kl, vl))

                # ==============================================================================
                # SUB-BLOCK `l.f` (Feed-Forward of layer `l` — `0f..34f`)
                # ==============================================================================
                pos_f = 2 * l + 1
                if mode == "70core":
                    pnames_f = [f"{p}.ffn_down.weight"]
                else:
                    pnames_f = [f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight", f"{p}.ffn_down.weight"]

                with torch.no_grad():
                    stay_fn_list: list[torch.Tensor] = []
                    stay_hid_list: list[torch.Tensor] = []
                    stay_turn_f_list: list[torch.Tensor] = []

                    for i, a in enumerate(a_bg):
                        L_i = a.shape[0]
                        sub = list(range(4, L_i, 3))
                        a_sub = a[sub]
                        h_fn = rms_norm(a_sub, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
                        hid = gelu_exact(F.linear(h_fn, model.w(f"{p}.ffn_gate.weight"))) * F.linear(h_fn, model.w(f"{p}.ffn_up.weight"))
                        bo = a_sub + rms_norm(F.linear(hid, model.w(f"{p}.ffn_down.weight")), model.w(f"{p}.post_ffw_norm.weight"), model.norm_eps)
                        tf_bg, _ = unit_turn_and_gain(a_sub, bo)
                        stay_fn_list.append(h_fn)
                        stay_hid_list.append(hid)
                        stay_turn_f_list.append(tf_bg)

                    for i, a in enumerate(a_c60):
                        q_i = int(fit_members[i]["question"])
                        s_i = int(fit_members[i]["steps"])
                        sub_c = list(range(q_i, q_i + min(s_i, 120), 6))
                        if sub_c:
                            a_sub = a[sub_c]
                            h_fn = rms_norm(a_sub, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
                            hid = gelu_exact(F.linear(h_fn, model.w(f"{p}.ffn_gate.weight"))) * F.linear(h_fn, model.w(f"{p}.ffn_up.weight"))
                            bo = a_sub + rms_norm(F.linear(hid, model.w(f"{p}.ffn_down.weight")), model.w(f"{p}.post_ffw_norm.weight"), model.norm_eps)
                            tf_c, _ = unit_turn_and_gain(a_sub, bo)
                            stay_fn_list.append(h_fn)
                            stay_hid_list.append(hid)
                            stay_turn_f_list.append(tf_c)

                    X_stay_fn = torch.cat(stay_fn_list, dim=0)
                    X_stay_hid = torch.cat(stay_hid_list, dim=0)
                    T_stay_f = torch.cat(stay_turn_f_list, dim=0)
                    del stay_fn_list, stay_hid_list, stay_turn_f_list

                    qf_hid = QuietRightFilter(X_stay_hid, kappa_in=kappa_in)
                    qfilters_f: dict[str, QuietRightFilter] = {f"{p}.ffn_down.weight": qf_hid}
                    if mode != "70core":
                        qf_fn = QuietRightFilter(X_stay_fn, kappa_in=kappa_in)
                        qfilters_f[f"{p}.ffn_gate.weight"] = qf_fn
                        qfilters_f[f"{p}.ffn_up.weight"] = qf_fn
                    P_out_filter_f = QuietRightFilter(T_stay_f, kappa_in=kappa_out)
                    del X_stay_fn, X_stay_hid, T_stay_f

                    # Build targets & tokenwise inputs for `wrong_specs`
                    rel_targets_f: list[torch.Tensor] = []
                    a_u_cached: list[torch.Tensor] = []
                    hid_u_cached: list[torch.Tensor] = []
                    n_pre_cached: list[int] = []
                    sqrt_gw_cached: list[torch.Tensor] = []
                    outside_any_f = False
                    r_ball_f = float(r_rel_hull_by_pos[pos_f])

                    for ws in wrong_specs:
                        mi = ws["mi"]
                        aw = a_c60[mi]
                        u_pos = ws["pre_seq_pos"] + ws["act_seq_pos"]
                        n_pre = len(ws["pre_seq_pos"])
                        u_idx = torch.tensor(u_pos, device=dev, dtype=torch.long)
                        a_u = aw.index_select(0, u_idx)
                        h_fn_u = rms_norm(a_u, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
                        hid_u = gelu_exact(F.linear(h_fn_u, model.w(f"{p}.ffn_gate.weight"))) * F.linear(h_fn_u, model.w(f"{p}.ffn_up.weight"))
                        b_u = a_u + rms_norm(F.linear(hid_u, model.w(f"{p}.ffn_down.weight")), model.w(f"{p}.post_ffw_norm.weight"), model.norm_eps)

                        t_u, _ = unit_turn_and_gain(a_u, b_u)
                        t_pre_m = t_u[:n_pre].mean(dim=0, keepdim=True)
                        rel_cur = t_u[n_pre:] - t_pre_m

                        d_loc = ws["donor_clean_local_steps"]
                        d_stack = torch.stack(
                            [
                                (
                                    clean_full_turns_list[pos_f][j].index_select(0, torch.tensor(d_loc[:, j]))
                                    - clean_pre_turns_list[pos_f][j]
                                ).to(dev)
                                for j in range(len(c_m))
                            ],
                            dim=1,
                        )
                        p_hull = lhp.project_convex_hull_batch(d_stack, rel_cur, iters=60).float()
                        diff = rel_cur - p_hull
                        dist = torch.linalg.norm(diff, dim=-1, keepdim=True).clamp_min(1e-12)
                        if bool((dist.squeeze(-1) > r_ball_f).any().item()):
                            outside_any_f = True
                        tube_rel = torch.where(
                            dist <= r_ball_f,
                            rel_cur,
                            p_hull + (r_ball_f / dist) * diff,
                        )
                        deconf_shift = P_out_filter_f.apply_right(tube_rel - rel_cur)
                        rel_targets_f.append((rel_cur + deconf_shift).detach())
                        a_u_cached.append(a_u.detach())
                        if mode == "70core":
                            hid_u_cached.append(hid_u.detach())
                        n_pre_cached.append(n_pre)
                        sqrt_gw_cached.append(torch.tensor(ws["gamma_weights"], device=dev, dtype=torch.float32).sqrt().unsqueeze(-1))

                blocks_diverging += 1
                if not outside_any_f:
                    blocks_inside_resolution += 1

                def _eval_res_f(ov_w: dict[str, torch.Tensor], sub_w: list[int]) -> torch.Tensor:
                    chunks: list[torch.Tensor] = []
                    for idx_w in sub_w:
                        a_u = a_u_cached[idx_w]
                        n_pre = n_pre_cached[idx_w]
                        if mode == "70core":
                            hid_u = hid_u_cached[idx_w]
                            b_u = a_u + rms_norm(
                                F.linear(hid_u, ov_w[f"{p}.ffn_down.weight"]),
                                model.w(f"{p}.post_ffw_norm.weight"),
                                model.norm_eps,
                            )
                        else:
                            b_u = a_u + model.feed_forward(l, a_u, override=ov_w)
                        t_u, _ = unit_turn_and_gain(a_u, b_u)
                        rel_u = t_u[n_pre:] - t_u[:n_pre].mean(dim=0, keepdim=True)
                        chunks.append((sqrt_gw_cached[idx_w] * (rel_u - rel_targets_f[idx_w])).reshape(-1))
                    return torch.cat(chunks, dim=0)

                base_w_f = {n: model.w(n).detach().clone() for n in pnames_f}
                best_ov_f, info_f = solve_subblock_cg_quiet(
                    pnames_f, base_w_f, qfilters_f, _eval_res_f, f0_w_idx, f1_w_idx, all_w_idx, dev, cg_iters=7
                )
                del rel_targets_f, a_u_cached, hid_u_cached, qfilters_f, P_out_filter_f

                if info_f["written"]:
                    blocks_written += 1
                    with torch.no_grad():
                        for n, val in best_ov_f.items():
                            model.weights[n].copy_(val.to(dtype=model.weights[n].dtype))
                pass_loss_before += float(info_f["loss_before"])
                pass_loss_after += float(info_f["loss_after"])
                block_logs.append({"block": f"{l}f", **info_f})

                # Causal propagation through `l.f` + frozen `third` (PLE) + frozen `layer_output_scale` into `l + 1`!
                with torch.no_grad():
                    next_x_c60 = []
                    for i, a in enumerate(a_c60):
                        b = a + model.feed_forward(l, a)
                        c_out = b + model.third(l, b, per_c60[i][:, l])
                        next_x_c60.append(c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out)
                    x_c60 = next_x_c60

                    next_x_bg = []
                    for i, a in enumerate(a_bg):
                        b = a + model.feed_forward(l, a)
                        c_out = b + model.third(l, b, per_bg[i][:, l])
                        next_x_bg.append(c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out)
                    x_bg = next_x_bg
                    del a_c60, a_bg

            dt_pass = time.monotonic() - t_pass
            rel_drop_within_pass = (pass_loss_before - pass_loss_after) / max(pass_loss_before, 1e-12)
            rel_drop_across_pass = (
                (prev_pass_total_loss - pass_loss_after) / max(prev_pass_total_loss, 1e-12)
                if prev_pass_total_loss is not None
                else rel_drop_within_pass
            )

            print(
                f"  [{mode}] Pass {pass_idx} ({dt_pass:.1f}s) | written={blocks_written}/69 | "
                f"inside_res={blocks_inside_resolution}/{blocks_diverging} | "
                f"rel_loss: {pass_loss_before:.4f} -> {pass_loss_after:.4f} "
                f"(within_drop={100*rel_drop_within_pass:+.2f}%, cross_pass_drop={100*rel_drop_across_pass:+.2f}%)",
                flush=True,
            )
            pass_summaries.append({
                "pass": pass_idx,
                "elapsed_s": round(dt_pass, 2),
                "blocks_written": blocks_written,
                "blocks_inside_resolution": blocks_inside_resolution,
                "blocks_diverging": blocks_diverging,
                "rel_loss_before": round(pass_loss_before, 6),
                "rel_loss_after": round(pass_loss_after, 6),
                "rel_drop_within_pass": round(rel_drop_within_pass, 5),
                "rel_drop_across_pass": round(rel_drop_across_pass, 5),
            })

            # Open-ended purely computational stop rule (`0` `max_passes` cap!):
            if blocks_inside_resolution == blocks_diverging:
                stop_reason = "wrong_trace_reached_clean_relational_resolution"
                break
            if blocks_written == 0:
                stop_reason = "bf16_weight_fixed_point"
                break
            if prev_pass_total_loss is not None and rel_drop_across_pass < BF16_REL_FLOOR:
                stop_reason = "causal_pass_improvement_below_bf16_floor"
                break
            prev_pass_total_loss = pass_loss_after

        # Extract changed float32 deltas `(W_final - W_stock)` for all modified matrices (`0` PLE, `0` 1D norms!)
        trained_deltas: dict[str, np.ndarray] = {}
        total_bf16_entries_changed = 0
        rel_norms: list[float] = []
        with torch.no_grad():
            for name, w_cur in model.weights.items():
                w0 = stock_snapshot[name].to(device=w_cur.device, dtype=w_cur.dtype)
                diff = w_cur - w0
                ch = int((diff != 0).sum().item())
                if ch > 0:
                    assert not any(s in name for s in ("inp_gate", "proj", "post_norm", "norm", "scale", "embd")), f"Forbidden tensor modified: {name}"
                    assert not name.startswith("blk.0.attn_"), f"Control C1 violation on 0a: {name}"
                    total_bf16_entries_changed += ch
                    rn = float(torch.linalg.norm(diff.double()).item() / max(torch.linalg.norm(w0.double()).item(), 1e-12))
                    rel_norms.append(rn)
                    trained_deltas[name] = diff.float().cpu().numpy()

        del model, stock_snapshot, clean_full_turns_list, clean_pre_turns_list
        gc.collect()
        torch.cuda.empty_cache()

    train_meta = {
        "mode": mode,
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "passes_executed": pass_idx,
        "stop_reason": stop_reason,
        "matrices_modified": len(trained_deltas),
        "total_bf16_entries_changed": total_bf16_entries_changed,
        "median_rel_dw_pct": round(100.0 * float(np.median(rel_norms)) if rel_norms else 0.0, 4),
        "max_rel_dw_pct": round(100.0 * float(np.max(rel_norms)) if rel_norms else 0.0, 4),
        "passes": pass_summaries,
    }
    return trained_deltas, train_meta


def evaluate_unseen_clean60_half1_identical_tokens(
    trained_deltas_by_arm: dict[str, dict[str, np.ndarray]],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    unseen_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    baseline_dir: Path,
    lock_path: Path,
) -> dict[str, Any]:
    """Strictly Out-of-Sample Unseen `Clean-60-v2` Half-1 Identical-Token Computational Trace Evaluation (`0a == 0.0`)."""
    dev = torch.device("cuda:0")
    active_toks: set[int] = set()
    unseen_seqs: list[list[int]] = []
    for m in unseen_members:
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        unseen_seqs.append(s)

    # Load Stock Half-0 turns so `core.score_external_steps_with_localizer` localizes Half-1 steps strictly out-of-sample!
    correct_fit = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
    steps_fit = sum(int(m["steps"]) for m in fit_members)
    q_fit = sum(int(m["question"]) for m in fit_members)
    fit_counts = [int(m["steps"]) for m in fit_members]
    t_h0 = np.empty((steps_fit, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = exp._read_turn_prefix(
            baseline_dir / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit
        )

    unseen_counts = [int(m["steps"]) for m in unseen_members]
    unseen_correct = np.array([bool(m["correct"]) for m in unseen_members], dtype=bool)
    steps_u = sum(unseen_counts)

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=True
        )
        stock_snap = {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in model.weights.items()}

        def _capture_unseen_turns() -> np.ndarray:
            out_t = np.empty((steps_u, 70, 1536), dtype=np.float32)
            cur = 0
            with torch.no_grad():
                for m, toks in zip(unseen_members, unseen_seqs):
                    L = len(toks)
                    q_i = int(m["question"])
                    s_i = int(m["steps"])
                    x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
                    per = model.per_layer_input(x, toks)
                    kc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    for l in range(35):
                        if l < model.keys_from:
                            kc[l] = model.keys(l, x, L)
                        k, v = kc[model.keys_of(l)]
                        a = x + model.attention(l, x, L, k, v)
                        b = a + model.feed_forward(l, a)
                        if l == 0:
                            # `0a` raw unit direction per `io-influence-path/6` baseline convention
                            na = torch.linalg.norm(a[q_i : q_i + s_i], dim=-1, keepdim=True).clamp_min(1e-12)
                            ta = a[q_i : q_i + s_i] / na
                        else:
                            ta, _ = unit_turn_and_gain(x[q_i : q_i + s_i], a[q_i : q_i + s_i])
                        tf, _ = unit_turn_and_gain(a[q_i : q_i + s_i], b[q_i : q_i + s_i])
                        out_t[cur : cur + s_i, 2 * l] = ta.float().cpu().numpy()
                        out_t[cur : cur + s_i, 2 * l + 1] = tf.float().cpu().numpy()
                        c_out = b + model.third(l, b, per[:, l])
                        x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out
                    cur += s_i
            return out_t

        t_u_stock = _capture_unseen_turns()
        loc_u = core.score_external_steps_with_localizer(t_h0, fit_counts, correct_fit, t_u_stock, unseen_counts, device=dev)
        del t_h0

        offs_u = loc_u["eval_offsets"]
        gam_u = loc_u["gamma"]
        c_u_idx = [i for i in range(len(unseen_members)) if unseen_correct[i]]
        w_u_idx = [i for i in range(len(unseen_members)) if not unseen_correct[i]]

        # Precompute unseen clean relational transitions & unseen wrong pre/active masks
        u_clean_rel: dict[int, np.ndarray] = {}
        for k in range(1, 70):
            rels_c = []
            for ci in c_u_idx:
                sc, ec = offs_u[ci]
                s_len = ec - sc
                p0, p1 = max(2, int(0.08 * s_len)), max(6, int(0.45 * s_len))
                a0, a1 = p1, min(s_len, p1 + 20)
                rels_c.append(t_u_stock[sc + a0 : sc + a1, k].mean(axis=0) - t_u_stock[sc + p0 : sc + p1, k].mean(axis=0))
            u_clean_rel[k] = np.stack(rels_c, axis=0).astype(np.float64)

        eval_out: dict[str, Any] = {}
        for arm_name, d_map in trained_deltas_by_arm.items():
            with torch.no_grad():
                for k_n, v_s in stock_snap.items():
                    model.weights[k_n].copy_(v_s)
                for k_n, d_np in d_map.items():
                    w0_g = stock_snap[k_n].to(device=dev, dtype=torch.float32)
                    w_b = core.rounded_bf16_exact(w0_g + torch.from_numpy(d_np).to(dev, dtype=torch.float32))
                    model.weights[k_n].copy_(w_b.to(dtype=model.weights[k_n].dtype))

            t_u_arm = _capture_unseen_turns()
            c1_max_0a = float(np.max(np.abs(t_u_arm[:, 0, :] - t_u_stock[:, 0, :])))
            assert c1_max_0a == 0.0, f"Control C1 failed on {arm_name}: 0a diff = {c1_max_0a}"

            rel_closures_69: list[float] = []
            act_moves_69: list[float] = []
            intact_moves_69: list[float] = []
            right_moves_69: list[float] = []

            for k in range(1, 70):
                turn_rms_k = max(float(np.sqrt(np.mean(np.sum(t_u_stock[:, k, :].astype(np.float64) ** 2, axis=1)))), 1e-12)
                c_don_t = torch.from_numpy(u_clean_rel[k]).to(dev, dtype=torch.float32).unsqueeze(0)

                err_before_sq = 0.0
                err_after_sq = 0.0
                act_m_list = []
                int_m_list = []
                for wi in w_u_idx:
                    sw, ew = offs_u[wi]
                    gw = gam_u[sw:ew]
                    act = np.flatnonzero(gw > 0.0)
                    intact = np.flatnonzero(gw <= 0.0)
                    if intact.size > 0:
                        dm_i = t_u_arm[sw + intact, k].astype(np.float64) - t_u_stock[sw + intact, k].astype(np.float64)
                        int_m_list.append(float(np.mean(np.linalg.norm(dm_i, axis=1))) / turn_rms_k)
                    if act.size > 0:
                        dm_a = t_u_arm[sw + act, k].astype(np.float64) - t_u_stock[sw + act, k].astype(np.float64)
                        act_m_list.append(float(np.mean(np.linalg.norm(dm_a, axis=1))) / turn_rms_k)
                        p0 = max(2, int(0.08 * (ew - sw)))
                        p1 = max(p0 + 4, min(int(act[0]), (ew - sw) - 2))
                        rel_b = torch.from_numpy(
                            t_u_stock[sw + act, k] - t_u_stock[sw + p0 : sw + p1, k].mean(axis=0, keepdims=True)
                        ).to(dev)
                        rel_a = torch.from_numpy(
                            t_u_arm[sw + act, k] - t_u_arm[sw + p0 : sw + p1, k].mean(axis=0, keepdims=True)
                        ).to(dev)
                        don_rep = c_don_t.expand(rel_b.shape[0], -1, -1)
                        pb = lhp.project_convex_hull_batch(don_rep, rel_b, iters=40).float()
                        pa = lhp.project_convex_hull_batch(don_rep, rel_a, iters=40).float()
                        wt = torch.from_numpy(gw[act]).to(dev, dtype=torch.float64)
                        err_before_sq += float((wt * ((rel_b - pb).double() ** 2).sum(dim=-1)).sum().item())
                        err_after_sq += float((wt * ((rel_a - pa).double() ** 2).sum(dim=-1)).sum().item())

                r_m_list = []
                for ci in c_u_idx:
                    sc, ec = offs_u[ci]
                    dm_r = t_u_arm[sc:ec, k].astype(np.float64) - t_u_stock[sc:ec, k].astype(np.float64)
                    r_m_list.append(float(np.mean(np.linalg.norm(dm_r, axis=1))) / turn_rms_k)

                clos_k = 100.0 * (1.0 - err_after_sq / max(err_before_sq, 1e-12))
                rel_closures_69.append(clos_k)
                act_moves_69.append(float(np.mean(act_m_list)) if act_m_list else 0.0)
                intact_moves_69.append(float(np.mean(int_m_list)) if int_m_list else 0.0)
                right_moves_69.append(float(np.mean(r_m_list)) if r_m_list else 0.0)

            med_act = float(np.median(act_moves_69))
            med_int = max(float(np.median(intact_moves_69)), 1e-12)
            med_rig = max(float(np.median(right_moves_69)), 1e-12)
            eval_out[arm_name] = {
                "control_c1_0a_max_abs_diff": c1_max_0a,
                "unseen_half1_positive_blocks_of_69": int(sum(1 for c in rel_closures_69 if c > 0.0)),
                "unseen_half1_median_rel_hull_sq_err_closed_pct": round(float(np.median(rel_closures_69)), 2),
                "unseen_half1_peak_rel_hull_sq_err_closed_pct": round(float(np.max(rel_closures_69)), 2),
                "unseen_half1_active_wrong_step_rms_over_turn": round(med_act, 5),
                "unseen_half1_intact_wrong_step_rms_over_turn": round(med_int, 5),
                "unseen_half1_right_step_rms_over_turn": round(med_rig, 5),
                "unseen_half1_selectivity_active_over_intact_x": round(med_act / med_int, 3),
                "unseen_half1_selectivity_active_over_right_x": round(med_act / med_rig, 3),
            }
            print(
                f"  [Unseen H1 Trace: {arm_name:30s}] C1_0a={c1_max_0a:.1f} | "
                f"pos={eval_out[arm_name]['unseen_half1_positive_blocks_of_69']}/69 | "
                f"med_rel_closed={eval_out[arm_name]['unseen_half1_median_rel_hull_sq_err_closed_pct']:+.2f}% "
                f"(peak={eval_out[arm_name]['unseen_half1_peak_rel_hull_sq_err_closed_pct']:+.2f}%) | "
                f"right_drift={med_rig:.4f} | sel(act/right)={eval_out[arm_name]['unseen_half1_selectivity_active_over_right_x']:.2f}x",
                flush=True,
            )

        del model, stock_snap
        gc.collect()
        torch.cuda.empty_cache()
    return eval_out


def build_cross_whitened_sym_for_trained_model(
    trained_deltas: dict[str, np.ndarray],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    base_f32: dict[str, np.ndarray],
    lock_path: Path,
) -> dict[str, np.ndarray]:
    """Build Symbolic `Zone II+III` (`Z2_full_or_clean + Z3_FFN1340` — keeping `13a/13f`'s `KV_14` write that
    `Round 2A` proved `Z3_FFN1340` needs for `16/24` Symbolic `M_op`!) with `V_sym` cross-whitened against the
    newly trained `InfluenceStar` model's own Half-0 Physics inputs (`Theorem m6`)!
    """
    active_toks: set[int] = set()
    seqs: list[list[int]] = []
    for m in fit_members:
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        seqs.append(s)

    z23_names = {f"blk.{l}.{'attn_output' if ks == 'a' else 'ffn_down'}.weight" for l, ks in Z23_SPECS}
    x_lists: dict[str, list[np.ndarray]] = {tn: [] for tn in z23_names}

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=True
        )
        with torch.no_grad():
            for n, d_np in trained_deltas.items():
                w_b = core.rounded_bf16_exact(model.weights[n].float() + torch.from_numpy(d_np).to("cuda:0", dtype=torch.float32))
                model.weights[n].copy_(w_b.to(dtype=model.weights[n].dtype))

            for m, toks in zip(fit_members, seqs):
                L = len(toks)
                q_i = int(m["question"])
                s_i = int(m["steps"])
                sub = [q_i + s for s in range(0, s_i, 3)]
                x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
                per = model.per_layer_input(x, toks)
                kc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for l in range(22):
                    if l < model.keys_from:
                        kc[l] = model.keys(l, x, L)
                    kl, vl = kc[model.keys_of(l)]
                    p = f"blk.{l}"
                    n_hd = model.head_width(l)
                    cos_r, sin_r = model.rotation(l, L)
                    h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                    qp = F.linear(h_an, model.w(f"{p}.attn_q.weight")).view(L, model.heads, n_hd)
                    q = apply_rope(rms_norm(qp, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                    sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L)[None, :, :], float("-inf"))
                    mx = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L, model.heads * n_hd)
                    a = x + rms_norm(F.linear(mx, model.w(f"{p}.attn_output.weight")), model.w(f"{p}.post_attention_norm.weight"), model.norm_eps)
                    h_fn = rms_norm(a, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
                    hid = gelu_exact(F.linear(h_fn, model.w(f"{p}.ffn_gate.weight"))) * F.linear(h_fn, model.w(f"{p}.ffn_up.weight"))
                    b = a + rms_norm(F.linear(hid, model.w(f"{p}.ffn_down.weight")), model.w(f"{p}.post_ffw_norm.weight"), model.norm_eps)
                    if (l, "a") in Z23_SPECS:
                        x_lists[f"blk.{l}.attn_output.weight"].append(mx[sub].float().cpu().numpy())
                    if (l, "f") in Z23_SPECS:
                        x_lists[f"blk.{l}.ffn_down.weight"].append(hid[sub].float().cpu().numpy())
                    c_out = b + model.third(l, b, per[:, l])
                    x = c_out * model.w(f"blk.{l}.layer_output_scale.weight")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    z_sm = np.load(STAGE5_DIR / "stage5b_source_means.npz")

    M_Q = np.zeros((1536, 1536), dtype=np.float64)
    M_FFN = np.zeros((1536, 1536), dtype=np.float64)
    for l in range(21, 35):
        ga = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.attn_norm.weight"]).astype(np.float64)
        Wq = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.attn_q.weight"]).astype(np.float64) * ga[None, :]
        M_Q += (Wq.T @ Wq) / float(np.sum(Wq ** 2))
        gf = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.ffn_norm.weight"]).astype(np.float64)
        Wg = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.ffn_gate.weight"]).astype(np.float64) * gf[None, :]
        Wu = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.ffn_up.weight"]).astype(np.float64) * gf[None, :]
        M_FFN += 0.5 * ((Wg.T @ Wg) / float(np.sum(Wg ** 2)) + (Wu.T @ Wu) / float(np.sum(Wu ** 2)))
    D_QF = M_Q / float(np.trace(M_Q)) - M_FFN / float(np.trace(M_FFN))

    sym_delta: dict[str, np.ndarray] = {}
    for l, ks in Z23_SPECS:
        mk = f"{l}{ks}"
        tname = f"blk.{l}.{'attn_output' if ks == 'a' else 'ffn_down'}.weight"
        npart = "post_attention_norm" if ks == "a" else "post_ffw_norm"
        gp = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{npart}.weight"]).astype(np.float64)
        w0_n = float(np.linalg.norm(base_f32[tname].astype(np.float64).ravel()))

        dW_s = z_pf[f"op__{tname}"].astype(np.float64)
        u, _, vt = np.linalg.svd(dW_s, full_matrices=False)
        u1, v1 = u[:, 0].copy(), vt[0, :].copy()
        se_sym = z_sm[f"se__{mk}"].astype(np.float64)
        if float(np.dot(v1, se_sym)) < 0.0:
            u1, v1 = -u1, -v1

        # Keep full `u1` at `13a, 13f` (preserving `KV_14` global payload that `Round 2A` proved `FFN1340` needs!)
        # and use `FFN1340` channel at `19a, 20a, 21a` (`16/24` `M_op` configuration!)
        if l == 13:
            u_use = u1
        else:
            D_pre = (gp[:, None] * D_QF) * gp[None, :]
            ev_d, vec_d = np.linalg.eigh(D_pre)
            B_F = vec_d[:, ev_d <= 0.0]
            u_use = B_F @ (B_F.T @ u1)
            u_use /= max(float(np.linalg.norm(u_use)), 1e-12)

        X_phy = np.concatenate(x_lists[tname], axis=0).astype(np.float64)
        n_p, d_in = X_phy.shape
        Xp_t = torch.from_numpy(X_phy).to("cuda:0", dtype=torch.float64) / math.sqrt(float(n_p))
        _, s_p, vh_p = torch.linalg.svd(Xp_t, full_matrices=False)
        s2_p = s_p ** 2
        lam_p = 0.03 * float(s2_p.sum().item()) / float(d_in)
        w_p = s2_p / (s2_p + max(lam_p, 1e-18))
        v1_t = torch.from_numpy(v1).to("cuda:0", dtype=torch.float64)
        v_xw = (v1_t - ((v1_t @ vh_p.T) * w_p) @ vh_p).cpu().numpy()
        v_xw /= max(float(np.linalg.norm(v_xw)), 1e-12)
        if float(np.dot(v_xw, se_sym)) < 0.0:
            v_xw = -v_xw

        sym_delta[tname] = (np.outer(u_use, v_xw) * (ALPHA * w0_n)).astype(np.float32)
        del Xp_t, s_p, vh_p, v1_t
    torch.cuda.empty_cache()
    return sym_delta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    tok = Tokenizer.from_file(str(TOK_PATH))
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, index_c60 = exp.load_cohort(decl_mp)
    fit_members, unseen_members = exp.split_halves(members_c60)
    order = list(exp.matrices(index_c60["layers"]))
    baseline_dir = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline"
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")

    print("1. Running Half-0 step localization & deriving parameter-free noise ratios (`0` Half 1)...", flush=True)
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        prep = prepare_half0_localization_and_parameters(fit_members, order, baseline_dir, torch.device("cuda:0"))
    print(f"   Derived kappa_in={prep['kappa_in']:.5f}, kappa_out={prep['kappa_out']:.5f}, tau_emerge={prep['parameter_provenance']['tau_emerge']['value']}", flush=True)

    print("2. Training Arm 1: `influencestar_70core` (69 core matrices, 0 PLE, 0 1D norms)...", flush=True)
    deltas_70, meta_70 = train_influencestar_clean60_half0(
        "70core", tok, tensors_meta, architecture, fit_members, order, prep, lock_path
    )

    print("3. Training Arm 2: `influencestar_coadapted197` (197 co-adapted QKV/O + gate/up/down matrices, 0 PLE, 0 1D norms)...", flush=True)
    deltas_197, meta_197 = train_influencestar_clean60_half0(
        "coadapted197", tok, tensors_meta, architecture, fit_members, order, prep, lock_path
    )

    # Read Stock float32 base tensors ONLY for the modified tensors + Z23 (`<= 197` tensors)
    all_needed_names = set(deltas_70.keys()) | set(deltas_197.keys()) | {
        f"blk.{l}.{'attn_output' if ks == 'a' else 'ffn_down'}.weight" for l, ks in Z23_SPECS
    }
    base_f32 = {tn: read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tn]) for tn in sorted(all_needed_names)}

    print("4. Building cross-whitened Symbolic Z23 (`KV14-intact + FFN1340`) for Arm 3 composition...", flush=True)
    sym_xw_for_197 = build_cross_whitened_sym_for_trained_model(
        deltas_197, tensors_meta, architecture, fit_members, base_f32, lock_path
    )
    deltas_composed = dict(deltas_197)
    for tn, ds in sym_xw_for_197.items():
        cur_d = deltas_composed.get(tn, np.zeros_like(ds))
        deltas_composed[tn] = (cur_d.astype(np.float64) + ds.astype(np.float64)).astype(np.float32)

    print("5. Evaluating out-of-sample Unseen `Clean-60-v2` Half-1 identical-token computational traces (`0a == 0.0`)...", flush=True)
    unseen_h1_trace_eval = evaluate_unseen_clean60_half1_identical_tokens(
        {
            "influencestar_70core": deltas_70,
            "influencestar_coadapted197": deltas_197,
            "composed_influencestar197_plus_sym_xwhite": deltas_composed,
        },
        tensors_meta,
        architecture,
        fit_members,
        unseen_members,
        order,
        baseline_dir,
        lock_path,
    )

    out_path = OUT_DIR / "carbon_test4_influencestar_clean60_results.json"
    doc_out: dict[str, Any] = {
        "parameter_provenance": prep["parameter_provenance"],
        "training_summaries": {
            "influencestar_70core": meta_70,
            "influencestar_coadapted197": meta_197,
        },
        "unseen_clean60_half1_identical_token_trace_eval": unseen_h1_trace_eval,
        "arms_unified_60_generation": {},
    }
    out_path.write_text(json.dumps(doc_out, indent=2) + "\n")

    print("6. Running live RAM `memfd` Unified 60-Prompt 4-Domain Generation Suite across all 3 newly trained models...", flush=True)
    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [
        c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
    ]
    s4b = json.loads((STAGE4_DIR / "stage4b_zone_isolation_results.json").read_text())
    stock_p2_ids = {str(p["id"]) for p in s4b["stock"]["physics_p2_1792"]["problems"] if bool(p["exact"])}

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    app = baseline.controller(baseline.MEASURED)
    mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
    mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
    touched: set[str] = set()

    gen_arms = [
        ("influencestar_70core", "NEW TRAINING ARM 1: 0-PLE, 0-1D-norm, 69 core matrices, Quiet-Cone + Intact-Deconfounded Relational Transition Hull", deltas_70),
        ("influencestar_coadapted197", "NEW TRAINING ARM 2: 0-PLE, 0-1D-norm, 197 co-adapted QKV/O + gate/up/down matrices, Quiet-Cone + Relational Transition Hull", deltas_197),
        ("composed_influencestar197_plus_sym_xwhite", "NEW COMPOSED ARM 3: influencestar_coadapted197 + cross-whitened Symbolic Z23 (KV14-intact + FFN1340)", deltas_composed),
    ]

    try:
        for arm_id, desc, d_map in gen_arms:
            tag = f"ct4-{arm_id}"
            with lock_path.open("a+") as lock_fd:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                t_a = time.monotonic()
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                sym_sum, p2_res, da_res = eval_unified_60_batch(
                    sym_h1_cases, p2_panel, dna_arith_cases, mem_arg, (mem_fd,), env, tag
                )
                dt = time.monotonic() - t_a
            shutil.rmtree(Path(f"/tmp/stage5b-{tag}"), ignore_errors=True)

            p2_audit = audit_p2_dollar_safe_and_transitions(p2_res, stock_p2_ids)
            dna_s = da_res["by_domain"]["antiparallel_dna_indel_frame"]
            ari_s = da_res["by_domain"]["nonframe_3digit_alternating_arith"]
            ds_t = p2_audit["dollar_safe_by_tier"]

            doc_out["arms_unified_60_generation"][arm_id] = {
                "description": desc,
                "elapsed_s": round(dt, 2),
                "write": w_info,
                "symbolic_unseen_half1": sym_sum,
                "physics_p2_1792": p2_res,
                "physics_p2_dollar_safe_audit": p2_audit,
                "dna_and_arith": da_res,
            }
            out_path.write_text(json.dumps(doc_out, indent=2) + "\n")

            print(
                f"  [{arm_id:42s}] ({dt:5.1f}s) | "
                f"SymH1: M_op={sym_sum['M_op_ok']:2d}/24 (full={sym_sum['task_exact']:2d}/24, M_time={sym_sum['M_time_live']:2d}/{sym_sum['M_time_denom']:2d}) | "
                f"PhysP2={p2_audit['dollar_safe_exact_of_16']:2d}/16 [raw={p2_res['exact_of_16']:2d}] "
                f"(A={ds_t['A']}/8 B={ds_t['B']}/4 C={ds_t['C']}/4 | kept={p2_audit['kept_of_8']} new={p2_audit['new_of_8']} lost={p2_audit['lost_of_8']}) | "
                f"DNA={dna_s['exact']}/10 | Arith3D={ari_s['exact']}/10",
                flush=True,
            )
    finally:
        os.close(mem_fd)

    print(f"\nCompleted Carbon Test 4 -> {out_path} in {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
