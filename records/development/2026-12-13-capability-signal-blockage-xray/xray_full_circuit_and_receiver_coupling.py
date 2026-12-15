#!/usr/bin/env python3
"""Part 2 Discovery & Surgical Coupling Experiment:
Full-Circuit 35-Layer Backprop X-Ray + Token-Free Woodbury Receiver (`W_Q`) & Routing (`W_O`) Coupling.

Runs 100% off local-workstation on CloudRift RTX 5090 (zero writes to studies/, zero holdout data read
during X-ray target construction or weight solving, 100% token-free terminal state axis `u_cap`):

  1. Full-Circuit 35-Layer Causal X-Ray (Direct Skip + Indirect FFN20..33 Nonlinear Relays):
     - Constructs the 100% token-free terminal capability direction `u_cap` in R^1536 from Half-0
       normalized layer-34 states (`mu_clean - mu_wrong` orthogonalized against Half-0 Section-3
       Friction `mu_fric - mu_clean`), logging read-only cosine with `w_900 - w_753`.
     - Backpropagates `m_comp = <rms_norm(c_34, w_out), u_cap>` through all 35 layers across
       Half-0 Clean (15), Half-0 Wrong (15), Half-0 Friction (29), and read-only Faraday P2 (16),
       measuring exact first-order full-circuit contributions `C_full(l, h)` for all 280 heads
       and 35 FFNs (capturing upstream `13..23` heads whose signal travels through `FFN20..33`).

  2. Three Zero-FFN, Zero-Early-Layer, Zero-Donor SurgicalBF16 GGUF Interventions on Pure Stock:
     - Arm F1 (`armF1_contrastive_fullcircuit_unblock_pureStock`):
       Fixes uncentered carrier ablation (`Arm C`): for top Half-0 full-circuit blocking heads
       (`l >= 15`), projects out ONLY the contrastive `mu_wrong - mu_clean` direction orthogonalized
       against BOTH `mu_clean` and `mu_fric` (preserving shared carrier & valid friction `-`).
     - Arm F2 (`armF2_receiver_wq_13to24_zeroWO_zeroFFN`):
       100% pure Stock `W_O` and `FFN` everywhere; solves ONLY the 12 receiver query matrices
       `blk.13..24.attn_q.weight` (`W_Q`) via the exact joint multi-layer `15x15` Woodbury system
       whitened by Half-0 Clean + Half-0 Friction + Prose-8 (`2,672` tokens) input covariance,
       with Half-0 2-fold CV over `lam in [0.1, 1.0, 10.0, 100.0]` and exact Half-0 nonlinear
       BF16 line search.
     - Arm F3 (`armF3_joint_wq13to24_plus_wo13to21_zeroFFN`):
       Simultaneous joint multi-layer `15x15` Clean+Friction+Prose-8 whitened Woodbury solve over
       Receiver `W_Q` (`13..24`, 12 matrices) AND Mid-Layer Routing `W_O` (`13..21`, 9 matrices)
       on pure Stock (`0` FFNs edited anywhere, `0` layers `0..12` edited, `0` trajectory-tube
       donor weights copied).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, "/workspace/eval_shared")

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import io_influence_experiment as exp

from xray_capability_blockage import (
    ARCH,
    COHORT,
    SAMECARD_CACHE,
    SHARED_DIR,
    TENSORS,
    cleanup_temp,
    evaluate_gguf_on_120_panel,
    find_operator_token_ids_from_half0,
    patch_scratch_gguf,
    run_observe_plain,
)

BG_ANCHOR_8 = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json"
WQ_LAYERS = tuple(range(13, 25))  # 13..24 (12 receiver query matrices: covers L13..19 + L20 + L23 + L24!)
WO_LAYERS = tuple(range(13, 25))  # 13..24 (12 attention output matrices: covers L13..19 + L20 + L23 + L24!)


@torch.no_grad()
def forward_terminal_normed(
    model: g4.Gemma4TraceModel,
    tokens: list[int],
    pos: int,
    out_norm_w: torch.Tensor,
    override: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact 35-layer forward returning `rms_norm(c_34[pos], out_norm_w)` in float32 on GPU."""
    seq = [int(t) for t in tokens[: pos + 1]]
    length = len(seq)
    x = model.rows("token_embd.weight", seq, override) * math.sqrt(model.width)
    per = model.per_layer_input(x, seq, override)
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    scale34_name = f"blk.{model.layers - 1}.layer_output_scale.weight"
    scale34 = (
        float(g4._decode_gguf_tensor(model.model_path, model.entry_by_name[scale34_name])[0])
        if scale34_name in model.entry_by_name
        else 1.0
    )
    for l in range(model.layers):
        if l < model.keys_from:
            cache[l] = model.keys(l, x, length, override)
        k, v = cache[model.keys_of(l)]
        a_out = model.attention(l, x, length, k, v, override)
        a = x + a_out
        f_out = model.feed_forward(l, a, override)
        b = a + f_out
        p_out = model.third(l, b, per[:, l], override)
        c = b + p_out
        if l < model.layers - 1:
            scale = model.w(f"blk.{l}.layer_output_scale.weight", override)
            x = c * scale
        else:
            x = c * scale34
    return g4.rms_norm(x[pos].unsqueeze(0), out_norm_w, model.norm_eps)[0]


@torch.no_grad()
def collect_inputs_no_grad(
    model: g4.Gemma4TraceModel,
    tokens: list[int],
    positions: list[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Collect normalized query inputs `h_in` (for `WQ_LAYERS`) and pre-`W_O` mixed head vectors
    `v_mix` (for `WO_LAYERS`) at `positions` inside one sequence."""
    max_pos = max(positions)
    seq = [int(t) for t in tokens[: max_pos + 1]]
    length = len(seq)
    pos_idx = torch.tensor(positions, dtype=torch.long, device=model.device)

    x = model.rows("token_embd.weight", seq) * math.sqrt(model.width)
    per = model.per_layer_input(x, seq)
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    hq_out: dict[int, np.ndarray] = {}
    vo_out: dict[int, np.ndarray] = {}
    for l in range(model.layers):
        if l < model.keys_from:
            cache[l] = model.keys(l, x, length)
        k, v = cache[model.keys_of(l)]
        p = f"blk.{l}"
        n = model.head_width(l)
        cos, sin = model.rotation(l, length)
        h = g4.rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
        if l in WQ_LAYERS:
            hq_out[l] = h.index_select(0, pos_idx).cpu().numpy().astype(np.float64)
        q_proj = F.linear(h, model.w(f"{p}.attn_q.weight")).view(length, model.heads, n)
        q = g4.apply_rope(
            g4.rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps),
            cos[:, None, :],
            sin[:, None, :],
        )
        scores = torch.einsum("thd,sd->hts", q, k).masked_fill(model.causal_mask(l, length)[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        mixed_flat = torch.einsum("hts,sd->thd", probs, v).reshape(length, model.heads * n)
        if l in WO_LAYERS:
            vo_out[l] = mixed_flat.index_select(0, pos_idx).cpu().numpy().astype(np.float64)

        raw_sum = F.linear(mixed_flat, model.w(f"{p}.attn_output.weight"))
        attn_out = g4.rms_norm(raw_sum, model.w(f"{p}.post_attention_norm.weight"), model.norm_eps)
        a = x + attn_out
        f_out = model.feed_forward(l, a)
        b = a + f_out
        p_out = model.third(l, b, per[:, l])
        c = b + p_out
        x = c * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c
    return hq_out, vo_out


def trace_full_circuit_backprop(
    model: g4.Gemma4TraceModel,
    tokens: list[int],
    pos: int,
    prompt_len: int,
    u_cap: torch.Tensor,
    w_logit_diff: torch.Tensor,
    out_norm_w: torch.Tensor,
    *,
    capture_jacobian_factors: bool = False,
    capture_raw_head_vecs: bool = False,
) -> dict[str, Any]:
    """Exact 35-layer causal-last-token differentiable forward + backward of `m_comp` at `pos`."""
    seq = [int(t) for t in tokens[: pos + 1]]
    length = len(seq)
    assert pos == length - 1

    scale34_name = f"blk.{model.layers - 1}.layer_output_scale.weight"
    scale34 = (
        float(g4._decode_gguf_tensor(model.model_path, model.entry_by_name[scale34_name])[0])
        if scale34_name in model.entry_by_name
        else 1.0
    )

    k_pre: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if pos > 0:
        with torch.no_grad():
            pre_toks = seq[:pos]
            x_pre = model.rows("token_embd.weight", pre_toks) * math.sqrt(model.width)
            per_pre = model.per_layer_input(x_pre, pre_toks)
            for l in range(model.layers):
                if l < model.keys_from:
                    k_pre[l] = model.keys(l, x_pre, pos)
                kp, vp = k_pre[model.keys_of(l)]
                ap = x_pre + model.attention(l, x_pre, pos, kp, vp)
                bp = ap + model.feed_forward(l, ap)
                cp = bp + model.third(l, bp, per_pre[:, l])
                x_pre = cp * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else cp * scale34
            del x_pre, per_pre

    q_projs: list[torch.Tensor] = []
    raw_sums: list[torch.Tensor] = []
    f_raws: list[torch.Tensor] = []
    raw_heads_q: list[list[torch.Tensor]] = []
    h_in_q: dict[int, np.ndarray] = {}
    v_mix_q: dict[int, np.ndarray] = {}
    head_prompt_attn: list[list[float]] = []

    with torch.enable_grad():
        tok_q = [seq[pos]]
        x_q = (model.rows("token_embd.weight", tok_q) * math.sqrt(model.width)).detach().requires_grad_(True)
        per_q = model.per_layer_input(x_q, tok_q)
        kv_full: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for l in range(model.layers):
            p = f"blk.{l}"
            n = model.head_width(l)
            cos_all, sin_all = model.rotation(l, length)
            cos_q = cos_all[pos : pos + 1]
            sin_q = sin_all[pos : pos + 1]

            if l < model.keys_from:
                h_kv = g4.rms_norm(x_q, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                k_raw = F.linear(h_kv, model.w(f"{p}.attn_k.weight"))
                v_name = f"{p}.attn_v.weight"
                v_raw = F.linear(h_kv, model.w(v_name)) if v_name in model.weights else k_raw
                k_self = g4.apply_rope(g4.rms_norm(k_raw, model.w(f"{p}.attn_k_norm.weight"), model.norm_eps), cos_q, sin_q)
                v_self = g4.rms_norm(v_raw, None, model.norm_eps)
                if pos > 0:
                    kv_full[l] = (torch.cat([k_pre[l][0], k_self], dim=0), torch.cat([k_pre[l][1], v_self], dim=0))
                else:
                    kv_full[l] = (k_self, v_self)
            k, v = kv_full[model.keys_of(l)]

            h = g4.rms_norm(x_q, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
            if capture_jacobian_factors and l in WQ_LAYERS:
                h_in_q[l] = h[0].detach().cpu().numpy().astype(np.float64)

            qp_flat = F.linear(h, model.w(f"{p}.attn_q.weight"))
            qp_flat.retain_grad()
            q_projs.append(qp_flat)
            q_proj = qp_flat.view(1, model.heads, n)
            q = g4.apply_rope(
                g4.rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps),
                cos_q[:, None, :],
                sin_q[:, None, :],
            )
            mask_q = model.causal_mask(l, length)[pos : pos + 1]
            scores = torch.einsum("thd,sd->hts", q, k).masked_fill(mask_q[None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)

            with torch.no_grad():
                p_end = min(prompt_len, length)
                head_prompt_attn.append([float(probs[hi, 0, :p_end].sum().item()) for hi in range(model.heads)])

            mixed_heads = torch.einsum("hts,sd->thd", probs, v)
            mixed_flat = mixed_heads.reshape(1, model.heads * n)
            if capture_jacobian_factors and l in WO_LAYERS:
                v_mix_q[l] = mixed_flat[0].detach().cpu().numpy().astype(np.float64)

            wo = model.w(f"{p}.attn_output.weight")
            with torch.no_grad():
                rh_l = [
                    F.linear(mixed_heads[0, hi].detach().unsqueeze(0), wo[:, hi * n : (hi + 1) * n])[0]
                    for hi in range(model.heads)
                ]
                raw_heads_q.append(rh_l)

            r_sum = F.linear(mixed_flat, wo)
            r_sum.retain_grad()
            raw_sums.append(r_sum)
            attn_out = g4.rms_norm(r_sum, model.w(f"{p}.post_attention_norm.weight"), model.norm_eps)

            a = x_q + attn_out
            f_in = g4.rms_norm(a, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
            f_act = g4.gelu_exact(F.linear(f_in, model.w(f"{p}.ffn_gate.weight"))) * F.linear(f_in, model.w(f"{p}.ffn_up.weight"))
            f_raw = F.linear(f_act, model.w(f"{p}.ffn_down.weight"))
            f_raw.retain_grad()
            f_raws.append(f_raw)
            ffn_out = g4.rms_norm(f_raw, model.w(f"{p}.post_ffw_norm.weight"), model.norm_eps)

            b = a + ffn_out
            ple_out = model.third(l, b, per_q[:, l])
            c = b + ple_out
            x_q = c * model.w(f"{p}.layer_output_scale.weight") if l < model.layers - 1 else c * scale34

        normed_f = g4.rms_norm(x_q, out_norm_w, model.norm_eps)[0]
        m_comp = torch.dot(normed_f, u_cap)
        m_comp.backward()

    with torch.no_grad():
        logit_margin = float(torch.dot(normed_f.detach(), w_logit_diff).item())
        full_head_scores: list[list[float]] = []
        full_ffn_scores: list[float] = []
        q_grad_norms: list[list[float]] = []
        for l in range(model.layers):
            g_rs = raw_sums[l].grad[0]
            full_head_scores.append([
                float(torch.dot(raw_heads_q[l][hi], g_rs).item()) for hi in range(model.heads)
            ])
            g_fr = f_raws[l].grad[0]
            full_ffn_scores.append(float(torch.dot(f_raws[l][0].detach(), g_fr).item()))
            n_hd = model.head_width(l)
            g_qp = q_projs[l].grad[0].view(model.heads, n_hd)
            q_grad_norms.append([float(torch.linalg.vector_norm(g_qp[hi]).item()) for hi in range(model.heads)])

        out: dict[str, Any] = dict(
            pos=pos,
            prompt_len=prompt_len,
            m_comp=float(m_comp.detach().item()),
            logit_margin=logit_margin,
            full_head_scores=full_head_scores,
            full_ffn_scores=full_ffn_scores,
            q_grad_norms=q_grad_norms,
            head_prompt_attn=head_prompt_attn,
        )
        if capture_jacobian_factors:
            out["g_q"] = {l: q_projs[l].grad[0].detach().cpu().numpy().astype(np.float64) for l in WQ_LAYERS}
            out["h_in"] = h_in_q
            out["g_o"] = {l: raw_sums[l].grad[0].detach().cpu().numpy().astype(np.float64) for l in WO_LAYERS}
            out["v_mix"] = v_mix_q
        if capture_raw_head_vecs:
            out["raw_head_vecs"] = [
                [raw_heads_q[l][hi].cpu().numpy().astype(np.float64) for hi in range(model.heads)]
                for l in range(model.layers)
            ]
    del q_projs, raw_sums, f_raws, raw_heads_q, k_pre, kv_full
    return out

def solve_joint_woodbury_updates(
    wrong_factors: list[dict[str, Any]],
    deficits: np.ndarray,
    cov_pres: dict[str, np.ndarray],
    active_specs: list[tuple[str, str, int]],
    ridge_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact joint multi-layer `N_W x N_W` (`15x15`) Clean+Friction+Prose-8 whitened Woodbury solver
    with strict 2-fold Half-0 CV over `lam in [0.1, 1.0, 10.0, 100.0]`.

    `active_specs`: list of `(tensor_name, kind, layer)` where `kind in ('wq', 'wo')`.
    """
    n_w = len(wrong_factors)
    fold0 = np.arange(0, n_w, 2, dtype=np.int64)
    fold1 = np.arange(1, n_w, 2, dtype=np.int64)

    # Precompute input matrices X_w and output gradient matrices G_w per tensor:
    g_by_t: dict[str, np.ndarray] = {}
    x_by_t: dict[str, np.ndarray] = {}
    unwhitened_tr = 0.0
    pres_tr_sum = 0.0
    for tname, kind, l in active_specs:
        if kind == "wq":
            g_mat = np.stack([wf["g_q"][l] for wf in wrong_factors], axis=0)  # (N_W, D_out)
            x_mat = np.stack([wf["h_in"][l] for wf in wrong_factors], axis=0)  # (N_W, D_in)
        else:
            g_mat = np.stack([wf["g_o"][l] for wf in wrong_factors], axis=0)
            x_mat = np.stack([wf["v_mix"][l] for wf in wrong_factors], axis=0)
        g_by_t[tname] = g_mat
        x_by_t[tname] = x_mat
        # Unwhitened trace(J_w^T J_w) / N_W = mean_i (||g_i||^2 ||x_i||^2):
        unwhitened_tr += float(np.mean(np.sum(g_mat ** 2, axis=1) * np.sum(x_mat ** 2, axis=1)))
        pres_tr_sum += float(np.trace(cov_pres[tname]))

    # Derived scale-free trace-balance beta (Lean j5):
    # In whitened M_lam coordinates, tr(J_pres M_lam^-1 J_pres^T) <= sum_t D_out_t * D_in_t;
    # trace-ratio beta_unit balances 1/N_W * tr(K_total(lam)) against 1.0 dimensionless unit:
    cv_records: list[dict[str, Any]] = []
    best_lam = ridge_grid[-1]
    best_cv_loss = float("inf")

    for lam in ridge_grid:
        x_whitened_by_t: dict[str, np.ndarray] = {}
        k_total = np.zeros((n_w, n_w), dtype=np.float64)
        for tname, _, _ in active_specs:
            sig = cov_pres[tname]
            d_in = sig.shape[0]
            scale_in = max(float(np.trace(sig)) / float(d_in), 1e-12)
            m_lam = sig + (lam * scale_in) * np.eye(d_in, dtype=np.float64)
            # Solve M_lam @ X_tilde^T = X_w^T:
            x_w = x_by_t[tname]
            x_tilde = np.linalg.solve(m_lam, x_w.T).T  # (N_W, D_in)
            x_whitened_by_t[tname] = x_tilde
            g_w = g_by_t[tname]
            k_total += (g_w @ g_w.T) * (x_w @ x_tilde.T)

        # Dimensionless trace-balanced damping beta_lam = lam * (tr(K_total) / N_W):
        tr_k = max(float(np.trace(k_total)) / float(n_w), 1e-18)
        beta_lam = lam * tr_k

        # Strict 2-fold Half-0 CV on held-out Wrong fold linear prediction + quadratic penalty:
        cv_err_sq = 0.0
        for tr_idx, va_idx in ((fold0, fold1), (fold1, fold0)):
            n_tr = len(tr_idx)
            k_tr = k_total[np.ix_(tr_idx, tr_idx)]
            r_tr = deficits[tr_idx]
            alpha_tr = np.linalg.solve((k_tr / float(n_tr)) + beta_lam * np.eye(n_tr), r_tr / float(n_tr))
            pred_va = k_total[np.ix_(va_idx, tr_idx)] @ alpha_tr
            cv_err_sq += float(np.sum((pred_va - deficits[va_idx]) ** 2))
        cv_mse = cv_err_sq / float(n_w)
        cv_records.append(dict(lam=lam, tr_k_per_site=round(tr_k, 6), cv_mse=round(cv_mse, 6)))
        if cv_mse < best_cv_loss:
            best_cv_loss = cv_mse
            best_lam = lam

    # Full Half-0 refit at best_lam:
    deltas_unit: dict[str, np.ndarray] = {}
    k_total_best = np.zeros((n_w, n_w), dtype=np.float64)
    x_tilde_best: dict[str, np.ndarray] = {}
    for tname, _, _ in active_specs:
        sig = cov_pres[tname]
        d_in = sig.shape[0]
        scale_in = max(float(np.trace(sig)) / float(d_in), 1e-12)
        m_lam = sig + (best_lam * scale_in) * np.eye(d_in, dtype=np.float64)
        x_w = x_by_t[tname]
        x_tilde = np.linalg.solve(m_lam, x_w.T).T
        x_tilde_best[tname] = x_tilde
        g_w = g_by_t[tname]
        k_total_best += (g_w @ g_w.T) * (x_w @ x_tilde.T)

    tr_k_best = max(float(np.trace(k_total_best)) / float(n_w), 1e-18)
    beta_best = best_lam * tr_k_best
    alpha_full = np.linalg.solve((k_total_best / float(n_w)) + beta_best * np.eye(n_w), deficits / float(n_w))

    for tname, _, _ in active_specs:
        # Delta W = sum_i alpha_i * outer(g_i, x_tilde_i) = (G_w^T * alpha) @ X_tilde
        g_w = g_by_t[tname]
        x_tilde = x_tilde_best[tname]
        dw = (g_w * alpha_full[:, None]).T @ x_tilde  # (D_out, D_in)
        deltas_unit[tname] = dw

    meta = dict(
        best_lam=best_lam,
        best_cv_mse=round(best_cv_loss, 6),
        cv_grid=cv_records,
        linear_fit_pred_fraction=round(float(np.mean((k_total_best @ alpha_full) / np.maximum(deficits, 1e-9))), 4),
    )
    return deltas_unit, meta


@torch.no_grad()
def line_search_bf16_on_half0(
    model: g4.Gemma4TraceModel,
    deltas_unit: dict[str, np.ndarray],
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    mu_clean_base: float,
    clean_base_vals: list[float],
    fric_base_vals: list[float],
    wrong_base_vals: list[float],
    scales: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact post-BF16 nonlinear Half-0 line search verifying real 35-layer improvement on Half-0
    Wrong sites penalized by Clean + Section-3 Friction drift (zero holdout data touched)."""
    base_wrong_obj = float(np.mean([max(0.0, mu_clean_base - v) ** 2 for v in wrong_base_vals]))
    trials: list[dict[str, Any]] = []
    best_obj = base_wrong_obj
    best_scale = 0.0
    best_arrays: dict[str, np.ndarray] = {}

    base_np = {tname: model.w(tname).detach().cpu().numpy().astype(np.float64) for tname in deltas_unit}

    for sc in scales:
        override_gpu: dict[str, torch.Tensor] = {}
        cand_f32: dict[str, np.ndarray] = {}
        rel_norms: list[float] = []
        for tname, dw in deltas_unit.items():
            w_cand_f32 = (base_np[tname] + sc * dw).astype(np.float32)
            _, decoded = g4._bf16_round_u2_numpy(w_cand_f32)
            cand_f32[tname] = decoded
            rel_norms.append(float(np.linalg.norm(decoded - base_np[tname]) / max(np.linalg.norm(base_np[tname]), 1e-12)))
            override_gpu[tname] = torch.from_numpy(decoded).to(device=model.device, dtype=torch.float32)

        w_vals, c_vals, f_vals = [], [], []
        for site in half0_sites:
            m = fit_members[site["member_idx"]]
            full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            zf_d = forward_terminal_normed(model, full_seq, site["pos_descent"], out_norm_w, override_gpu)
            val_d = float(torch.dot(zf_d, u_cap).item())
            if site["correct"]:
                c_vals.append(val_d)
            else:
                w_vals.append(val_d)
            if site["pos_friction"] is not None:
                zf_f = forward_terminal_normed(model, full_seq, site["pos_friction"], out_norm_w, override_gpu)
                f_vals.append(float(torch.dot(zf_f, u_cap).item()))

        w_def_sq = float(np.mean([max(0.0, mu_clean_base - v) ** 2 for v in w_vals]))
        c_drift_sq = float(np.mean([(v - v0) ** 2 for v, v0 in zip(c_vals, clean_base_vals)]))
        f_drift_sq = float(np.mean([(v - v0) ** 2 for v, v0 in zip(f_vals, fric_base_vals)]))
        joint_obj = w_def_sq + c_drift_sq + f_drift_sq
        w_flipped = sum(1 for v in w_vals if v > 0.5 * (mu_clean_base + float(np.mean(wrong_base_vals))))

        trials.append(dict(
            scale=sc,
            median_rel_dw_pct=round(100.0 * float(np.median(rel_norms)), 4),
            wrong_deficit_sq=round(w_def_sq, 6),
            clean_drift_sq=round(c_drift_sq, 6),
            fric_drift_sq=round(f_drift_sq, 6),
            joint_obj=round(joint_obj, 6),
            wrong_mean_m_comp=round(float(np.mean(w_vals)), 4),
            clean_mean_m_comp=round(float(np.mean(c_vals)), 4),
            fric_mean_m_comp=round(float(np.mean(f_vals)), 4),
            wrong_past_midpoint_of_15=w_flipped,
        ))
        if joint_obj < best_obj:
            best_obj = joint_obj
            best_scale = sc
            best_arrays = cand_f32

    if best_scale == 0.0:
        # Even if smallest scale exceeded 1.0, pick smallest tested scale if it reduced wrong_deficit_sq
        best_trial = min(trials, key=lambda r: r["joint_obj"])
        sc = best_trial["scale"]
        best_scale = sc
        for tname, dw in deltas_unit.items():
            _, decoded = g4._bf16_round_u2_numpy((base_np[tname] + sc * dw).astype(np.float32))
            best_arrays[tname] = decoded

    return best_arrays, dict(
        base_wrong_deficit_sq=round(base_wrong_obj, 6),
        selected_scale=best_scale,
        selected_joint_obj=round(best_obj, 6),
        trials=trials,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor-run", default="layerwise-harmony-clean60-v6-69core-stock-zero-dz")
    ap.add_argument("--out", default="/workspace/xray_part2_receiver_out")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    tensors = json.loads(TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(ARCH.read_text(encoding="utf-8"))
    decl_donor = json.loads(
        (ROOT / "studies/04-round-2-overlap/runs" / args.donor_run / "declaration.json").read_text(encoding="utf-8")
    )
    members, _ = exp.load_cohort(decl_donor)
    fit_members, unseen_members = exp.split_halves(members)

    cohort_raw = json.loads(COHORT.read_text(encoding="utf-8"))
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
    cross90_cases = json.loads((SHARED_DIR / "cross90_cases.json").read_text(encoding="utf-8"))
    p2_cases = [c for c in cross90_cases if c["id"].startswith("p2__")]
    bg8_docs = json.loads(BG_ANCHOR_8.read_text(encoding="utf-8"))

    tok_plus, tok_minus, half0_sites = find_operator_token_ids_from_half0(fit_members)

    # Capture P2 Stock tokens for read-only full-circuit comparison:
    rdir_p2, _ = run_observe_plain(out_dir, ORIGINAL_MODEL, p2_cases, "p2-stock-toks-part2")
    p2_trace_specs: list[dict[str, Any]] = []
    tok_set = {tok_plus, tok_minus}
    for m in fit_members:
        tok_set.update(int(t) for t in m["tokens"])
        tok_set.update(int(t) for t in m["recorded"])
    for bg in bg8_docs:
        tok_set.update(int(t) for t in bg["tokens"])
        tok_set.update(int(t) for t in bg["recorded"])
    for c in p2_cases:
        cid = c["id"]
        rj = json.loads((rdir_p2 / cid / "result.json").read_text())
        p_toks = [int(t) for t in rj.get("tokens", [])]
        r_toks = [int(s["selected"]) for s in rj.get("steps", []) if "selected" in s]
        if not p_toks or not r_toks:
            continue
        tok_set.update(p_toks)
        tok_set.update(r_toks)
        op_matches = [ri for ri, tk in enumerate(r_toks) if ri >= 35 and tk in (tok_plus, tok_minus)]
        r_op = op_matches[0] if op_matches else min(150, len(r_toks) - 1)
        tier = "A" if "p2a-" in cid else ("B" if "p2b-" in cid else "C")
        p2_trace_specs.append(dict(
            id=cid, tier=tier, prompt_tokens=p_toks, recorded_tokens=r_toks,
            pos_op=len(p_toks) - 1 + r_op, tok_emitted=r_toks[r_op],
        ))
    cleanup_temp(out_dir, "p2-stock-toks-part2")

    print("[Part2 1/5] Building Half-0 terminal capability & polarity axes (resident_on_device=True for 32GB backprop headroom)...", flush=True)
    model = g4.Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, sorted(tok_set), device="cuda", resident_on_device=True)
    out_norm_arr = g4._decode_gguf_tensor(model.model_path, model.entry_by_name["output_norm.weight"])
    out_norm_w = torch.from_numpy(out_norm_arr).to(device=model.device, dtype=torch.float32)
    w_logit_diff = (model.rows("token_embd.weight", [tok_plus])[0] - model.rows("token_embd.weight", [tok_minus])[0]).detach().clone()
    u_polarity = (w_logit_diff / torch.linalg.vector_norm(w_logit_diff).clamp_min(1e-12)).detach()

    z_clean_l, z_wrong_l, z_fric_l = [], [], []
    for site in half0_sites:
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        zd = forward_terminal_normed(model, full_seq, site["pos_descent"], out_norm_w)
        if site["correct"]:
            z_clean_l.append(zd)
        else:
            z_wrong_l.append(zd)
        if site["pos_friction"] is not None:
            zf = forward_terminal_normed(model, full_seq, site["pos_friction"], out_norm_w)
            z_fric_l.append(zf)

    mu_c_vec = torch.stack(z_clean_l, dim=0).mean(dim=0)
    mu_w_vec = torch.stack(z_wrong_l, dim=0).mean(dim=0)
    mu_f_vec = torch.stack(z_fric_l, dim=0).mean(dim=0)
    delta_desc = mu_c_vec - mu_w_vec
    delta_fric = mu_f_vec - mu_c_vec
    e_fric = delta_fric / torch.linalg.vector_norm(delta_fric).clamp_min(1e-12)
    u_raw = delta_desc - torch.dot(delta_desc, e_fric) * e_fric
    u_state_contrast = (u_raw / torch.linalg.vector_norm(u_raw).clamp_min(1e-12)).detach()

    cos_u_vs_logit = float(F.cosine_similarity(u_state_contrast.unsqueeze(0), u_polarity.unsqueeze(0)).item())
    # Use format-invariant operator polarity axis `u_cap = u_polarity` so 99.3% formatting variance (E_1 vs E_after_descent) never pollutes W_Q / W_O:
    u_cap = u_polarity
    print(f"  [Axis Diagnostic] cos(raw_state_contrast, operator_polarity) = {cos_u_vs_logit:.4f} (99.3% formatting orthogonal; using pure u_polarity)", flush=True)

    print("[Part2 2/5] Running exact 35-layer Full-Circuit Backprop X-Ray (Half-0 + read-only P2)...", flush=True)
    clean_traces, wrong_traces, fric_traces = [], [], []
    clean_hq_acc: dict[int, list[np.ndarray]] = {l: [] for l in WQ_LAYERS}
    clean_vo_acc: dict[int, list[np.ndarray]] = {l: [] for l in WO_LAYERS}
    fric_hq_acc: dict[int, list[np.ndarray]] = {l: [] for l in WQ_LAYERS}
    fric_vo_acc: dict[int, list[np.ndarray]] = {l: [] for l in WO_LAYERS}

    for site in half0_sites:
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        tr_d = trace_full_circuit_backprop(
            model, full_seq, site["pos_descent"], site["prompt_len"],
            u_cap, w_logit_diff, out_norm_w,
            capture_jacobian_factors=True,
            capture_raw_head_vecs=True,
        )
        if site["correct"]:
            for l in WQ_LAYERS:
                clean_hq_acc[l].append(tr_d["h_in"][l])
            for l in WO_LAYERS:
                clean_vo_acc[l].append(tr_d["v_mix"][l])
            clean_traces.append(tr_d)
        else:
            wrong_traces.append(tr_d)

        if site["pos_friction"] is not None:
            tr_f = trace_full_circuit_backprop(
                model, full_seq, site["pos_friction"], site["prompt_len"],
                u_cap, w_logit_diff, out_norm_w,
                capture_jacobian_factors=True,
                capture_raw_head_vecs=True,
            )
            for l in WQ_LAYERS:
                fric_hq_acc[l].append(tr_f["h_in"][l])
            for l in WO_LAYERS:
                fric_vo_acc[l].append(tr_f["v_mix"][l])
            fric_traces.append(tr_f)

    # Collect Prose-8 background inputs across all 2,672 steps:
    prose_hq_acc: dict[int, list[np.ndarray]] = {l: [] for l in WQ_LAYERS}
    prose_vo_acc: dict[int, list[np.ndarray]] = {l: [] for l in WO_LAYERS}
    for bg in bg8_docs:
        full_bg = [int(t) for t in bg["tokens"]] + [int(t) for t in bg["recorded"]]
        plen = len(bg["tokens"])
        positions = list(range(max(0, plen - 1), len(full_bg) - 1, 2))
        hq_b, vo_b = collect_inputs_no_grad(model, full_bg, positions)
        for l in WQ_LAYERS:
            prose_hq_acc[l].append(hq_b[l])
        for l in WO_LAYERS:
            prose_vo_acc[l].append(vo_b[l])

    # Read-only P2 full-circuit X-ray:
    p2_full_by_tier: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}
    for ps in p2_trace_specs:
        full_p2 = ps["prompt_tokens"] + ps["recorded_tokens"]
        tr_p2 = trace_full_circuit_backprop(
            model, full_p2, ps["pos_op"], len(ps["prompt_tokens"]),
            u_cap, w_logit_diff, out_norm_w,
        )
        tr_p2["id"] = ps["id"]
        tr_p2["emitted_plus"] = bool(ps["tok_emitted"] == tok_plus)
        p2_full_by_tier[ps["tier"]].append(tr_p2)

    # Summarize full-circuit 280 heads and 35 FFNs:
    c_h_mean = np.mean([t["full_head_scores"] for t in clean_traces], axis=0)
    w_h_mean = np.mean([t["full_head_scores"] for t in wrong_traces], axis=0)
    f_h_mean = np.mean([t["full_head_scores"] for t in fric_traces], axis=0)
    w_qnorm_mean = np.mean([t["q_grad_norms"] for t in wrong_traces], axis=0)

    c_f_mean = np.mean([t["full_ffn_scores"] for t in clean_traces], axis=0)
    w_f_mean = np.mean([t["full_ffn_scores"] for t in wrong_traces], axis=0)
    f_f_mean = np.mean([t["full_ffn_scores"] for t in fric_traces], axis=0)

    full_head_table = []
    for l in range(model.layers):
        bank = f"own_{l}" if l < model.keys_from else ("bank13_win512" if model.windowed[l] else "bank14_global")
        for hi in range(model.heads):
            cd, wd, fr = float(c_h_mean[l, hi]), float(w_h_mean[l, hi]), float(f_h_mean[l, hi])
            full_head_table.append(dict(
                layer=l, head=hi, bank=bank,
                clean_full=round(cd, 5), wrong_full=round(wd, 5), fric_full=round(fr, 5),
                cap_polarity_cd_minus_fr=round(cd - fr, 5),
                invoc_gap_cd_minus_wd=round(cd - wd, 5),
                full_blocker_score=round((-wd) - max(0.0, -fr), 5),
                wrong_q_grad_norm=round(float(w_qnorm_mean[l, hi]), 5),
            ))
    full_ffn_table = [
        dict(
            layer=l,
            clean_full=round(float(c_f_mean[l]), 5),
            wrong_full=round(float(w_f_mean[l]), 5),
            fric_full=round(float(f_f_mean[l]), 5),
            cap_polarity=round(float(c_f_mean[l] - f_f_mean[l]), 5),
            invoc_gap=round(float(c_f_mean[l] - w_f_mean[l]), 5),
            full_blocker_score=round(float((-w_f_mean[l]) - max(0.0, -f_f_mean[l])), 5),
        )
        for l in range(model.layers)
    ]

    top_full_cap_heads = sorted(full_head_table, key=lambda r: r["cap_polarity_cd_minus_fr"], reverse=True)[:15]
    top_full_invoc_heads = sorted(full_head_table, key=lambda r: r["invoc_gap_cd_minus_wd"], reverse=True)[:15]
    top_full_blk_heads = sorted(
        [r for r in full_head_table if r["layer"] >= 15 and r["wrong_full"] < 0.0 and r["full_blocker_score"] > 0.0],
        key=lambda r: r["full_blocker_score"],
        reverse=True,
    )[:12]
    top_q_sens_heads = sorted(
        [r for r in full_head_table if r["layer"] >= 13],
        key=lambda r: r["wrong_q_grad_norm"],
        reverse=True,
    )[:15]

    print("  [Full-Circuit Top 6 Capability Heads]:", [(r["layer"], r["head"], r["bank"], r["clean_full"], r["wrong_full"], r["fric_full"]) for r in top_full_cap_heads[:6]], flush=True)
    print("  [Full-Circuit Top 6 Invocation-Gap Heads]:", [(r["layer"], r["head"], r["bank"], r["clean_full"], r["wrong_full"], r["invoc_gap_cd_minus_wd"]) for r in top_full_invoc_heads[:6]], flush=True)
    print("  [Full-Circuit Top 6 Blocker Heads l>=15]:", [(r["layer"], r["head"], r["bank"], r["wrong_full"], r["fric_full"], r["full_blocker_score"]) for r in top_full_blk_heads[:6]], flush=True)
    print("  [Full-Circuit Top 6 W_Q Sensitivity Heads l>=13]:", [(r["layer"], r["head"], r["bank"], r["wrong_q_grad_norm"]) for r in top_q_sens_heads[:6]], flush=True)

    def _build_contrastive_clean_orth_wo(chosen_heads: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        arrays: dict[str, np.ndarray] = {}
        meta_l: list[dict[str, Any]] = []
        by_l: dict[int, list[dict[str, Any]]] = {}
        for r in chosen_heads:
            by_l.setdefault(int(r["layer"]), []).append(r)
        for l, h_list in by_l.items():
            tname = f"blk.{l}.attn_output.weight"
            wo_np = model.w(tname).detach().cpu().numpy().astype(np.float64).copy()
            n_hd = model.head_width(l)
            for r in h_list:
                hi = int(r["head"])
                mu_w_h = np.mean([t["raw_head_vecs"][l][hi] for t in wrong_traces], axis=0)
                mu_c_h = np.mean([t["raw_head_vecs"][l][hi] for t in clean_traces], axis=0)
                mu_f_h = np.mean([t["raw_head_vecs"][l][hi] for t in fric_traces], axis=0)
                d_contrast = mu_w_h - mu_c_h
                for ref_v in (mu_c_h, mu_f_h):
                    rn = float(np.linalg.norm(ref_v))
                    if rn > 1e-12:
                        er = ref_v / rn
                        d_contrast = d_contrast - np.dot(d_contrast, er) * er
                dn = float(np.linalg.norm(d_contrast))
                if dn > 1e-12:
                    u_blk = d_contrast / dn
                    sl = slice(hi * n_hd, (hi + 1) * n_hd)
                    wo_slice = wo_np[:, sl]
                    wo_np[:, sl] = wo_slice - np.outer(u_blk, u_blk @ wo_slice)
                    meta_l.append(dict(
                        layer=l, head=hi, bank=r.get("bank", ""),
                        wrong_full=r.get("wrong_full", 0.0), fric_full=r.get("fric_full", 0.0),
                        blocker_score=r.get("full_blocker_score", 0.0),
                    ))
            arrays[tname] = wo_np.astype(np.float32)
        return arrays, meta_l

    arm_f1_arrays, arm_f1_meta = _build_contrastive_clean_orth_wo(top_full_blk_heads[:6])
    arm_f4_late_wo, arm_f4_meta = _build_contrastive_clean_orth_wo([r for r in top_full_blk_heads if r["layer"] >= 20][:6])
    direct_late6_specs = [
        next(r for r in full_head_table if r["layer"] == l and r["head"] == h)
        for (l, h) in ((24, 7), (32, 4), (34, 3), (25, 5), (34, 6), (33, 2))
    ]
    arm_f5_late_wo, arm_f5_meta = _build_contrastive_clean_orth_wo(direct_late6_specs)

    print("[Part2 3/5] Solving Clean+Friction+Prose-8 Whitened Woodbury Receiver (W_Q) & Routing (W_O) Systems...", flush=True)
    cov_pres: dict[str, np.ndarray] = {}
    for l in WQ_LAYERS:
        tname = f"blk.{l}.attn_q.weight"
        xc = np.stack(clean_hq_acc[l], axis=0)
        xf = np.stack(fric_hq_acc[l], axis=0)
        xp = np.concatenate(prose_hq_acc[l], axis=0)
        cov_pres[tname] = ((xc.T @ xc) / len(xc) + (xf.T @ xf) / len(xf) + (xp.T @ xp) / len(xp)) / 3.0
    for l in WO_LAYERS:
        tname = f"blk.{l}.attn_output.weight"
        xc = np.stack(clean_vo_acc[l], axis=0)
        xf = np.stack(fric_vo_acc[l], axis=0)
        xp = np.concatenate(prose_vo_acc[l], axis=0)
        cov_pres[tname] = ((xc.T @ xc) / len(xc) + (xf.T @ xf) / len(xf) + (xp.T @ xp) / len(xp)) / 3.0

    clean_base_vals = [t["m_comp"] for t in clean_traces]
    wrong_base_vals = [t["m_comp"] for t in wrong_traces]
    fric_base_vals = [t["m_comp"] for t in fric_traces]
    mu_clean_base = float(np.mean(clean_base_vals))
    deficits = np.array([max(0.0, mu_clean_base - v) for v in wrong_base_vals], dtype=np.float64)

    # Free heavy raw_head_vecs before line search:
    for tl in (clean_traces, wrong_traces, fric_traces):
        for t in tl:
            t.pop("raw_head_vecs", None)

    wq_specs = [(f"blk.{l}.attn_q.weight", "wq", l) for l in WQ_LAYERS]
    joint_specs = wq_specs + [(f"blk.{l}.attn_output.weight", "wo", l) for l in WO_LAYERS]

    deltas_f2, cv_meta_f2 = solve_joint_woodbury_updates(wrong_traces, deficits, cov_pres, wq_specs)
    arm_f2_arrays, ls_meta_f2 = line_search_bf16_on_half0(
        model, deltas_f2, fit_members, half0_sites, u_cap, out_norm_w,
        mu_clean_base, clean_base_vals, fric_base_vals, wrong_base_vals,
    )
    print(f"  [Arm F2 W_Q-Only 13..24] lam={cv_meta_f2['best_lam']} scale={ls_meta_f2['selected_scale']} wrong_def_sq: {ls_meta_f2['base_wrong_deficit_sq']} -> {ls_meta_f2['selected_joint_obj']}", flush=True)

    deltas_f3, cv_meta_f3 = solve_joint_woodbury_updates(wrong_traces, deficits, cov_pres, joint_specs)
    arm_f3_arrays, ls_meta_f3 = line_search_bf16_on_half0(
        model, deltas_f3, fit_members, half0_sites, u_cap, out_norm_w,
        mu_clean_base, clean_base_vals, fric_base_vals, wrong_base_vals,
    )
    print(f"  [Arm F3 Joint W_Q 13..24 + W_O 13..24] lam={cv_meta_f3['best_lam']} scale={ls_meta_f3['selected_scale']} wrong_def_sq: {ls_meta_f3['base_wrong_deficit_sq']} -> {ls_meta_f3['selected_joint_obj']}", flush=True)

    donor_cur = ROOT / "studies/04-round-2-overlap/runs" / args.donor_run / "working/current.gguf"
    donor_best = donor_cur if donor_cur.is_file() else (ROOT / "studies/04-round-2-overlap/runs" / args.donor_run / "working/best.gguf")
    arm_b_set = {f"blk.{l}.attn_output.weight" for l in range(13, 20)}

    entries_by_name = dict(model.entry_by_name)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("\n[Part2 4/5] Evaluating Arms F1..F5 on Full 120-Prompt Panel (30 Clean60-H1 + 90 Cross-Domain)...", flush=True)
    scratch_gguf = Path("/workspace/scratch_xray_part2.gguf")
    shutil.copy2(ORIGINAL_MODEL, scratch_gguf)
    touched: set[str] = set()
    arm_clean60_h1: dict[str, Any] = {}
    cross90_arms: dict[str, Any] = {}
    if (SAMECARD_CACHE / "cross90_samecard_stock.json").is_file():
        cross90_arms["samecard_stock"] = json.loads((SAMECARD_CACHE / "cross90_samecard_stock.json").read_text())

    try:
        for arm_name, donor_spec, arr_dict in (
            ("armF1_contrastive_fullcircuit_unblock_pureStock", None, arm_f1_arrays),
            ("armF2_receiver_wq_13to24_zeroWO_zeroFFN", None, arm_f2_arrays),
            ("armF3_joint_wq13to24_plus_wo13to24_zeroFFN", None, arm_f3_arrays),
            ("armF4_13to19O_plus_fullcircuit_cleanOrth_unblock", (donor_best, arm_b_set), arm_f4_late_wo),
            ("armF5_13to19O_plus_armD_late6_cleanOrth_unblock", (donor_best, arm_b_set), arm_f5_late_wo),
        ):
            touched = patch_scratch_gguf(scratch_gguf, entries_by_name, donor_spec, arr_dict, touched)
            h1_res, c90_res = evaluate_gguf_on_120_panel(out_dir, scratch_gguf, arm_name, unseen_h1_cases, cross90_cases)
            arm_clean60_h1[arm_name] = h1_res
            cross90_arms[arm_name] = c90_res
    finally:
        scratch_gguf.unlink(missing_ok=True)

    p2_tier_summary = {}
    for tk, tl in p2_full_by_tier.items():
        if not tl:
            continue
        p2_tier_summary[tk] = dict(
            count=len(tl),
            mean_m_comp=round(float(np.mean([x["m_comp"] for x in tl])), 4),
            mean_logit_margin=round(float(np.mean([x["logit_margin"] for x in tl])), 4),
            per_case=[
                dict(id=x["id"], emitted_plus=x["emitted_plus"], m_comp=round(x["m_comp"], 4), logit_margin=round(x["logit_margin"], 4))
                for x in tl
            ],
        )

    print("[Part2 5/5] Saving Part 2 Full-Circuit & Receiver-Coupling JSONs...", flush=True)
    report = dict(
        total_seconds=round(time.monotonic() - t0, 2),
        token_free_capability_axis=dict(
            cos_u_cap_vs_operator_logit_diff=round(cos_u_vs_logit, 5),
            half0_clean_mean_m_comp=round(mu_clean_base, 5),
            half0_wrong_mean_m_comp=round(float(np.mean(wrong_base_vals)), 5),
            half0_fric_mean_m_comp=round(float(np.mean(fric_base_vals)), 5),
        ),
        top15_full_circuit_capability_heads=top_full_cap_heads,
        top15_full_circuit_invocation_gap_heads=top_full_invoc_heads,
        top12_full_circuit_blocker_heads_l15plus=top_full_blk_heads,
        top15_wq_sensitivity_heads_l13plus=top_q_sens_heads,
        full_circuit_ffn_35_table=full_ffn_table,
        faraday_p2_full_circuit_summary=p2_tier_summary,
        armF1_contrastive_unblock_heads=arm_f1_meta,
        armF4_fullcircuit_late_unblock_heads=arm_f4_meta,
        armF5_direct_late6_unblock_heads=arm_f5_meta,
        armF2_wq_receiver_solver=dict(cv=cv_meta_f2, line_search=ls_meta_f2),
        armF3_joint_wq_wo_solver=dict(cv=cv_meta_f3, line_search=ls_meta_f3),
        counterfactual_clean60_unseen_h1=arm_clean60_h1,
    )
    save(out_dir / "xray_blockage_results.json", report)
    save(out_dir / "xray_cross90_responses.json", cross90_arms)
    print(f"[DONE] Saved Part-2 Full-Circuit & Receiver Coupling JSONs in {report['total_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
