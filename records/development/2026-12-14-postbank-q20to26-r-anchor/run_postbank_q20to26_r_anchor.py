#!/usr/bin/env python3
"""Post-Bank Query Scope (`Q20..26` vs `Q13..26`), Section-4 Required-Energy (`R`) Anchoring,
Equivariant Four-Mate `R` Drop-Invariance & Post-Bank `Retain` Datum Unblocking (`Arms Q1–Q5`).

Formalized in `spec/lean/PostBankQueriesAndRAnchor.lean` (`5` kernel-audited theorems `q1–q5`, `0 sorry`):
  * `samecard_stock`: Unmodified Stock Gemma 4 E2B BF16 on the identical GPU card (150 prompts).
  * `samecard_armV2_Q13to26_NoRAnchor`: Saved `Arm V2` (`blk.13..26.attn_q.weight`, no `R`-anchor)
    re-evaluated on the identical GPU card for exact 1:1 `kept / gained / lost` pairing.
  * `armQ1_PostBank_Q20to26_NoRAnchor`: Strict 1-variable post-bank scope ablation of `Arm V2`
    (`blk.20..26.attn_q.weight` ONLY — `7` matrices, `0` `W_O`, `0` `FFN`, exact `0.0`-ULP
    `Bank 13` & `Bank 14` K/V invariance per Theorem `q1`, no `R`-anchor).
  * `armQ2_PrePost_Q13to26_WithRAnchor`: Strict 1-variable Section-4 `R`-anchor ablation of `Arm V2`
    (`blk.13..26.attn_q.weight` + `3,171` intact Half-0 Wrong Section-4 `w_required` tokens in
    `15,509`-token 4-domain `Sigma_all_intact` [Theorem `q2`] + post-BF16 nonlinear `req_drift_sq`
    line-search protection across all `60` Half-0 Section-4 formula/report checkpoints [Theorem `q3`]).
  * `armQ3_PostBank_Q20to26_WithRAnchor`: Complete 2x2 intersection (`blk.20..26.attn_q.weight`
    ONLY + full Section-4 `R`-anchor: exact `0.0` `Bank 13/14` K/V drift + `R` query protection).
  * `armQ4_PostBank_Q20to26_RAnchor_plus_StarRDropInv`: `Arm Q3` augmented with Half-0 Four-Mate
    equivariant `R` drop-invariance (`z_R(10_R) - z_R(00_R) -> 0` across all 15 Half-0 fitting
    templates from `half0_relational_star_manifest.json`, 100% vocabulary-free on `R`-star rows,
    `30 x 30` PSD trace-balanced Woodbury system, Theorem `q4`).
  * `armQ5_PostBank_Q20to26_RAnchor_plus_Retain20to26WO`: `Arm Q3` (`Q20..26 + R-anchor`) followed
    by gentle post-bank `Retain` (`P + L(Y - JP)`, Theorem `q5`) datum-blocker removal on `20..26 W_O`
    (`24a H4, 25a H4, 26a H0`), selected strictly on Half-0 `joint_obj_with_r` (still `0.0` `Bank 13/14`
    K/V drift, `0` `FFN`s, `0` `0..19` edits).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/workspace/wp") if Path("/workspace/wp").exists() else Path(__file__).resolve().parents[3]
V_DIR = (
    Path("/workspace/v_prev")
    if Path("/workspace/v_prev").exists()
    else (ROOT / "records/development/2026-12-14-v-subspace-unblocking-and-coupling")
)
STAR_MANIFEST = (
    Path("/workspace/eval_shared/half0_relational_star_manifest.json")
    if Path("/workspace/eval_shared/half0_relational_star_manifest.json").exists()
    else (ROOT / "records/development/2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json")
)
SAVED_V2_NPZ = (
    Path("/workspace/eval_shared/armV2_13to26WQ.npz")
    if Path("/workspace/eval_shared/armV2_13to26WQ.npz").exists()
    else (V_DIR / "armV2_13to26WQ.npz")
)

sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(V_DIR))

import run_v_subspace_unblocking_and_coupling as vbase  # noqa: E402
from pipeline.weight_edit import gemma4_trace_graph as g4  # noqa: E402
from pipeline.weight_edit import io_influence_experiment as exp  # noqa: E402
from pipeline.weight_edit.a2 import save  # noqa: E402

PRE_POST_LAYERS = tuple(range(13, 27))  # 14 matrices (13..26)
POST_BANK_LAYERS = tuple(range(20, 27))  # 7 matrices (20..26), strictly >= layers_sharing_keys (20)!


def find_half0_sites_with_r(fit_members: list[dict]) -> tuple[int, int, list[dict[str, Any]]]:
    """Identify Half-0 `KE_i`, Section-2 `Descent`, Section-3 `Friction`, AND Section-4
    `Required energy` (`R`) paragraph span + `[pos_req_formula, pos_req_report]` checkpoints."""
    tok_plus, tok_minus, tok_para = 900, 753, 108
    per_sites: list[dict[str, Any]] = []
    for mi, m in enumerate(fit_members):
        recs = [int(t) for t in m["recorded"]]
        plen = len(m["tokens"])
        target_tok = tok_plus if bool(m["correct"]) else tok_minus
        cand_steps = [r for r, tk in enumerate(recs) if r >= 30 and tk == target_tok]
        r_desc = cand_steps[0] if cand_steps else min(120, len(recs) - 1)

        paras_after_d = [r for r in range(r_desc + 5, len(recs)) if recs[r] == tok_para]
        start_f = paras_after_d[0] if paras_after_d else (r_desc + 60)
        frics = [r for r in range(start_f, len(recs)) if recs[r] == tok_minus]
        r_fric = frics[0] if frics else None

        fric_ref = r_fric if r_fric is not None else min(len(recs) - 50, start_f + 30)
        paras_after_f = [r for r in range(fric_ref + 5, max(fric_ref + 6, len(recs) - 15)) if recs[r] == tok_para]
        r_req_start = paras_after_f[0] if paras_after_f else min(max(0, len(recs) - 40), fric_ref + 35)
        r_req_formula = min(len(recs) - 6, r_req_start + 35)
        r_req_report = max(r_req_start + 3, len(recs) - 10)
        r_ke = max(10, r_desc - 8)

        per_sites.append(dict(
            id=m["id"],
            member_idx=mi,
            correct=bool(m["correct"]),
            prompt_len=plen,
            r_descent=r_desc,
            pos_descent=plen - 1 + r_desc,
            r_ke=r_ke,
            pos_ke=plen - 1 + r_ke,
            r_friction=r_fric,
            pos_friction=(plen - 1 + r_fric) if r_fric is not None else None,
            r_req_start=r_req_start,
            pos_req_start=plen - 1 + r_req_start,
            pos_req_formula=plen - 1 + r_req_formula,
            pos_req_report=plen - 1 + r_req_report,
        ))
    return tok_plus, tok_minus, per_sites


@torch.no_grad()
def accumulate_covariances_with_and_without_r(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    bg8_docs: list[dict],
    layers: tuple[int, ...] = PRE_POST_LAYERS,
    override: dict[str, torch.Tensor] | None = None,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[tuple[int, int], np.ndarray],
    dict[str, int],
]:
    """Accumulate both:
      * `cov_no_r` (`3` domains: `clean`, `w_kefric`, `prose` — `12,338` tokens, exact `Arm V2` parity), and
      * `cov_with_r` (`4` domains: `clean`, `w_kefric`, `w_required`, `prose` — `15,509` tokens, Theorem `q2`),
    plus per-head `W_O` covariance `head_cov_with_r` (`20..26`) in a single GPU pass!"""
    dev = model.device
    doms = ("clean", "w_kefric", "w_required", "prose")
    hq_gram: dict[str, dict[int, torch.Tensor]] = {dom: {} for dom in doms}
    vo_gram: dict[str, dict[int, torch.Tensor]] = {dom: {} for dom in doms}
    counts = {dom: 0 for dom in doms}

    for l in layers:
        d_q = model.width
        d_o = model.heads * model.head_width(l)
        for dom in doms:
            hq_gram[dom][l] = torch.zeros((d_q, d_q), device=dev, dtype=torch.float64)
            vo_gram[dom][l] = torch.zeros((d_o, d_o), device=dev, dtype=torch.float64)

    def _run_one_seq(full_seq: list[int], positions_by_dom: dict[str, list[int]]) -> None:
        all_pos = sorted({p for plist in positions_by_dom.values() for p in plist})
        if not all_pos:
            return
        max_pos = max(all_pos)
        seq = [int(t) for t in full_seq[: max_pos + 1]]
        length = len(seq)
        idx_by_dom: dict[str, torch.Tensor] = {}
        for dom, plist in positions_by_dom.items():
            if plist:
                counts[dom] += len(plist)
                idx_by_dom[dom] = torch.tensor(plist, dtype=torch.long, device=dev)

        x = model.rows("token_embd.weight", seq, override) * math.sqrt(model.width)
        per = model.per_layer_input(x, seq, override)
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in range(model.layers):
            if l < model.keys_from:
                cache[l] = model.keys(l, x, length, override)
            k, v = cache[model.keys_of(l)]
            p = f"blk.{l}"
            if l in layers:
                n = model.head_width(l)
                cos, sin = model.rotation(l, length)
                h = g4.rms_norm(x, model.w(f"{p}.attn_norm.weight", override), model.norm_eps)
                for dom, pidx in idx_by_dom.items():
                    hs = h.index_select(0, pidx).double()
                    hq_gram[dom][l].add_(hs.T @ hs)

                q_proj = F.linear(h, model.w(f"{p}.attn_q.weight", override)).view(length, model.heads, n)
                q = g4.apply_rope(
                    g4.rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight", override), model.norm_eps),
                    cos[:, None, :],
                    sin[:, None, :],
                )
                scores = torch.einsum("thd,sd->hts", q, k).masked_fill(
                    model.causal_mask(l, length)[None, :, :], float("-inf")
                )
                probs = torch.softmax(scores, dim=-1)
                mixed_flat = torch.einsum("hts,sd->thd", probs, v).reshape(length, model.heads * n)
                for dom, pidx in idx_by_dom.items():
                    vs = mixed_flat.index_select(0, pidx).double()
                    vo_gram[dom][l].add_(vs.T @ vs)

                raw_sum = F.linear(mixed_flat, model.w(f"{p}.attn_output.weight", override))
                attn_out = g4.rms_norm(raw_sum, model.w(f"{p}.post_attention_norm.weight", override), model.norm_eps)
                a = x + attn_out
            else:
                a = x + model.attention(l, x, length, k, v, override)
            b = a + model.feed_forward(l, a, override)
            c = b + model.third(l, b, per[:, l], override)
            x = c * model.w(f"{p}.layer_output_scale.weight", override) if l < model.layers - 1 else c

    for site in half0_sites:
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        plen = site["prompt_len"]
        max_valid = len(full_seq) - 1
        if site["correct"]:
            _run_one_seq(full_seq, {"clean": list(range(max(0, plen - 1), max_valid))})
        else:
            pre_end = min(max_valid, max(plen - 1, site["pos_descent"] - 1))
            kefric_set = set(range(max(0, plen - 1), pre_end))
            if site["pos_friction"] is not None:
                pf = site["pos_friction"]
                for p_off in range(-4, 9):
                    cand_p = pf + p_off
                    if plen - 1 <= cand_p < max_valid:
                        kefric_set.add(cand_p)
            req_start = min(max_valid, max(plen - 1, site["pos_req_start"]))
            req_list = [p for p in range(req_start, max_valid) if p not in kefric_set]
            _run_one_seq(full_seq, {"w_kefric": sorted(kefric_set), "w_required": req_list})

    for bg in bg8_docs:
        full_bg = [int(t) for t in bg["tokens"]] + [int(t) for t in bg["recorded"]]
        plen = len(bg["tokens"])
        _run_one_seq(full_bg, {"prose": list(range(max(0, plen - 1), len(full_bg) - 1))})

    cov_no_r: dict[str, np.ndarray] = {}
    cov_with_r: dict[str, np.ndarray] = {}
    head_cov_with_r: dict[tuple[int, int], np.ndarray] = {}
    for l in layers:
        tq = f"blk.{l}.attn_q.weight"
        to = f"blk.{l}.attn_output.weight"
        cq3 = (
            hq_gram["clean"][l] / max(counts["clean"], 1)
            + hq_gram["w_kefric"][l] / max(counts["w_kefric"], 1)
            + hq_gram["prose"][l] / max(counts["prose"], 1)
        ) / 3.0
        co3 = (
            vo_gram["clean"][l] / max(counts["clean"], 1)
            + vo_gram["w_kefric"][l] / max(counts["w_kefric"], 1)
            + vo_gram["prose"][l] / max(counts["prose"], 1)
        ) / 3.0
        cq4 = (
            hq_gram["clean"][l] / max(counts["clean"], 1)
            + hq_gram["w_kefric"][l] / max(counts["w_kefric"], 1)
            + hq_gram["w_required"][l] / max(counts["w_required"], 1)
            + hq_gram["prose"][l] / max(counts["prose"], 1)
        ) / 4.0
        co4 = (
            vo_gram["clean"][l] / max(counts["clean"], 1)
            + vo_gram["w_kefric"][l] / max(counts["w_kefric"], 1)
            + vo_gram["w_required"][l] / max(counts["w_required"], 1)
            + vo_gram["prose"][l] / max(counts["prose"], 1)
        ) / 4.0
        cov_no_r[tq] = cq3.cpu().numpy()
        cov_no_r[to] = co3.cpu().numpy()
        cov_with_r[tq] = cq4.cpu().numpy()
        co4_np = co4.cpu().numpy()
        cov_with_r[to] = co4_np
        n_hd = model.head_width(l)
        for hi in range(model.heads):
            sl = slice(hi * n_hd, (hi + 1) * n_hd)
            head_cov_with_r[(l, hi)] = co4_np[sl, sl].copy()

    return cov_no_r, cov_with_r, head_cov_with_r, counts


@torch.no_grad()
def verify_bank13_and_bank14_invariance(
    model: g4.Gemma4TraceModel,
    star_sequences: list[dict],
    override_gpu: dict[str, torch.Tensor] | None,
) -> dict[str, float]:
    """Explicit numerical audit of Theorem `q1`: measure max absolute key and value drift in
    `Bank 13` (`blk.13`, `keys_from - 2`) and `Bank 14` (`blk.14`, `keys_from - 1`) across Half-0 Four-Mate prefixes."""
    assert model.keys_from == 15, f"Expected keys_from=15, got {model.keys_from}"
    max_b13_k = max_b13_v = max_b14_k = max_b14_v = 0.0
    sample_seqs = [s["tokens"] for s in star_sequences[:16]]
    for seq in sample_seqs:
        length = len(seq)
        # Stock forward across K/V-forming layers l = 0..14 (keys_from = 15):
        xs = model.rows("token_embd.weight", seq, None) * math.sqrt(model.width)
        ps = model.per_layer_input(xs, seq, None)
        cs_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in range(model.keys_from):
            cs_cache[l] = model.keys(l, xs, length, None)
            k, v = cs_cache[model.keys_of(l)]
            a = xs + model.attention(l, xs, length, k, v, None)
            b = a + model.feed_forward(l, a, None)
            c = b + model.third(l, b, ps[:, l], None)
            xs = c * model.w(f"blk.{l}.layer_output_scale.weight", None)

        # Edited forward across K/V-forming layers l = 0..14:
        xe = model.rows("token_embd.weight", seq, override_gpu) * math.sqrt(model.width)
        pe = model.per_layer_input(xe, seq, override_gpu)
        ce_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in range(model.keys_from):
            ce_cache[l] = model.keys(l, xe, length, override_gpu)
            k, v = ce_cache[model.keys_of(l)]
            a = xe + model.attention(l, xe, length, k, v, override_gpu)
            b = a + model.feed_forward(l, a, override_gpu)
            c = b + model.third(l, b, pe[:, l], override_gpu)
            xe = c * model.w(f"blk.{l}.layer_output_scale.weight", override_gpu)

        max_b13_k = max(max_b13_k, float((ce_cache[13][0] - cs_cache[13][0]).abs().max().item()))
        max_b13_v = max(max_b13_v, float((ce_cache[13][1] - cs_cache[13][1]).abs().max().item()))
        max_b14_k = max(max_b14_k, float((ce_cache[14][0] - cs_cache[14][0]).abs().max().item()))
        max_b14_v = max(max_b14_v, float((ce_cache[14][1] - cs_cache[14][1]).abs().max().item()))

    return dict(
        bank13_max_abs_key_diff=round(max_b13_k, 8),
        bank13_max_abs_val_diff=round(max_b13_v, 8),
        bank14_max_abs_key_diff=round(max_b14_k, 8),
        bank14_max_abs_val_diff=round(max_b14_v, 8),
    )


@torch.no_grad()
def evaluate_half0_objective_with_r(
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
    req_stock_vecs: list[tuple[torch.Tensor, torch.Tensor]],
    override_gpu: dict[str, torch.Tensor] | None,
    *,
    include_r_in_joint_obj: bool = True,
    star_r_pairs: list[tuple[list[int], list[int], list[int], torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Evaluate 35-layer post-BF16 Half-0 nonlinear objective including Section-4 `req_drift_sq`
    (Theorem `q3`) and optional Half-0 Four-Mate `R` drop-leakage / rise-preservation diagnostics."""
    w_vals, c_vals, f_vals = [], [], []
    ke_drifts_sq = []
    req_drifts_sq = []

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

    w_def_sq = float(np.mean([max(0.0, mu_clean_stock - v) ** 2 for v in w_vals]))
    c_drift_sq = float(np.mean([(v - v0) ** 2 for v, v0 in zip(c_vals, clean_stock_vals)]))
    f_drift_sq = float(np.mean([(v - v0) ** 2 for v, v0 in zip(f_vals, fric_stock_vals)]))
    ke_drift_sq = float(np.mean(ke_drifts_sq))
    req_drift_sq = float(np.mean(req_drifts_sq))

    star_drop_leak_sq = 0.0
    star_rise_pres_sq = 0.0
    if star_r_pairs is not None:
        drop_leaks, rise_drifts = [], []
        for t00, t10, t01, rise_diff_stock in star_r_pairs:
            z00 = vbase.forward_terminal_normed_multi(model, t00, [len(t00) - 1], out_norm_w, scale34, override_gpu)[0]
            z10 = vbase.forward_terminal_normed_multi(model, t10, [len(t10) - 1], out_norm_w, scale34, override_gpu)[0]
            z01 = vbase.forward_terminal_normed_multi(model, t01, [len(t01) - 1], out_norm_w, scale34, override_gpu)[0]
            d_drop = z10 - z00
            d_rise = (z01 - z00) - rise_diff_stock
            drop_leaks.append(float(torch.mean(d_drop * d_drop).item()) * 16.0)
            rise_drifts.append(float(torch.mean(d_rise * d_rise).item()) * 16.0)
        star_drop_leak_sq = float(np.mean(drop_leaks))
        star_rise_pres_sq = float(np.mean(rise_drifts))

    base_obj = w_def_sq + c_drift_sq + f_drift_sq + ke_drift_sq
    joint_obj = base_obj + (req_drift_sq if include_r_in_joint_obj else 0.0)
    if star_r_pairs is not None:
        joint_obj = joint_obj + star_drop_leak_sq + star_rise_pres_sq

    return dict(
        wrong_deficit_sq=w_def_sq,
        clean_drift_sq=c_drift_sq,
        fric_drift_sq=f_drift_sq,
        ke_drift_sq=ke_drift_sq,
        req_drift_sq=req_drift_sq,
        star_r_drop_leak_sq=star_drop_leak_sq,
        star_r_rise_pres_sq=star_rise_pres_sq,
        base_obj_no_r=base_obj,
        joint_obj=joint_obj,
        wrong_mean_m_comp=float(np.mean(w_vals)),
        clean_mean_m_comp=float(np.mean(c_vals)),
        fric_mean_m_comp=float(np.mean(f_vals)),
        wrong_vals=w_vals,
    )


def build_stock_half0_references(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
) -> tuple[float, float, float, list[float], list[float], list[float], list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
    clean_stock_vals, wrong_stock_vals, fric_stock_vals = [], [], []
    ke_stock_vecs: list[torch.Tensor] = []
    req_stock_vecs: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for site in half0_sites:
            m = fit_members[site["member_idx"]]
            full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            has_f = site["pos_friction"] is not None
            if has_f:
                pos_list = [site["pos_ke"], site["pos_descent"], site["pos_friction"], site["pos_req_formula"], site["pos_req_report"]]
            else:
                pos_list = [site["pos_ke"], site["pos_descent"], site["pos_req_formula"], site["pos_req_report"]]
            z_m = vbase.forward_terminal_normed_multi(model, full_seq, pos_list, out_norm_w, scale34, None)
            ke_stock_vecs.append(z_m[0].detach().clone())
            vd = float(torch.dot(z_m[1], u_cap).item())
            if site["correct"]:
                clean_stock_vals.append(vd)
            else:
                wrong_stock_vals.append(vd)
            if has_f:
                fric_stock_vals.append(float(torch.dot(z_m[2], u_cap).item()))
                req_stock_vecs.append((z_m[3].detach().clone(), z_m[4].detach().clone()))
            else:
                req_stock_vecs.append((z_m[2].detach().clone(), z_m[3].detach().clone()))

    mu_clean_stock = float(np.mean(clean_stock_vals))
    clean_natural_var = float(np.var(clean_stock_vals))
    stock_wrong_def_sq = float(np.mean([max(0.0, mu_clean_stock - v) ** 2 for v in wrong_stock_vals]))
    return (
        mu_clean_stock, clean_natural_var, stock_wrong_def_sq,
        clean_stock_vals, wrong_stock_vals, fric_stock_vals,
        ke_stock_vecs, req_stock_vecs,
    )


def run_query_gauss_newton_with_r(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    bg8_docs: list[dict],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    active_layers: tuple[int, ...],
    cov_init: dict[str, np.ndarray],
    *,
    include_r_in_cov: bool,
    include_r_in_obj: bool,
    star_templates: list[dict[str, Any]] | None = None,
    scales: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0),
    arm_tag: str = "Q",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Open-ended Re-Linearized `W_Q` Gauss-Newton with optional Section-4 `R`-Anchor (`Theorems q1–q3`)
    and optional Half-0 Four-Mate Equivariant `R` Drop-Invariance (`Theorem q4`)."""
    (
        mu_clean_stock, clean_natural_var, stock_wrong_def_sq,
        clean_stock_vals, wrong_stock_vals, fric_stock_vals,
        ke_stock_vecs, req_stock_vecs,
    ) = build_stock_half0_references(model, fit_members, half0_sites, u_cap, out_norm_w, scale34)

    star_r_pairs: list[tuple[list[int], list[int], list[int], torch.Tensor]] | None = None
    if star_templates is not None:
        star_r_pairs = []
        with torch.no_grad():
            for st in star_templates:
                t00, t10, t01 = st["00_R"], st["10_R"], st["01_R"]
                z00 = vbase.forward_terminal_normed_multi(model, t00, [len(t00) - 1], out_norm_w, scale34, None)[0]
                z01 = vbase.forward_terminal_normed_multi(model, t01, [len(t01) - 1], out_norm_w, scale34, None)[0]
                star_r_pairs.append((t00, t10, t01, (z01 - z00).detach().clone()))

    active_specs = [(f"blk.{l}.attn_q.weight", "wq", l) for l in active_layers]
    cur_arrays = {
        tname: model.w(tname).detach().cpu().numpy().astype(np.float32).copy()
        for tname, _, _ in active_specs
    }

    def _to_gpu_ovr(arrs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in arrs.items()}

    cur_eval = evaluate_half0_objective_with_r(
        model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
        mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
        _to_gpu_ovr(cur_arrays), include_r_in_joint_obj=include_r_in_obj, star_r_pairs=star_r_pairs,
    )
    cur_obj = cur_eval["joint_obj"]
    cov_pres = cov_init
    step_logs: list[dict[str, Any]] = []
    step_idx = 0
    stop_reason = ""

    while True:
        step_idx += 1
        ovr = _to_gpu_ovr(cur_arrays)
        if step_idx > 1:
            c_no_r, c_with_r, _, _ = accumulate_covariances_with_and_without_r(
                model, fit_members, half0_sites, bg8_docs, layers=active_layers, override=ovr
            )
            cov_pres = c_with_r if include_r_in_cov else c_no_r

        wrong_traces = []
        for site in half0_sites:
            if site["correct"]:
                continue
            m = fit_members[site["member_idx"]]
            full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            tr_w = vbase.trace_full_circuit_backprop(
                model, full_seq, site["pos_descent"], u_cap, out_norm_w, scale34,
                active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
            )
            wrong_traces.append(tr_w)

        deficits = np.array([max(0.0, mu_clean_stock - t["m_comp"]) for t in wrong_traces], dtype=np.float64)
        if float(np.mean(deficits ** 2)) <= clean_natural_var and star_templates is None:
            stop_reason = "wrong_deficit_inside_clean_natural_spread"
            break

        if star_templates is None:
            deltas_unit, cv_meta = vbase.solve_block_jacobi_woodbury_step(
                wrong_traces, deficits, cov_pres, active_specs
            )
        else:
            # Coupled 30x30 (15 A-deficit rows + 15 Four-Mate R-drop-invariance rows, 100% vocab-free on R!)
            # PSD trace-balanced Woodbury normal equations (Theorem q4):
            star_diff_rows: list[dict[str, Any]] = []
            star_targets: list[float] = []
            star_folds: list[int] = []
            for st in star_templates:
                t00, t10 = st["00_R"], st["10_R"]
                with torch.no_grad():
                    z00 = vbase.forward_terminal_normed_multi(model, t00, [len(t00) - 1], out_norm_w, scale34, ovr)[0]
                    z10 = vbase.forward_terminal_normed_multi(model, t10, [len(t10) - 1], out_norm_w, scale34, ovr)[0]
                    d_vec = z10 - z00
                    d_norm = float(torch.linalg.vector_norm(d_vec).item())
                    u_leak = (d_vec / max(d_norm, 1e-12)).detach()
                tr10 = vbase.trace_full_circuit_backprop(
                    model, t10, len(t10) - 1, u_leak, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                tr00 = vbase.trace_full_circuit_backprop(
                    model, t00, len(t00) - 1, u_leak, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                star_diff_rows.append(dict(tr10=tr10, tr00=tr00))
                star_targets.append(-d_norm)
                star_folds.append(int(st["fold"]))

            deltas_unit, cv_meta = solve_coupled_a_and_star_r_woodbury(
                wrong_traces, deficits, star_diff_rows, np.array(star_targets, dtype=np.float64),
                np.array(star_folds, dtype=np.int64), cov_pres, active_specs,
            )

        best_step_obj = cur_obj
        best_sc = 0.0
        best_cand = cur_arrays
        best_trial_eval = cur_eval
        trials = []
        stock_np = {tname: model.w(tname).detach().cpu().numpy().astype(np.float64) for tname, _, _ in active_specs}

        for sc in scales:
            cand = dict(cur_arrays)
            rel_norms = []
            for tname, dw in deltas_unit.items():
                w_f32 = (cur_arrays[tname].astype(np.float64) + sc * dw).astype(np.float32)
                _, dec = g4._bf16_round_u2_numpy(w_f32)
                cand[tname] = dec
                rel_norms.append(float(np.linalg.norm(dec - stock_np[tname]) / max(np.linalg.norm(stock_np[tname]), 1e-12)))
            ev = evaluate_half0_objective_with_r(
                model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
                mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
                _to_gpu_ovr(cand), include_r_in_joint_obj=include_r_in_obj, star_r_pairs=star_r_pairs,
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
            wrong_mean_m_comp=round(best_trial_eval["wrong_mean_m_comp"], 4),
            trials=trials,
        ))
        print(
            f"  [{arm_tag} GN Step {step_idx}] lam={cv_meta['best_lam']} scale={best_sc} "
            f"joint_obj: {cur_obj:.3f} -> {best_step_obj:.3f} "
            f"(w_def={best_trial_eval['wrong_deficit_sq']:.3f}, c_dr={best_trial_eval['clean_drift_sq']:.4f}, "
            f"f_dr={best_trial_eval['fric_drift_sq']:.4f}, ke_dr={best_trial_eval['ke_drift_sq']:.4f}, "
            f"req_dr={best_trial_eval['req_drift_sq']:.4f}, r_leak={best_trial_eval['star_r_drop_leak_sq']:.4f}, "
            f"w_mean={best_trial_eval['wrong_mean_m_comp']:+.3f})",
            flush=True,
        )

        if best_sc == 0.0 or improv < 0.005 * max(stock_wrong_def_sq, 1e-6):
            if best_sc > 0.0:
                cur_arrays = best_cand
                cur_obj = best_step_obj
                cur_eval = best_trial_eval
            stop_reason = "bf16_nonlinear_objective_converged"
            break

        cur_arrays = best_cand
        cur_obj = best_step_obj
        cur_eval = best_trial_eval
        if cur_eval["wrong_deficit_sq"] <= clean_natural_var and star_templates is None:
            stop_reason = "wrong_deficit_inside_clean_natural_spread"
            break
        if step_idx >= 4 and improv < 0.02 * max(stock_wrong_def_sq, 1e-6):
            stop_reason = "bf16_nonlinear_objective_converged"
            break

    return cur_arrays, dict(
        active_layers=list(active_layers),
        include_r_in_cov=include_r_in_cov,
        include_r_in_obj=include_r_in_obj,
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
        gn_steps_executed=len(step_logs),
        stop_reason=stop_reason,
        steps=step_logs,
    )


def solve_coupled_a_and_star_r_woodbury(
    wrong_traces: list[dict[str, Any]],
    deficits_a: np.ndarray,
    star_diff_rows: list[dict[str, Any]],
    targets_r: np.ndarray,
    star_folds: np.ndarray,
    cov_pres: dict[str, np.ndarray],
    active_specs: list[tuple[str, str, int]],
    ridge_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact Symmetric PSD `30 x 30` (`15` A-deficit rows + `15` Four-Mate `R` drop-invariance rows)
    Task-Trace-Balanced Woodbury Solver (`Theorem q4`).

     Note: row `15 + t` is a difference of two rank-1 outer products `g10 x10^T - g00 x00^T` (rank 2),
    assembled directly into the `30 x 30` whitened Gram matrix `K = J M_lam^-1 J^T` (`< 1ms`!).
    """
    n_a = len(wrong_traces)
    n_r = len(star_diff_rows)
    n_tot = n_a + n_r
    a_folds = np.arange(n_a, dtype=np.int64) % 2
    all_folds = np.concatenate([a_folds, star_folds], axis=0)
    fold0 = np.where(all_folds == 0)[0]
    fold1 = np.where(all_folds == 1)[0]

    # Stack rank-1 sub-rows: first `n_a` rows for A, then `2 * n_r` sub-rows `(10, -00)` for R:
    # A compression matrix `C` of shape `(n_tot, n_a + 2*n_r)` maps sub-rows to the 30 task rows!
    n_sub = n_a + 2 * n_r
    c_mat = np.zeros((n_tot, n_sub), dtype=np.float64)
    for i in range(n_a):
        c_mat[i, i] = 1.0
    for t in range(n_r):
        c_mat[n_a + t, n_a + 2 * t] = 1.0
        c_mat[n_a + t, n_a + 2 * t + 1] = -1.0

    g_sub_by_t: dict[str, np.ndarray] = {}
    x_sub_by_t: dict[str, np.ndarray] = {}
    for tname, _, l in active_specs:
        g_list = [wf["g_q"][l] for wf in wrong_traces]
        x_list = [wf["h_in"][l] for wf in wrong_traces]
        for sr in star_diff_rows:
            g_list.append(sr["tr10"]["g_q"][l])
            g_list.append(sr["tr00"]["g_q"][l])
            x_list.append(sr["tr10"]["h_in"][l])
            x_list.append(sr["tr00"]["h_in"][l])
        g_sub_by_t[tname] = np.stack(g_list, axis=0)
        x_sub_by_t[tname] = np.stack(x_list, axis=0)

    def _build_psd_task_balanced(lam: float) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, float, float]:
        x_tilde_sub: dict[str, np.ndarray] = {}
        k_sub = np.zeros((n_sub, n_sub), dtype=np.float64)
        for tname, _, _ in active_specs:
            sig = cov_pres[tname]
            d_in = sig.shape[0]
            scale_in = max(float(np.trace(sig)) / float(d_in), 1e-12)
            m_lam = sig + (lam * scale_in) * np.eye(d_in, dtype=np.float64)
            xs = x_sub_by_t[tname]
            xt = np.linalg.solve(m_lam, xs.T).T
            x_tilde_sub[tname] = xt
            gs = g_sub_by_t[tname]
            k_sub += (gs @ gs.T) * (xs @ xt.T)

        k_raw = c_mat @ k_sub @ c_mat.T  # exact 30x30 symmetric PSD Gram!
        tau_a = max(float(np.trace(k_raw[:n_a, :n_a])) / float(n_a), 1e-12)
        tau_r = max(float(np.trace(k_raw[n_a:, n_a:])) / float(n_r), 1e-12)
        d_inv_sqrt = np.concatenate([
            np.full(n_a, 1.0 / math.sqrt(tau_a), dtype=np.float64),
            np.full(n_r, 1.0 / math.sqrt(tau_r), dtype=np.float64),
        ])
        k_bal = (d_inv_sqrt[:, None] * k_raw) * d_inv_sqrt[None, :]
        # Balanced targets `y_bal = d_inv_sqrt * y_raw` so `J_bal dW == y_bal` <=> `J_raw dW == y_raw`!
        return k_bal, x_tilde_sub, d_inv_sqrt, tau_a, tau_r

    y_raw = np.concatenate([deficits_a, targets_r], axis=0)
    best_lam = ridge_grid[-1]
    best_cv = float("inf")
    cv_records = []

    for lam in ridge_grid:
        k_bal, _, d_inv_sqrt, tau_a, tau_r = _build_psd_task_balanced(lam)
        y_bal = d_inv_sqrt * y_raw
        tr_bal = max(float(np.trace(k_bal)) / float(n_tot), 1e-18)  # == 1.0
        beta_lam = lam * tr_bal
        cv_err = 0.0
        for tr_idx, va_idx in ((fold0, fold1), (fold1, fold0)):
            n_tr = len(tr_idx)
            alpha_tr = np.linalg.solve((k_bal[np.ix_(tr_idx, tr_idx)] / float(n_tr)) + beta_lam * np.eye(n_tr), y_bal[tr_idx] / float(n_tr))
            pred_va = k_bal[np.ix_(va_idx, tr_idx)] @ alpha_tr
            cv_err += float(np.sum((pred_va - y_bal[va_idx]) ** 2))
        cv_mse = cv_err / float(n_tot)
        cv_records.append(dict(lam=lam, tau_a=round(tau_a, 4), tau_r=round(tau_r, 4), cv_mse=round(cv_mse, 6)))
        if cv_mse < best_cv:
            best_cv = cv_mse
            best_lam = lam

    k_best, x_tilde_best, d_inv_sqrt_best, tau_a_b, tau_r_b = _build_psd_task_balanced(best_lam)
    y_bal_best = d_inv_sqrt_best * y_raw
    tr_best = max(float(np.trace(k_best)) / float(n_tot), 1e-18)
    alpha_bal = np.linalg.solve((k_best / float(n_tot)) + (best_lam * tr_best) * np.eye(n_tot), y_bal_best / float(n_tot))
    # Map 30 task weights back to `n_sub` rank-1 sub-rows: `w_sub = C^T (d_inv_sqrt * alpha_bal)`:
    w_sub = c_mat.T @ (d_inv_sqrt_best * alpha_bal)

    deltas_unit: dict[str, np.ndarray] = {}
    for tname, _, _ in active_specs:
        gs = g_sub_by_t[tname]
        xt = x_tilde_best[tname]
        deltas_unit[tname] = ((gs * w_sub[:, None]).T) @ xt

    return deltas_unit, dict(
        best_lam=best_lam,
        best_cv_mse=round(best_cv, 6),
        tau_a=round(tau_a_b, 4),
        tau_r=round(tau_r_b, 4),
        cv_grid=cv_records,
    )


def solve_postbank_retain_unblock_over_q3(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    head_cov_with_r: dict[tuple[int, int], np.ndarray],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    q3_arrays_f32: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """`Arm Q5`: Starting from `Arm Q3` (`Q20..26 + R-Anchor`), construct simultaneous-QR
    orthogonalized rank-1 `Retain` (`P + L(Y - JP)`) datum-blocker unblocking strictly on
    post-bank `20..26 W_O` (`24a H4, 25a H4, 26a H0`), selecting `(tau, scale)` strictly on
    `joint_obj_with_r` (including `req_drift_sq`) and reporting fixed-ridge `Retain` vs `Zero` (`Theorem q5`)."""
    (
        mu_clean_stock, _, _,
        clean_stock_vals, _, fric_stock_vals,
        ke_stock_vecs, req_stock_vecs,
    ) = build_stock_half0_references(model, fit_members, half0_sites, u_cap, out_norm_w, scale34)

    ovr_q3 = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in q3_arrays_f32.items()}

    clean_traces, wrong_traces, fric_traces = [], [], []
    for site in half0_sites:
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        # Measure blockers on pure Stock before Q3 or under Q3? Measure under Stock (`None`) so the
        # 3 post-bank datum-blocker heads (`24a H4, 25a H4, 26a H0`, which block Tier C narratives where
        # Q3's short-format descent query hasn't fired) are identified cleanly, then select scale on Q3!
        tr_d = vbase.trace_full_circuit_backprop(
            model, full_seq, site["pos_descent"], u_cap, out_norm_w, scale34,
            override=None, capture_jacobian_factors=False, capture_raw_head_vecs=True,
        )
        if site["correct"]:
            clean_traces.append(tr_d)
        else:
            wrong_traces.append(tr_d)
        if site["pos_friction"] is not None:
            tr_f = vbase.trace_full_circuit_backprop(
                model, full_seq, site["pos_friction"], u_cap, out_norm_w, scale34,
                override=None, capture_jacobian_factors=False, capture_raw_head_vecs=True,
            )
            fric_traces.append(tr_f)

    c_h = np.mean([t["full_head_scores"] for t in clean_traces], axis=0)
    w_h = np.mean([t["full_head_scores"] for t in wrong_traces], axis=0)
    f_h = np.mean([t["full_head_scores"] for t in fric_traces], axis=0)

    cand_heads = []
    for l in POST_BANK_LAYERS:
        for hi in range(model.heads):
            wd, cd, fr = float(w_h[l, hi]), float(c_h[l, hi]), float(f_h[l, hi])
            b_score = (-wd) - max(0.0, -fr)
            if wd < -0.75 and b_score > 0.75:
                cand_heads.append(dict(
                    layer=l, head=hi, clean_full=round(cd, 4), wrong_full=round(wd, 4),
                    fric_full=round(fr, 4), blocker_score=round(b_score, 4),
                ))
    cand_heads.sort(key=lambda r: r["blocker_score"], reverse=True)
    chosen_heads = cand_heads[:4]
    print("  [ArmQ5 Selected Post-Bank 20..26 Blocker Heads]:", [(r["layer"], r["head"], r["wrong_full"], r["fric_full"]) for r in chosen_heads], flush=True)

    by_l: dict[int, list[dict[str, Any]]] = {}
    for r in chosen_heads:
        by_l.setdefault(int(r["layer"]), []).append(r)

    p_proposal_by_lh: dict[tuple[int, int], np.ndarray] = {}
    for l, h_list in by_l.items():
        tname = f"blk.{l}.attn_output.weight"
        wo_base = model.w(tname, None).detach().cpu().numpy().astype(np.float64)
        n_hd = model.head_width(l)
        for r in h_list:
            hi = int(r["head"])
            sl = slice(hi * n_hd, (hi + 1) * n_hd)
            mu_w_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in wrong_traces], axis=0)
            mu_c_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in clean_traces], axis=0)
            mu_f_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in fric_traces], axis=0)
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
                wo_sl = wo_base[:, sl]
                p_proposal_by_lh[(l, hi)] = -np.outer(u_blk, u_blk @ wo_sl)
            else:
                p_proposal_by_lh[(l, hi)] = np.zeros((model.width, n_hd), dtype=np.float64)

    q3_base_ev = evaluate_half0_objective_with_r(
        model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
        mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
        ovr_q3, include_r_in_joint_obj=True,
    )

    best_obj = float("inf")
    best_cfg: dict[str, Any] = {}
    best_arrays = dict(q3_arrays_f32)

    for tau in (0.02, 0.05, 0.1):
        deltas_retain: dict[int, np.ndarray] = {}
        deltas_zero: dict[int, np.ndarray] = {}
        for l, h_list in by_l.items():
            n_hd = model.head_width(l)
            dw_r = np.zeros((model.width, model.heads * n_hd), dtype=np.float64)
            dw_z = np.zeros((model.width, model.heads * n_hd), dtype=np.float64)
            for r in h_list:
                hi = int(r["head"])
                sl = slice(hi * n_hd, (hi + 1) * n_hd)
                v_w = np.stack([t["v_heads"][(l, hi)] for t in wrong_traces], axis=0)
                g_w = (v_w.T @ v_w) / float(len(wrong_traces))
                sig_h = head_cov_with_r[(l, hi)]
                tr_w = max(float(np.trace(g_w)) / float(n_hd), 1e-12)
                tr_int = max(float(np.trace(sig_h)) / float(n_hd), 1e-12)
                beta_h = tr_w / tr_int
                m_reg = g_w + beta_h * sig_h + (tau * tr_w) * np.eye(n_hd, dtype=np.float64)
                p_h = p_proposal_by_lh[(l, hi)]
                rhs_z = p_h @ g_w
                rhs_r = rhs_z + (tau * tr_w) * p_h
                dw_z[:, sl] = np.linalg.solve(m_reg.T, rhs_z.T).T
                dw_r[:, sl] = np.linalg.solve(m_reg.T, rhs_r.T).T
            deltas_retain[l] = dw_r
            deltas_zero[l] = dw_z

        for sc in (0.25, 0.5, 0.75, 1.0):
            cand = dict(q3_arrays_f32)
            for l, dw_l in deltas_retain.items():
                tname = f"blk.{l}.attn_output.weight"
                wo_stock = model.w(tname, None).detach().cpu().numpy().astype(np.float64)
                _, dec = g4._bf16_round_u2_numpy((wo_stock + sc * dw_l).astype(np.float32))
                cand[tname] = dec
            ovr_c = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in cand.items()}
            ev = evaluate_half0_objective_with_r(
                model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
                mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
                ovr_c, include_r_in_joint_obj=True,
            )
            if ev["joint_obj"] < best_obj:
                # Also evaluate fixed-action Zero at the EXACT SAME (tau, sc) (Theorem q5 check!):
                cand_z = dict(q3_arrays_f32)
                for l, dw_lz in deltas_zero.items():
                    tname = f"blk.{l}.attn_output.weight"
                    wo_stock = model.w(tname, None).detach().cpu().numpy().astype(np.float64)
                    _, dec_z = g4._bf16_round_u2_numpy((wo_stock + sc * dw_lz).astype(np.float32))
                    cand_z[tname] = dec_z
                ovr_z = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in cand_z.items()}
                ev_z = evaluate_half0_objective_with_r(
                    model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
                    mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs, req_stock_vecs,
                    ovr_z, include_r_in_joint_obj=True,
                )
                best_obj = ev["joint_obj"]
                best_arrays = cand
                best_cfg = dict(
                    q3_base_joint_obj=round(q3_base_ev["joint_obj"], 5),
                    selected_tau=tau,
                    selected_scale=sc,
                    retain_joint_obj=round(ev["joint_obj"], 5),
                    retain_wrong_deficit_sq=round(ev["wrong_deficit_sq"], 5),
                    retain_clean_drift_sq=round(ev["clean_drift_sq"], 5),
                    retain_fric_drift_sq=round(ev["fric_drift_sq"], 5),
                    retain_ke_drift_sq=round(ev["ke_drift_sq"], 5),
                    retain_req_drift_sq=round(ev["req_drift_sq"], 5),
                    fixed_action_same_tau_scale_zero_joint_obj=round(ev_z["joint_obj"], 5),
                    fixed_action_same_tau_scale_zero_req_drift_sq=round(ev_z["req_drift_sq"], 5),
                )

    print(f"  [ArmQ5 Retain20..26 over Q3] {best_cfg}", flush=True)
    return best_arrays, dict(chosen_heads=chosen_heads, selection=best_cfg)


def evaluate_gguf_on_150_panel_saving_h1(
    out_dir: Path,
    model_path: Path,
    arm_name: str,
    unseen_h1_cases: list[dict],
    cross90_cases: list[dict],
    ord30_cases: list[dict],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run native greedy generation across 150 prompts and ALSO retain full `Clean-60-v2` H1 texts!"""
    h1_tagged = [dict(id=f"c60h1__{c['id']}", prompt=c["prompt"], max_tokens=768) for c in unseen_h1_cases]
    ord_tagged = [dict(id=f"ord30__{c['id']}", prompt=c["prompt"], max_tokens=int(c.get("max_tokens", 384))) for c in ord30_cases]
    all_cases = h1_tagged + cross90_cases + ord_tagged
    rdir, dt = vbase.run_observe_plain(out_dir, model_path, all_cases, f"panel150-{arm_name}")

    h1_texts: dict[str, str] = {}
    h1_arm_cases: dict[str, dict[str, Any]] = {}
    cross90_arm_cases: dict[str, dict[str, Any]] = {}
    ord30_arm_cases: dict[str, dict[str, Any]] = {}

    for c in unseen_h1_cases:
        cid = c["id"]
        rj = json.loads((rdir / f"c60h1__{cid}" / "result.json").read_text())
        h1_texts[cid] = rj["content"]
        h1_arm_cases[cid] = dict(
            content=rj["content"],
            ended=bool(rj.get("ended", not rj.get("stopped_limit", False))),
            stopped_limit=bool(rj.get("stopped_limit", False)),
            steps=len(rj.get("steps", [])),
        )
    for c in cross90_cases:
        cid = c["id"]
        rj = json.loads((rdir / cid / "result.json").read_text())
        cross90_arm_cases[cid] = dict(
            content=rj["content"],
            ended=bool(rj.get("ended", not rj.get("stopped_limit", False))),
            stopped_limit=bool(rj.get("stopped_limit", False)),
            steps=len(rj.get("steps", [])),
        )
    for c in ord30_cases:
        cid = c["id"]
        rj = json.loads((rdir / f"ord30__{cid}" / "result.json").read_text())
        ord30_arm_cases[cid] = dict(
            content=rj["content"],
            ended=bool(rj.get("ended", not rj.get("stopped_limit", False))),
            stopped_limit=bool(rj.get("stopped_limit", False)),
            steps=len(rj.get("steps", [])),
        )
    vbase.cleanup_temp(out_dir, f"panel150-{arm_name}")

    h1_exact = h1_avail_ok = h1_req_ok = h1_vd_ok = 0
    h1_climb_add = h1_sub_err = h1_req_dpr = h1_ke_corrupt = 0
    h1_per_case = []
    h1_misses = []
    for c in unseen_h1_cases:
        cid = c["id"]
        g = vbase.classify_clean60_case(h1_texts[cid], c["expected"])
        h1_exact += int(g["complete_ok"])
        h1_avail_ok += int(g["avail_ok"])
        h1_req_ok += int(g["req_ok"])
        h1_vd_ok += int(g["verdict_ok"])
        h1_climb_add += int(g["climb_add"])
        h1_sub_err += int(g["sub_err"])
        h1_req_dpr += int(g["req_drop_plus_rise"])
        h1_ke_corrupt += int(g["ke_corrupt"])
        row = dict(id=cid, cohort_correct=c["cohort_correct"], expected=c["expected"], grade=g)
        h1_per_case.append(row)
        if not g["complete_ok"]:
            h1_misses.append(row)

    h1_summary = dict(
        arm=arm_name,
        elapsed_s=dt,
        clean60_unseen_h1=dict(
            exact=h1_exact,
            avail_ok=h1_avail_ok,
            req_ok=h1_req_ok,
            verdict_ok=h1_vd_ok,
            total=len(unseen_h1_cases),
            sub_err=h1_sub_err,
            req_drop_plus_rise=h1_req_dpr,
            climb_add=h1_climb_add,
            ke_corrupt=h1_ke_corrupt,
            per_case=h1_per_case,
            misses=h1_misses,
        ),
    )
    print(
        f"  [{arm_name}] Clean60-H1={h1_exact}/30 (avail={h1_avail_ok}/30, req={h1_req_ok}/30, "
        f"sub={h1_sub_err}, req_dpr={h1_req_dpr}, clb={h1_climb_add}, ke={h1_ke_corrupt}) + 90 Cross + 30 Ord [{dt}s]",
        flush=True,
    )
    return (
        h1_summary,
        {"elapsed_s": dt, "cases": h1_arm_cases},
        {"elapsed_s": dt, "cases": cross90_arm_cases},
        {"elapsed_s": dt, "cases": ord30_arm_cases},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/q_postbank_out")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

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

    # Load Half-0 Four-Mate R star templates (`strictly half == 0`):
    star_doc = json.loads(STAR_MANIFEST.read_text(encoding="utf-8"))["physics_kar_stars"]
    seq_by_id = {s["id"]: [int(t) for t in s["tokens"]] for s in star_doc["sequences"]}
    star_templates: list[dict[str, Any]] = []
    for tmpl in star_doc["templates"]:
        star_templates.append(dict(
            template_index=int(tmpl["template_index"]),
            fold=int(tmpl["fold"]),
            donor_id=tmpl["donor_id"],
            **{
                k: seq_by_id[tmpl["sequences"][k]]
                for k in ("00_R", "10_R", "01_R", "00_A", "10_A", "01_A")
            },
        ))

    tok_plus, tok_minus, half0_sites = find_half0_sites_with_r(fit_members)
    tok_set = {tok_plus, tok_minus}
    for m in fit_members:
        tok_set.update(int(t) for t in m["tokens"])
        tok_set.update(int(t) for t in m["recorded"])
    for bg in bg8_docs:
        tok_set.update(int(t) for t in bg["tokens"])
        tok_set.update(int(t) for t in bg["recorded"])
    for s in star_doc["sequences"]:
        tok_set.update(int(t) for t in s["tokens"])

    print("[Step 1/4] Loading Stock Gemma 4 E2B BF16 & accumulating 12,338-token (No-R) + 15,509-token (With-R) V-Covariances...", flush=True)
    model = g4.Gemma4TraceModel(vbase.ORIGINAL_MODEL, tensors, architecture, sorted(tok_set), device="cuda", resident_on_device=True)
    out_norm_arr = g4._decode_gguf_tensor(model.model_path, model.entry_by_name["output_norm.weight"])
    out_norm_w = torch.from_numpy(out_norm_arr).to(device=model.device, dtype=torch.float32)
    scale34_name = f"blk.{model.layers - 1}.layer_output_scale.weight"
    scale34 = (
        float(g4._decode_gguf_tensor(model.model_path, model.entry_by_name[scale34_name])[0])
        if scale34_name in model.entry_by_name
        else 1.0
    )
    w_logit_diff = (model.rows("token_embd.weight", [tok_plus])[0] - model.rows("token_embd.weight", [tok_minus])[0]).detach().clone()
    u_cap = (w_logit_diff / torch.linalg.vector_norm(w_logit_diff).clamp_min(1e-12)).detach()

    cov_no_r, cov_with_r, head_cov_with_r, intact_counts = accumulate_covariances_with_and_without_r(
        model, fit_members, half0_sites, bg8_docs, layers=PRE_POST_LAYERS, override=None
    )
    print(f"  [V-Covariance Token Counts] {intact_counts} (total_with_r={sum(intact_counts.values())})", flush=True)

    # Load saved Arm V2 BF16 arrays (`blk.13..26.attn_q.weight`):
    saved_v2_npz = np.load(SAVED_V2_NPZ)
    arm_v2_arrays: dict[str, np.ndarray] = {}
    for k in saved_v2_npz.files:
        u2_arr = saved_v2_npz[k]
        f32_arr = (u2_arr.astype(np.uint32) << 16).view(np.float32)
        arm_v2_arrays[k] = f32_arr

    print("\n[Step 2/4] Solving 2x2 Factorial {Q13..26 vs Post-Bank Q20..26} x {No R-Anchor vs Section-4 R-Anchor} (Arms Q1, Q2, Q3)...", flush=True)
    arm_q1_arrays, arm_q1_meta = run_query_gauss_newton_with_r(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        POST_BANK_LAYERS, cov_no_r, include_r_in_cov=False, include_r_in_obj=False,
        arm_tag="ArmQ1_PostBank_Q20to26_NoRAnchor",
    )
    arm_q2_arrays, arm_q2_meta = run_query_gauss_newton_with_r(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        PRE_POST_LAYERS, cov_with_r, include_r_in_cov=True, include_r_in_obj=True,
        arm_tag="ArmQ2_PrePost_Q13to26_WithRAnchor",
    )
    arm_q3_arrays, arm_q3_meta = run_query_gauss_newton_with_r(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        POST_BANK_LAYERS, cov_with_r, include_r_in_cov=True, include_r_in_obj=True,
        arm_tag="ArmQ3_PostBank_Q20to26_WithRAnchor",
    )

    print("\n[Step 3/4] Solving Arm Q4 (Q20..26 + R-Anchor + Four-Mate R Drop-Invariance) & Arm Q5 (Q3 + Post-Bank Retain 20..26 W_O)...", flush=True)
    arm_q4_arrays, arm_q4_meta = run_query_gauss_newton_with_r(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        POST_BANK_LAYERS, cov_with_r, include_r_in_cov=True, include_r_in_obj=True,
        star_templates=star_templates, arm_tag="ArmQ4_PostBank_Q20to26_RAnchor_StarRDropInv",
    )
    arm_q5_arrays, arm_q5_meta = solve_postbank_retain_unblock_over_q3(
        model, fit_members, half0_sites, head_cov_with_r, u_cap, out_norm_w, scale34, arm_q3_arrays
    )

    # Explicit Theorem (q1) Bank 13 & Bank 14 K/V invariance verification across all arms!
    bank_invariance_audit: dict[str, Any] = {}
    for aname, adict, expect_zero_bank in (
        ("samecard_armV2_Q13to26_NoRAnchor", arm_v2_arrays, False),
        ("armQ1_PostBank_Q20to26_NoRAnchor", arm_q1_arrays, True),
        ("armQ2_PrePost_Q13to26_WithRAnchor", arm_q2_arrays, False),
        ("armQ3_PostBank_Q20to26_WithRAnchor", arm_q3_arrays, True),
        ("armQ4_PostBank_Q20to26_RAnchor_plus_StarRDropInv", arm_q4_arrays, True),
        ("armQ5_PostBank_Q20to26_RAnchor_plus_Retain20to26WO", arm_q5_arrays, True),
    ):
        for tn in adict:
            parts = tn.split(".")
            l_id = int(parts[1])
            assert parts[0] == "blk" and 13 <= l_id <= 26 and parts[2] in ("attn_q", "attn_output"), f"Scope breach {aname}: {tn}"
            if expect_zero_bank:
                assert l_id >= 20, f"Post-bank breach in {aname}: {tn}"
        ovr_g = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in adict.items()}
        inv = verify_bank13_and_bank14_invariance(model, star_doc["sequences"], ovr_g)
        bank_invariance_audit[aname] = inv
        print(f"  [Bank 13/14 Invariance Audit] {aname}: {inv}", flush=True)
        if expect_zero_bank:
            assert inv["bank13_max_abs_key_diff"] == 0.0 and inv["bank13_max_abs_val_diff"] == 0.0
            assert inv["bank14_max_abs_key_diff"] == 0.0 and inv["bank14_max_abs_val_diff"] == 0.0

    # Also evaluate saved Arm V2 on Half-0 objective_with_r so we see V2's exact req_drift_sq & star_r_drop_leak_sq!
    (
        mu_c_s, _, _, c_s_v, _, f_s_v, ke_s_v, req_s_v,
    ) = build_stock_half0_references(model, fit_members, half0_sites, u_cap, out_norm_w, scale34)
    star_pairs_diag = []
    with torch.no_grad():
        for st in star_templates:
            t00, t10, t01 = st["00_R"], st["10_R"], st["01_R"]
            z00 = vbase.forward_terminal_normed_multi(model, t00, [len(t00) - 1], out_norm_w, scale34, None)[0]
            z01 = vbase.forward_terminal_normed_multi(model, t01, [len(t01) - 1], out_norm_w, scale34, None)[0]
            star_pairs_diag.append((t00, t10, t01, (z01 - z00).detach().clone()))
    half0_diag_table: dict[str, Any] = {}
    for aname, adict in (
        ("stock", {}),
        ("armV2_Q13to26_NoRAnchor", arm_v2_arrays),
        ("armQ1_PostBank_Q20to26_NoRAnchor", arm_q1_arrays),
        ("armQ2_PrePost_Q13to26_WithRAnchor", arm_q2_arrays),
        ("armQ3_PostBank_Q20to26_WithRAnchor", arm_q3_arrays),
        ("armQ4_PostBank_Q20to26_RAnchor_plus_StarRDropInv", arm_q4_arrays),
        ("armQ5_PostBank_Q20to26_RAnchor_plus_Retain20to26WO", arm_q5_arrays),
    ):
        ovr_d = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in adict.items()} if adict else None
        ev_d = evaluate_half0_objective_with_r(
            model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
            mu_c_s, c_s_v, f_s_v, ke_s_v, req_s_v, ovr_d,
            include_r_in_joint_obj=True, star_r_pairs=star_pairs_diag,
        )
        half0_diag_table[aname] = {k: round(v, 5) for k, v in ev_d.items() if isinstance(v, float)}
        print(f"  [Half-0 Unified Diagnostic] {aname}: {half0_diag_table[aname]}", flush=True)

    entries_by_name = dict(model.entry_by_name)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Save solved BF16 weight arrays & pre-eval Half-0 diagnostics immediately before Step 4/4!
    for fn, adict in (
        ("armQ1_PostBank_Q20to26_NoRAnchor.npz", arm_q1_arrays),
        ("armQ2_PrePost_Q13to26_WithRAnchor.npz", arm_q2_arrays),
        ("armQ3_PostBank_Q20to26_WithRAnchor.npz", arm_q3_arrays),
        ("armQ4_PostBank_Q20to26_RAnchor_StarRDropInv.npz", arm_q4_arrays),
        ("armQ5_PostBank_Q20to26_RAnchor_Retain20to26WO.npz", arm_q5_arrays),
    ):
        u2_dict = {k: g4._bf16_round_u2_numpy(v)[0] for k, v in adict.items()}
        np.savez_compressed(out_dir / fn, **u2_dict)

    def write_checkpoint() -> None:
        summary_ckpt = dict(
            total_seconds=round(time.monotonic() - t0, 2),
            v_covariance_token_counts=intact_counts,
            bank13_and_bank14_invariance_audit=bank_invariance_audit,
            half0_unified_diagnostic_table=half0_diag_table,
            armQ1_postbank_q20to26_no_r_anchor=arm_q1_meta,
            armQ2_prepost_q13to26_with_r_anchor=arm_q2_meta,
            armQ3_postbank_q20to26_with_r_anchor=arm_q3_meta,
            armQ4_postbank_q20to26_r_anchor_star_drop_inv=arm_q4_meta,
            armQ5_postbank_q20to26_r_anchor_retain_20to26wo=arm_q5_meta,
            clean60_unseen_h1=arm_clean60_h1,
        )
        save(out_dir / "postbank_q20to26_results.json", summary_ckpt)
        save(out_dir / "postbank_q20to26_clean60_h1_responses.json", clean60_h1_responses)
        save(out_dir / "postbank_q20to26_cross90_responses.json", cross90_arms)
        save(out_dir / "postbank_q20to26_ord30_responses.json", ord30_arms)

    arm_clean60_h1: dict[str, Any] = {}
    clean60_h1_responses: dict[str, Any] = {}
    cross90_arms: dict[str, Any] = {}
    ord30_arms: dict[str, Any] = {}
    write_checkpoint()

    print("\n[Step 4/4] Evaluating Same-Card Stock + Saved Arm V2 + 5 New Arms (Q1..Q5) on 150-Prompt Battery...", flush=True)
    scratch_gguf = Path("/workspace/scratch_q_postbank.gguf")
    shutil.copy2(vbase.ORIGINAL_MODEL, scratch_gguf)
    touched: set[str] = set()

    try:
        h1_s, h1_txt_s, c90_s, ord_s = evaluate_gguf_on_150_panel_saving_h1(
            out_dir, vbase.ORIGINAL_MODEL, "samecard_stock", unseen_h1_cases, cross90_cases, ord30_cases
        )
        arm_clean60_h1["samecard_stock"] = h1_s
        clean60_h1_responses["samecard_stock"] = h1_txt_s
        cross90_arms["samecard_stock"] = c90_s
        ord30_arms["samecard_stock"] = ord_s
        write_checkpoint()

        for arm_name, arr_dict in (
            ("samecard_armV2_Q13to26_NoRAnchor", arm_v2_arrays),
            ("armQ1_PostBank_Q20to26_NoRAnchor", arm_q1_arrays),
            ("armQ2_PrePost_Q13to26_WithRAnchor", arm_q2_arrays),
            ("armQ3_PostBank_Q20to26_WithRAnchor", arm_q3_arrays),
            ("armQ4_PostBank_Q20to26_RAnchor_plus_StarRDropInv", arm_q4_arrays),
            ("armQ5_PostBank_Q20to26_RAnchor_plus_Retain20to26WO", arm_q5_arrays),
        ):
            touched = vbase.patch_scratch_gguf(scratch_gguf, entries_by_name, arr_dict, touched)
            with vbase.ORIGINAL_MODEL.open("rb") as f0, scratch_gguf.open("rb") as f1:
                e0a = entries_by_name["blk.0.attn_output.weight"]
                f0.seek(e0a.offset_bytes)
                f1.seek(e0a.offset_bytes)
                assert f0.read(e0a.nbytes) == f1.read(e0a.nbytes), f"0a drift in {arm_name}!"
            h1_r, h1_txt_r, c90_r, ord_r = evaluate_gguf_on_150_panel_saving_h1(
                out_dir, scratch_gguf, arm_name, unseen_h1_cases, cross90_cases, ord30_cases
            )
            arm_clean60_h1[arm_name] = h1_r
            clean60_h1_responses[arm_name] = h1_txt_r
            cross90_arms[arm_name] = c90_r
            ord30_arms[arm_name] = ord_r
            write_checkpoint()
    finally:
        scratch_gguf.unlink(missing_ok=True)

    write_checkpoint()
    print(f"\n[ALL DONE] Saved Post-Bank Q20..26 & R-Anchor 150-prompt results in {round(time.monotonic() - t0, 2)}s!", flush=True)


if __name__ == "__main__":
    main()
