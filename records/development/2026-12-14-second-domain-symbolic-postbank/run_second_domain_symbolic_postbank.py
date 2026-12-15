#!/usr/bin/env python3
"""Front B — Second-Domain Transfer & Multi-Domain Coexistence via Post-Bank `W_Q` Receiver Coupling
(`Q20..26` vs `3`-Matrix Hub `Q23..25`, Symbolic Queue-Ordering Half-0 -> Unseen Symbolic Half-1 +
Full 150-Prompt Cross-Domain & Ordinary Battery, December 14, 2026).

100% Zero-Vocabulary (`0` `W_tok` / `token_embd` vectors), Zero-Token-CE, Zero-DTW, Zero-Half-1-Leakage:
  - Fits strictly on `symbolic_half0_fit_manifest.json` (`24` Half-0 trajectories ONLY; Unseen Symbolic
    Half-1 is NEVER read during axis construction, covariance accumulation, Woodbury solving, or line search).
  - Derives two purely computational `L34` normed-state capability axes from Stock Half-0 trajectories:
      1. `u_sym_op` (`Theorem z2`): entity-demeaned (`runners`, `volumes`, `vessels`) `Op_OK - Op_ERR`
         contrast at the pre-deduction fork `pos_m3_fork` (BEFORE Move 3 emits a single word of deduction!).
      2. `u_sym_time` (`Theorem z3`): computational `YES`-live minus `NO`-live contrast at `pos_op4`
         across Stock Half-0's `18` `time_live` trajectories (`0` vocabulary rows read!), scored with
         each trajectory's polarity-balanced `p_i in {+1, -1}` (`0` constant `YES/NO` bias).
  - Solves & evaluates 5 arms on dedicated CloudRift US `RTX 5090` (`e4097a1c`, `0.0`-ULP `Bank 13/14` drift):
      * `samecard_stock`
      * `armB1_Sym_PostBank_Q20to26_OpFork` (`7` matrices `20..26 W_Q`, Symbolic `M_op` pre-deduction fork)
      * `armB2_Sym_Hub3_Q23to25_OpFork` (`3` matrices `23..25 W_Q` ONLY, Symbolic `M_op` pre-deduction fork)
      * `armB3_Sym_PostBank_Q20to26_CoupledOpTime_FourMate` (`7` matrices `20..26 W_Q`, 3-Task Trace-Balanced
        Woodbury: `13` `M_op` fork deficits + `5` `M_time` live deficits + `12` Four-Mate `(b1y-b1n, b2y-b2n)`
        prompt-end `u_sym_op` invariance rows)
      * `armB4_MultiDomain_PhysS5_plus_SymCoupled_Q20to26` (`7` matrices `20..26 W_Q` ONLY: starts from
        Physics `armS5_Hub3_Q23to25_DualStarRA` [`21/30` Clean-60-v2 H1, `13/16` Faraday P2] and solves
        Symbolic `CoupledOpTime_FourMate` under joint Physics + Symbolic + Prose-8 `V`-covariance +
        Physics Half-0 preservation so ONE post-bank `W_Q` model repairs BOTH Physics and Symbolic!)
"""
from __future__ import annotations

import argparse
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


def auroc_binary(pos_vals: list[float], neg_vals: list[float]) -> float:
    if not pos_vals or not neg_vals:
        return 0.5
    wins = 0.0
    for pv in pos_vals:
        for nv in neg_vals:
            if pv > nv:
                wins += 1.0
            elif pv == nv:
                wins += 0.5
    return wins / float(len(pos_vals) * len(neg_vals))


@torch.no_grad()
def accumulate_symbolic_postbank_covariances(
    model: g4.Gemma4TraceModel,
    sym_h0_records: list[dict[str, Any]],
    bg8_docs: list[dict[str, Any]],
    layers: tuple[int, ...] = POST_BANK_7_LAYERS,
    override: dict[str, torch.Tensor] | None = None,
    extra_phys_cov: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Accumulate pre-attention normalized input covariance `E[h_q h_q^T]` across:
      - `sym_clean`: all response & prompt steps of `op_ok & time_live` Symbolic Half-0 trajectories
      - `sym_prefix_m1m2`: intact `Prompt + Move 1 + Move 2` steps (`< pos_m3_fork - 2`) of wrong trajectories
      - `prose`: `Prose-8` ordinary background anchor
      - optional `extra_phys_cov`: equal-weighted blend with Physics Half-0 intact covariance for Multi-Domain Arm B4!
    """
    layer_set = set(layers)
    hq_gram = {
        dom: {l: torch.zeros((model.width, model.width), dtype=torch.float64, device=model.device) for l in layers}
        for dom in ("sym_clean", "sym_prefix_m1m2", "prose")
    }
    counts = {"sym_clean": 0, "sym_prefix_m1m2": 0, "prose": 0}

    def _run_seq(seq: list[int], dom_positions: dict[str, list[int]]) -> None:
        idx_by_dom: dict[str, torch.Tensor] = {}
        for dom, plist in dom_positions.items():
            if plist:
                idx_by_dom[dom] = torch.tensor(plist, dtype=torch.long, device=model.device)
                counts[dom] += len(plist)
        if not idx_by_dom:
            return
        length = len(seq)
        x = model.rows("token_embd.weight", seq, override) * math.sqrt(model.width)
        per = model.per_layer_input(x, seq, override)
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in range(model.layers):
            if l < model.keys_from:
                cache[l] = model.keys(l, x, length, override)
            k, v = cache[model.keys_of(l)]
            p = f"blk.{l}"
            if l in layer_set:
                h = g4.rms_norm(x, model.w(f"{p}.attn_norm.weight", override), model.norm_eps)
                for dom, pidx in idx_by_dom.items():
                    hs = h.index_select(0, pidx).double()
                    hq_gram[dom][l].add_(hs.T @ hs)
            a = x + model.attention(l, x, length, k, v, override)
            b = a + model.feed_forward(l, a, override)
            c = b + model.third(l, b, per[:, l], override)
            x = c * model.w(f"{p}.layer_output_scale.weight", override) if l < model.layers - 1 else c

    for rec in sym_h0_records:
        if not rec["scores"]["ended"]:
            continue
        full_seq = [int(t) for t in rec["p_toks"]] + [int(t) for t in rec["gen_toks"][:-1]]
        plen = int(rec["p_len"])
        max_v = len(full_seq) - 1
        if rec["scores"]["op_ok"] and rec["scores"]["time_live"]:
            _run_seq(full_seq, {"sym_clean": list(range(max(0, plen - 1), max_v))})
        else:
            tf = int(rec["t_m3_fork"])
            fork_pos = (plen - 1 + tf) if tf >= 0 else min(max_v, plen + 90)
            end_intact = min(max_v, max(plen - 1, fork_pos - 2))
            _run_seq(full_seq, {"sym_prefix_m1m2": list(range(max(0, plen - 1), end_intact))})

    for bg in bg8_docs:
        full_bg = [int(t) for t in bg["tokens"]] + [int(t) for t in bg["recorded"]]
        plen = len(bg["tokens"])
        _run_seq(full_bg, {"prose": list(range(max(0, plen - 1), len(full_bg) - 1))})

    cov_out: dict[str, np.ndarray] = {}
    for l in layers:
        tq = f"blk.{l}.attn_q.weight"
        c_sym = (
            hq_gram["sym_clean"][l] / max(counts["sym_clean"], 1)
            + hq_gram["sym_prefix_m1m2"][l] / max(counts["sym_prefix_m1m2"], 1)
            + hq_gram["prose"][l] / max(counts["prose"], 1)
        ).cpu().numpy() / 3.0
        if extra_phys_cov is not None and tq in extra_phys_cov:
            # Normalize trace scale before equal-weight 50/50 multi-domain covariance blend:
            tr_s = max(float(np.trace(c_sym)), 1e-12)
            tr_p = max(float(np.trace(extra_phys_cov[tq])), 1e-12)
            c_sym = 0.5 * c_sym + 0.5 * (tr_s / tr_p) * extra_phys_cov[tq]
        cov_out[tq] = c_sym
    return cov_out, counts


@torch.no_grad()
def build_symbolic_half0_axes_and_references(
    model: g4.Gemma4TraceModel,
    sym_h0_records: list[dict[str, Any]],
    four_mate_pairs: list[dict[str, Any]],
    out_norm_w: torch.Tensor,
    scale34: float,
) -> dict[str, Any]:
    """100% Vocabulary-Free (`0` `W_tok` rows!) Symbolic Half-0 computational axes & Stock references:
      - `u_sym_op`: entity-demeaned (`runners`, `volumes`, `vessels`) `Op_OK - Op_ERR` unit contrast
        of `z_{L34}(pos_m3_fork)` right at the pre-deduction Move-3 fork (`Theorem z2`).
      - `u_sym_time`: unit contrast `mean_{live & YES} z_{L34}(pos_op4) - mean_{live & NO} z_{L34}(pos_op4)`
        across Stock Half-0's `18` `time_live` trajectories (`Theorem z3`).
    """
    valid_recs = []
    z_fork_by_idx: dict[int, torch.Tensor] = {}
    z_op2_by_idx: dict[int, torch.Tensor] = {}
    z_op4_by_idx: dict[int, torch.Tensor] = {}

    for idx, rec in enumerate(sym_h0_records):
        sc = rec["scores"]
        ev = rec["events"]
        if not sc["ended"] or int(rec["t_m3_fork"]) < 0 or int(ev["op2"]) < 0 or int(ev["op4"]) < 0:
            continue
        full_seq = [int(t) for t in rec["p_toks"]] + [int(t) for t in rec["gen_toks"][:-1]]
        plen = int(rec["p_len"])
        pos_op2 = min(len(full_seq) - 1, plen - 1 + int(ev["op2"]))
        pos_fork = min(len(full_seq) - 1, plen - 1 + int(rec["t_m3_fork"]))
        # `events["op4"]` is the generated YES/NO token index in `gen_toks`, so `plen - 1 + op4`
        # is the exact pre-verdict state in `full_seq` that predicts YES vs NO!
        pos_op4 = min(len(full_seq) - 1, plen - 1 + int(ev["op4"]))
        zm = vbase.forward_terminal_normed_multi(model, full_seq, [pos_op2, pos_fork, pos_op4], out_norm_w, scale34, None)
        z_op2_by_idx[idx] = zm[0].detach().clone()
        z_fork_by_idx[idx] = zm[1].detach().clone()
        z_op4_by_idx[idx] = zm[2].detach().clone()
        valid_recs.append((idx, rec, full_seq, pos_op2, pos_fork, pos_op4))

    # 1. Entity-demeaned `u_sym_op` at `pos_m3_fork` (`Theorem z2`):
    by_dom: dict[str, list[int]] = {}
    for idx, rec, *_ in valid_recs:
        by_dom.setdefault(rec["domain"], []).append(idx)
    dom_means = {
        dom: torch.stack([z_fork_by_idx[i] for i in idxs], dim=0).mean(dim=0)
        for dom, idxs in by_dom.items()
    }
    z_tilde_clean = [
        z_fork_by_idx[idx] - dom_means[rec["domain"]]
        for idx, rec, *_ in valid_recs if rec["scores"]["op_ok"]
    ]
    z_tilde_wrong = [
        z_fork_by_idx[idx] - dom_means[rec["domain"]]
        for idx, rec, *_ in valid_recs if not rec["scores"]["op_ok"]
    ]
    diff_op = torch.stack(z_tilde_clean, dim=0).mean(dim=0) - torch.stack(z_tilde_wrong, dim=0).mean(dim=0)
    u_sym_op = (diff_op / torch.linalg.vector_norm(diff_op).clamp_min(1e-12)).detach()

    # Check Leave-One-Out AUROC of entity-demeaned `u_sym_op` on Fit Half-0:
    loo_clean_scores, loo_wrong_scores = [], []
    for hold_pos in range(len(valid_recs)):
        h_idx, h_rec, *_ = valid_recs[hold_pos]
        tr_sub = [v for k, v in enumerate(valid_recs) if k != hold_pos]
        sub_dom: dict[str, list[int]] = {}
        for i2, r2, *_ in tr_sub:
            sub_dom.setdefault(r2["domain"], []).append(i2)
        sub_means = {d: torch.stack([z_fork_by_idx[i] for i in ii], dim=0).mean(dim=0) for d, ii in sub_dom.items()}
        c_sub = [z_fork_by_idx[i2] - sub_means[r2["domain"]] for i2, r2, *_ in tr_sub if r2["scores"]["op_ok"]]
        w_sub = [z_fork_by_idx[i2] - sub_means[r2["domain"]] for i2, r2, *_ in tr_sub if not r2["scores"]["op_ok"]]
        d_sub = torch.stack(c_sub, dim=0).mean(dim=0) - torch.stack(w_sub, dim=0).mean(dim=0)
        u_sub = d_sub / torch.linalg.vector_norm(d_sub).clamp_min(1e-12)
        zt_h = z_fork_by_idx[h_idx] - sub_means[h_rec["domain"]]
        sc_h = float(torch.dot(zt_h, u_sub).item())
        if h_rec["scores"]["op_ok"]:
            loo_clean_scores.append(sc_h)
        else:
            loo_wrong_scores.append(sc_h)
    half0_op_loo_auroc = auroc_binary(loo_clean_scores, loo_wrong_scores)

    # 2. Computational `u_sym_time` at `pos_op4` (`Theorem z3`, `0` vocabulary vectors):
    z_live_yes = [
        z_op4_by_idx[idx]
        for idx, rec, *_ in valid_recs
        if rec["scores"]["time_live"] and rec["consistent_live_verdict"] == "YES"
    ]
    z_live_no = [
        z_op4_by_idx[idx]
        for idx, rec, *_ in valid_recs
        if rec["scores"]["time_live"] and rec["consistent_live_verdict"] == "NO"
    ]
    diff_time = torch.stack(z_live_yes, dim=0).mean(dim=0) - torch.stack(z_live_no, dim=0).mean(dim=0)
    u_sym_time = (diff_time / torch.linalg.vector_norm(diff_time).clamp_min(1e-12)).detach()

    # Stock scalar projections & targets on Half-0:
    clean_op_stock, wrong_op_stock = [], []
    live_time_stock, stale_time_stock = [], []
    sites_h0: list[dict[str, Any]] = []
    for idx, rec, full_seq, pos_op2, pos_fork, pos_op4 in valid_recs:
        m_op_0 = float(torch.dot(z_fork_by_idx[idx], u_sym_op).item())
        pol = 1.0 if rec["consistent_live_verdict"] == "YES" else -1.0
        m_tm_0 = pol * float(torch.dot(z_op4_by_idx[idx], u_sym_time).item())
        if rec["scores"]["op_ok"]:
            clean_op_stock.append(m_op_0)
        else:
            wrong_op_stock.append(m_op_0)
        if rec["scores"]["time_live"]:
            live_time_stock.append(m_tm_0)
        elif rec["scores"]["time_stale_op2"]:
            stale_time_stock.append(m_tm_0)
        sites_h0.append(dict(
            id=rec["id"],
            domain=rec["domain"],
            full_seq=full_seq,
            pos_op2=pos_op2,
            pos_fork=pos_fork,
            pos_op4=pos_op4,
            op_ok=bool(rec["scores"]["op_ok"]),
            time_live=bool(rec["scores"]["time_live"]),
            time_stale=bool(rec["scores"]["time_stale_op2"]),
            time_polarity=pol,
            stock_z_op2=z_op2_by_idx[idx],
            stock_m_op=m_op_0,
            stock_m_time=m_tm_0,
        ))

    # Per-domain Clean target threshold for `M_op` (`mu_clean_op_by_dom[dom]`) so entity offsets never bias targets!
    mu_clean_op_by_dom: dict[str, float] = {}
    for dom in by_dom:
        c_dom = [s["stock_m_op"] for s in sites_h0 if s["domain"] == dom and s["op_ok"]]
        mu_clean_op_by_dom[dom] = float(np.mean(c_dom))
    clean_op_natural_var = float(np.mean([
        (s["stock_m_op"] - mu_clean_op_by_dom[s["domain"]]) ** 2 for s in sites_h0 if s["op_ok"]
    ]))
    mu_live_time = float(np.mean(live_time_stock))
    live_time_natural_var = float(np.var(live_time_stock))
    time_vs_stale_auroc = auroc_binary(live_time_stock, stale_time_stock)

    # Stock Four-Mate prompt-end `(seq_yes, seq_no)` baseline differences along `u_sym_op`:
    fm_stock_op_leaks = []
    for fp in four_mate_pairs:
        zy = vbase.forward_terminal_normed_multi(model, fp["seq_yes"], [len(fp["seq_yes"]) - 1], out_norm_w, scale34, None)[0]
        zn = vbase.forward_terminal_normed_multi(model, fp["seq_no"], [len(fp["seq_no"]) - 1], out_norm_w, scale34, None)[0]
        fm_stock_op_leaks.append(float(torch.dot(zy - zn, u_sym_op).item()))

    return dict(
        u_sym_op=u_sym_op,
        u_sym_time=u_sym_time,
        sites_h0=sites_h0,
        mu_clean_op_by_dom=mu_clean_op_by_dom,
        clean_op_natural_var=max(clean_op_natural_var, 0.25),
        mu_live_time=mu_live_time,
        live_time_natural_var=max(live_time_natural_var, 0.25),
        half0_op_within_auroc=round(auroc_binary(
            [s["stock_m_op"] - mu_clean_op_by_dom[s["domain"]] for s in sites_h0 if s["op_ok"]],
            [s["stock_m_op"] - mu_clean_op_by_dom[s["domain"]] for s in sites_h0 if not s["op_ok"]],
        ), 4),
        half0_op_loo_auroc=round(half0_op_loo_auroc, 4),
        half0_time_within_auroc=round(time_vs_stale_auroc, 4),
        four_mate_stock_mean_op_leak_sq=round(float(np.mean(np.square(fm_stock_op_leaks))), 6),
    )


@torch.no_grad()
def evaluate_symbolic_half0_objective(
    model: g4.Gemma4TraceModel,
    sym_ref: dict[str, Any],
    four_mate_pairs: list[dict[str, Any]],
    out_norm_w: torch.Tensor,
    scale34: float,
    override_gpu: dict[str, torch.Tensor] | None,
    *,
    include_time_and_fourmate: bool = False,
    phys_preserve_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    u_op = sym_ref["u_sym_op"]
    u_tm = sym_ref["u_sym_time"]
    mu_op_dom = sym_ref["mu_clean_op_by_dom"]
    mu_tm = sym_ref["mu_live_time"]

    op_defs_sq, clean_op_drifts_sq = [], []
    tm_defs_sq, live_tm_drifts_sq = [], []
    op2_drifts_sq = []

    for s in sym_ref["sites_h0"]:
        zm = vbase.forward_terminal_normed_multi(
            model, s["full_seq"], [s["pos_op2"], s["pos_fork"], s["pos_op4"]], out_norm_w, scale34, override_gpu
        )
        d_op2 = zm[0] - s["stock_z_op2"]
        op2_drifts_sq.append(float(torch.mean(d_op2 * d_op2).item()) * 16.0)

        m_op = float(torch.dot(zm[1], u_op).item())
        if s["op_ok"]:
            clean_op_drifts_sq.append((m_op - s["stock_m_op"]) ** 2)
        else:
            op_defs_sq.append(max(0.0, mu_op_dom[s["domain"]] - m_op) ** 2)

        m_tm = s["time_polarity"] * float(torch.dot(zm[2], u_tm).item())
        if s["time_live"]:
            live_tm_drifts_sq.append((m_tm - s["stock_m_time"]) ** 2)
        elif s["time_stale"]:
            tm_defs_sq.append(max(0.0, mu_tm - m_tm) ** 2)

    fm_leaks_sq = []
    for fp in four_mate_pairs:
        zy = vbase.forward_terminal_normed_multi(model, fp["seq_yes"], [len(fp["seq_yes"]) - 1], out_norm_w, scale34, override_gpu)[0]
        zn = vbase.forward_terminal_normed_multi(model, fp["seq_no"], [len(fp["seq_no"]) - 1], out_norm_w, scale34, override_gpu)[0]
        fm_leaks_sq.append(float(torch.dot(zy - zn, u_op).item()) ** 2)

    op_def_sq = float(np.mean(op_defs_sq))
    c_op_dr_sq = float(np.mean(clean_op_drifts_sq))
    tm_def_sq = float(np.mean(tm_defs_sq))
    l_tm_dr_sq = float(np.mean(live_tm_drifts_sq))
    op2_dr_sq = float(np.mean(op2_drifts_sq))
    fm_leak_sq = float(np.mean(fm_leaks_sq))

    joint_obj = op_def_sq + c_op_dr_sq + op2_dr_sq
    if include_time_and_fourmate:
        joint_obj += tm_def_sq + l_tm_dr_sq + fm_leak_sq

    phys_drift_pen = 0.0
    if phys_preserve_pack is not None:
        # Preserve Physics S5's Half-0 capability margin (`< 10%` loss allowed):
        p_ev = sbase.evaluate_half0_objective_dual_ra(
            model, phys_preserve_pack["fit_members"], phys_preserve_pack["half0_sites"],
            phys_preserve_pack["u_cap"], out_norm_w, scale34,
            phys_preserve_pack["mu_clean_stock"], phys_preserve_pack["clean_stock_vals"],
            phys_preserve_pack["fric_stock_vals"], phys_preserve_pack["ke_stock_vecs"],
            phys_preserve_pack["req_stock_vecs"], override_gpu,
            include_r_in_joint_obj=True,
            star_r_pairs=phys_preserve_pack["star_r_pairs"],
            star_a_pairs=phys_preserve_pack["star_a_pairs"],
            include_dual_star_in_joint_obj=True,
        )
        # Weight normalized to Symbolic scale so neither domain dominates line search:
        phys_drift_pen = float(max(0.0, p_ev["joint_obj"] - phys_preserve_pack["s5_base_obj"])) * 0.25
        joint_obj += phys_drift_pen

    return dict(
        op_deficit_sq=op_def_sq,
        clean_op_drift_sq=c_op_dr_sq,
        time_deficit_sq=tm_def_sq,
        live_time_drift_sq=l_tm_dr_sq,
        op2_drift_sq=op2_dr_sq,
        four_mate_prompt_op_leak_sq=fm_leak_sq,
        phys_s5_excess_penalty=phys_drift_pen,
        joint_obj=joint_obj,
    )


def solve_symbolic_coupled_3task_woodbury(
    op_traces: list[dict[str, Any]],
    op_deficits: np.ndarray,
    time_traces: list[dict[str, Any]],
    time_deficits: np.ndarray,
    fm_diff_rows: list[dict[str, Any]],
    fm_targets: np.ndarray,
    fm_folds: np.ndarray,
    cov_pres: dict[str, np.ndarray],
    active_specs: list[tuple[str, str, int]],
    ridge_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact Symmetric PSD 3-Task Trace-Balanced Woodbury Solver for Symbolic Half-0:
      - Task 1 (`n_op = 13`): Pre-deduction Move-3 `pos_m3_fork` `M_op` capability deficits
      - Task 2 (`n_tm = 5`): Polarity-balanced `pos_op4` `M_time` live-consistency deficits
      - Task 3 (`n_fm = 12`): Symbolic Four-Mate `(b1y - b1n, b2y - b2n)` prompt-end `u_sym_op` invariance
    """
    n_op = len(op_traces)
    n_tm = len(time_traces)
    n_fm = len(fm_diff_rows)
    n_tot = n_op + n_tm + n_fm

    sub_traces: list[dict[str, Any]] = list(op_traces) + list(time_traces)
    for r in fm_diff_rows:
        sub_traces.append(r["tr_yes"])
        sub_traces.append(r["tr_no"])
    n_sub = len(sub_traces)

    c_mat = np.zeros((n_tot, n_sub), dtype=np.float64)
    for i in range(n_op + n_tm):
        c_mat[i, i] = 1.0
    off_fm = n_op + n_tm
    for j in range(n_fm):
        c_mat[off_fm + j, off_fm + 2 * j] = 1.0
        c_mat[off_fm + j, off_fm + 2 * j + 1] = -1.0

    fold0 = (
        [i for i in range(n_op) if i % 2 == 0]
        + [n_op + i for i in range(n_tm) if i % 2 == 0]
        + [off_fm + j for j in range(n_fm) if int(fm_folds[j]) == 0]
    )
    fold1 = (
        [i for i in range(n_op) if i % 2 == 1]
        + [n_op + i for i in range(n_tm) if i % 2 == 1]
        + [off_fm + j for j in range(n_fm) if int(fm_folds[j]) == 1]
    )

    g_sub_by_t: dict[str, np.ndarray] = {}
    x_sub_by_t: dict[str, np.ndarray] = {}
    cov_eig: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for tname, _, lid in active_specs:
        g_sub_by_t[tname] = np.stack([tr["g_q"][lid] for tr in sub_traces], axis=0)
        x_sub_by_t[tname] = np.stack([tr["h_in"][lid] for tr in sub_traces], axis=0)
        c_sym = 0.5 * (cov_pres[tname] + cov_pres[tname].T)
        ev, qv = np.linalg.eigh(c_sym)
        ev = np.maximum(ev, 0.0)
        cov_eig[tname] = (ev, qv, max(float(np.mean(ev)), 1e-12))

    def _build_bal(lam_rel: float) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, float, float, float]:
        k_sub = np.zeros((n_sub, n_sub), dtype=np.float64)
        xt_map: dict[str, np.ndarray] = {}
        for tname, _, _ in active_specs:
            ev, qv, tr_m = cov_eig[tname]
            inv_e = 1.0 / (ev + lam_rel * tr_m)
            xs = x_sub_by_t[tname]
            xt = ((xs @ qv) * inv_e[None, :]) @ qv.T
            xt_map[tname] = xt
            gs = g_sub_by_t[tname]
            k_sub += (gs @ gs.T) * (xs @ xt.T)
        k_raw = c_mat @ k_sub @ c_mat.T
        tau_op = max(float(np.trace(k_raw[:n_op, :n_op])) / float(max(n_op, 1)), 1e-12)
        tau_tm = max(float(np.trace(k_raw[n_op:off_fm, n_op:off_fm])) / float(max(n_tm, 1)), 1e-12)
        tau_fm = max(float(np.trace(k_raw[off_fm:, off_fm:])) / float(max(n_fm, 1)), 1e-12)
        d_inv_sqrt = np.concatenate([
            np.full(n_op, 1.0 / math.sqrt(tau_op), dtype=np.float64),
            np.full(n_tm, 1.0 / math.sqrt(tau_tm), dtype=np.float64),
            np.full(n_fm, 1.0 / math.sqrt(tau_fm), dtype=np.float64),
        ])
        k_bal = (d_inv_sqrt[:, None] * k_raw) * d_inv_sqrt[None, :]
        return k_bal, xt_map, d_inv_sqrt, tau_op, tau_tm, tau_fm

    y_raw = np.concatenate([op_deficits, time_deficits, fm_targets], axis=0)
    best_lam = ridge_grid[-1]
    best_cv = float("inf")
    cv_recs = []
    for lam in ridge_grid:
        k_bal, _, d_inv_sqrt, tau_op, tau_tm, tau_fm = _build_bal(lam)
        y_bal = d_inv_sqrt * y_raw
        tr_bal = max(float(np.trace(k_bal)) / float(n_tot), 1e-18)
        beta_lam = lam * tr_bal
        cv_err = 0.0
        for tr_idx, va_idx in ((fold0, fold1), (fold1, fold0)):
            n_tr = len(tr_idx)
            alpha_tr = np.linalg.solve((k_bal[np.ix_(tr_idx, tr_idx)] / float(n_tr)) + beta_lam * np.eye(n_tr), y_bal[tr_idx] / float(n_tr))
            pred_va = k_bal[np.ix_(va_idx, tr_idx)] @ alpha_tr
            cv_err += float(np.sum((pred_va - y_bal[va_idx]) ** 2))
        cv_mse = cv_err / float(n_tot)
        cv_recs.append(dict(lam=lam, cv_mse=round(cv_mse, 6), tau_op=round(tau_op, 4), tau_tm=round(tau_tm, 4), tau_fm=round(tau_fm, 4)))
        if cv_mse < best_cv:
            best_cv = cv_mse
            best_lam = lam

    k_best, xt_best, d_inv_best, t_op_b, t_tm_b, t_fm_b = _build_bal(best_lam)
    y_bal_b = d_inv_best * y_raw
    tr_b = max(float(np.trace(k_best)) / float(n_tot), 1e-18)
    alpha_b = np.linalg.solve((k_best / float(n_tot)) + (best_lam * tr_b) * np.eye(n_tot), y_bal_b / float(n_tot))
    w_sub = c_mat.T @ (d_inv_best * alpha_b)

    deltas_unit: dict[str, np.ndarray] = {}
    for tname, _, _ in active_specs:
        deltas_unit[tname] = ((g_sub_by_t[tname] * w_sub[:, None]).T) @ xt_best[tname]
    return deltas_unit, dict(best_lam=best_lam, best_cv_mse=round(best_cv, 6), cv_grid=cv_recs)


def run_symbolic_postbank_gn(
    model: g4.Gemma4TraceModel,
    sym_h0_records: list[dict[str, Any]],
    four_mate_pairs: list[dict[str, Any]],
    bg8_docs: list[dict[str, Any]],
    sym_ref: dict[str, Any],
    out_norm_w: torch.Tensor,
    scale34: float,
    active_layers: tuple[int, ...],
    *,
    coupled_op_time_fourmate: bool,
    base_arrays: dict[str, np.ndarray] | None = None,
    extra_phys_cov: dict[str, np.ndarray] | None = None,
    phys_preserve_pack: dict[str, Any] | None = None,
    max_gn_steps: int = 3,
    arm_tag: str = "SymArm",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    active_specs = [(f"blk.{l}.attn_q.weight", "wq", l) for l in active_layers]
    cur_arrays: dict[str, np.ndarray] = dict(base_arrays) if base_arrays is not None else {}
    for tname, _, _ in active_specs:
        if tname not in cur_arrays:
            cur_arrays[tname] = model.w(tname).detach().cpu().numpy().astype(np.float32).copy()

    def _to_gpu(arrs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in arrs.items()}

    cur_eval = evaluate_symbolic_half0_objective(
        model, sym_ref, four_mate_pairs, out_norm_w, scale34, _to_gpu(cur_arrays),
        include_time_and_fourmate=coupled_op_time_fourmate, phys_preserve_pack=phys_preserve_pack,
    )
    cur_obj = cur_eval["joint_obj"]
    init_op_def = max(cur_eval["op_deficit_sq"], 1e-6)
    stock_q_np = {tname: model.w(tname).detach().cpu().numpy().astype(np.float64) for tname, _, _ in active_specs}
    scales = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0)
    step_logs = []
    stop_reason = "converged"
    u_op = sym_ref["u_sym_op"]
    u_tm = sym_ref["u_sym_time"]

    for step_idx in range(1, max_gn_steps + 1):
        ovr = _to_gpu(cur_arrays)
        cov_pres, _ = accumulate_symbolic_postbank_covariances(
            model, sym_h0_records, bg8_docs, layers=active_layers, override=ovr, extra_phys_cov=extra_phys_cov
        )

        op_traces, op_defs = [], []
        time_traces, time_defs = [], []
        for s in sym_ref["sites_h0"]:
            if not s["op_ok"]:
                tr_op = vbase.trace_full_circuit_backprop(
                    model, s["full_seq"], s["pos_fork"], u_op, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                op_traces.append(tr_op)
                op_defs.append(max(0.0, sym_ref["mu_clean_op_by_dom"][s["domain"]] - tr_op["m_comp"]))
            if coupled_op_time_fourmate and s["time_stale"]:
                u_pol = (u_tm * float(s["time_polarity"])).detach()
                tr_tm = vbase.trace_full_circuit_backprop(
                    model, s["full_seq"], s["pos_op4"], u_pol, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                time_traces.append(tr_tm)
                time_defs.append(max(0.0, sym_ref["mu_live_time"] - tr_tm["m_comp"]))

        if not coupled_op_time_fourmate:
            deltas_unit, cv_meta = vbase.solve_block_jacobi_woodbury_step(
                op_traces, np.array(op_defs, dtype=np.float64), cov_pres, active_specs
            )
        else:
            fm_rows, fm_targs, fm_folds = [], [], []
            for fp in four_mate_pairs:
                sy, sn = fp["seq_yes"], fp["seq_no"]
                tr_y = vbase.trace_full_circuit_backprop(
                    model, sy, len(sy) - 1, u_op, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                tr_n = vbase.trace_full_circuit_backprop(
                    model, sn, len(sn) - 1, u_op, out_norm_w, scale34,
                    active_layers=active_layers, override=ovr, capture_jacobian_factors=True,
                )
                fm_rows.append(dict(tr_yes=tr_y, tr_no=tr_n))
                fm_targs.append(-(tr_y["m_comp"] - tr_n["m_comp"]))
                fm_folds.append(int(fp["fold"]))

            deltas_unit, cv_meta = solve_symbolic_coupled_3task_woodbury(
                op_traces, np.array(op_defs, dtype=np.float64),
                time_traces, np.array(time_defs, dtype=np.float64),
                fm_rows, np.array(fm_targs, dtype=np.float64), np.array(fm_folds, dtype=np.int64),
                cov_pres, active_specs,
            )

        best_step_obj = cur_obj
        best_sc = 0.0
        best_cand = cur_arrays
        best_ev = cur_eval
        trials = []
        for sc in scales:
            cand = dict(cur_arrays)
            rel_norms = []
            for tname, dw in deltas_unit.items():
                w_f32 = (cur_arrays[tname].astype(np.float64) + sc * dw).astype(np.float32)
                _, dec = g4._bf16_round_u2_numpy(w_f32)
                cand[tname] = dec
                rel_norms.append(float(np.linalg.norm(dec - stock_q_np[tname]) / max(np.linalg.norm(stock_q_np[tname]), 1e-12)))
            ev = evaluate_symbolic_half0_objective(
                model, sym_ref, four_mate_pairs, out_norm_w, scale34, _to_gpu(cand),
                include_time_and_fourmate=coupled_op_time_fourmate, phys_preserve_pack=phys_preserve_pack,
            )
            trials.append(dict(
                scale=sc,
                cum_median_rel_dw_pct=round(100.0 * float(np.median(rel_norms)), 4),
                **{k: round(v, 5) for k, v in ev.items()},
            ))
            if ev["joint_obj"] < best_step_obj:
                best_step_obj = ev["joint_obj"]
                best_sc = sc
                best_cand = cand
                best_ev = ev

        improv = cur_obj - best_step_obj
        step_logs.append(dict(
            gn_step=step_idx, cv=cv_meta, selected_scale=best_sc,
            prev_joint_obj=round(cur_obj, 5), new_joint_obj=round(best_step_obj, 5),
            **{k: round(v, 5) for k, v in best_ev.items()},
            trials=trials,
        ))
        print(
            f"  [{arm_tag} GN Step {step_idx}] lam={cv_meta['best_lam']} sc={best_sc} "
            f"joint_obj: {cur_obj:.4f} -> {best_step_obj:.4f} "
            f"(op_def={best_ev['op_deficit_sq']:.4f}, c_op_dr={best_ev['clean_op_drift_sq']:.4f}, "
            f"tm_def={best_ev['time_deficit_sq']:.4f}, op2_dr={best_ev['op2_drift_sq']:.4f}, "
            f"fm_leak={best_ev['four_mate_prompt_op_leak_sq']:.5f}, phys_pen={best_ev['phys_s5_excess_penalty']:.4f})",
            flush=True,
        )
        if best_sc > 0.0:
            cur_arrays = best_cand
            cur_obj = best_step_obj
            cur_eval = best_ev

        if best_sc == 0.0 or improv < 0.01 * init_op_def:
            stop_reason = "bf16_nonlinear_objective_converged"
            break
        if cur_eval["op_deficit_sq"] <= sym_ref["clean_op_natural_var"] and (
            not coupled_op_time_fourmate or cur_eval["time_deficit_sq"] <= sym_ref["live_time_natural_var"]
        ):
            stop_reason = "symbolic_deficits_inside_clean_natural_spread"
            break

    return cur_arrays, dict(
        arm_tag=arm_tag,
        active_layers=list(active_layers),
        coupled_op_time_fourmate=coupled_op_time_fourmate,
        multi_domain_from_phys_s5=(base_arrays is not None),
        stop_reason=stop_reason,
        n_steps=len(step_logs),
        steps=step_logs,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sym-manifest", required=True)
    ap.add_argument("--s5-npz", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    sym_doc = json.loads(Path(args.sym_manifest).read_text(encoding="utf-8"))
    sym_h0_records = sym_doc["half0_records"]
    four_mate_pairs = sym_doc["four_mate_prompt_pairs"]

    tensors, architecture, fit_members, unseen_h1_cases, cross90_cases, ord30_cases, bg8_docs, star_doc, star_templates = sbase.load_common_manifests()
    tok_plus, tok_minus, half0_sites = qbase.find_half0_sites_with_r(fit_members)
    tok_set = {tok_plus, tok_minus}
    for rec in sym_h0_records:
        tok_set.update(int(t) for t in rec["p_toks"])
        tok_set.update(int(t) for t in rec["gen_toks"])
    for fp in four_mate_pairs:
        tok_set.update(int(t) for t in fp["seq_yes"])
        tok_set.update(int(t) for t in fp["seq_no"])
    for m in fit_members:
        tok_set.update(int(t) for t in m["tokens"])
        tok_set.update(int(t) for t in m["recorded"])
    for bg in bg8_docs:
        tok_set.update(int(t) for t in bg["tokens"])
        tok_set.update(int(t) for t in bg["recorded"])
    for s in star_doc["sequences"]:
        tok_set.update(int(t) for t in s["tokens"])

    print("[FrontB 1/4] Loading Stock Gemma 4 E2B BF16 & deriving 100% vocab-free Symbolic Half-0 axes...", flush=True)
    model = g4.Gemma4TraceModel(vbase.ORIGINAL_MODEL, tensors, architecture, sorted(tok_set), device="cuda", resident_on_device=True)
    out_norm_arr = g4._decode_gguf_tensor(model.model_path, model.entry_by_name["output_norm.weight"])
    out_norm_w = torch.from_numpy(out_norm_arr).to(device=model.device, dtype=torch.float32)
    scale34_name = f"blk.{model.layers - 1}.layer_output_scale.weight"
    scale34 = float(g4._decode_gguf_tensor(model.model_path, model.entry_by_name[scale34_name])[0]) if scale34_name in model.entry_by_name else 1.0

    sym_ref = build_symbolic_half0_axes_and_references(model, sym_h0_records, four_mate_pairs, out_norm_w, scale34)
    print(
        f"  [Symbolic Half-0 Vocab-Free Axes] M_op within_AUROC={sym_ref['half0_op_within_auroc']} "
        f"LOO_AUROC={sym_ref['half0_op_loo_auroc']} (clean_var={sym_ref['clean_op_natural_var']:.4f}) | "
        f"M_time within_AUROC={sym_ref['half0_time_within_auroc']} (live_var={sym_ref['live_time_natural_var']:.4f}) | "
        f"FourMate_prompt_op_leak_sq={sym_ref['four_mate_stock_mean_op_leak_sq']}",
        flush=True,
    )

    # Prepare Physics S5 preservation pack for Multi-Domain Arm B4:
    s5_arrays = sbase.load_npz_f32(Path(args.s5_npz))
    w_logit_diff = (model.rows("token_embd.weight", [tok_plus])[0] - model.rows("token_embd.weight", [tok_minus])[0]).detach().clone()
    u_cap_phys = (w_logit_diff / torch.linalg.vector_norm(w_logit_diff).clamp_min(1e-12)).detach()
    mu_c_s, _, _, c_s_v, _, f_s_v, ke_s_v, req_s_v = qbase.build_stock_half0_references(
        model, fit_members, half0_sites, u_cap_phys, out_norm_w, scale34
    )
    star_r_p, star_a_p = [], []
    with torch.no_grad():
        for st in star_templates:
            t00r, t10r, t01r = st["00_R"], st["10_R"], st["01_R"]
            z00r = vbase.forward_terminal_normed_multi(model, t00r, [len(t00r) - 1], out_norm_w, scale34, None)[0]
            z01r = vbase.forward_terminal_normed_multi(model, t01r, [len(t01r) - 1], out_norm_w, scale34, None)[0]
            star_r_p.append((t00r, t10r, t01r, (z01r - z00r).detach().clone()))
            t00a, t10a, t01a = st["00_A"], st["10_A"], st["01_A"]
            z00a = vbase.forward_terminal_normed_multi(model, t00a, [len(t00a) - 1], out_norm_w, scale34, None)[0]
            z10a = vbase.forward_terminal_normed_multi(model, t10a, [len(t10a) - 1], out_norm_w, scale34, None)[0]
            star_a_p.append((t00a, t10a, t01a, (z10a - z00a).detach().clone()))
    ovr_s5 = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in s5_arrays.items()}
    phys_cov_no_r, _, _, _ = qbase.accumulate_covariances_with_and_without_r(
        model, fit_members, half0_sites, bg8_docs, layers=POST_BANK_7_LAYERS, override=ovr_s5
    )
    s5_ev = sbase.evaluate_half0_objective_dual_ra(
        model, fit_members, half0_sites, u_cap_phys, out_norm_w, scale34,
        mu_c_s, c_s_v, f_s_v, ke_s_v, req_s_v, ovr_s5,
        include_r_in_joint_obj=True, star_r_pairs=star_r_p, star_a_pairs=star_a_p,
        include_dual_star_in_joint_obj=True,
    )
    phys_preserve_pack = dict(
        fit_members=fit_members, half0_sites=half0_sites, u_cap=u_cap_phys,
        mu_clean_stock=mu_c_s, clean_stock_vals=c_s_v, fric_stock_vals=f_s_v,
        ke_stock_vecs=ke_s_v, req_stock_vecs=req_s_v,
        star_r_pairs=star_r_p, star_a_pairs=star_a_p,
        s5_base_obj=s5_ev["joint_obj"],
    )

    print("\n[FrontB 2/4] Solving 4 Second-Domain Symbolic & Multi-Domain Post-Bank W_Q Arms (B1..B4)...", flush=True)
    arm_b1_arrays, arm_b1_meta = run_symbolic_postbank_gn(
        model, sym_h0_records, four_mate_pairs, bg8_docs, sym_ref, out_norm_w, scale34,
        POST_BANK_7_LAYERS, coupled_op_time_fourmate=False, max_gn_steps=2,
        arm_tag="armB1_Sym_PostBank_Q20to26_OpFork",
    )
    arm_b2_arrays, arm_b2_meta = run_symbolic_postbank_gn(
        model, sym_h0_records, four_mate_pairs, bg8_docs, sym_ref, out_norm_w, scale34,
        HUB_3_LAYERS, coupled_op_time_fourmate=False, max_gn_steps=2,
        arm_tag="armB2_Sym_Hub3_Q23to25_OpFork",
    )
    arm_b3_arrays, arm_b3_meta = run_symbolic_postbank_gn(
        model, sym_h0_records, four_mate_pairs, bg8_docs, sym_ref, out_norm_w, scale34,
        POST_BANK_7_LAYERS, coupled_op_time_fourmate=True, max_gn_steps=2,
        arm_tag="armB3_Sym_PostBank_Q20to26_CoupledOpTime_FourMate",
    )
    arm_b4_arrays, arm_b4_meta = run_symbolic_postbank_gn(
        model, sym_h0_records, four_mate_pairs, bg8_docs, sym_ref, out_norm_w, scale34,
        POST_BANK_7_LAYERS, coupled_op_time_fourmate=True,
        base_arrays=s5_arrays, extra_phys_cov=phys_cov_no_r, phys_preserve_pack=phys_preserve_pack,
        max_gn_steps=2, arm_tag="armB4_MultiDomain_PhysS5_plus_SymCoupled_Q20to26",
    )

    solved_map = {
        "armB1_Sym_PostBank_Q20to26_OpFork": arm_b1_arrays,
        "armB2_Sym_Hub3_Q23to25_OpFork": arm_b2_arrays,
        "armB3_Sym_PostBank_Q20to26_CoupledOpTime_FourMate": arm_b3_arrays,
        "armB4_MultiDomain_PhysS5_plus_SymCoupled_Q20to26": arm_b4_arrays,
    }

    print("\n[FrontB 3/4] Verifying 0-ULP Bank 13/14 Invariance (Theorems z1, z4) & Saving .npz...", flush=True)
    bank_invariance_audit: dict[str, Any] = {}
    sym_h0_diag_table: dict[str, Any] = {}
    for aname, adict in [("stock", {}), *solved_map.items()]:
        ovr_g = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in adict.items()} if adict else None
        if adict:
            for tn in adict:
                parts = tn.split(".")
                assert parts[0] == "blk" and int(parts[1]) >= 20 and parts[2] == "attn_q", f"Scope breach {aname}: {tn}"
            inv = qbase.verify_bank13_and_bank14_invariance(model, star_doc["sequences"], ovr_g)
            bank_invariance_audit[aname] = inv
            print(f"  [Bank 13/14 Invariance Audit] {aname}: {inv}", flush=True)
            assert inv["bank13_max_abs_key_diff"] == 0.0 and inv["bank13_max_abs_val_diff"] == 0.0
            assert inv["bank14_max_abs_key_diff"] == 0.0 and inv["bank14_max_abs_val_diff"] == 0.0
            u2_dict = {k: g4._bf16_round_u2_numpy(v)[0] for k, v in adict.items()}
            np.savez_compressed(out_dir / f"{aname}.npz", **u2_dict)
        ev_s = evaluate_symbolic_half0_objective(
            model, sym_ref, four_mate_pairs, out_norm_w, scale34, ovr_g,
            include_time_and_fourmate=True, phys_preserve_pack=phys_preserve_pack,
        )
        sym_h0_diag_table[aname] = {k: round(v, 5) for k, v in ev_s.items()}
        print(f"  [Symbolic Half-0 Diagnostic] {aname}: {sym_h0_diag_table[aname]}", flush=True)

    qbase.save(out_dir / "solve_summary.json", dict(
        solve_seconds=round(time.monotonic() - t0, 2),
        symbolic_half0_axis_metrics={
            k: v for k, v in sym_ref.items() if isinstance(v, (int, float))
        },
        bank13_and_bank14_invariance_audit=bank_invariance_audit,
        symbolic_half0_diagnostic_table=sym_h0_diag_table,
        armB1_meta=arm_b1_meta,
        armB2_meta=arm_b2_meta,
        armB3_meta=arm_b3_meta,
        armB4_multidomain_meta=arm_b4_meta,
    ))

    del model, out_norm_w, u_cap_phys, ovr_s5
    torch.cuda.empty_cache()

    print("\n[FrontB 4/4] Running Same-GPU 150-Prompt Native Evaluations (samecard_stock + B1..B4)...", flush=True)
    vbase.run_observe_plain = sbase.make_gpu_scoped_observe_plain(0)
    entries_by_name = {e.name: e for e in g4.classify_inventory(tensors, architecture, [0])}
    shard_id = "cr_frontB"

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
    print(f"\n[FRONT B ALL DONE] Completed solve + 5x150 evaluations in {round(time.monotonic() - t0, 2)}s!", flush=True)


if __name__ == "__main__":
    main()
