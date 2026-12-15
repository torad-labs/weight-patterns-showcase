"""Equivariant Multi-Receiver (K/A/R) & Cross-Domain Relational-Star 69-Core Harmony Solver.

Derived from `spec/lean/StockZeroDzAndReceiverStars.lean` (Theorems `t1`–`t7`, `0 sorry`) and
validated on the 3-seed coupled BF16 simulator (`front2_natural_unit_stars` in
`records/development/2026-12-13-track1d-and-relational-stars/simulation_results.json`):
  1. Preserves `layerwise_harmony_path.py` untouched as an immutable library (zero drift on active
     Track I-D `v6` bindings).
  2. Restricts editable parameters strictly to `core69_output_only` (`69` disjoint 2D sublayer-output
     matrices: `blk.1..34.attn_output.weight` + `blk.0..34.ffn_down.weight`; `0a` untouched Control C1,
     all 105 PLE shortcut tensors, 216 1D gains, and 132 inner Q/K/V & gate/up matrices frozen).
  3. Combines three fitting-side Half-0 computational objectives in natural variance units
     (NEVER dividing by `tr(J_s^T J_s)`, so zero-leverage token-local blocks naturally abstain):
     - `Clean-60-v2` Half-0 wrong-only convex-hull + spotless LOO resolution-ball manifold tube `r_w`,
     - Half-0 `15`-template `(drop, rise) -> (K, A, R)` difference-of-differences & `K`-anchor stars
       `r_kar` (`Lean t4, t5, t6`), suppressing edit-induced `rise -> A` (`climb_add`), `drop -> R`,
       and `{drop, rise} -> K` cross-talk in natural `1 / (7 * N_kar * 2 S_k)` units (`gamma_kar`),
     - Half-0 Symbolic Ordering (`runners`, `volumes`, `vessels`) intra-trajectory operational stars
       `r_sym` (`(m3_fork - op2)` and `(op3 - op2)`, `Lean t4, t7`) in natural LOO difference-variance
       units (`gamma_sym`),
     regularized by `Clean-60-v2` + `Prose-8` (+ clean Symbolic Half-0) Multi-Context Fisher curvature
     and Stock anchoring (`stock_loo_deadzone` or `stock_zero_deadzone`) under strict 2-fold CV.
  4. Zero vocabulary decoding, zero token/text parsing, zero DTW, zero pass cap, zero protection veto.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .gemma4_trace_graph import BF16ErrorFeedbackState, Gemma4TraceModel, rms_norm
from . import layerwise_harmony_path as lhp
from .layerwise_harmony_path import _merge_io_turn_gain

KAR_IDX_OFFSET = 1000
SYM_IDX_OFFSET = 2000

KAR_CELL_REC_KEYS = (
    '00_K', '00_A', '00_R',
    '10_K', '10_A', '10_R',
    '01_K', '01_A', '01_R',
)
KAR_DIFF_SPECS = (
    ('10_K', '00_K'),  # drop -> K cross-talk difference-of-differences
    ('01_K', '00_K'),  # rise -> K cross-talk difference-of-differences
    ('10_R', '00_R'),  # drop -> R cross-talk difference-of-differences
    ('01_A', '00_A'),  # rise -> A (climb_add) cross-talk difference-of-differences
    ('10_A', '00_A'),  # drop -> A clean response preservation
    ('01_R', '00_R'),  # rise -> R clean response preservation
)


@dataclass(frozen=True)
class StockKarBlockTarget:
    """Immutable Pass-0 Stock `(K, A, R)` perturbation differentials and `K` anchor for 1 template at 1 block."""

    diff_turns: torch.Tensor   # (6, D) float32 CPU: 6 `KAR_DIFF_SPECS` Stock turn differences
    diff_gains: torch.Tensor   # (6,) float32 CPU: 6 `KAR_DIFF_SPECS` Stock gain differences
    k00_turn: torch.Tensor     # (D,) float32 CPU: `00_K` Stock turn
    k00_gain: float            # scalar float: `00_K` Stock gain


@dataclass(frozen=True)
class StockSymbolicBlockTarget:
    """Immutable Pass-0 Stock Symbolic Half-0 operational differentials & LOO variance at 1 block."""

    clean_diff_turns: torch.Tensor        # (N_sym_c, 2, D) float32 CPU: `[fork-op2, op3-op2]`
    clean_diff_gains: torch.Tensor        # (N_sym_c, 2) float32 CPU
    donor_turn_full: dict[str, torch.Tensor]   # domain -> (2, D)
    donor_gain_full: dict[str, torch.Tensor]   # domain -> (2,)
    donor_turn_f0: dict[str, torch.Tensor]     # Fold-0 isolated domain -> (2, D)
    donor_gain_f0: dict[str, torch.Tensor]     # Fold-0 isolated domain -> (2,)
    donor_turn_f1: dict[str, torch.Tensor]     # Fold-1 isolated domain -> (2, D)
    donor_gain_f1: dict[str, torch.Tensor]     # Fold-1 isolated domain -> (2,)
    spread_sym_turn_full: float
    spread_sym_gain_full: float
    spread_sym_turn_f0: float
    spread_sym_gain_f0: float
    spread_sym_turn_f1: float
    spread_sym_gain_f1: float
    emerge_gamma_full: float
    emerge_gamma_f0: float
    emerge_gamma_f1: float


def _symbolic_welch_z2(
    clean_dt: torch.Tensor,  # (N_c, 2, D)
    clean_dg: torch.Tensor,  # (N_c, 2)
    wrong_dt: torch.Tensor,  # (N_w, 2, D)
    wrong_dg: torch.Tensor,  # (N_w, 2)
    c_sub: Sequence[int],
    w_sub: Sequence[int],
) -> float:
    """Dimension-calibrated Welch F-ratio across `(fork-op2, op3-op2)` operational differences (null mean = 1.0)."""
    ci = [int(i) for i in c_sub]
    wi = [int(i) for i in w_sub]
    mc, mw = len(ci), len(wi)
    if mc < 2 or mw < 2:
        return 0.0
    cdt = clean_dt[ci].double()
    cdg = clean_dg[ci].double()
    wdt = wrong_dt[wi].double()
    wdg = wrong_dg[wi].double()
    d_dim = float(cdt.shape[-1])

    mu_ct = cdt.mean(dim=0)
    mu_wt = wdt.mean(dim=0)
    mu_cg = cdg.mean(dim=0)
    mu_wg = wdg.mean(dim=0)

    var_ct = (cdt - mu_ct.unsqueeze(0)).square().sum(dim=-1).sum(dim=0) / float(mc - 1)
    var_wt = (wdt - mu_wt.unsqueeze(0)).square().sum(dim=-1).sum(dim=0) / float(mw - 1)
    var_cg = (cdg - mu_cg.unsqueeze(0)).square().sum(dim=0) / float(mc - 1)
    var_wg = (wdg - mu_wg.unsqueeze(0)).square().sum(dim=0) / float(mw - 1)

    den_t = (var_ct / float(mc) + var_wt / float(mw)).clamp_min(1e-18)
    den_g = (var_cg / float(mc) + var_wg / float(mw)).clamp_min(1e-18)
    f_t = (mu_ct - mu_wt).square().sum(dim=-1) / den_t
    f_g = (mu_cg - mu_wg).square() / den_g
    z2 = ((d_dim * f_t + f_g) / (d_dim + 1.0)).mean().item()
    return float(z2) if math.isfinite(z2) else 0.0


def _emerge_shrinkage_from_0a(z2_cur: float, z2_0a: float) -> float:
    """Parameter-free beyond-`0a` Wiener shrinkage `max(0, 1 - max(z2_0a, 1) / z2_cur)`."""
    noise_floor = max(float(z2_0a), 1.0)
    if float(z2_cur) <= noise_floor:
        return 0.0
    return max(0.0, 1.0 - noise_floor / float(z2_cur))


def _symbolic_donor_means_and_loo_spread(
    clean_entries: Sequence[Mapping[str, Any]],
    diff_turns: torch.Tensor,  # (N_c, 2, D)
    diff_gains: torch.Tensor,  # (N_c, 2)
    subset_indices: Sequence[int],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float, float]:
    """Compute strictly subset-isolated domain donor means and Lean-(e2) LOO difference spread."""
    sub = [int(i) for i in subset_indices]
    if not sub:
        raise ValueError('Symbolic clean subset must be non-empty')
    dt_sub = diff_turns[sub].double()  # (M, 2, D)
    dg_sub = diff_gains[sub].double()  # (M, 2)
    pooled_t = dt_sub.mean(dim=0).float()
    pooled_g = dg_sub.mean(dim=0).float()

    domains = sorted({str(clean_entries[i]['domain']) for i in range(len(clean_entries))})
    dom_t: dict[str, torch.Tensor] = {}
    dom_g: dict[str, torch.Tensor] = {}
    for dom in domains:
        d_idx = [k for k, orig_i in enumerate(sub) if str(clean_entries[orig_i]['domain']) == dom]
        if d_idx:
            dom_t[dom] = dt_sub[d_idx].mean(dim=0).float()
            dom_g[dom] = dg_sub[d_idx].mean(dim=0).float()
        else:
            dom_t[dom] = pooled_t
            dom_g[dom] = pooled_g

    m_cnt = len(sub)
    if m_cnt >= 2:
        # Lean Theorem (e2) unbiased LOO spread across the 2 operational differences per clean trajectory
        loo_scale = ((float(m_cnt) / float(m_cnt - 1)) ** 2) / float(m_cnt)
        mean_t = dt_sub.mean(dim=0, keepdim=True)
        mean_g = dg_sub.mean(dim=0, keepdim=True)
        # Average per-relation squared norm across the 2 relations (`fork-op2`, `op3-op2`)
        sq_t = float((dt_sub - mean_t).square().sum().item()) / 2.0
        sq_g = float((dg_sub - mean_g).square().sum().item()) / 2.0
        sp_t = max(loo_scale * sq_t, 1e-12)
        sp_g = max(loo_scale * sq_g, 1e-12)
    else:
        sp_t = 1e-4
        sp_g = 1e-4
    return dom_t, dom_g, sp_t, sp_g


def _init_pure_pytorch_stream_at_0a(
    model: Gemma4TraceModel,
    token_lists: Sequence[Sequence[int]],
    probe_positions: Sequence[torch.Tensor] | None = None,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[dict[int, tuple[torch.Tensor, torch.Tensor]]],
    list[tuple[torch.Tensor, torch.Tensor]],
]:
    """Initialize pure-PyTorch sequences at exact untouched `0a` output (Control C1 `0a` & `token_embd` fixed)."""
    scale_emb = math.sqrt(float(model.width))
    x_list: list[torch.Tensor] = []
    per_list: list[torch.Tensor] = []
    kv_caches: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(token_lists))]
    probes_0a: list[tuple[torch.Tensor, torch.Tensor]] = []
    store_0 = 0 in (model.keys_from - 2, model.keys_from - 1)
    with torch.no_grad():
        for i, toks in enumerate(token_lists):
            t_tup = tuple(int(t) for t in toks)
            seq_len = len(t_tup)
            inp0 = model.rows('token_embd.weight', t_tup) * scale_emb
            per = model.per_layer_input(inp0, t_tup).detach().cpu()
            k0, v0 = model.keys(0, inp0, seq_len)
            if store_0:
                kv_caches[i][0] = (k0.detach().cpu(), v0.detach().cpu())
            a0_dev = (inp0 + model.attention(0, inp0, seq_len, k0, v0)).detach()
            if probe_positions is not None:
                p_idx = probe_positions[i].to(model.device)
                t0_p, l0_p = _merge_io_turn_gain(inp0.index_select(0, p_idx), a0_dev.index_select(0, p_idx))
                probes_0a.append((t0_p.detach().cpu(), l0_p.detach().cpu()))
            x_list.append(a0_dev.cpu())
            per_list.append(per)
            del inp0, k0, v0, a0_dev
    return x_list, per_list, kv_caches, probes_0a


def capture_stock_relational_stars_table(
    *,
    model: Gemma4TraceModel,
    star_manifest: Mapping[str, Any],
    order: Sequence[tuple[int, int, str]],
) -> tuple[
    dict[int, list[StockKarBlockTarget]],
    dict[int, StockSymbolicBlockTarget],
    dict[str, Any],
]:
    """Capture immutable Pass-0 Stock `(K, A, R)` and Symbolic Half-0 star targets across all 70 blocks in GPU RAM."""
    t0 = time.monotonic()
    dev = model.device
    kar_sec = star_manifest['physics_kar_stars']
    kar_templates = list(kar_sec['templates'])
    kar_seqs = list(kar_sec['sequences'])
    seq_idx_by_id = {str(s['id']): i for i, s in enumerate(kar_seqs)}
    kar_tokens = [tuple(int(t) for t in s['tokens']) for s in kar_seqs]
    kar_endpoints = [int(s['endpoint']) for s in kar_seqs]

    sym_sec = star_manifest['symbolic_half0_stars']
    sym_seqs = list(sym_sec['sequences'])
    sym_clean = [s for s in sym_seqs if bool(s['op_ok'])]
    sym_wrong = [s for s in sym_seqs if not bool(s['op_ok'])]
    # Keep deterministic order: clean first (`0..N_c-1`), wrong second (`N_c..N_c+N_w-1`)
    sym_ordered = sym_clean + sym_wrong
    n_sym_c = len(sym_clean)
    sym_tokens = [tuple(int(t) for t in s['tokens']) for s in sym_ordered]
    sym_probes = [
        torch.tensor([int(s['idx_op2']), int(s['idx_m3_fork']), int(s['idx_op3'])], dtype=torch.long)
        for s in sym_ordered
    ]
    sym_c_f0 = [i for i, s in enumerate(sym_clean) if int(s['fold']) == 0]
    sym_c_f1 = [i for i, s in enumerate(sym_clean) if int(s['fold']) == 1]
    sym_c_all = list(range(n_sym_c))
    n_sym_w = len(sym_wrong)
    sym_w_f0 = [i for i, s in enumerate(sym_wrong) if int(s['fold']) == 0]
    sym_w_f1 = [i for i, s in enumerate(sym_wrong) if int(s['fold']) == 1]
    sym_w_all = list(range(n_sym_w))

    x_kar, per_kar, kv_kar, _ = _init_pure_pytorch_stream_at_0a(model, kar_tokens)
    x_sym, per_sym, kv_sym, sym_0a_probes = _init_pure_pytorch_stream_at_0a(model, sym_tokens, probe_positions=sym_probes)

    dt0_c = torch.stack([torch.stack([t[1] - t[0], t[2] - t[0]], dim=0) for t, _ in sym_0a_probes[:n_sym_c]], dim=0)
    dg0_c = torch.stack([torch.stack([l[1] - l[0], l[2] - l[0]], dim=0) for _, l in sym_0a_probes[:n_sym_c]], dim=0)
    dt0_w = torch.stack([torch.stack([t[1] - t[0], t[2] - t[0]], dim=0) for t, _ in sym_0a_probes[n_sym_c:]], dim=0)
    dg0_w = torch.stack([torch.stack([l[1] - l[0], l[2] - l[0]], dim=0) for _, l in sym_0a_probes[n_sym_c:]], dim=0)
    z2_0a_full = _symbolic_welch_z2(dt0_c, dg0_c, dt0_w, dg0_w, sym_c_all, sym_w_all)
    z2_0a_f0 = _symbolic_welch_z2(dt0_c, dg0_c, dt0_w, dg0_w, sym_c_f0, sym_w_f0)
    z2_0a_f1 = _symbolic_welch_z2(dt0_c, dg0_c, dt0_w, dg0_w, sym_c_f1, sym_w_f1)

    kar_by_pos: dict[int, list[StockKarBlockTarget]] = {}
    sym_by_pos: dict[int, StockSymbolicBlockTarget] = {}
    emerge_active_blocks = 0

    with torch.no_grad():
        for pos_i, layer_i, kind_i in order:
            if pos_i == 0:
                continue
            if kind_i in ('ffn', 'feedforward'):
                # Evaluate K/A/R endpoints at FFN `layer_i`
                kar_t_ep: list[torch.Tensor] = []
                kar_l_ep: list[float] = []
                for si, a_cpu in enumerate(x_kar):
                    a_dev = a_cpu.to(dev)
                    b_dev = (a_dev + model.feed_forward(layer_i, a_dev)).detach()
                    ep = kar_endpoints[si]
                    t_ep, l_ep = _merge_io_turn_gain(a_dev[ep:ep + 1], b_dev[ep:ep + 1])
                    kar_t_ep.append(t_ep[0].detach().cpu())
                    kar_l_ep.append(float(l_ep[0].item()))
                    x_kar[si] = b_dev.cpu()
                    del a_dev, b_dev

                sym_dt_c: list[torch.Tensor] = []
                sym_dg_c: list[torch.Tensor] = []
                sym_dt_w: list[torch.Tensor] = []
                sym_dg_w: list[torch.Tensor] = []
                for si, a_cpu in enumerate(x_sym):
                    a_dev = a_cpu.to(dev)
                    b_dev = (a_dev + model.feed_forward(layer_i, a_dev)).detach()
                    p_idx = sym_probes[si].to(dev)
                    t_p, l_p = _merge_io_turn_gain(a_dev.index_select(0, p_idx), b_dev.index_select(0, p_idx))
                    dt = torch.stack([t_p[1] - t_p[0], t_p[2] - t_p[0]], dim=0).detach().cpu()
                    dg = torch.stack([l_p[1] - l_p[0], l_p[2] - l_p[0]], dim=0).detach().cpu()
                    if si < n_sym_c:
                        sym_dt_c.append(dt)
                        sym_dg_c.append(dg)
                    else:
                        sym_dt_w.append(dt)
                        sym_dg_w.append(dg)
                    x_sym[si] = b_dev.cpu()
                    del a_dev, b_dev
            else:
                prev_l = layer_i - 1
                is_kv_prod = layer_i < model.keys_from
                s_w = model.w(f'blk.{prev_l}.layer_output_scale.weight')

                kar_t_ep = []
                kar_l_ep = []
                for si, b_prev_cpu in enumerate(x_kar):
                    seq_len = len(kar_tokens[si])
                    b_prev = b_prev_cpu.to(dev)
                    p_prev = per_kar[si][:, prev_l, :].to(dev)
                    x_l = ((b_prev + model.third(prev_l, b_prev, p_prev)) * s_w).detach()
                    if is_kv_prod:
                        kl, vl = model.keys(layer_i, x_l, seq_len)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            kv_kar[si][layer_i] = (kl.detach().cpu(), vl.detach().cpu())
                    else:
                        k_c, v_c = kv_kar[si][model.keys_of(layer_i)]
                        kl, vl = k_c.to(dev), v_c.to(dev)
                    a_l = (x_l + model.attention(layer_i, x_l, seq_len, kl, vl)).detach()
                    ep = kar_endpoints[si]
                    t_ep, l_ep = _merge_io_turn_gain(x_l[ep:ep + 1], a_l[ep:ep + 1])
                    kar_t_ep.append(t_ep[0].detach().cpu())
                    kar_l_ep.append(float(l_ep[0].item()))
                    x_kar[si] = a_l.cpu()
                    del b_prev, p_prev, x_l, kl, vl, a_l

                sym_dt_c = []
                sym_dg_c = []
                sym_dt_w = []
                sym_dg_w = []
                for si, b_prev_cpu in enumerate(x_sym):
                    seq_len = len(sym_tokens[si])
                    b_prev = b_prev_cpu.to(dev)
                    p_prev = per_sym[si][:, prev_l, :].to(dev)
                    x_l = ((b_prev + model.third(prev_l, b_prev, p_prev)) * s_w).detach()
                    if is_kv_prod:
                        kl, vl = model.keys(layer_i, x_l, seq_len)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            kv_sym[si][layer_i] = (kl.detach().cpu(), vl.detach().cpu())
                    else:
                        k_c, v_c = kv_sym[si][model.keys_of(layer_i)]
                        kl, vl = k_c.to(dev), v_c.to(dev)
                    a_l = (x_l + model.attention(layer_i, x_l, seq_len, kl, vl)).detach()
                    p_idx = sym_probes[si].to(dev)
                    t_p, l_p = _merge_io_turn_gain(x_l.index_select(0, p_idx), a_l.index_select(0, p_idx))
                    dt = torch.stack([t_p[1] - t_p[0], t_p[2] - t_p[0]], dim=0).detach().cpu()
                    dg = torch.stack([l_p[1] - l_p[0], l_p[2] - l_p[0]], dim=0).detach().cpu()
                    if si < n_sym_c:
                        sym_dt_c.append(dt)
                        sym_dg_c.append(dg)
                    else:
                        sym_dt_w.append(dt)
                        sym_dg_w.append(dg)
                    x_sym[si] = a_l.cpu()
                    del b_prev, p_prev, x_l, kl, vl, a_l

            # Pack per-template K/A/R Stock differences
            tmpl_targets: list[StockKarBlockTarget] = []
            for tmpl in kar_templates:
                smap = tmpl['sequences']
                d_t_rows = []
                d_l_rows = []
                for k_hi, k_lo in KAR_DIFF_SPECS:
                    i_hi = seq_idx_by_id[str(smap[k_hi])]
                    i_lo = seq_idx_by_id[str(smap[k_lo])]
                    d_t_rows.append(kar_t_ep[i_hi] - kar_t_ep[i_lo])
                    d_l_rows.append(kar_l_ep[i_hi] - kar_l_ep[i_lo])
                i_00k = seq_idx_by_id[str(smap['00_K'])]
                tmpl_targets.append(StockKarBlockTarget(
                    diff_turns=torch.stack(d_t_rows, dim=0),
                    diff_gains=torch.tensor(d_l_rows, dtype=torch.float32),
                    k00_turn=kar_t_ep[i_00k],
                    k00_gain=float(kar_l_ep[i_00k]),
                ))
            kar_by_pos[int(pos_i)] = tmpl_targets

            # Pack Symbolic Half-0 clean donor differences, fold-isolated LOO spreads, and `0a`-subtracted Wiener shrinkage
            dt_c_stack = torch.stack(sym_dt_c, dim=0)  # (N_sym_c, 2, D)
            dg_c_stack = torch.stack(sym_dg_c, dim=0)  # (N_sym_c, 2)
            dt_w_stack = torch.stack(sym_dt_w, dim=0)  # (N_sym_w, 2, D)
            dg_w_stack = torch.stack(sym_dg_w, dim=0)  # (N_sym_w, 2)
            dom_t_full, dom_g_full, sp_t_full, sp_g_full = _symbolic_donor_means_and_loo_spread(
                sym_clean, dt_c_stack, dg_c_stack, sym_c_all
            )
            dom_t_f0, dom_g_f0, sp_t_f0, sp_g_f0 = _symbolic_donor_means_and_loo_spread(
                sym_clean, dt_c_stack, dg_c_stack, sym_c_f0
            )
            dom_t_f1, dom_g_f1, sp_t_f1, sp_g_f1 = _symbolic_donor_means_and_loo_spread(
                sym_clean, dt_c_stack, dg_c_stack, sym_c_f1
            )
            eg_full = _emerge_shrinkage_from_0a(
                _symbolic_welch_z2(dt_c_stack, dg_c_stack, dt_w_stack, dg_w_stack, sym_c_all, sym_w_all),
                z2_0a_full,
            )
            eg_f0 = _emerge_shrinkage_from_0a(
                _symbolic_welch_z2(dt_c_stack, dg_c_stack, dt_w_stack, dg_w_stack, sym_c_f0, sym_w_f0),
                z2_0a_f0,
            )
            eg_f1 = _emerge_shrinkage_from_0a(
                _symbolic_welch_z2(dt_c_stack, dg_c_stack, dt_w_stack, dg_w_stack, sym_c_f1, sym_w_f1),
                z2_0a_f1,
            )
            if eg_full > 0.0:
                emerge_active_blocks += 1
            sym_by_pos[int(pos_i)] = StockSymbolicBlockTarget(
                clean_diff_turns=dt_c_stack,
                clean_diff_gains=dg_c_stack,
                donor_turn_full=dom_t_full,
                donor_gain_full=dom_g_full,
                donor_turn_f0=dom_t_f0,
                donor_gain_f0=dom_g_f0,
                donor_turn_f1=dom_t_f1,
                donor_gain_f1=dom_g_f1,
                spread_sym_turn_full=sp_t_full,
                spread_sym_gain_full=sp_g_full,
                spread_sym_turn_f0=sp_t_f0,
                spread_sym_gain_f0=sp_g_f0,
                spread_sym_turn_f1=sp_t_f1,
                spread_sym_gain_f1=sp_g_f1,
                emerge_gamma_full=eg_full,
                emerge_gamma_f0=eg_f0,
                emerge_gamma_f1=eg_f1,
            )

    meta = {
        'kar_templates': len(kar_templates),
        'kar_sequences': len(kar_seqs),
        'symbolic_clean_sequences': n_sym_c,
        'symbolic_wrong_sequences': len(sym_wrong),
        'symbolic_z2_0a_full': round(z2_0a_full, 6),
        'symbolic_z2_0a_f0': round(z2_0a_f0, 6),
        'symbolic_z2_0a_f1': round(z2_0a_f1, 6),
        'symbolic_emerge_active_blocks': emerge_active_blocks,
        'stock_star_capture_seconds': round(time.monotonic() - t0, 3),
    }
    return kar_by_pos, sym_by_pos, meta


def run_causal_relational_star_pass(
    *,
    pass_idx: int,
    model: Gemma4TraceModel,
    ef_state: BF16ErrorFeedbackState,
    working_model: Path,
    wrong_members: Sequence[Mapping[str, Any]],
    order: Sequence[tuple[int, int, str]],
    targets_by_pos: Mapping[int, Sequence[lhp.LayerwiseBlockTarget]],
    load_member_merges: Callable[[str], tuple[list[np.ndarray], list[np.ndarray]]],
    build_jsonl_path: Path,
    star_manifest: Mapping[str, Any],
    stock_kar_by_pos: Mapping[int, Sequence[StockKarBlockTarget]],
    stock_sym_by_pos: Mapping[int, StockSymbolicBlockTarget],
    gamma_kar: float = 1.0,
    gamma_sym: float = 1.0,
    on_block_done: Callable[[int, str, dict[str, Any]], None] | None = None,
    ridge_grid: Sequence[float] = lhp.DEFAULT_RIDGE_GRID,
    cg_iters: int = 8,
    hutch_probes: int = 8,
    hutch_seed_base: int = 20261213,
    stock_baseline_dir: Path | None = None,
    steps_total: int = 0,
    q_total: int = 0,
    radii_by_pos: Mapping[int, lhp.LayerwiseManifoldRadii] | None = None,
    clean_members: Sequence[Mapping[str, Any]] | None = None,
    load_clean_merges: Callable[[str], tuple[list[np.ndarray], list[np.ndarray]]] | None = None,
    clean_fisher_beta_mult: float = 1.0,
    clean_microbatch: int = 5,
    bg_members: Sequence[Mapping[str, Any]] | None = None,
    load_bg_merges: Callable[[str], tuple[list[np.ndarray], list[np.ndarray]]] | None = None,
    bg_fisher_beta_mult: float = 1.0,
    bg_microbatch: int = 4,
    strict_fold_isolated_cv: bool = True,
    fold_isolated_targets: Mapping[str, Any] | None = None,
    hull_iters: int = 80,
    clean_bg_anchor_mode: str = 'stock_loo_deadzone',
    fit_members_full: Sequence[Mapping[str, Any]] | None = None,
    stock_bg_dir: Path | None = None,
    dz_radii_by_pos: Mapping[int, lhp.StockDeadZoneRadii] | None = None,
    fold0_dz_radii_by_pos: Mapping[int, lhp.StockDeadZoneRadii] | None = None,
    fold1_dz_radii_by_pos: Mapping[int, lhp.StockDeadZoneRadii] | None = None,
) -> dict[str, Any]:
    """Execute ONE causal `69`-core (`0a -> 0f -> 1a -> ... -> 34f`) Relational-Star Harmony pass (`Lean t4-t7`)."""
    t_pass = time.monotonic()
    dev = model.device
    width = int(model.width)
    if clean_bg_anchor_mode not in lhp.CLEAN_BG_ANCHOR_MODES:
        raise ValueError(f'unknown clean_bg_anchor_mode: {clean_bg_anchor_mode!r}')
    use_stock_dz = str(clean_bg_anchor_mode) in ('stock_loo_deadzone', 'stock_zero_deadzone')
    if stock_baseline_dir is None or radii_by_pos is None or steps_total <= 0:
        raise ValueError('run_causal_relational_star_pass requires stock_baseline_dir, radii_by_pos, steps_total')
    if strict_fold_isolated_cv and fold_isolated_targets is None:
        raise ValueError('strict_fold_isolated_cv=True requires fold_isolated_targets')

    n_wrong = len(wrong_members)
    member_ids = [str(m['id']) for m in wrong_members]
    tokens_by_m = [tuple(int(t) for t in list(m['tokens']) + list(m['recorded'])[:-1]) for m in wrong_members]
    idx_by_mid = {mid: i for i, mid in enumerate(member_ids)}

    use_clean = bool(clean_members and load_clean_merges is not None and clean_fisher_beta_mult > 0.0)
    clean_list = list(clean_members) if use_clean else []
    n_clean = len(clean_list)
    clean_ids = [str(m['id']) for m in clean_list]
    clean_tokens = [tuple(int(t) for t in list(m['tokens']) + list(m['recorded'])[:-1]) for m in clean_list]
    clean_resp_pos = [
        torch.arange(int(m['question']), int(m['question']) + int(m['steps']), dtype=torch.long)
        for m in clean_list
    ]

    use_bg = bool(bg_members and load_bg_merges is not None and bg_fisher_beta_mult > 0.0)
    bg_list = list(bg_members) if use_bg else []
    n_bg = len(bg_list)
    bg_ids = [str(m['id']) for m in bg_list]
    bg_tokens = [tuple(int(t) for t in list(m['tokens']) + list(m['recorded'])[:-1]) for m in bg_list]
    bg_resp_pos = [
        torch.arange(int(m['question']), int(m['question']) + int(m['steps']), dtype=torch.long)
        for m in bg_list
    ]
    bg_indices = list(range(n_bg))
    bg_f0_indices = [bi for bi in range(n_bg) if bi % 2 == 0]
    bg_f1_indices = [bi for bi in range(n_bg) if bi % 2 == 1]

    # Relational-Star streams (`K/A/R` 15 templates + `Symbolic Half-0` 10 clean / 13 wrong)
    use_kar = float(gamma_kar) > 0.0
    use_sym = float(gamma_sym) > 0.0
    kar_sec = star_manifest['physics_kar_stars']
    kar_templates = list(kar_sec['templates'])
    kar_seqs = list(kar_sec['sequences'])
    seq_idx_by_id = {str(s['id']): i for i, s in enumerate(kar_seqs)}
    kar_tokens = [tuple(int(t) for t in s['tokens']) for s in kar_seqs]
    kar_endpoints = [int(s['endpoint']) for s in kar_seqs]
    n_kar_tmpls = len(kar_templates)
    kar_all_vids = [KAR_IDX_OFFSET + ti for ti in range(n_kar_tmpls)] if use_kar else []
    kar_f0_vids = [KAR_IDX_OFFSET + ti for ti, t in enumerate(kar_templates) if int(t['fold']) == 0] if use_kar else []
    kar_f1_vids = [KAR_IDX_OFFSET + ti for ti, t in enumerate(kar_templates) if int(t['fold']) == 1] if use_kar else []

    sym_sec = star_manifest['symbolic_half0_stars']
    sym_seqs_raw = list(sym_sec['sequences'])
    sym_clean_meta = [s for s in sym_seqs_raw if bool(s['op_ok'])]
    sym_wrong_meta = [s for s in sym_seqs_raw if not bool(s['op_ok'])]
    sym_ordered = sym_clean_meta + sym_wrong_meta
    n_sym_c = len(sym_clean_meta)
    n_sym_w = len(sym_wrong_meta)
    sym_tokens = [tuple(int(t) for t in s['tokens']) for s in sym_ordered]
    sym_probes = [
        torch.tensor([int(s['idx_op2']), int(s['idx_m3_fork']), int(s['idx_op3'])], dtype=torch.long)
        for s in sym_ordered
    ]
    sym_w_all_vids = [SYM_IDX_OFFSET + wi for wi in range(n_sym_w)] if use_sym else []
    sym_w_f0_vids = [SYM_IDX_OFFSET + wi for wi, s in enumerate(sym_wrong_meta) if int(s['fold']) == 0] if use_sym else []
    sym_w_f1_vids = [SYM_IDX_OFFSET + wi for wi, s in enumerate(sym_wrong_meta) if int(s['fold']) == 1] if use_sym else []

    # Clean indices include `Clean-60-v2` clean (`0..n_clean-1`) PLUS clean Symbolic Half-0 (`n_clean..n_clean+n_sym_c-1`)
    sym_c_offset = n_clean
    clean_indices = list(range(n_clean)) + ([sym_c_offset + ci for ci in range(n_sym_c)] if use_sym else [])
    clean_f0_indices = (
        [ci for ci in range(n_clean) if ci % 2 == 0]
        + ([sym_c_offset + ci for ci, s in enumerate(sym_clean_meta) if int(s['fold']) == 0] if use_sym else [])
    )
    clean_f1_indices = (
        [ci for ci in range(n_clean) if ci % 2 == 1]
        + ([sym_c_offset + ci for ci, s in enumerate(sym_clean_meta) if int(s['fold']) == 1] if use_sym else [])
    )

    clean_stock_slices: list[tuple[int, int]] = []
    bg_stock_slices: list[tuple[int, int]] = []
    bg_steps_total_disk = 0
    bg_q_total_disk = 0
    if use_stock_dz:
        if dz_radii_by_pos is None or (strict_fold_isolated_cv and (fold0_dz_radii_by_pos is None or fold1_dz_radii_by_pos is None)):
            raise ValueError(f'{clean_bg_anchor_mode!r} requires full and fold0/fold1 dz_radii_by_pos')
        if use_clean:
            assert fit_members_full is not None
            slice_by_id: dict[str, tuple[int, int]] = {}
            ptr_c = 0
            for fm in fit_members_full:
                s_len = int(fm['steps'])
                slice_by_id[str(fm['id'])] = (ptr_c, ptr_c + s_len)
                ptr_c += s_len
            for cid in clean_ids:
                clean_stock_slices.append(slice_by_id[cid])
        if use_bg:
            assert stock_bg_dir is not None
            for bm in bg_list:
                s_b = int(bm['steps'])
                bg_stock_slices.append((bg_steps_total_disk, bg_steps_total_disk + s_b))
                bg_steps_total_disk += s_b
                bg_q_total_disk += int(bm['question'])

    def _load_stock_clean_block(layer_i: int, kind_i: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
        assert stock_baseline_dir is not None
        t_mm = np.memmap(stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32', dtype='<f4', mode='r', shape=(steps_total + q_total, width))
        l_mm = np.memmap(stock_baseline_dir / f'gain-{kind_i}-{layer_i}.f32', dtype='<f4', mode='r', shape=(steps_total + q_total,))
        out_c = [
            (
                torch.from_numpy(np.array(t_mm[sc:ec], dtype=np.float32, copy=True)).to(dev),
                torch.from_numpy(np.array(l_mm[sc:ec], dtype=np.float32, copy=True)).to(dev),
            )
            for sc, ec in clean_stock_slices
        ]
        del t_mm, l_mm
        return out_c

    def _load_stock_bg_block(layer_i: int, kind_i: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
        assert stock_bg_dir is not None
        tot_bg = bg_steps_total_disk + bg_q_total_disk
        t_mm = np.memmap(stock_bg_dir / f'turn-{kind_i}-{layer_i}.f32', dtype='<f4', mode='r', shape=(tot_bg, width))
        l_mm = np.memmap(stock_bg_dir / f'gain-{kind_i}-{layer_i}.f32', dtype='<f4', mode='r', shape=(tot_bg,))
        out_b = [
            (
                torch.from_numpy(np.array(t_mm[sb:eb], dtype=np.float32, copy=True)).to(dev),
                torch.from_numpy(np.array(l_mm[sb:eb], dtype=np.float32, copy=True)).to(dev),
            )
            for sb, eb in bg_stock_slices
        ]
        del t_mm, l_mm
        return out_b

    # Initialize native-anchored streams (`wrong`, `clean`, `bg`) + pure-PyTorch star streams (`kar`, `sym`) at `0a`
    x_cur: list[torch.Tensor] = []
    per_cur: list[torch.Tensor] = []
    nat_merges_cache: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    x_cur_c: list[torch.Tensor] = []
    per_cur_c: list[torch.Tensor] = []
    nat_merges_c: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    x_cur_bg: list[torch.Tensor] = []
    per_cur_bg: list[torch.Tensor] = []
    nat_merges_bg: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    with torch.no_grad():
        for m_idx, mid in enumerate(member_ids):
            nat_in, nat_out = load_member_merges(mid)
            nat_merges_cache[mid] = (nat_in, nat_out)
            inp0_dev = torch.from_numpy(np.array(nat_in[0], dtype=np.float32, copy=True)).to(dev)
            per_cur.append(model.per_layer_input(inp0_dev, tokens_by_m[m_idx]).detach().cpu())
            x_cur.append(torch.from_numpy(np.array(nat_out[0], dtype=np.float32, copy=True)))
            del inp0_dev
        if use_clean:
            assert load_clean_merges is not None
            for c_idx, cid in enumerate(clean_ids):
                nat_in_c, nat_out_c = load_clean_merges(cid)
                nat_merges_c[cid] = (nat_in_c, nat_out_c)
                inp0_c = torch.from_numpy(np.array(nat_in_c[0], dtype=np.float32, copy=True)).to(dev)
                per_cur_c.append(model.per_layer_input(inp0_c, clean_tokens[c_idx]).detach().cpu())
                x_cur_c.append(torch.from_numpy(np.array(nat_out_c[0], dtype=np.float32, copy=True)))
                del inp0_c
        if use_bg:
            assert load_bg_merges is not None
            for b_idx, bid in enumerate(bg_ids):
                nat_in_b, nat_out_b = load_bg_merges(bid)
                nat_merges_bg[bid] = (nat_in_b, nat_out_b)
                inp0_b = torch.from_numpy(np.array(nat_in_b[0], dtype=np.float32, copy=True)).to(dev)
                per_cur_bg.append(model.per_layer_input(inp0_b, bg_tokens[b_idx]).detach().cpu())
                x_cur_bg.append(torch.from_numpy(np.array(nat_out_b[0], dtype=np.float32, copy=True)))
                del inp0_b

    x_kar, per_kar, kv_kar, _ = _init_pure_pytorch_stream_at_0a(model, kar_tokens) if use_kar else ([], [], [], [])
    x_sym, per_sym, kv_sym, _ = _init_pure_pytorch_stream_at_0a(model, sym_tokens) if use_sym else ([], [], [], [])

    def _get_nat_layer_generic(cache: Mapping[str, tuple[list[np.ndarray], list[np.ndarray]]], mid: str, layer: int):
        nat_in, nat_out = cache[mid]
        i = 3 * layer
        return (
            torch.from_numpy(np.array(nat_in[i], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i + 1], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i + 2], dtype=np.float32, copy=True)),
        )

    base_kv_cache: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(n_wrong)]
    live_kv_cache: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(n_wrong)]
    base_kv_cache_c: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(n_clean)]
    live_kv_cache_c: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(n_clean)]
    base_kv_cache_bg: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(n_bg)]
    live_kv_cache_bg: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(n_bg)]

    build_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    if build_jsonl_path.exists():
        build_jsonl_path.unlink()

    blocks_written = 0
    total_tensors_changed = 0
    total_changed_values = 0
    max_ef_err = 0.0
    block_records: list[dict[str, Any]] = []
    windowed_moves: list[float] = []
    global_moves: list[float] = []
    betas_seen: list[float] = []
    bg_betas_seen: list[float] = []
    dz_restoring_blocks = 0

    def _emit_row(pos_i: int, mat_name: str, row: dict[str, Any]) -> None:
        with build_jsonl_path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(row) + '\n')
            fh.flush()
        block_records.append(row)
        if on_block_done is not None:
            on_block_done(pos_i, mat_name, row)

    def _load_block_donors(layer_i: int, kind_i: str, blk_targets: Sequence[lhp.LayerwiseBlockTarget]) -> tuple[torch.Tensor, torch.Tensor]:
        assert stock_baseline_dir is not None
        o_ts_mm = np.memmap(stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32', dtype='<f4', mode='r', shape=(steps_total + q_total, width))
        o_ls_mm = np.memmap(stock_baseline_dir / f'gain-{kind_i}-{layer_i}.f32', dtype='<f4', mode='r', shape=(steps_total + q_total,))
        d_rows = np.concatenate([bt.donor_global_rows for bt in blk_targets], axis=0)
        d_turns = torch.from_numpy(np.asarray(o_ts_mm[d_rows], dtype=np.float32)).to(dev)
        d_gains = torch.from_numpy(np.asarray(o_ls_mm[d_rows], dtype=np.float32)).to(dev)
        del o_ts_mm, o_ls_mm
        return d_turns, d_gains

    for pos_i, layer_i, kind_i in order:
        mat_name = f'{layer_i}{"a" if kind_i == "attention" else "f"}'

        if pos_i == 0:
            if 0 in (model.keys_from - 2, model.keys_from - 1):
                with torch.no_grad():
                    for mi, mid in enumerate(member_ids):
                        nat_in0, _, _, _ = _get_nat_layer_generic(nat_merges_cache, mid, 0)
                        k0, v0 = model.keys(0, nat_in0.to(dev), len(tokens_by_m[mi]))
                        kv0 = (k0.detach().cpu(), v0.detach().cpu())
                        base_kv_cache[mi][0] = kv0
                        live_kv_cache[mi][0] = kv0
                    for ci, cid in enumerate(clean_ids):
                        nat_in0c, _, _, _ = _get_nat_layer_generic(nat_merges_c, cid, 0)
                        k0c, v0c = model.keys(0, nat_in0c.to(dev), len(clean_tokens[ci]))
                        kv0c = (k0c.detach().cpu(), v0c.detach().cpu())
                        base_kv_cache_c[ci][0] = kv0c
                        live_kv_cache_c[ci][0] = kv0c
                    for bi, bid in enumerate(bg_ids):
                        nat_in0b, _, _, _ = _get_nat_layer_generic(nat_merges_bg, bid, 0)
                        k0b, v0b = model.keys(0, nat_in0b.to(dev), len(bg_tokens[bi]))
                        kv0b = (k0b.detach().cpu(), v0b.detach().cpu())
                        base_kv_cache_bg[bi][0] = kv0b
                        live_kv_cache_bg[bi][0] = kv0b
            _emit_row(0, '0a', dict(
                pass_idx=pass_idx, position=0, layer=0, kind='attention', matrix='0a', written=False,
                path_gap_rms=0.0, pre_path_wrong_proj=0.0, post_path_wrong_proj=0.0,
                post_path_sq_closed_pct=0.0, post_path_orth_rms=0.0, post_path_corr_proj=1.0,
                post_corr_drift_rms=0.0, post_bg_drift_rms=0.0, dw_over_w_pct=0.0,
                changed_values=0, tensors_in_block=0, note='control_c1_0a_untouched',
            ))
            continue

        blk_targets = list(targets_by_pos.get(pos_i, ()))
        blk_tensors = lhp.block_participating_tensors(model, layer_i, kind_i, tensor_scope='core69_output_only')
        assert len(blk_tensors) == 1
        weight_name = blk_tensors[0]
        is_ffn = kind_i in ('ffn', 'feedforward')
        norm_weight = model.w(f'blk.{layer_i}.{"post_ffw_norm" if is_ffn else "post_attention_norm"}.weight').detach()

        target_by_mi = {idx_by_mid[bt.member_id]: bt for bt in blk_targets}
        rad = radii_by_pos[pos_i]
        spread_t_c = max(float(rad.spread_t), 1e-12)
        spread_l_c = max(float(rad.spread_l), 1e-12)
        stock_kar_blk = stock_kar_by_pos[pos_i]
        stock_sym_blk = stock_sym_by_pos[pos_i]

        # Precompute upstream native/PyTorch bases for attention if `not is_ffn`
        prev_l = layer_i - 1
        is_kv_producer = (not is_ffn) and (layer_i < model.keys_from)
        nat_p_out_w: list[torch.Tensor] = []
        comp_p_w: list[torch.Tensor] = []
        exit_prev_w: list[torch.Tensor] = []
        nat_in_a_w: list[torch.Tensor] = []
        nat_out_a_w: list[torch.Tensor] = []
        comp_a_w: list[torch.Tensor] = []

        nat_p_out_c: list[torch.Tensor] = []
        comp_p_c: list[torch.Tensor] = []
        exit_prev_c: list[torch.Tensor] = []
        nat_in_a_c: list[torch.Tensor] = []
        nat_out_a_c: list[torch.Tensor] = []
        comp_a_c: list[torch.Tensor] = []

        nat_p_out_bg: list[torch.Tensor] = []
        comp_p_bg: list[torch.Tensor] = []
        exit_prev_bg: list[torch.Tensor] = []
        nat_in_a_bg: list[torch.Tensor] = []
        nat_out_a_bg: list[torch.Tensor] = []
        comp_a_bg: list[torch.Tensor] = []

        kar_x_l_cpu: list[torch.Tensor] = []
        sym_x_l_cpu: list[torch.Tensor] = []

        if not is_ffn:
            with torch.no_grad():
                w_scale_prev = model.w(f'blk.{prev_l}.layer_output_scale.weight')
                for lists_out, n_seq, ids_seq, cache_seq, per_seq, toks_seq, bkv_seq in (
                    ((nat_p_out_w, comp_p_w, exit_prev_w, nat_in_a_w, nat_out_a_w, comp_a_w), n_wrong, member_ids, nat_merges_cache, per_cur, tokens_by_m, base_kv_cache),
                    ((nat_p_out_c, comp_p_c, exit_prev_c, nat_in_a_c, nat_out_a_c, comp_a_c), n_clean, clean_ids, nat_merges_c, per_cur_c, clean_tokens, base_kv_cache_c),
                    ((nat_p_out_bg, comp_p_bg, exit_prev_bg, nat_in_a_bg, nat_out_a_bg, comp_a_bg), n_bg, bg_ids, nat_merges_bg, per_cur_bg, bg_tokens, base_kv_cache_bg),
                ):
                    np_l, cp_l, ep_l, nia_l, noa_l, ca_l = lists_out
                    for idx_s in range(n_seq):
                        _, _, nat_f_p, nat_p_p = _get_nat_layer_generic(cache_seq, ids_seq[idx_s], prev_l)
                        nat_in_a, nat_out_a, _, _ = _get_nat_layer_generic(cache_seq, ids_seq[idx_s], layer_i)
                        nf_dev = nat_f_p.to(dev)
                        np_dev = nat_p_p.to(dev)
                        pl_dev = per_seq[idx_s][:, prev_l, :].to(dev)
                        comp_p = (nf_dev + model.third(prev_l, nf_dev, pl_dev)).detach()
                        exit_p = (np_dev * w_scale_prev).detach()
                        na_in_dev = nat_in_a.to(dev)
                        slen = len(toks_seq[idx_s])
                        if is_kv_producer:
                            kb, vb = model.keys(layer_i, na_in_dev, slen)
                            if layer_i in (model.keys_from - 2, model.keys_from - 1):
                                bkv_seq[idx_s][layer_i] = (kb.detach().cpu(), vb.detach().cpu())
                        else:
                            k_c, v_c = bkv_seq[idx_s][model.keys_of(layer_i)]
                            kb, vb = k_c.to(dev), v_c.to(dev)
                        comp_a = (na_in_dev + model.attention(layer_i, na_in_dev, slen, kb, vb)).detach()
                        np_l.append(nat_p_p)
                        cp_l.append(comp_p.cpu())
                        ep_l.append(exit_p.cpu())
                        nia_l.append(nat_in_a)
                        noa_l.append(nat_out_a)
                        ca_l.append(comp_a.cpu())
                        del nf_dev, np_dev, pl_dev, comp_p, exit_p, na_in_dev, kb, vb, comp_a

                # Advance pure-PyTorch `kar` and `sym` streams across `third(prev_l)` + `layer_output_scale(prev_l)`
                if use_kar:
                    for si, b_prev_cpu in enumerate(x_kar):
                        b_prev = b_prev_cpu.to(dev)
                        p_prev = per_kar[si][:, prev_l, :].to(dev)
                        x_l = ((b_prev + model.third(prev_l, b_prev, p_prev)) * w_scale_prev).detach()
                        if is_kv_producer:
                            kl, vl = model.keys(layer_i, x_l, len(kar_tokens[si]))
                            if layer_i in (model.keys_from - 2, model.keys_from - 1):
                                kv_kar[si][layer_i] = (kl.detach().cpu(), vl.detach().cpu())
                            del kl, vl
                        kar_x_l_cpu.append(x_l.cpu())
                        del b_prev, p_prev, x_l
                if use_sym:
                    for si, b_prev_cpu in enumerate(x_sym):
                        b_prev = b_prev_cpu.to(dev)
                        p_prev = per_sym[si][:, prev_l, :].to(dev)
                        x_l = ((b_prev + model.third(prev_l, b_prev, p_prev)) * w_scale_prev).detach()
                        if is_kv_producer:
                            kl, vl = model.keys(layer_i, x_l, len(sym_tokens[si]))
                            if layer_i in (model.keys_from - 2, model.keys_from - 1):
                                kv_sym[si][layer_i] = (kl.detach().cpu(), vl.detach().cpu())
                            del kl, vl
                        sym_x_l_cpu.append(x_l.cpu())
                        del b_prev, p_prev, x_l

        def _precache_native_sub(
            x_m: torch.Tensor,
            per_m: torch.Tensor,
            pos_cpu: torch.Tensor,
            seq_len: int,
            *,
            nat_a_m: torch.Tensor | None = None,
            nat_f_m: torch.Tensor | None = None,
            nat_p_m: torch.Tensor | None = None,
            comp_p_m: torch.Tensor | None = None,
            exit_p_m: torch.Tensor | None = None,
            nat_in_a_m: torch.Tensor | None = None,
            nat_out_a_m: torch.Tensor | None = None,
            comp_a_m: torch.Tensor | None = None,
            kv_m: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Return `(inc_sub, pre_linear_sub, base_offset_sub)` on `dev` (0-ULP `core69_output_only`)."""
            pos_dev = pos_cpu.to(dev)
            if is_ffn:
                assert nat_a_m is not None and nat_f_m is not None
                a_sub = x_m.index_select(0, pos_cpu).to(dev).detach()
                na_sub = nat_a_m.index_select(0, pos_cpu).to(dev)
                nf_sub = nat_f_m.index_select(0, pos_cpu).to(dev)
                comp_f = (na_sub + model.feed_forward(layer_i, na_sub)).detach()
                act_sub = lhp._ffn_pre_down(model, layer_i, a_sub).detach()
                boff = (nf_sub + a_sub - comp_f).detach()
                return a_sub, act_sub, boff
            assert (
                nat_p_m is not None and comp_p_m is not None and exit_p_m is not None
                and nat_in_a_m is not None and nat_out_a_m is not None and comp_a_m is not None and kv_m is not None
            )
            s_w0 = model.w(f'blk.{prev_l}.layer_output_scale.weight')
            if is_kv_producer:
                b_prev = x_m.to(dev)
                p_prev = per_m[:, prev_l, :].to(dev)
                c_prev = nat_p_m.to(dev) + (b_prev + model.third(prev_l, b_prev, p_prev) - comp_p_m.to(dev))
                x_l = nat_in_a_m.to(dev) + (c_prev * s_w0 - exit_p_m.to(dev))
                kl, vl = model.keys(layer_i, x_l, seq_len)
                x_sub = x_l.index_select(0, pos_dev).detach()
                no_sub = nat_out_a_m.to(dev).index_select(0, pos_dev)
                ca_sub = comp_a_m.to(dev).index_select(0, pos_dev)
            else:
                b_sub = x_m.index_select(0, pos_cpu).to(dev)
                p_sub = per_m[:, prev_l, :].index_select(0, pos_cpu).to(dev)
                c_sub = nat_p_m.index_select(0, pos_cpu).to(dev) + (
                    b_sub + model.third(prev_l, b_sub, p_sub) - comp_p_m.index_select(0, pos_cpu).to(dev)
                )
                x_sub = (nat_in_a_m.index_select(0, pos_cpu).to(dev) + (
                    c_sub * s_w0 - exit_p_m.index_select(0, pos_cpu).to(dev)
                )).detach()
                k_c, v_c = kv_m[model.keys_of(layer_i)]
                kl, vl = k_c.to(dev), v_c.to(dev)
                no_sub = nat_out_a_m.index_select(0, pos_cpu).to(dev)
                ca_sub = comp_a_m.index_select(0, pos_cpu).to(dev)
            mx_sub = lhp._attn_pre_output_at_positions(model, layer_i, x_sub, pos_dev, seq_len, kl, vl).detach()
            boff_a = (no_sub + x_sub - ca_sub).detach()
            return x_sub, mx_sub, boff_a

        # Precache pure-PyTorch `kar` (`135` endpoints) and `sym` (`23 * 3 = 69` endpoints) once on GPU!
        kar_inc_cat: torch.Tensor | None = None
        kar_act_cat: torch.Tensor | None = None
        if use_kar:
            with torch.no_grad():
                inc_k_l: list[torch.Tensor] = []
                act_k_l: list[torch.Tensor] = []
                for si in range(len(kar_seqs)):
                    ep = kar_endpoints[si]
                    pos_ep = torch.tensor([ep], dtype=torch.long, device=dev)
                    if is_ffn:
                        inc_s = x_kar[si][ep:ep + 1].to(dev).detach()
                        act_s = lhp._ffn_pre_down(model, layer_i, inc_s).detach()
                    else:
                        x_l_dev = kar_x_l_cpu[si].to(dev)
                        slen = len(kar_tokens[si])
                        if is_kv_producer:
                            kl, vl = model.keys(layer_i, x_l_dev, slen)
                        else:
                            kc, vc = kv_kar[si][model.keys_of(layer_i)]
                            kl, vl = kc.to(dev), vc.to(dev)
                        inc_s = x_l_dev.index_select(0, pos_ep).detach()
                        act_s = lhp._attn_pre_output_at_positions(model, layer_i, inc_s, pos_ep, slen, kl, vl).detach()
                        del x_l_dev, kl, vl
                    inc_k_l.append(inc_s)
                    act_k_l.append(act_s)
                kar_inc_cat = torch.cat(inc_k_l, dim=0)  # (135, D)
                kar_act_cat = torch.cat(act_k_l, dim=0)  # (135, H_in)

        sym_inc_cat: torch.Tensor | None = None
        sym_act_cat: torch.Tensor | None = None
        if use_sym:
            with torch.no_grad():
                inc_s_l: list[torch.Tensor] = []
                act_s_l: list[torch.Tensor] = []
                for si in range(len(sym_ordered)):
                    p_cpu = sym_probes[si]
                    p_dev = p_cpu.to(dev)
                    if is_ffn:
                        inc_s = x_sym[si].index_select(0, p_cpu).to(dev).detach()
                        act_s = lhp._ffn_pre_down(model, layer_i, inc_s).detach()
                    else:
                        x_l_dev = sym_x_l_cpu[si].to(dev)
                        slen = len(sym_tokens[si])
                        if is_kv_producer:
                            kl, vl = model.keys(layer_i, x_l_dev, slen)
                        else:
                            kc, vc = kv_sym[si][model.keys_of(layer_i)]
                            kl, vl = kc.to(dev), vc.to(dev)
                        inc_s = x_l_dev.index_select(0, p_dev).detach()
                        act_s = lhp._attn_pre_output_at_positions(model, layer_i, inc_s, p_dev, slen, kl, vl).detach()
                        del x_l_dev, kl, vl
                    inc_s_l.append(inc_s)  # (3, D)
                    act_s_l.append(act_s)  # (3, H_in)
                sym_inc_cat = torch.cat(inc_s_l, dim=0)  # (3 * N_sym, D)
                sym_act_cat = torch.cat(act_s_l, dim=0)  # (3 * N_sym, H_in)

        # Pre- cache Stock K/A/R targets on `dev` for this block
        kar_diff_t_stock_dev = torch.stack([st.diff_turns for st in stock_kar_blk], dim=0).to(dev) if use_kar else None  # (15, 6, D)
        kar_diff_l_stock_dev = torch.stack([st.diff_gains for st in stock_kar_blk], dim=0).to(dev) if use_kar else None  # (15, 6)
        kar_k00_t_stock_dev = torch.stack([st.k00_turn for st in stock_kar_blk], dim=0).to(dev) if use_kar else None     # (15, D)
        kar_k00_l_stock_dev = torch.tensor([st.k00_gain for st in stock_kar_blk], dtype=torch.float32, device=dev) if use_kar else None

        kar_hi_idx_by_tmpl: list[torch.Tensor] = []
        kar_lo_idx_by_tmpl: list[torch.Tensor] = []
        kar_00k_idx_by_tmpl: list[int] = []
        if use_kar:
            for tmpl in kar_templates:
                smap = tmpl['sequences']
                kar_hi_idx_by_tmpl.append(torch.tensor([seq_idx_by_id[str(smap[kh])] for kh, _ in KAR_DIFF_SPECS], dtype=torch.long, device=dev))
                kar_lo_idx_by_tmpl.append(torch.tensor([seq_idx_by_id[str(smap[kl])] for _, kl in KAR_DIFF_SPECS], dtype=torch.long, device=dev))
                kar_00k_idx_by_tmpl.append(seq_idx_by_id[str(smap['00_K'])])

        def _measure_kar_crosstalk_rms(override: Mapping[str, torch.Tensor] | None) -> float:
            """Measure edit-induced `K/A/R` cross-talk RMS across the 4 invariance relations (`drop->K, rise->K, drop->R, rise->A`)."""
            if not use_kar or kar_inc_cat is None or kar_act_cat is None or kar_diff_t_stock_dev is None:
                return 0.0
            with torch.no_grad():
                w_mat = model.w(weight_name, override)
                mrg_all = kar_inc_cat + rms_norm(F.linear(kar_act_cat, w_mat), norm_weight, model.norm_eps)
                t_all, _ = _merge_io_turn_gain(kar_inc_cat, mrg_all)
                sq_sum = 0.0
                cnt = 0
                for ti in range(n_kar_tmpls):
                    dt_cur = t_all.index_select(0, kar_hi_idx_by_tmpl[ti]) - t_all.index_select(0, kar_lo_idx_by_tmpl[ti])
                    # Indices 0..3 are the 4 orthogonal cross-talk channels (`drop->K`, `rise->K`, `drop->R`, `rise->A`)
                    err4 = dt_cur[:4] - kar_diff_t_stock_dev[ti, :4]
                    sq_sum += float(err4.double().square().sum().item())
                    cnt += 4
                return math.sqrt(sq_sum / max(float(cnt), 1.0))

        def _prepare_joint_wrong_and_star_eval(
            t_items: Sequence[lhp.LayerwiseBlockTarget],
            rad_item: lhp.LayerwiseManifoldRadii,
            kar_scope_vids: Sequence[int],
            sym_w_scope_vids: Sequence[int],
            sym_donor_t: Mapping[str, torch.Tensor],
            sym_donor_g: Mapping[str, torch.Tensor],
            sym_sp_t: float,
            sym_sp_g: float,
            sym_emerge_gamma: float,
        ) -> tuple[
            Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
            list[int],
            list[torch.Tensor],
            dict[str, float],
        ]:
            w_0 = model.w(weight_name)
            precache_w: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            pt_list: list[torch.Tensor] = []
            pl_list: list[torch.Tensor] = []
            raw_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            with torch.no_grad():
                for bt in t_items:
                    mi = idx_by_mid[bt.member_id]
                    if is_ffn:
                        _, nat_a, nat_f, _ = _get_nat_layer_generic(nat_merges_cache, member_ids[mi], layer_i)
                        inc_s, act_s, boff_s = _precache_native_sub(
                            x_cur[mi], per_cur[mi], bt.seq_positions, len(tokens_by_m[mi]),
                            nat_a_m=nat_a, nat_f_m=nat_f,
                        )
                    else:
                        inc_s, act_s, boff_s = _precache_native_sub(
                            x_cur[mi], per_cur[mi], bt.seq_positions, len(tokens_by_m[mi]),
                            nat_p_m=nat_p_out_w[mi], comp_p_m=comp_p_w[mi], exit_p_m=exit_prev_w[mi],
                            nat_in_a_m=nat_in_a_w[mi], nat_out_a_m=nat_out_a_w[mi], comp_a_m=comp_a_w[mi],
                            kv_m=live_kv_cache[mi],
                        )
                    mrg_s = boff_s + rms_norm(F.linear(act_s, w_0), norm_weight, model.norm_eps)
                    t_pre, l_pre = _merge_io_turn_gain(inc_s, mrg_s)
                    raw_cache.append((inc_s, act_s, boff_s))
                    pt_list.append(t_pre.detach())
                    pl_list.append(l_pre.detach())

            tdiag_local: dict[str, float] = {}
            if t_items:
                d_turns_dev, d_gains_dev = _load_block_donors(layer_i, kind_i, t_items)
                sizes_w = [int(t.shape[0]) for t in pt_list]
                t_tube_cat, l_tube_cat, tdiag_local = lhp.compute_manifold_tube_targets(
                    torch.cat(pt_list, dim=0),
                    torch.cat(pl_list, dim=0),
                    d_turns_dev,
                    d_gains_dev,
                    rad_item.r_hull_turn,
                    rad_item.r_hull_gain,
                    hull_iters=hull_iters,
                )
                del d_turns_dev, d_gains_dev
                tt_k = list(torch.split(t_tube_cat, sizes_w, dim=0))
                tl_k = list(torch.split(l_tube_cat, sizes_w, dim=0))
                for k_i, bt in enumerate(t_items):
                    mi = idx_by_mid[bt.member_id]
                    inc_s, act_s, boff_s = raw_cache[k_i]
                    precache_w[mi] = (
                        inc_s, act_s, boff_s,
                        bt.sqrt_wt_turn.to(dev), bt.sqrt_wt_gain.to(dev),
                        tt_k[k_i], tl_k[k_i],
                    )

            sp_t_loc = max(float(rad_item.spread_t), 1e-12)
            sp_l_loc = max(float(rad_item.spread_l), 1e-12)
            n_kar_scope = max(len(kar_scope_vids), 1)
            # Natural variance weights for K/A/R stars (`gamma_kar`, NO `1 / tr_s` inverse-leverage division!):
            # 7 relations per template; differences have variance `2 * S_k`, `00_K` level has variance `1 * S_k`.
            om_kar_rel = float(gamma_kar) / float(7 * n_kar_scope)
            swt_kar_diff = math.sqrt(om_kar_rel / (2.0 * sp_t_loc))
            swl_kar_diff = math.sqrt(om_kar_rel / (2.0 * sp_l_loc))
            swt_kar_lvl = math.sqrt(om_kar_rel / sp_t_loc)
            swl_kar_lvl = math.sqrt(om_kar_rel / sp_l_loc)

            eff_sym_vids = list(sym_w_scope_vids) if float(sym_emerge_gamma) > 0.0 else []
            n_sym_scope = max(len(eff_sym_vids), 1)
            sp_sym_t_eff = max(float(sym_sp_t), 2.0 * sp_t_loc)
            sp_sym_l_eff = max(float(sym_sp_g), 2.0 * sp_l_loc)
            om_sym_rel = (float(gamma_sym) * float(sym_emerge_gamma)) / float(2 * n_sym_scope)
            swt_sym = math.sqrt(om_sym_rel / sp_sym_t_eff)
            swl_sym = math.sqrt(om_sym_rel / sp_sym_l_eff)

            sym_w_donor_t = [
                sym_donor_t[str(sym_wrong_meta[wi]['domain'])].to(dev)
                for wi in range(n_sym_w)
            ] if use_sym else []
            sym_w_donor_g = [
                sym_donor_g[str(sym_wrong_meta[wi]['domain'])].to(dev)
                for wi in range(n_sym_w)
            ] if use_sym else []

            m_idxs = [idx_by_mid[bt.member_id] for bt in t_items] + list(kar_scope_vids) + eff_sym_vids

            def _eval_joint(
                override: Mapping[str, torch.Tensor] | None,
                subset: Sequence[int],
            ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
                w_mat = model.w(weight_name, override)
                chunks_out: list[torch.Tensor] = []
                turns_out: list[torch.Tensor] = []

                w_sub = [idx for idx in subset if idx < KAR_IDX_OFFSET]
                k_sub = [idx - KAR_IDX_OFFSET for idx in subset if KAR_IDX_OFFSET <= idx < SYM_IDX_OFFSET]
                s_sub = [idx - SYM_IDX_OFFSET for idx in subset if idx >= SYM_IDX_OFFSET]

                for mi in w_sub:
                    inc_s, act_s, boff_s, swt_s, swl_s, tt_s, tl_s = precache_w[mi]
                    mrg_s = boff_s + rms_norm(F.linear(act_s, w_mat), norm_weight, model.norm_eps)
                    t_s, l_s = _merge_io_turn_gain(inc_s, mrg_s)
                    chunks_out.append((t_s - tt_s) * swt_s)
                    chunks_out.append((l_s - tl_s) * swl_s)
                    turns_out.append(t_s)

                if k_sub and kar_inc_cat is not None and kar_act_cat is not None:
                    assert (
                        kar_diff_t_stock_dev is not None and kar_diff_l_stock_dev is not None
                        and kar_k00_t_stock_dev is not None and kar_k00_l_stock_dev is not None
                    )
                    mrg_k = kar_inc_cat + rms_norm(F.linear(kar_act_cat, w_mat), norm_weight, model.norm_eps)
                    t_k, l_k = _merge_io_turn_gain(kar_inc_cat, mrg_k)
                    for ti in k_sub:
                        hi_i = kar_hi_idx_by_tmpl[ti]
                        lo_i = kar_lo_idx_by_tmpl[ti]
                        i00k = kar_00k_idx_by_tmpl[ti]
                        dt_cur = t_k.index_select(0, hi_i) - t_k.index_select(0, lo_i)
                        dl_cur = l_k.index_select(0, hi_i) - l_k.index_select(0, lo_i)
                        chunks_out.append((dt_cur - kar_diff_t_stock_dev[ti]) * swt_kar_diff)
                        chunks_out.append((dl_cur - kar_diff_l_stock_dev[ti]) * swl_kar_diff)
                        chunks_out.append((t_k[i00k:i00k + 1] - kar_k00_t_stock_dev[ti:ti + 1]) * swt_kar_lvl)
                        chunks_out.append((l_k[i00k:i00k + 1] - kar_k00_l_stock_dev[ti:ti + 1]) * swl_kar_lvl)

                if s_sub and sym_inc_cat is not None and sym_act_cat is not None:
                    off_w = 3 * n_sym_c
                    inc_w = sym_inc_cat[off_w:]
                    act_w = sym_act_cat[off_w:]
                    mrg_sw = inc_w + rms_norm(F.linear(act_w, w_mat), norm_weight, model.norm_eps)
                    t_sw, l_sw = _merge_io_turn_gain(inc_w, mrg_sw)
                    for wi in s_sub:
                        base_r = 3 * wi
                        dt_sw = torch.stack([t_sw[base_r + 1] - t_sw[base_r], t_sw[base_r + 2] - t_sw[base_r]], dim=0)
                        dl_sw = torch.stack([l_sw[base_r + 1] - l_sw[base_r], l_sw[base_r + 2] - l_sw[base_r]], dim=0)
                        chunks_out.append((dt_sw - sym_w_donor_t[wi]) * swt_sym)
                        chunks_out.append((dl_sw - sym_w_donor_g[wi]) * swl_sym)

                return chunks_out, turns_out

            return _eval_joint, m_idxs, pt_list, tdiag_local

        eval_joint_full, joint_m_indices, pre_turns_w, tube_diag = _prepare_joint_wrong_and_star_eval(
            blk_targets, rad, kar_all_vids, sym_w_all_vids,
            stock_sym_blk.donor_turn_full, stock_sym_blk.donor_gain_full,
            stock_sym_blk.spread_sym_turn_full, stock_sym_blk.spread_sym_gain_full,
            stock_sym_blk.emerge_gamma_full,
        )
        pre_metrics = lhp._measure_block_path_metrics(pre_turns_w, blk_targets)
        kar_ct_before = _measure_kar_crosstalk_rms(None)

        skip_w_only = (not blk_targets) or (bool(tube_diag) and tube_diag.get('tube_active_any_frac', 1.0) == 0.0)
        sym_any_active = use_sym and (
            stock_sym_blk.emerge_gamma_full > 0.0
            or stock_sym_blk.emerge_gamma_f0 > 0.0
            or stock_sym_blk.emerge_gamma_f1 > 0.0
        )
        skip_block = skip_w_only and (not use_kar) and (not sym_any_active)

        # Clean-Fisher + Stock anchor setup (`Clean-60-v2` clean + clean Symbolic Half-0 operational diffs)
        clean_precache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]] = {}
        sym_c_base_dt: list[torch.Tensor] = []
        sym_c_base_dg: list[torch.Tensor] = []
        sym_c_stock_dt_dev = stock_sym_blk.clean_diff_turns.to(dev) if use_sym else None
        sym_c_stock_dg_dev = stock_sym_blk.clean_diff_gains.to(dev) if use_sym else None
        swt_sym_c = 0.0
        swl_sym_c = 0.0

        eval_clean_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
        if use_clean and not skip_block:
            n_clean_tot = n_clean + (n_sym_c if use_sym else 0)
            with torch.no_grad():
                w_0 = model.w(weight_name)
                for ci in range(n_clean):
                    pos_c = clean_resp_pos[ci]
                    if is_ffn:
                        _, nat_ac, nat_fc, _ = _get_nat_layer_generic(nat_merges_c, clean_ids[ci], layer_i)
                        inc_c, act_c, boff_c = _precache_native_sub(
                            x_cur_c[ci], per_cur_c[ci], pos_c, len(clean_tokens[ci]),
                            nat_a_m=nat_ac, nat_f_m=nat_fc,
                        )
                    else:
                        inc_c, act_c, boff_c = _precache_native_sub(
                            x_cur_c[ci], per_cur_c[ci], pos_c, len(clean_tokens[ci]),
                            nat_p_m=nat_p_out_c[ci], comp_p_m=comp_p_c[ci], exit_p_m=exit_prev_c[ci],
                            nat_in_a_m=nat_in_a_c[ci], nat_out_a_m=nat_out_a_c[ci], comp_a_m=comp_a_c[ci],
                            kv_m=live_kv_cache_c[ci],
                        )
                    mrg_c = boff_c + rms_norm(F.linear(act_c, w_0), norm_weight, model.norm_eps)
                    bt_c, bl_c = _merge_io_turn_gain(inc_c, mrg_c)
                    om_c = 1.0 / float(n_clean_tot * max(int(pos_c.numel()), 1))
                    swt_c = math.sqrt(om_c / spread_t_c)
                    swl_c = math.sqrt(om_c / spread_l_c)
                    clean_precache[ci] = (inc_c, act_c, boff_c, bt_c.detach(), bl_c.detach(), swt_c, swl_c)

                if use_sym and sym_inc_cat is not None and sym_act_cat is not None:
                    inc_sc = sym_inc_cat[:3 * n_sym_c]
                    act_sc = sym_act_cat[:3 * n_sym_c]
                    mrg_sc = inc_sc + rms_norm(F.linear(act_sc, w_0), norm_weight, model.norm_eps)
                    t_sc, l_sc = _merge_io_turn_gain(inc_sc, mrg_sc)
                    for sci in range(n_sym_c):
                        br = 3 * sci
                        sym_c_base_dt.append(torch.stack([t_sc[br + 1] - t_sc[br], t_sc[br + 2] - t_sc[br]], dim=0).detach())
                        sym_c_base_dg.append(torch.stack([l_sc[br + 1] - l_sc[br], l_sc[br + 2] - l_sc[br]], dim=0).detach())
                    om_sc = 1.0 / float(n_clean_tot * 2)
                    sp_sc_t = max(float(stock_sym_blk.spread_sym_turn_full), 2.0 * spread_t_c)
                    sp_sc_l = max(float(stock_sym_blk.spread_sym_gain_full), 2.0 * spread_l_c)
                    swt_sym_c = math.sqrt(om_sc / sp_sc_t)
                    swl_sym_c = math.sqrt(om_sc / sp_sc_l)

            def _eval_clean_base(override: Mapping[str, torch.Tensor] | None, c_sub: Sequence[int]) -> list[torch.Tensor]:
                w_mat = model.w(weight_name, override)
                out_ch: list[torch.Tensor] = []
                p_sub = [ci for ci in c_sub if ci < sym_c_offset]
                s_c_sub = [ci - sym_c_offset for ci in c_sub if ci >= sym_c_offset]
                for ci in p_sub:
                    inc_c, act_c, boff_c, bt_c, bl_c, swt_c, swl_c = clean_precache[ci]
                    mrg_c = boff_c + rms_norm(F.linear(act_c, w_mat), norm_weight, model.norm_eps)
                    tc, lc = _merge_io_turn_gain(inc_c, mrg_c)
                    out_ch.append((tc - bt_c) * swt_c)
                    out_ch.append((lc - bl_c) * swl_c)
                if s_c_sub and sym_inc_cat is not None and sym_act_cat is not None:
                    inc_sc = sym_inc_cat[:3 * n_sym_c]
                    act_sc = sym_act_cat[:3 * n_sym_c]
                    mrg_sc = inc_sc + rms_norm(F.linear(act_sc, w_mat), norm_weight, model.norm_eps)
                    t_sc, l_sc = _merge_io_turn_gain(inc_sc, mrg_sc)
                    for sci in s_c_sub:
                        br = 3 * sci
                        dt_sc = torch.stack([t_sc[br + 1] - t_sc[br], t_sc[br + 2] - t_sc[br]], dim=0)
                        dl_sc = torch.stack([l_sc[br + 1] - l_sc[br], l_sc[br + 2] - l_sc[br]], dim=0)
                        out_ch.append((dt_sc - sym_c_base_dt[sci]) * swt_sym_c)
                        out_ch.append((dl_sc - sym_c_base_dg[sci]) * swl_sym_c)
                return out_ch

            eval_clean_fn = _eval_clean_base

        eval_clean_dz_full: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
        eval_clean_dz_f0: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
        eval_clean_dz_f1: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
        clean_dz_active_frac = 0.0
        if use_stock_dz and eval_clean_fn is not None:
            assert dz_radii_by_pos is not None
            stock_c_blk = _load_stock_clean_block(layer_i, kind_i)
            dz_full_c = dz_radii_by_pos[pos_i]
            with torch.no_grad():
                tot_c_s = 0
                act_c_s = 0
                for ci in range(n_clean):
                    bt_cur_c, bl_cur_c = clean_precache[ci][3], clean_precache[ci][4]
                    st_tc, st_lc = stock_c_blk[ci]
                    out_t_c = ((bt_cur_c - st_tc).norm(dim=-1) > dz_full_c.r_dz_clean_turn)
                    out_l_c = ((bl_cur_c - st_lc).abs() > dz_full_c.r_dz_clean_gain)
                    tot_c_s += int(bt_cur_c.shape[0])
                    act_c_s += int((out_t_c | out_l_c).sum().item())
                if tot_c_s > 0:
                    clean_dz_active_frac = round(act_c_s / float(tot_c_s), 4)

            def _make_clean_dz(dz_r: lhp.StockDeadZoneRadii) -> Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]]:
                rt_c = dz_r.r_dz_clean_turn
                rl_c = dz_r.r_dz_clean_gain

                def _fn(override: Mapping[str, torch.Tensor] | None, c_sub: Sequence[int]) -> list[torch.Tensor]:
                    w_mat = model.w(weight_name, override)
                    out_ch: list[torch.Tensor] = []
                    p_sub = [ci for ci in c_sub if ci < sym_c_offset]
                    s_c_sub = [ci - sym_c_offset for ci in c_sub if ci >= sym_c_offset]
                    for ci in p_sub:
                        inc_c, act_c, boff_c, _, _, swt_c, swl_c = clean_precache[ci]
                        st_tc, st_lc = stock_c_blk[ci]
                        mrg_c = boff_c + rms_norm(F.linear(act_c, w_mat), norm_weight, model.norm_eps)
                        tc, lc = _merge_io_turn_gain(inc_c, mrg_c)
                        et_c, el_c = lhp.apply_stock_deadzone_turn_gain(tc, lc, st_tc, st_lc, rt_c, rl_c, swt_c, swl_c)
                        out_ch.append(et_c)
                        out_ch.append(el_c)
                    if s_c_sub and sym_inc_cat is not None and sym_act_cat is not None:
                        assert sym_c_stock_dt_dev is not None and sym_c_stock_dg_dev is not None
                        inc_sc = sym_inc_cat[:3 * n_sym_c]
                        act_sc = sym_act_cat[:3 * n_sym_c]
                        mrg_sc = inc_sc + rms_norm(F.linear(act_sc, w_mat), norm_weight, model.norm_eps)
                        t_sc, l_sc = _merge_io_turn_gain(inc_sc, mrg_sc)
                        for sci in s_c_sub:
                            br = 3 * sci
                            dt_sc = torch.stack([t_sc[br + 1] - t_sc[br], t_sc[br + 2] - t_sc[br]], dim=0)
                            dl_sc = torch.stack([l_sc[br + 1] - l_sc[br], l_sc[br + 2] - l_sc[br]], dim=0)
                            # Zero-radius Stock difference-of-differences anchor on clean Symbolic Half-0 donors
                            out_ch.append((dt_sc - sym_c_stock_dt_dev[sci]) * swt_sym_c)
                            out_ch.append((dl_sc - sym_c_stock_dg_dev[sci]) * swl_sym_c)
                    return out_ch

                return _fn

            eval_clean_dz_full = _make_clean_dz(dz_full_c)
            if strict_fold_isolated_cv:
                assert fold0_dz_radii_by_pos is not None and fold1_dz_radii_by_pos is not None
                eval_clean_dz_f0 = _make_clean_dz(fold0_dz_radii_by_pos[pos_i])
                eval_clean_dz_f1 = _make_clean_dz(fold1_dz_radii_by_pos[pos_i])

        # Prose-8 Background-Fisher + Stock anchor setup
        bg_precache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]] = {}
        eval_bg_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
        if use_bg and not skip_block:
            with torch.no_grad():
                w_0 = model.w(weight_name)
                for bi in range(n_bg):
                    pos_b = bg_resp_pos[bi]
                    if is_ffn:
                        _, nat_ab, nat_fb, _ = _get_nat_layer_generic(nat_merges_bg, bg_ids[bi], layer_i)
                        inc_b, act_b, boff_b = _precache_native_sub(
                            x_cur_bg[bi], per_cur_bg[bi], pos_b, len(bg_tokens[bi]),
                            nat_a_m=nat_ab, nat_f_m=nat_fb,
                        )
                    else:
                        inc_b, act_b, boff_b = _precache_native_sub(
                            x_cur_bg[bi], per_cur_bg[bi], pos_b, len(bg_tokens[bi]),
                            nat_p_m=nat_p_out_bg[bi], comp_p_m=comp_p_bg[bi], exit_p_m=exit_prev_bg[bi],
                            nat_in_a_m=nat_in_a_bg[bi], nat_out_a_m=nat_out_a_bg[bi], comp_a_m=comp_a_bg[bi],
                            kv_m=live_kv_cache_bg[bi],
                        )
                    mrg_b = boff_b + rms_norm(F.linear(act_b, w_0), norm_weight, model.norm_eps)
                    bt_b, bl_b = _merge_io_turn_gain(inc_b, mrg_b)
                    om_b = 1.0 / float(n_bg * max(int(pos_b.numel()), 1))
                    swt_b = math.sqrt(om_b / spread_t_c)
                    swl_b = math.sqrt(om_b / spread_l_c)
                    bg_precache[bi] = (inc_b, act_b, boff_b, bt_b.detach(), bl_b.detach(), swt_b, swl_b)

            def _eval_bg_base(override: Mapping[str, torch.Tensor] | None, b_sub: Sequence[int]) -> list[torch.Tensor]:
                w_mat = model.w(weight_name, override)
                out_ch: list[torch.Tensor] = []
                for bi in b_sub:
                    inc_b, act_b, boff_b, bt_b, bl_b, swt_b, swl_b = bg_precache[bi]
                    mrg_b = boff_b + rms_norm(F.linear(act_b, w_mat), norm_weight, model.norm_eps)
                    tb, lb = _merge_io_turn_gain(inc_b, mrg_b)
                    out_ch.append((tb - bt_b) * swt_b)
                    out_ch.append((lb - bl_b) * swl_b)
                return out_ch

            eval_bg_fn = _eval_bg_base

        eval_bg_dz_full: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
        eval_bg_dz_f0: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
        eval_bg_dz_f1: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
        bg_dz_active_frac = 0.0
        if use_stock_dz and eval_bg_fn is not None:
            assert dz_radii_by_pos is not None
            stock_b_blk = _load_stock_bg_block(layer_i, kind_i)
            dz_full_b = dz_radii_by_pos[pos_i]
            with torch.no_grad():
                tot_b_s = 0
                act_b_s = 0
                for bi in range(n_bg):
                    bt_cur_b, bl_cur_b = bg_precache[bi][3], bg_precache[bi][4]
                    st_tb, st_lb = stock_b_blk[bi]
                    out_t_b = ((bt_cur_b - st_tb).norm(dim=-1) > dz_full_b.r_dz_bg_turn)
                    out_l_b = ((bl_cur_b - st_lb).abs() > dz_full_b.r_dz_bg_gain)
                    tot_b_s += int(bt_cur_b.shape[0])
                    act_b_s += int((out_t_b | out_l_b).sum().item())
                if tot_b_s > 0:
                    bg_dz_active_frac = round(act_b_s / float(tot_b_s), 4)

            def _make_bg_dz(dz_r: lhp.StockDeadZoneRadii) -> Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]]:
                rt_b = dz_r.r_dz_bg_turn
                rl_b = dz_r.r_dz_bg_gain

                def _fn(override: Mapping[str, torch.Tensor] | None, b_sub: Sequence[int]) -> list[torch.Tensor]:
                    w_mat = model.w(weight_name, override)
                    out_ch: list[torch.Tensor] = []
                    for bi in b_sub:
                        inc_b, act_b, boff_b, _, _, swt_b, swl_b = bg_precache[bi]
                        st_tb, st_lb = stock_b_blk[bi]
                        mrg_b = boff_b + rms_norm(F.linear(act_b, w_mat), norm_weight, model.norm_eps)
                        tb, lb = _merge_io_turn_gain(inc_b, mrg_b)
                        et_b, el_b = lhp.apply_stock_deadzone_turn_gain(tb, lb, st_tb, st_lb, rt_b, rl_b, swt_b, swl_b)
                        out_ch.append(et_b)
                        out_ch.append(el_b)
                    return out_ch

                return _fn

            eval_bg_dz_full = _make_bg_dz(dz_full_b)
            if strict_fold_isolated_cv:
                assert fold0_dz_radii_by_pos is not None and fold1_dz_radii_by_pos is not None
                eval_bg_dz_f0 = _make_bg_dz(fold0_dz_radii_by_pos[pos_i])
                eval_bg_dz_f1 = _make_bg_dz(fold1_dz_radii_by_pos[pos_i])

        # Strict 2-fold template/answer-isolated CV (`Fold 0 <-> Fold 1`) across all streams
        isolated_folds: list[dict[str, Any]] | None = None
        if strict_fold_isolated_cv and not skip_block:
            assert fold_isolated_targets is not None
            f0_info = fold_isolated_targets['fold0']
            f1_info = fold_isolated_targets['fold1']
            f0_t = list(f0_info['targets_by_pos'].get(pos_i, ()))
            f1_t = list(f1_info['targets_by_pos'].get(pos_i, ()))
            f0_r = f0_info['radii_by_pos'][pos_i]
            f1_r = f1_info['radii_by_pos'][pos_i]
            eval_f0, idx_f0, _, _ = _prepare_joint_wrong_and_star_eval(
                f0_t, f0_r, kar_f0_vids, sym_w_f0_vids,
                stock_sym_blk.donor_turn_f0, stock_sym_blk.donor_gain_f0,
                stock_sym_blk.spread_sym_turn_f0, stock_sym_blk.spread_sym_gain_f0,
                stock_sym_blk.emerge_gamma_f0,
            )
            eval_f1, idx_f1, _, _ = _prepare_joint_wrong_and_star_eval(
                f1_t, f1_r, kar_f1_vids, sym_w_f1_vids,
                stock_sym_blk.donor_turn_f1, stock_sym_blk.donor_gain_f1,
                stock_sym_blk.spread_sym_turn_f1, stock_sym_blk.spread_sym_gain_f1,
                stock_sym_blk.emerge_gamma_f1,
            )
            n_tot_cv = max(len(idx_f0) + len(idx_f1), 1)
            isolated_folds = [
                dict(
                    train_w_eval=eval_f0,
                    train_w_indices=idx_f0,
                    val_w_eval=eval_f1,
                    val_w_indices=idx_f1,
                    train_c_indices=clean_f0_indices,
                    val_c_indices=clean_f1_indices,
                    train_bg_indices=bg_f0_indices,
                    val_bg_indices=bg_f1_indices,
                    train_c_dz_eval=eval_clean_dz_f0,
                    val_c_dz_eval=eval_clean_dz_f1,
                    train_bg_dz_eval=eval_bg_dz_f0,
                    val_bg_dz_eval=eval_bg_dz_f1,
                    val_weight=float(len(idx_f1)) / float(n_tot_cv),
                ),
                dict(
                    train_w_eval=eval_f1,
                    train_w_indices=idx_f1,
                    val_w_eval=eval_f0,
                    val_w_indices=idx_f0,
                    train_c_indices=clean_f1_indices,
                    val_c_indices=clean_f0_indices,
                    train_bg_indices=bg_f1_indices,
                    val_bg_indices=bg_f0_indices,
                    train_c_dz_eval=eval_clean_dz_f1,
                    val_c_dz_eval=eval_clean_dz_f0,
                    train_bg_dz_eval=eval_bg_dz_f1,
                    val_bg_dz_eval=eval_bg_dz_f0,
                    val_weight=float(len(idx_f0)) / float(n_tot_cv),
                ),
            ]

        if skip_block:
            dx_cpu, scale = None, 0.0
            sdiag: dict[str, Any] = dict(block=mat_name, accepted=False, reason='no_active_targets', block_seconds=0.0)
        else:
            dx_cpu, scale, sdiag = lhp.solve_single_block_harmony(
                block_name=mat_name,
                block_tensors=blk_tensors,
                model=model,
                ef_state=ef_state,
                eval_residuals=eval_joint_full,
                member_indices=joint_m_indices,
                eval_clean_chunks=eval_clean_fn,
                clean_indices=clean_indices if eval_clean_fn is not None else (),
                clean_microbatch=clean_microbatch,
                clean_fisher_beta_mult=clean_fisher_beta_mult,
                eval_bg_chunks=eval_bg_fn,
                bg_indices=bg_indices if eval_bg_fn is not None else (),
                bg_microbatch=bg_microbatch,
                bg_fisher_beta_mult=bg_fisher_beta_mult,
                eval_clean_dz_chunks=eval_clean_dz_full,
                eval_bg_dz_chunks=eval_bg_dz_full,
                isolated_cv_folds=isolated_folds,
                ridge_grid=ridge_grid,
                cg_iters=cg_iters,
                hutch_probes=hutch_probes,
                hutch_seed=hutch_seed_base + 1000 * pass_idx + pos_i,
            )

        # Compute pre-install `full_comp_f` for FFN native anchoring BEFORE reloading new weights
        full_comp_f_w: list[torch.Tensor] = []
        full_comp_f_c: list[torch.Tensor] = []
        full_comp_f_bg: list[torch.Tensor] = []
        if is_ffn:
            with torch.no_grad():
                for mi, mid in enumerate(member_ids):
                    _, nat_a, _, _ = _get_nat_layer_generic(nat_merges_cache, mid, layer_i)
                    na_dev = nat_a.to(dev)
                    full_comp_f_w.append((na_dev + model.feed_forward(layer_i, na_dev)).detach().cpu())
                    del na_dev
                for ci, cid in enumerate(clean_ids):
                    _, nat_ac, _, _ = _get_nat_layer_generic(nat_merges_c, cid, layer_i)
                    na_dev = nat_ac.to(dev)
                    full_comp_f_c.append((na_dev + model.feed_forward(layer_i, na_dev)).detach().cpu())
                    del na_dev
                for bi, bid in enumerate(bg_ids):
                    _, nat_ab, _, _ = _get_nat_layer_generic(nat_merges_bg, bid, layer_i)
                    na_dev = nat_ab.to(dev)
                    full_comp_f_bg.append((na_dev + model.feed_forward(layer_i, na_dev)).detach().cpu())
                    del na_dev

        install_diag: dict[str, Any] = dict(
            tensors_changed=0,
            total_changed_values=0,
            total_dw_over_w_pct=0.0,
            max_tensor_dw_over_w_pct=0.0,
            max_tensor_name=None,
            group_summary={},
            max_error_feedback_conservation_err=0.0,
        )
        written = False
        if dx_cpu is not None and scale > 0.0:
            install_diag = ef_state.apply_and_install(working_model, dx_cpu, scale, names=blk_tensors)
            model.reload_from_cpu_dict({n: ef_state.stored[n] for n in blk_tensors})
            written = int(install_diag['total_changed_values']) > 0
            if written:
                blocks_written += 1
                total_tensors_changed += int(install_diag['tensors_changed'])
                total_changed_values += int(install_diag['total_changed_values'])
                max_ef_err = max(max_ef_err, float(install_diag['max_error_feedback_conservation_err']))

        kar_ct_after = _measure_kar_crosstalk_rms(None) if written else kar_ct_before

        # Causal forward propagation across ALL 5 streams (`wrong`, `clean`, `bg`, `kar`, `sym`) into block `b+1`!
        post_turns_by_mi: dict[int, torch.Tensor] = {}
        c_step_drift_sq = 0.0
        c_step_wt_sum = 0.0
        bg_step_drift_sq = 0.0
        bg_step_wt_sum = 0.0

        with torch.no_grad():
            if is_ffn:
                for mi, mid in enumerate(member_ids):
                    _, _, nat_f, _ = _get_nat_layer_generic(nat_merges_cache, mid, layer_i)
                    a_dev = x_cur[mi].to(dev)
                    b_dev = nat_f.to(dev) + (a_dev + model.feed_forward(layer_i, a_dev) - full_comp_f_w[mi].to(dev))
                    if mi in target_by_mi:
                        pos_dev = target_by_mi[mi].seq_positions.to(dev)
                        t_post, _ = _merge_io_turn_gain(a_dev.index_select(0, pos_dev), b_dev.index_select(0, pos_dev))
                        post_turns_by_mi[mi] = t_post.detach().cpu()
                    x_cur[mi] = b_dev.detach().cpu()
                    del a_dev, b_dev
                for ci, cid in enumerate(clean_ids):
                    _, _, nat_fc, _ = _get_nat_layer_generic(nat_merges_c, cid, layer_i)
                    a_dev = x_cur_c[ci].to(dev)
                    b_dev = nat_fc.to(dev) + (a_dev + model.feed_forward(layer_i, a_dev) - full_comp_f_c[ci].to(dev))
                    if ci in clean_precache:
                        pos_dev = clean_resp_pos[ci].to(dev)
                        t_post_c, _ = _merge_io_turn_gain(a_dev.index_select(0, pos_dev), b_dev.index_select(0, pos_dev))
                        bt_c = clean_precache[ci][3]
                        om_c = 1.0 / float(n_clean * max(int(pos_dev.numel()), 1))
                        c_step_drift_sq += om_c * float((t_post_c - bt_c).double().square().sum().item())
                        c_step_wt_sum += om_c * float(int(pos_dev.numel()))
                    x_cur_c[ci] = b_dev.detach().cpu()
                    del a_dev, b_dev
                for bi, bid in enumerate(bg_ids):
                    _, _, nat_fb, _ = _get_nat_layer_generic(nat_merges_bg, bid, layer_i)
                    a_dev = x_cur_bg[bi].to(dev)
                    b_dev = nat_fb.to(dev) + (a_dev + model.feed_forward(layer_i, a_dev) - full_comp_f_bg[bi].to(dev))
                    if bi in bg_precache:
                        pos_dev = bg_resp_pos[bi].to(dev)
                        t_post_b, _ = _merge_io_turn_gain(a_dev.index_select(0, pos_dev), b_dev.index_select(0, pos_dev))
                        bt_b = bg_precache[bi][3]
                        om_b = 1.0 / float(n_bg * max(int(pos_dev.numel()), 1))
                        bg_step_drift_sq += om_b * float((t_post_b - bt_b).double().square().sum().item())
                        bg_step_wt_sum += om_b * float(int(pos_dev.numel()))
                    x_cur_bg[bi] = b_dev.detach().cpu()
                    del a_dev, b_dev
                if use_kar:
                    for si in range(len(x_kar)):
                        a_dev = x_kar[si].to(dev)
                        x_kar[si] = (a_dev + model.feed_forward(layer_i, a_dev)).detach().cpu()
                        del a_dev
                if use_sym:
                    for si in range(len(x_sym)):
                        a_dev = x_sym[si].to(dev)
                        x_sym[si] = (a_dev + model.feed_forward(layer_i, a_dev)).detach().cpu()
                        del a_dev
            else:
                s_w = model.w(f'blk.{prev_l}.layer_output_scale.weight')
                for mi in range(n_wrong):
                    slen = len(tokens_by_m[mi])
                    b_prev = x_cur[mi].to(dev)
                    p_prev = per_cur[mi][:, prev_l, :].to(dev)
                    c_prev = nat_p_out_w[mi].to(dev) + (b_prev + model.third(prev_l, b_prev, p_prev) - comp_p_w[mi].to(dev))
                    x_l = nat_in_a_w[mi].to(dev) + (c_prev * s_w - exit_prev_w[mi].to(dev))
                    if is_kv_producer:
                        kl, vl = model.keys(layer_i, x_l, slen)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            live_kv_cache[mi][layer_i] = (kl.detach().cpu(), vl.detach().cpu())
                    else:
                        kc, vc = live_kv_cache[mi][model.keys_of(layer_i)]
                        kl, vl = kc.to(dev), vc.to(dev)
                    a_l = nat_out_a_w[mi].to(dev) + (x_l + model.attention(layer_i, x_l, slen, kl, vl) - comp_a_w[mi].to(dev))
                    if mi in target_by_mi:
                        pos_dev = target_by_mi[mi].seq_positions.to(dev)
                        t_post, _ = _merge_io_turn_gain(x_l.index_select(0, pos_dev), a_l.index_select(0, pos_dev))
                        post_turns_by_mi[mi] = t_post.detach().cpu()
                    x_cur[mi] = a_l.detach().cpu()
                    del b_prev, p_prev, c_prev, x_l, kl, vl, a_l

                for ci in range(n_clean):
                    slen = len(clean_tokens[ci])
                    b_prev = x_cur_c[ci].to(dev)
                    p_prev = per_cur_c[ci][:, prev_l, :].to(dev)
                    c_prev = nat_p_out_c[ci].to(dev) + (b_prev + model.third(prev_l, b_prev, p_prev) - comp_p_c[ci].to(dev))
                    x_l = nat_in_a_c[ci].to(dev) + (c_prev * s_w - exit_prev_c[ci].to(dev))
                    if is_kv_producer:
                        kl, vl = model.keys(layer_i, x_l, slen)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            live_kv_cache_c[ci][layer_i] = (kl.detach().cpu(), vl.detach().cpu())
                    else:
                        kc, vc = live_kv_cache_c[ci][model.keys_of(layer_i)]
                        kl, vl = kc.to(dev), vc.to(dev)
                    a_l = nat_out_a_c[ci].to(dev) + (x_l + model.attention(layer_i, x_l, slen, kl, vl) - comp_a_c[ci].to(dev))
                    if ci in clean_precache:
                        pos_dev = clean_resp_pos[ci].to(dev)
                        t_post_c, _ = _merge_io_turn_gain(x_l.index_select(0, pos_dev), a_l.index_select(0, pos_dev))
                        bt_c = clean_precache[ci][3]
                        om_c = 1.0 / float(n_clean * max(int(pos_dev.numel()), 1))
                        c_step_drift_sq += om_c * float((t_post_c - bt_c).double().square().sum().item())
                        c_step_wt_sum += om_c * float(int(pos_dev.numel()))
                    x_cur_c[ci] = a_l.detach().cpu()
                    del b_prev, p_prev, c_prev, x_l, kl, vl, a_l

                for bi in range(n_bg):
                    slen = len(bg_tokens[bi])
                    b_prev = x_cur_bg[bi].to(dev)
                    p_prev = per_cur_bg[bi][:, prev_l, :].to(dev)
                    c_prev = nat_p_out_bg[bi].to(dev) + (b_prev + model.third(prev_l, b_prev, p_prev) - comp_p_bg[bi].to(dev))
                    x_l = nat_in_a_bg[bi].to(dev) + (c_prev * s_w - exit_prev_bg[bi].to(dev))
                    if is_kv_producer:
                        kl, vl = model.keys(layer_i, x_l, slen)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            live_kv_cache_bg[bi][layer_i] = (kl.detach().cpu(), vl.detach().cpu())
                    else:
                        kc, vc = live_kv_cache_bg[bi][model.keys_of(layer_i)]
                        kl, vl = kc.to(dev), vc.to(dev)
                    a_l = nat_out_a_bg[bi].to(dev) + (x_l + model.attention(layer_i, x_l, slen, kl, vl) - comp_a_bg[bi].to(dev))
                    if bi in bg_precache:
                        pos_dev = bg_resp_pos[bi].to(dev)
                        t_post_b, _ = _merge_io_turn_gain(x_l.index_select(0, pos_dev), a_l.index_select(0, pos_dev))
                        bt_b = bg_precache[bi][3]
                        om_b = 1.0 / float(n_bg * max(int(pos_dev.numel()), 1))
                        bg_step_drift_sq += om_b * float((t_post_b - bt_b).double().square().sum().item())
                        bg_step_wt_sum += om_b * float(int(pos_dev.numel()))
                    x_cur_bg[bi] = a_l.detach().cpu()
                    del b_prev, p_prev, c_prev, x_l, kl, vl, a_l

                if use_kar:
                    for si in range(len(x_kar)):
                        x_l_dev = kar_x_l_cpu[si].to(dev)
                        slen = len(kar_tokens[si])
                        if is_kv_producer:
                            kl, vl = model.keys(layer_i, x_l_dev, slen)
                        else:
                            kc, vc = kv_kar[si][model.keys_of(layer_i)]
                            kl, vl = kc.to(dev), vc.to(dev)
                        x_kar[si] = (x_l_dev + model.attention(layer_i, x_l_dev, slen, kl, vl)).detach().cpu()
                        del x_l_dev, kl, vl
                if use_sym:
                    for si in range(len(x_sym)):
                        x_l_dev = sym_x_l_cpu[si].to(dev)
                        slen = len(sym_tokens[si])
                        if is_kv_producer:
                            kl, vl = model.keys(layer_i, x_l_dev, slen)
                        else:
                            kc, vc = kv_sym[si][model.keys_of(layer_i)]
                            kl, vl = kc.to(dev), vc.to(dev)
                        x_sym[si] = (x_l_dev + model.attention(layer_i, x_l_dev, slen, kl, vl)).detach().cpu()
                        del x_l_dev, kl, vl

        post_clean_drift_rms = round(math.sqrt(c_step_drift_sq / c_step_wt_sum), 5) if c_step_wt_sum > 1e-18 else 0.0
        post_bg_drift_rms = round(math.sqrt(bg_step_drift_sq / bg_step_wt_sum), 5) if bg_step_wt_sum > 1e-18 else 0.0
        post_metrics = lhp._measure_block_path_metrics(
            [post_turns_by_mi[idx_by_mid[bt.member_id]] for bt in blk_targets],
            blk_targets,
        )
        if not is_ffn:
            if model.windowed[layer_i]:
                windowed_moves.append(float(post_metrics['path_sq_closed_pct']))
            else:
                global_moves.append(float(post_metrics['path_sq_closed_pct']))

        if written:
            if sdiag.get('beta_eff') is not None:
                betas_seen.append(float(sdiag['beta_eff']))
            if sdiag.get('beta_bg_eff') is not None:
                bg_betas_seen.append(float(sdiag['beta_bg_eff']))

        if use_stock_dz and (
            float(sdiag.get('loss_before_clean', 0.0)) > 0.0 or float(sdiag.get('loss_before_bg', 0.0)) > 0.0
        ):
            dz_restoring_blocks += 1

        dz_extra: dict[str, Any] = {}
        if use_stock_dz and dz_radii_by_pos is not None and pos_i in dz_radii_by_pos:
            dz_p = dz_radii_by_pos[pos_i]
            dz_extra = dict(
                r_dz_clean_turn=round(dz_p.r_dz_clean_turn, 6),
                r_dz_clean_gain=round(dz_p.r_dz_clean_gain, 6),
                r_dz_bg_turn=round(dz_p.r_dz_bg_turn, 6),
                r_dz_bg_gain=round(dz_p.r_dz_bg_gain, 6),
                clean_dz_active_frac=clean_dz_active_frac,
                bg_dz_active_frac=bg_dz_active_frac,
                loss_before_clean_dz=sdiag.get('loss_before_clean', 0.0),
                loss_before_bg_dz=sdiag.get('loss_before_bg', 0.0),
                loss_after_clean_dz=sdiag.get('loss_after_clean', 0.0),
                loss_after_bg_dz=sdiag.get('loss_after_bg', 0.0),
            )

        row = dict(
            pass_idx=pass_idx,
            position=pos_i,
            layer=layer_i,
            kind=kind_i,
            matrix=mat_name,
            written=written,
            path_gap_rms=post_metrics['path_gap_rms'],
            pre_path_wrong_proj=pre_metrics['path_wrong_proj'],
            post_path_wrong_proj=post_metrics['path_wrong_proj'],
            post_path_sq_closed_pct=post_metrics['path_sq_closed_pct'],
            post_path_orth_rms=post_metrics['path_orth_rms'],
            post_path_corr_proj=1.0,
            post_corr_drift_rms=post_clean_drift_rms,
            post_bg_drift_rms=post_bg_drift_rms,
            kar_crosstalk_before_rms=round(kar_ct_before, 6),
            kar_crosstalk_after_rms=round(kar_ct_after, 6),
            sym_emerge_gamma=round(stock_sym_blk.emerge_gamma_full, 4),
            dw_over_w_pct=install_diag['total_dw_over_w_pct'],
            max_tensor_dw_over_w_pct=install_diag['max_tensor_dw_over_w_pct'],
            max_tensor_name=install_diag['max_tensor_name'],
            changed_values=install_diag['total_changed_values'],
            tensors_changed=install_diag['tensors_changed'],
            tensors_in_block=len(blk_tensors),
            norm_scale_dw_share=0.0,
            max_ef_err=install_diag['max_error_feedback_conservation_err'],
            best_lam=sdiag.get('best_lam'),
            accepted_scale=sdiag.get('accepted_scale', 0.0),
            trust_ratio_rho=sdiag.get('trust_ratio_rho'),
            loss_before=sdiag.get('loss_before'),
            loss_after=sdiag.get('loss_after'),
            loss_before_wrong=sdiag.get('loss_before_wrong'),
            loss_after_wrong=sdiag.get('loss_after_wrong'),
            beta_eff=sdiag.get('beta_eff'),
            beta_bg_eff=sdiag.get('beta_bg_eff'),
            tube_active_any_frac=tube_diag.get('tube_active_any_frac'),
            block_seconds=sdiag.get('block_seconds', 0.0),
            **dz_extra,
        )
        _emit_row(pos_i, mat_name, row)

        del clean_precache, bg_precache, isolated_folds
        del kar_inc_cat, kar_act_cat, sym_inc_cat, sym_act_cat

    rhos = [float(r['trust_ratio_rho']) for r in block_records if r.get('written') and r.get('trust_ratio_rho') is not None]
    dws = [float(r['dw_over_w_pct']) for r in block_records if r.get('written')]
    sq_c = [float(r['post_path_sq_closed_pct']) for r in block_records if r.get('position', 0) > 0 and r.get('path_gap_rms', 0.0) > 0.0]
    kar_afters = [float(r['kar_crosstalk_after_rms']) for r in block_records if r.get('position', 0) > 0]
    max_row = max((r for r in block_records if r.get('written')), key=lambda r: float(r.get('max_tensor_dw_over_w_pct', 0.0)), default=None)

    return dict(
        pass_idx=pass_idx,
        tensor_scope='core69_output_only',
        clean_bg_anchor_mode=clean_bg_anchor_mode,
        blocks_total=len(order) - 1,
        blocks_written=blocks_written,
        total_tensors_changed=total_tensors_changed,
        total_changed_values=total_changed_values,
        median_block_dw_over_w_pct=round(float(np.median(dws)), 4) if dws else 0.0,
        max_tensor_dw_over_w_pct=float(max_row['max_tensor_dw_over_w_pct']) if max_row else 0.0,
        max_tensor_name=max_row['max_tensor_name'] if max_row else None,
        median_trust_ratio_rho=round(float(np.median(rhos)), 4) if rhos else 0.0,
        median_norm_scale_dw_share=0.0,
        median_beta_eff=round(float(np.median(betas_seen)), 5) if betas_seen else 0.0,
        median_beta_bg_eff=round(float(np.median(bg_betas_seen)), 5) if bg_betas_seen else 0.0,
        dz_restoring_blocks=dz_restoring_blocks,
        median_kar_crosstalk_after_rms=round(float(np.median(kar_afters)), 6) if kar_afters else 0.0,
        median_post_path_sq_closed_pct=round(float(np.median(sq_c)), 2) if sq_c else 0.0,
        median_windowed_attn_sq_closed_pct=round(float(np.median(windowed_moves)), 2) if windowed_moves else 0.0,
        median_global_attn_sq_closed_pct=round(float(np.median(global_moves)), 2) if global_moves else 0.0,
        max_error_feedback_conservation_err=max_ef_err,
        pass_seconds=round(time.monotonic() - t_pass, 2),
    )
