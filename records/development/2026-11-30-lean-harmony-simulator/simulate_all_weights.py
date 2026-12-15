"""Coupled nonlinear multi-weight BF16 simulator testing Marcos's Lean-First hypotheses:
  1. Lean Section (g): All participating weights moving together (zero freezing) with
     NO protection (wrong traces ONLY) vs Output-only frozen vs All-weights unified.
     Measures strictly unseen Half-1 wrong closure, unseen right drift, unseen ordinary
     spillover, max single-weight distortion dW/W, and multi-step progression.
  2. Lean Section (f): Cached SPD Kronecker preconditioner reuse vs repeated `eigh`
     refresh on real `trace_simulator.py` + `io_influence_path.py` blocks (exact parity + speedup).

Each of the 5 coupled MergeIO blocks has 4 participating BF16/FP32 weight tensors:
  - W_up   (D -> H): upstream projection
  - W_gate (D -> H): nonlinear SiLU gating projection
  - W_down (H -> D): output projection
  - g      (D,):     RMSNorm post-projection gain
Forward law per block b (all blocks coupled in series):
  x_b = bf16(r_b / rms(r_b))
  u_b = SiLU(x_b @ W_gate_b) * (x_b @ W_up_b)
  y_b = u_b @ W_down_b
  m_b = r_b + g_b * (y_b / sqrt(mean(y_b^2) + eps))
  turn_b = m_b / ||m_b|| - r_b / ||r_b||,   gain_b = log||m_b|| - log||r_b||
  r_{b+1} = m_b
Block 0 is the never-edited 0a control (exact 0.0).
A planted defect lives in BOTH W_up and W_down (realistic distributed circuit across layers 1, 2, 3)
so freezing W_up / W_gate / g genuinely tests what happens when participating links are left behind.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit import trace_simulator as ts

EPS = core.NORM_EPSILON


def bf16(t: torch.Tensor) -> torch.Tensor:
    return core.rounded_bf16_exact(t.float()).double()


def make_multiweight_world(seed: int = 7, D: int = 24, H: int = 48, n_blocks: int = 5):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    q_raw = torch.randn((D, D), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(q_raw)
    Q = Q * torch.where(torch.diag(R) >= 0, 1.0, -1.0)[None, :]

    pat_dims = 8       # shared physics pattern subspace
    ord_dims = 8       # ordinary/arithmetic-like subspace (partially overlapping + distinct)
    amb_dims = D - pat_dims - ord_dims - 1
    u_fault = Q[:, -1]

    # Build spotless multi-weight network (W_up, W_gate, W_down, g)
    spotless = []
    stock = []
    for b in range(n_blocks):
        w_up = torch.randn((D, H), generator=gen, dtype=torch.float64) / math.sqrt(D)
        w_gate = torch.randn((D, H), generator=gen, dtype=torch.float64) / math.sqrt(D)
        w_down = torch.randn((H, D), generator=gen, dtype=torch.float64) / math.sqrt(H)
        g = 1.0 + 0.05 * torch.randn(D, generator=gen, dtype=torch.float64)
        # Keep spotless orthogonal to u_fault so clean paths have clean structure
        w_up = w_up - torch.outer(u_fault, u_fault @ w_up)
        w_gate = w_gate - torch.outer(u_fault, u_fault @ w_gate)
        spotless.append([bf16(w_up), bf16(w_gate), bf16(w_down), bf16(g)])

        su, sg, sd, sgain = w_up.clone(), w_gate.clone(), w_down.clone(), g.clone()
        if b in (1, 2, 3):
            # Distributed defect across BOTH upstream (W_up, W_gate) and downstream (W_down)!
            h_dir = torch.randn(H, generator=gen, dtype=torch.float64)
            h_dir = h_dir / h_dir.norm()
            out_dir = Q[:, :pat_dims] @ (torch.randn(pat_dims, generator=gen, dtype=torch.float64))
            out_dir = out_dir / out_dir.norm()
            su = su + 1.8 * torch.outer(u_fault, h_dir)
            sg = sg + 1.2 * torch.outer(u_fault, h_dir)
            sd = sd + 2.2 * torch.outer(h_dir, out_dir)
        stock.append([bf16(su), bf16(sg), bf16(sd), bf16(sgain)])

    # Generate Half 0 (fit: 8W + 8C), Half 1 (unseen: 8W + 8C), and Ordinary (12 non-physics tasks)
    steps_per = 6
    fault_steps = (2, 3, 4)
    pats = torch.randn((steps_per, pat_dims), generator=gen, dtype=torch.float64)
    ord_pats = torch.randn((steps_per, ord_dims), generator=gen, dtype=torch.float64)

    def sample_cohort(n_wrong: int, n_right: int, ordinary: bool = False):
        rows, is_wrong, is_fault = [], [], []
        for idx in range(n_wrong + n_right):
            w_flag = (idx < n_wrong) and (not ordinary)
            for s in range(steps_per):
                c = torch.zeros(D, dtype=torch.float64)
                if ordinary:
                    # Ordinary arithmetic/language shares 25% overlap with pattern dims + 75% own dims
                    c[pat_dims:pat_dims + ord_dims] = ord_pats[s] + 0.15 * torch.randn(ord_dims, generator=gen, dtype=torch.float64)
                    c[:pat_dims] = 0.25 * (pats[s] + 0.2 * torch.randn(pat_dims, generator=gen, dtype=torch.float64))
                else:
                    c[:pat_dims] = pats[s] + 0.14 * torch.randn(pat_dims, generator=gen, dtype=torch.float64)
                    c[pat_dims:pat_dims + ord_dims] = 0.10 * torch.randn(ord_dims, generator=gen, dtype=torch.float64)
                if amb_dims > 0:
                    c[pat_dims + ord_dims:D - 1] = 0.06 * torch.randn(amb_dims, generator=gen, dtype=torch.float64)
                if w_flag and s in fault_steps:
                    c[-1] = 0.45 * math.sqrt(D)
                v = Q @ c
                v = v / v.norm().clamp_min(1e-12) * math.sqrt(D)
                rows.append(v)
                is_wrong.append(w_flag)
                is_fault.append(w_flag and (s in fault_steps))
        return torch.stack(rows), np.array(is_wrong, dtype=bool), np.array(is_fault, dtype=bool)

    h0_r0, h0_w, h0_f = sample_cohort(8, 8, ordinary=False)
    h1_r0, h1_w, h1_f = sample_cohort(8, 8, ordinary=False)
    ord_r0, _, _ = sample_cohort(0, 12, ordinary=True)
    return dict(
        D=D, H=H, n_blocks=n_blocks, spotless=spotless, stock=stock,
        h0=(h0_r0, h0_w, h0_f), h1=(h1_r0, h1_w, h1_f), ord_r0=ord_r0,
    )


def forward_multi(params, r0: torch.Tensor):
    r = r0.double()
    turns, gains = [], []
    for w_up, w_gate, w_down, g in params:
        rms_r = torch.sqrt((r * r).mean(1, keepdim=True) + EPS)
        x = r / rms_r
        u = F.silu(x @ w_gate) * (x @ w_up)
        y = u @ w_down
        rms_y = torch.sqrt((y * y).mean(1, keepdim=True) + EPS)
        m = r + g[None, :] * (y / rms_y)
        nr = r.norm(dim=1, keepdim=True)
        nm = m.norm(dim=1, keepdim=True)
        turns.append(m / nm - r / nr)
        gains.append(torch.log(nm[:, 0]) - torch.log(nr[:, 0]))
        r = m
    return turns, gains


def run_regime(world, *, freeze_upstream: bool, include_clean_anchor: bool, n_steps: int = 8, lam: float = 0.05):
    """Run coupled damped Gauss-Newton / L-BFGS-like exact JVP/VJP revisions with BF16 rounding.

    - freeze_upstream=True:  only W_down (blocks 1..4) moves; W_up, W_gate, g are FROZEN.
    - freeze_upstream=False: ALL participating weights (W_up, W_gate, W_down, g across blocks 1..4) move together!
    - include_clean_anchor=False: ZERO protection (loss uses ONLY wrong-answer diverging steps -> matched spotless targets!).
    - include_clean_anchor=True:  Unified reference-anchored loss (wrong -> matched clean mean, clean/intact -> own stock).
    """
    stock = world['stock']
    h0_r0, h0_w, h0_f = world['h0']
    h1_r0, h1_w, h1_f = world['h1']
    ord_r0 = world['ord_r0']
    n_blocks = world['n_blocks']

    with torch.no_grad():
        st_h0_t, st_h0_l = forward_multi(stock, h0_r0)
        st_h1_t, st_h1_l = forward_multi(stock, h1_r0)
        st_ord_t, _ = forward_multi(stock, ord_r0)

    # Target per step: for fault steps, mean of matched-step clean Stock traces; for others, own Stock trace
    steps_per = 6
    t_star_h0, l_star_h0 = [], []
    t_star_h1, l_star_h1 = [], []
    for b in range(n_blocks):
        ts0, ls0 = st_h0_t[b].clone(), st_h0_l[b].clone()
        ts1, ls1 = st_h1_t[b].clone(), st_h1_l[b].clone()
        c0_idx = np.flatnonzero(~h0_w)
        c1_idx = np.flatnonzero(~h1_w)
        for s in range(steps_per):
            c_rows0 = c0_idx[c0_idx % steps_per == s]
            c_rows1 = c1_idx[c1_idx % steps_per == s]
            cm_t0 = st_h0_t[b][c_rows0].mean(0)
            cm_l0 = st_h0_l[b][c_rows0].mean(0)
            cm_t1 = st_h1_t[b][c_rows1].mean(0)
            cm_l1 = st_h1_l[b][c_rows1].mean(0)
            for idx in np.flatnonzero(h0_f):
                if idx % steps_per == s:
                    ts0[idx], ls0[idx] = cm_t0, cm_l0
            for idx in np.flatnonzero(h1_f):
                if idx % steps_per == s:
                    ts1[idx], ls1[idx] = cm_t1, cm_l1
        t_star_h0.append(ts0)
        l_star_h0.append(ls0)
        t_star_h1.append(ts1)
        l_star_h1.append(ls1)

    # Clone parameters (block 0 stays 0a control)
    cur = [[t.clone() for t in blk] for blk in stock]

    def active_tensors(params):
        out = []
        for b in range(1, n_blocks):
            if freeze_upstream:
                out.append(params[b][2])  # W_down only
            else:
                out.extend(params[b])     # ALL 4 participating tensors: W_up, W_gate, W_down, g
        return out

    def eval_metrics(params):
        with torch.no_grad():
            eh0_t, eh0_l = forward_multi(params, h0_r0)
            eh1_t, eh1_l = forward_multi(params, h1_r0)
            eo_t, _ = forward_multi(params, ord_r0)
        h0_sq_list, h1_sq_list, h1_right_rms, h1_intact_rms, ord_rms = [], [], [], [], []
        h1_c = ~h1_w
        h1_intact = h1_w & (~h1_f)
        for b in range(1, n_blocks):
            e0 = ((st_h0_t[b][h0_f] - t_star_h0[b][h0_f]) ** 2).sum(1).mean().item()
            e1 = ((eh0_t[b][h0_f] - t_star_h0[b][h0_f]) ** 2).sum(1).mean().item()
            h0_sq_list.append((1.0 - e1 / max(e0, 1e-18)) * 100.0)

            u0 = ((st_h1_t[b][h1_f] - t_star_h1[b][h1_f]) ** 2).sum(1).mean().item()
            u1 = ((eh1_t[b][h1_f] - t_star_h1[b][h1_f]) ** 2).sum(1).mean().item()
            h1_sq_list.append((1.0 - u1 / max(u0, 1e-18)) * 100.0)

            r_num = ((eh1_t[b][h1_c] - st_h1_t[b][h1_c]) ** 2).sum(1).mean().item()
            r_den = (st_h1_t[b][h1_c] ** 2).sum(1).mean().item()
            h1_right_rms.append(math.sqrt(r_num / max(r_den, 1e-18)))

            i_num = ((eh1_t[b][h1_intact] - st_h1_t[b][h1_intact]) ** 2).sum(1).mean().item()
            i_den = (st_h1_t[b][h1_intact] ** 2).sum(1).mean().item()
            h1_intact_rms.append(math.sqrt(i_num / max(i_den, 1e-18)))

            o_num = ((eo_t[b] - st_ord_t[b]) ** 2).sum(1).mean().item()
            o_den = (st_ord_t[b] ** 2).sum(1).mean().item()
            ord_rms.append(math.sqrt(o_num / max(o_den, 1e-18)))

        # Total & max relative weight distortion across ALL participating weights
        tot_dw2, tot_w2, max_rel = 0.0, 0.0, 0.0
        for b in range(1, n_blocks):
            for p_cur, p_st in zip(params[b], stock[b]):
                dw2 = float(((p_cur - p_st) ** 2).sum().item())
                w2 = float((p_st ** 2).sum().item())
                tot_dw2 += dw2
                tot_w2 += w2
                max_rel = max(max_rel, math.sqrt(dw2 / max(w2, 1e-18)) * 100.0)
        return dict(
            h0_sq_closed=float(np.mean(h0_sq_list)),
            h1_sq_closed=float(np.mean(h1_sq_list)),
            h1_right_rms=float(np.mean(h1_right_rms)),
            h1_intact_rms=float(np.mean(h1_intact_rms)),
            ord_spill_rms=float(np.mean(ord_rms)),
            tot_dw_pct=math.sqrt(tot_dw2 / max(tot_w2, 1e-18)) * 100.0,
            max_tensor_dw_pct=max_rel,
        )

    # Full coupled multi-step optimization (coupled Gauss-Newton / L-BFGS on active_tensors, then exact BF16 round per step)
    history = []
    for step in range(1, n_steps + 1):
        opt_params = [[t.clone().detach() for t in blk] for blk in cur]
        trainables = active_tensors(opt_params)
        for t in trainables:
            t.requires_grad_(True)
        # Anchor reference for minimum-norm step regularity (current revision weights, so step finds min-norm harmony!)
        anchors = [t.detach().clone() for t in trainables]

        opt = torch.optim.LBFGS(trainables, lr=1.0, max_iter=25, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            turns, gains = forward_multi(opt_params, h0_r0)
            loss = torch.tensor(0.0, dtype=torch.float64)
            for b in range(1, n_blocks):
                if include_clean_anchor:
                    et = ((turns[b] - t_star_h0[b]) ** 2).sum(1).mean()
                    el = ((gains[b] - l_star_h0[b]) ** 2).mean()
                else:
                    # ZERO protection: optimize ONLY wrong diverging steps!
                    et = ((turns[b][h0_f] - t_star_h0[b][h0_f]) ** 2).sum(1).mean()
                    el = ((gains[b][h0_f] - l_star_h0[b][h0_f]) ** 2).mean()
                loss = loss + et + 0.5 * el
            reg = sum(((t - a) ** 2).sum() for t, a in zip(trainables, anchors))
            total = loss + lam * reg
            total.backward()
            return total

        opt.step(closure)
        # Install exact BF16 weights
        cur = [[bf16(t.detach()) for t in blk] for blk in opt_params]
        m = eval_metrics(cur)
        m['step'] = step
        history.append(m)
    return history


def benchmark_preconditioner_reuse():
    """Test Lean Section (f) on real `trace_simulator.py` + `io_influence_path.py` production solver."""
    sim_a = ts.make_simulation(seed=0, width=32, n_blocks=5, defect=8.0, device='cpu')
    sim_b = ts.make_simulation(seed=0, width=32, n_blocks=5, defect=8.0, device='cpu')

    orig_build = core.build_preconditioner
    calls_a = [0]
    def counted_a(*args, **kwargs):
        calls_a[0] += 1
        return orig_build(*args, **kwargs)

    # Run A: current production solver (refreshes build_preconditioner inside refine_io)
    core.build_preconditioner = counted_a
    t0 = time.perf_counter()
    res_a = ts.run_revisions(sim_a)
    dt_a = time.perf_counter() - t0
    core.build_preconditioner = orig_build

    # Run B: cached SPD eigenbasis (Lean Theorem f1-f3: reuse fold/full eigenbasis inside refine_io!)
    calls_b = [0]
    cache_map: dict[int, Any] = {}
    def cached_build(prob, merge):
        key = id(prob)
        if key in cache_map:
            return cache_map[key]
        calls_b[0] += 1
        val = orig_build(prob, merge)
        cache_map[key] = val
        return val

    core.build_preconditioner = cached_build
    t1 = time.perf_counter()
    res_b = ts.run_revisions(sim_b)
    dt_b = time.perf_counter() - t1
    core.build_preconditioner = orig_build

    return dict(
        prod_calls=calls_a[0], prod_s=round(dt_a, 3),
        prod_dist=round(res_a['revisions'][-1]['stop_signal']['distance_to_correct_answer_trace'], 5),
        prod_stop=res_a['stop_reason'],
        cached_calls=calls_b[0], cached_s=round(dt_b, 3),
        cached_dist=round(res_b['revisions'][-1]['stop_signal']['distance_to_correct_answer_trace'], 5),
        cached_stop=res_b['stop_reason'],
    )


def main():
    print('=== 1. LEAN SECTION (g) COUPLED NONLINEAR MULTI-WEIGHT BF16 SIMULATION ===', flush=True)
    world = make_multiweight_world(seed=7, D=24, H=48, n_blocks=5)
    regimes = [
        ('1. Output-only (FROZEN upstream) + Clean Anchor [v2-style]', True, True),
        ('2. Output-only (FROZEN upstream) + NO Protection (wrong-only)', True, False),
        ('3. ALL WEIGHTS (NO freeze)       + NO Protection (wrong-only)', False, False),
        ('4. ALL WEIGHTS (NO freeze)       + Unified (no separate gate)', False, True),
    ]
    print(f'{"Regime":<62s} | {"H0 sq%":>6} {"H1 sq%":>6} | {"H1 right":>8} {"H1 intct":>8} {"OrdSpill":>8} | {"Tot dW%":>7} {"Max dW%":>7}')
    print('-' * 130)
    for name, freeze, anchor in regimes:
        hist = run_regime(world, freeze_upstream=freeze, include_clean_anchor=anchor, n_steps=6, lam=0.05)
        s1, sf = hist[0], hist[-1]
        print(f'{name:<62s} | {sf["h0_sq_closed"]:5.1f}% {sf["h1_sq_closed"]:5.1f}% | {sf["h1_right_rms"]:8.4f} {sf["h1_intact_rms"]:8.4f} {sf["ord_spill_rms"]:8.4f} | {sf["tot_dw_pct"]:6.2f}% {sf["max_tensor_dw_pct"]:6.2f}%')
        print(f'   └─ Step 1 -> Step 6 progression: H1 sq% {s1["h1_sq_closed"]:.1f}% -> {sf["h1_sq_closed"]:.1f}%, H1 right {s1["h1_right_rms"]:.4f} -> {sf["h1_right_rms"]:.4f}, OrdSpill {s1["ord_spill_rms"]:.4f} -> {sf["ord_spill_rms"]:.4f}, Max dW% {s1["max_tensor_dw_pct"]:.2f}% -> {sf["max_tensor_dw_pct"]:.2f}%')

    print('\n=== 2. LEAN SECTION (f) PRECONDITIONER-REUSE BENCHMARK ON PRODUCTION SOLVER ===', flush=True)
    bench = benchmark_preconditioner_reuse()
    print(bench, flush=True)


if __name__ == '__main__':
    main()
