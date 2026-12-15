"""Simulate Lean Section (i): Layer-by-Layer Causal Forward Sweep (0a -> 34f) with
ALL participating weights inside each block unfrozen and ZERO separate protection.

Compares head-to-head on the Gemma-4-extreme multi-scale BF16 world
(tiny layer_output_scale = 0.02, giant norm = 128, W_up, W_gate + SiLU, W_down):
  1. Old Frozen Output-Only Layer-by-Layer (W_down only — what unified-revision-v2 did)
  2. All-at-Once Simultaneous Block-Jacobi (13 steps — what harmony-v2 just ran)
  3. NEW Layer-by-Layer Full-Block Harmony (Lean i1-i3: ALL 5 tensors inside block b solved
     together via scale-invariant metric-regularized Gauss-Newton (J_b^T J_b + lam D_b^-1) d = -J_b^T r_b
     with held-fold CV ridge + BF16 rounding, then exact causal forward propagation into block b+1,
     ZERO frozen weights inside the block, ZERO protection terms!) — Pass 1, Pass 2, Pass 3.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import forward_ad

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simulate_gemma4_extreme_curv as sim

EPS = sim.EPS
BF16_EPS = 2.0 ** -7
NAMES = sim.NAMES


def block_forward(blk_params, r_in: torch.Tensor):
    """Exact single-block forward pass (one block of the causal cascade)."""
    w_up, w_gate, w_down, g, s = blk_params
    rms_r = torch.sqrt((r_in * r_in).mean(1, keepdim=True) + EPS)
    x = r_in / rms_r
    u = F.silu(x @ w_gate) * (x @ w_up)
    y = u @ w_down
    rms_y = torch.sqrt((y * y).mean(1, keepdim=True) + EPS)
    m = s * (r_in + (g / g.detach().abs().mean().clamp_min(1.0)) * (y / rms_y))
    nr = r_in.norm(dim=1, keepdim=True).clamp_min(1e-12)
    nm = m.norm(dim=1, keepdim=True).clamp_min(1e-12)
    turn = m / nm - r_in / nr
    gain = torch.log(nm[:, 0]) - torch.log(nr[:, 0])
    return m, turn, gain


def block_residuals(blk_params, r_in, t_star, l_star, mask, s_t, s_l):
    """Exact wrong-only dimensionless MergeIO residuals for ONE block (ZERO protection)."""
    _, turn, gain = block_forward(blk_params, r_in)
    n_f = max(int(mask.sum()), 1)
    inv_n = 1.0 / math.sqrt(float(n_f))
    et = (turn[mask] - t_star[mask]) * (inv_n / math.sqrt(s_t))
    el = (gain[mask] - l_star[mask]) * (inv_n / math.sqrt(s_l))
    return torch.cat([et.reshape(-1), el.reshape(-1)])


def solve_single_block_gn(
    blk_params: list[torch.Tensor],
    blk_rem: list[torch.Tensor],
    r_in: torch.Tensor,
    t_star: torch.Tensor,
    l_star: torch.Tensor,
    fault_mask: np.ndarray,
    s_t: float,
    s_l: float,
    *,
    active_indices: tuple[int, ...],
    cg_iters: int = 8,
    ridge_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    hutch_probes: int = 8,
    seed: int = 7,
) -> tuple[list[torch.Tensor], list[torch.Tensor], float]:
    """Solve ONE block via Lean (i2)/(i3)/(i4) floored scale-invariant metric-regularized
    Gauss-Newton PCG with shared block Hutchinson metric, 2-fold CV ridge selection, exact
    F64 BF16 error feedback (Lean h3), and nonlinear trust ratio `rho`.
    """
    n_rows = len(fault_mask)
    fault_idx = np.flatnonzero(fault_mask)
    if len(fault_idx) == 0:
        return [t.clone() for t in blk_params], [e.clone() for e in blk_rem], 1.0

    # 2-fold split by answer index (6 steps per answer) for honest held-out CV ridge selection
    ans_ids = fault_idx // 6
    uniq_ans = np.unique(ans_ids)
    fold_masks = []
    for f in range(2):
        val_ans = set(uniq_ans[f::2].tolist())
        tr_m = np.zeros(n_rows, dtype=bool)
        va_m = np.zeros(n_rows, dtype=bool)
        for idx in fault_idx:
            if (idx // 6) in val_ans:
                va_m[idx] = True
            else:
                tr_m[idx] = True
        fold_masks.append((tr_m, va_m))

    def build_ops(train_mask):
        def jvp_fn(base_p, dirs):
            with torch.no_grad(), forward_ad.dual_level():
                duals = []
                d_iter = iter(dirs)
                for i, t in enumerate(base_p):
                    if i in active_indices:
                        duals.append(forward_ad.make_dual(t.detach(), next(d_iter).detach()))
                    else:
                        duals.append(t.detach())
                out = block_residuals(duals, r_in, t_star, l_star, train_mask, s_t, s_l)
                r, q = forward_ad.unpack_dual(out)
                return r, (torch.zeros_like(r) if q is None else q)

        def vjp_fn(base_p, vec_r=None):
            leaves, full = [], []
            for i, t in enumerate(base_p):
                if i in active_indices:
                    lv = t.detach().clone().requires_grad_(True)
                    leaves.append(lv)
                    full.append(lv)
                else:
                    full.append(t.detach())
            r = block_residuals(full, r_in, t_star, l_star, train_mask, s_t, s_l)
            scalar = (0.5 * (r * r).sum()) if vec_r is None else (r * vec_r).sum()
            grads = torch.autograd.grad(scalar, leaves, allow_unused=True)
            return r.detach(), [torch.zeros_like(lv) if g is None else g.detach() for lv, g in zip(leaves, grads)], leaves

        return jvp_fn, vjp_fn

    def estimate_block_metric(vjp_fn, r_shape, leaves):
        """Lean (h4) + (i4) floored Block-Jacobi curvature metric D_t = 1 / max(h_t, eps_bf16^2 * median_h)."""
        gen = torch.Generator(device='cpu').manual_seed(seed)
        acc = [0.0 for _ in leaves]
        for _ in range(hutch_probes):
            v = torch.where(torch.rand(r_shape, generator=gen) < 0.5, -1.0, 1.0).double()
            _, u_list, _ = vjp_fn(blk_params, vec_r=v)
            for idx_l, u in enumerate(u_list):
                acc[idx_l] += float((u * u).sum().item())
        h_bars = [(tr_s / hutch_probes) / max(lv.numel(), 1) for lv, tr_s in zip(leaves, acc)]
        pos_h = sorted(h for h in h_bars if h > 0.0 and math.isfinite(h))
        if not pos_h:
            return [0.0 for _ in leaves]
        median_h = pos_h[len(pos_h) // 2]
        h_floor = (BF16_EPS * BF16_EPS) * median_h
        return [1.0 / max(h, h_floor) for h in h_bars]

    def solve_for_ridge(jvp_fn, vjp_fn, g_list, d_metric, lam):
        # Solve (J^T J + lam * D^-1) x = -g via D-preconditioned CG (Lean i2, i3, i4!)
        inv_d = [(1.0 / dm if dm > 0.0 else 0.0) for dm in d_metric]
        x = [torch.zeros_like(g) for g in g_list]
        rc = [-g.clone() for g in g_list]
        zc = [dm * r_i for dm, r_i in zip(d_metric, rc)]
        pc = [z_i.clone() for z_i in zc]
        rz_old = sum(float((r_i * z_i).sum().item()) for r_i, z_i in zip(rc, zc))
        rz_init = rz_old
        for _ in range(cg_iters):
            if rz_old <= max(1e-24, 1e-6 * rz_init):
                break
            _, q_p = jvp_fn(blk_params, pc)
            _, jtq, _ = vjp_fn(blk_params, vec_r=q_p)
            ap = [jq + (lam * idm) * p_i for jq, idm, p_i in zip(jtq, inv_d, pc)]
            denom = sum(float((p_i * ap_i).sum().item()) for p_i, ap_i in zip(pc, ap))
            if denom <= 1e-24:
                break
            a_cg = rz_old / denom
            x = [x_i + a_cg * p_i for x_i, p_i in zip(x, pc)]
            rc = [r_i - a_cg * ap_i for r_i, ap_i in zip(rc, ap)]
            zc = [dm * r_i for dm, r_i in zip(d_metric, rc)]
            rz_new = sum(float((r_i * z_i).sum().item()) for r_i, z_i in zip(rc, zc))
            beta = rz_new / max(rz_old, 1e-30)
            pc = [z_i + beta * p_i for z_i, p_i in zip(zc, pc)]
            rz_old = rz_new
        return x

    def apply_bf16_ef(base_p, base_rem, step_dirs, scale=1.0):
        """Exact Lean (h3) BF16 error-feedback update: w_new + e_new = w + e + scale * dx."""
        out_p, out_e = [], []
        d_iter = iter(step_dirs)
        for i, (t, e) in enumerate(zip(base_p, base_rem)):
            if i in active_indices:
                target = t + e + scale * next(d_iter)
                w_new = sim.bf16(target)
                e_new = target - w_new
                out_p.append(w_new)
                out_e.append(e_new)
            else:
                out_p.append(t.clone())
                out_e.append(e.clone())
        return out_p, out_e

    # Compute floored Block-Jacobi metric D ONCE on full block and reuse across CV folds & refit!
    jvp_all, vjp_all = build_ops(fault_mask)
    r_all, g_all, lvs_all = vjp_all(blk_params)
    d_shared = estimate_block_metric(vjp_all, r_all.shape, lvs_all)
    if not any(d > 0.0 for d in d_shared):
        return [t.clone() for t in blk_params], [e.clone() for e in blk_rem], 1.0

    # 2-fold CV ridge selection on exact nonlinear BF16 held-out block loss
    base_cv = 0.0
    fold_ops = []
    for tr_m, va_m in fold_masks:
        jvp_fn, vjp_fn = build_ops(tr_m)
        _, g_tr, _ = vjp_fn(blk_params)
        with torch.no_grad():
            r_va0 = block_residuals(blk_params, r_in, t_star, l_star, va_m, s_t, s_l)
            base_cv += float((r_va0 * r_va0).sum().item())
        fold_ops.append((tr_m, va_m, jvp_fn, vjp_fn, g_tr))

    best_lam = None
    best_cv = base_cv
    for lam in ridge_grid:
        cv_loss = 0.0
        for tr_m, va_m, jvp_fn, vjp_fn, g_tr in fold_ops:
            dx = solve_for_ridge(jvp_fn, vjp_fn, g_tr, d_shared, lam)
            cand, _ = apply_bf16_ef(blk_params, blk_rem, dx, 1.0)
            with torch.no_grad():
                r_va = block_residuals(cand, r_in, t_star, l_star, va_m, s_t, s_l)
                cv_loss += float((r_va * r_va).sum().item())
        if cv_loss < best_cv:
            best_cv = cv_loss
            best_lam = lam

    if best_lam is None:
        return [t.clone() for t in blk_params], [e.clone() for e in blk_rem], 1.0

    # Refit on full Half-0 block data at CV-selected dimensionless ridge best_lam + exact BF16 decrease guard
    dx_all = solve_for_ridge(jvp_all, vjp_all, g_all, d_shared, best_lam)
    _, q_all = jvp_all(blk_params, dx_all)
    loss0 = float((r_all * r_all).sum().item())
    for bt in range(8):
        scale = 0.5 ** bt
        cand, cand_rem = apply_bf16_ef(blk_params, blk_rem, dx_all, scale)
        with torch.no_grad():
            r_c = block_residuals(cand, r_in, t_star, l_star, fault_mask, s_t, s_l)
            loss_c = float((r_c * r_c).sum().item())
            if loss_c < loss0:
                pred_r = r_all + scale * q_all
                pred_drop = max(loss0 - float((pred_r * pred_r).sum().item()), 1e-24)
                rho = (loss0 - loss_c) / pred_drop
                return cand, cand_rem, rho
    return [t.clone() for t in blk_params], [e.clone() for e in blk_rem], 0.0


def run_layerwise_sweep(world, active_indices: tuple[int, ...], n_passes: int = 3):
    stock = world['stock']
    h0_r0, h0_w, h0_f = world['h0']
    h1_r0, h1_w, h1_f = world['h1']
    ord_r0 = world['ord_r0']
    n_blocks = world['n_blocks']

    with torch.no_grad():
        st_h0_t, st_h0_l = sim.forward_extreme(stock, h0_r0)
        st_h1_t, st_h1_l = sim.forward_extreme(stock, h1_r0)
        st_ord_t, _ = sim.forward_extreme(stock, ord_r0)

    steps_per = 6
    t_star_h0, l_star_h0, t_star_h1, l_star_h1 = [], [], [], []
    s_t, s_l = {}, {}
    for b in range(n_blocks):
        ts0, ls0 = st_h0_t[b].clone(), st_h0_l[b].clone()
        ts1, ls1 = st_h1_t[b].clone(), st_h1_l[b].clone()
        c0_idx, c1_idx = np.flatnonzero(~h0_w), np.flatnonzero(~h1_w)
        sq_t_acc, sq_l_acc = [], []
        for si in range(steps_per):
            c0, c1 = c0_idx[c0_idx % steps_per == si], c1_idx[c1_idx % steps_per == si]
            cm_t0, cm_l0 = st_h0_t[b][c0].mean(0), st_h0_l[b][c0].mean(0)
            cm_t1, cm_l1 = st_h1_t[b][c1].mean(0), st_h1_l[b][c1].mean(0)
            nc = len(c0); loo = (nc / (nc - 1.0)) ** 2
            sq_t_acc.append(float((((st_h0_t[b][c0] - cm_t0) ** 2).sum(1).mean().item()) * loo))
            sq_l_acc.append(float((((st_h0_l[b][c0] - cm_l0) ** 2).mean().item()) * loo))
            for idx in np.flatnonzero(h0_f):
                if idx % steps_per == si:
                    ts0[idx], ls0[idx] = cm_t0, cm_l0
            for idx in np.flatnonzero(h1_f):
                if idx % steps_per == si:
                    ts1[idx], ls1[idx] = cm_t1, cm_l1
        s_t[b] = max(float(np.mean(sq_t_acc)), 1e-12)
        s_l[b] = max(float(np.mean(sq_l_acc)), 1e-12)
        t_star_h0.append(ts0); l_star_h0.append(ls0)
        t_star_h1.append(ts1); l_star_h1.append(ls1)

    cur = [[t.clone() for t in blk] for blk in stock]
    rem = [[torch.zeros_like(t) for t in blk] for blk in stock]
    pass_metrics = []
    for p in range(1, n_passes + 1):
        # EXACT CAUSAL FORWARD SWEEP: Block 0 (untouched 0a) -> Block 1 -> ... -> Block N-1!
        with torch.no_grad():
            r_cur, _, _ = block_forward(cur[0], h0_r0.double())
        rhos = []
        for b in range(1, n_blocks):
            cur[b], rem[b], rho_b = solve_single_block_gn(
                cur[b], rem[b], r_cur, t_star_h0[b], l_star_h0[b], h0_f, s_t[b], s_l[b],
                active_indices=active_indices,
                seed=7 + 100 * p + b,
            )
            rhos.append(rho_b)
            # Propagate the REAL updated nonlinear output of block b into block b+1 (Lean Theorem i1)!
            with torch.no_grad():
                r_cur, _, _ = block_forward(cur[b], r_cur)
        m = sim.eval_world(world, cur, t_star_h0, l_star_h0, t_star_h1, l_star_h1, st_h0_t, st_h1_t, st_ord_t)
        m['pass'] = p
        m['med_rho'] = float(np.median(rhos)) if rhos else 1.0
        pass_metrics.append(m)
    return pass_metrics


def main():
    world = sim.make_gemma4_extreme_world(seed=7)
    print('=' * 136)
    print('LEAN SECTION (i1-i4 + h3) SIMULATOR: LAYER-BY-LAYER CAUSAL FORWARD SWEEP (0a -> 34f) — NO FREEZE, NO PROTECTION')
    print('=' * 136)
    print(f'{"Method":46s} | {"H0 sq%":>7s} | {"H1 sq%":>7s} | {"Right":>7s} | {"OrdSpl":>7s} | {"2D dW%":>7s} | {"Scl dW%":>7s} | {"MedRho":>6s} | {"Max Moved":>17s}')
    print('-' * 136)

    # 1. Old Frozen Output-Only Layer-by-Layer (W_down only = index 2)
    h_frozen = run_layerwise_sweep(world, active_indices=(2,), n_passes=3)
    for m in h_frozen:
        lbl = f'1. Frozen Output-Only Layerwise (Pass {m["pass"]})'
        print(f'{lbl:46s} | {m["h0_sq"]:6.2f}% | {m["h1_sq"]:6.2f}% | {m["h1_right"]:7.4f} | {m["ord_spill"]:7.4f} | {m["w2d_pct"]:6.3f}% | {m["scale_pct"]:6.3f}% | {m["med_rho"]:6.3f} | {m["max_dw_pct"]:5.2f}% {m["max_name"]}')

    print('-' * 136)
    # 2. All-at-Once Simultaneous Block-Jacobi (13 steps, what harmony-v2 just ran)
    h_sim = sim.run_method(world, 'hutch_avg_elem', n_steps=13)
    f = h_sim[-1]
    lbl = '2. All-at-Once Block-Jacobi (13 steps = v2)'
    print(f'{lbl:46s} | {f["h0_sq"]:6.2f}% | {f["h1_sq"]:6.2f}% | {f["h1_right"]:7.4f} | {f["ord_spill"]:7.4f} | {f["w2d_pct"]:6.3f}% | {f["scale_pct"]:6.3f}% | {"  n/a ":>6s} | {f["max_dw_pct"]:5.2f}% {f["max_name"]}')

    print('-' * 136)
    # 3. NEW Layer-by-Layer Full-Block Harmony (ALL 5 tensors unfrozen: W_up, W_gate, W_down, norm_g, layer_scale!)
    h_full = run_layerwise_sweep(world, active_indices=(0, 1, 2, 3, 4), n_passes=3)
    for m in h_full:
        lbl = f'3. NEW Full-Block Layerwise (Pass {m["pass"]}, ALL 5)'
        print(f'{lbl:46s} | {m["h0_sq"]:6.2f}% | {m["h1_sq"]:6.2f}% | {m["h1_right"]:7.4f} | {m["ord_spill"]:7.4f} | {m["w2d_pct"]:6.3f}% | {m["scale_pct"]:6.3f}% | {m["med_rho"]:6.3f} | {m["max_dw_pct"]:5.2f}% {m["max_name"]}')


if __name__ == '__main__':
    main()
