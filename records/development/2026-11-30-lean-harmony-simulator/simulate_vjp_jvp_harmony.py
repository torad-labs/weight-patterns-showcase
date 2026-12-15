"""Simulate Lean Section (h): Coupled All-Participating-Weights VJP+JVP + BF16 Error-Feedback.

Compares three Lean-verified (Section h1-h3) zero-freeze, zero-protection coupled solvers
on the 5-block nonlinear multi-weight MergeIO world (W_up, W_gate + SiLU, W_down, g):
  1. Euclidean VJP + exact forward-mode JVP step length alpha* = -<r,q>/||q||^2 + F64 error-feedback
  2. RMS-Balanced Harmony VJP (D_i = rms(W_i)^2) + exact JVP step length + F64 error-feedback
  3. Matrix-free Gauss-Newton CG (5 CG steps via VJP+JVP) + F64 error-feedback
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.autograd import forward_ad

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import simulate_all_weights as sim


def _compute_residuals(params, r0, t_star, l_star, fault_mask, n_blocks, s_t, s_l):
    """Exact dimensionless wrong-only computational trace residual vector r(theta) (ZERO protection)."""
    turns, gains = sim.forward_multi(params, r0)
    parts = []
    n_f = int(fault_mask.sum())
    inv_n = 1.0 / math.sqrt(float((n_blocks - 1) * n_f))
    for b in range(1, n_blocks):
        et = (turns[b][fault_mask] - t_star[b][fault_mask]) * (inv_n / math.sqrt(s_t[b]))
        el = (gains[b][fault_mask] - l_star[b][fault_mask]) * (inv_n / math.sqrt(s_l[b]))
        parts.append(et.reshape(-1))
        parts.append(el.reshape(-1))
    return torch.cat(parts)


def _eval_world(world, cur, t_star_h0, l_star_h0, t_star_h1, l_star_h1, st_h0_t, st_h1_t, st_ord_t):
    h0_r0, h0_w, h0_f = world['h0']
    h1_r0, h1_w, h1_f = world['h1']
    ord_r0 = world['ord_r0']
    n_blocks = world['n_blocks']
    stock = world['stock']
    with torch.no_grad():
        eh0_t, _ = sim.forward_multi(cur, h0_r0)
        eh1_t, _ = sim.forward_multi(cur, h1_r0)
        eo_t, _ = sim.forward_multi(cur, ord_r0)
    h0_sq, h1_sq, h1_right, h1_intact, ord_rms = [], [], [], [], []
    h1_c = ~h1_w
    h1_i = h1_w & (~h1_f)
    for b in range(1, n_blocks):
        e0 = ((st_h0_t[b][h0_f] - t_star_h0[b][h0_f]) ** 2).sum(1).mean().item()
        e1 = ((eh0_t[b][h0_f] - t_star_h0[b][h0_f]) ** 2).sum(1).mean().item()
        h0_sq.append((1.0 - e1 / max(e0, 1e-18)) * 100.0)
        u0 = ((st_h1_t[b][h1_f] - t_star_h1[b][h1_f]) ** 2).sum(1).mean().item()
        u1 = ((eh1_t[b][h1_f] - t_star_h1[b][h1_f]) ** 2).sum(1).mean().item()
        h1_sq.append((1.0 - u1 / max(u0, 1e-18)) * 100.0)
        r_num = ((eh1_t[b][h1_c] - st_h1_t[b][h1_c]) ** 2).sum(1).mean().item()
        r_den = (st_h1_t[b][h1_c] ** 2).sum(1).mean().item()
        h1_right.append(math.sqrt(r_num / max(r_den, 1e-18)))
        i_num = ((eh1_t[b][h1_i] - st_h1_t[b][h1_i]) ** 2).sum(1).mean().item()
        i_den = (st_h1_t[b][h1_i] ** 2).sum(1).mean().item()
        h1_intact.append(math.sqrt(i_num / max(i_den, 1e-18)))
        o_num = ((eo_t[b] - st_ord_t[b]) ** 2).sum(1).mean().item()
        o_den = (st_ord_t[b] ** 2).sum(1).mean().item()
        ord_rms.append(math.sqrt(o_num / max(o_den, 1e-18)))
    tot_dw2, tot_w2, max_rel = 0.0, 0.0, 0.0
    for b in range(1, n_blocks):
        for pc, ps in zip(cur[b], stock[b]):
            dw2 = float(((pc - ps) ** 2).sum().item())
            w2 = float((ps ** 2).sum().item())
            tot_dw2 += dw2
            tot_w2 += w2
            max_rel = max(max_rel, math.sqrt(dw2 / max(w2, 1e-18)) * 100.0)
    return dict(
        h0_sq=float(np.mean(h0_sq)),
        h1_sq=float(np.mean(h1_sq)),
        h1_right=float(np.mean(h1_right)),
        h1_intact=float(np.mean(h1_intact)),
        ord_spill=float(np.mean(ord_rms)),
        tot_dw_pct=math.sqrt(tot_dw2 / max(tot_w2, 1e-18)) * 100.0,
        max_dw_pct=max_rel,
    )


def run_coupled_method(world, mode: str, n_steps: int = 15, use_error_feedback: bool = True):
    stock = world['stock']
    h0_r0, h0_w, h0_f = world['h0']
    h1_r0, h1_w, h1_f = world['h1']
    ord_r0 = world['ord_r0']
    n_blocks = world['n_blocks']

    with torch.no_grad():
        st_h0_t, st_h0_l = sim.forward_multi(stock, h0_r0)
        st_h1_t, st_h1_l = sim.forward_multi(stock, h1_r0)
        st_ord_t, _ = sim.forward_multi(stock, ord_r0)

    steps_per = 6
    t_star_h0, l_star_h0, t_star_h1, l_star_h1 = [], [], [], []
    s_t, s_l = {}, {}
    for b in range(n_blocks):
        ts0, ls0 = st_h0_t[b].clone(), st_h0_l[b].clone()
        ts1, ls1 = st_h1_t[b].clone(), st_h1_l[b].clone()
        c0_idx = np.flatnonzero(~h0_w)
        c1_idx = np.flatnonzero(~h1_w)
        sq_t_acc, sq_l_acc = [], []
        for s in range(steps_per):
            c0 = c0_idx[c0_idx % steps_per == s]
            c1 = c1_idx[c1_idx % steps_per == s]
            cm_t0, cm_l0 = st_h0_t[b][c0].mean(0), st_h0_l[b][c0].mean(0)
            cm_t1, cm_l1 = st_h1_t[b][c1].mean(0), st_h1_l[b][c1].mean(0)
            nc = len(c0)
            loo = (nc / (nc - 1.0)) ** 2
            sq_t_acc.append(float((((st_h0_t[b][c0] - cm_t0) ** 2).sum(1).mean().item()) * loo))
            sq_l_acc.append(float((((st_h0_l[b][c0] - cm_l0) ** 2).mean().item()) * loo))
            for idx in np.flatnonzero(h0_f):
                if idx % steps_per == s:
                    ts0[idx], ls0[idx] = cm_t0, cm_l0
            for idx in np.flatnonzero(h1_f):
                if idx % steps_per == s:
                    ts1[idx], ls1[idx] = cm_t1, cm_l1
        s_t[b] = max(float(np.mean(sq_t_acc)), 1e-12)
        s_l[b] = max(float(np.mean(sq_l_acc)), 1e-12)
        t_star_h0.append(ts0)
        l_star_h0.append(ls0)
        t_star_h1.append(ts1)
        l_star_h1.append(ls1)

    cur = [[t.clone() for t in blk] for blk in stock]
    rem = [[torch.zeros_like(t) for t in blk] for blk in stock]

    def jvp_of(base_params, dirs):
        with torch.no_grad(), forward_ad.dual_level():
            duals = []
            idx = 0
            for b in range(n_blocks):
                if b == 0:
                    duals.append([t.detach() for t in base_params[b]])
                else:
                    blk = []
                    for t in base_params[b]:
                        blk.append(forward_ad.make_dual(t.detach(), dirs[idx].detach()))
                        idx += 1
                    duals.append(blk)
            out = _compute_residuals(duals, h0_r0, t_star_h0, l_star_h0, h0_f, n_blocks, s_t, s_l)
            r, q = forward_ad.unpack_dual(out)
            return r, (torch.zeros_like(r) if q is None else q)

    def vjp_of(base_params, vec_r=None):
        leaves = []
        p_copy = []
        for b in range(n_blocks):
            if b == 0:
                p_copy.append([t.detach() for t in base_params[b]])
            else:
                blk = []
                for t in base_params[b]:
                    lv = t.detach().clone().requires_grad_(True)
                    leaves.append(lv)
                    blk.append(lv)
                p_copy.append(blk)
        r = _compute_residuals(p_copy, h0_r0, t_star_h0, l_star_h0, h0_f, n_blocks, s_t, s_l)
        scalar = (0.5 * (r * r).sum()) if vec_r is None else (r * vec_r).sum()
        grads = torch.autograd.grad(scalar, leaves)
        return r.detach(), [g.detach() for g in grads], leaves

    hist = []
    for step in range(1, n_steps + 1):
        r0_vec, g_list, leaves = vjp_of(cur)
        if mode == 'euclidean_vjp_jvp':
            dirs = [-g for g in g_list]
        elif mode == 'rms_balanced_vjp_jvp':
            dirs = [-(float((lv.detach() ** 2).mean().item()) * g) for lv, g in zip(leaves, g_list)]
        elif mode == 'gn_cg5':
            # Matrix-free Gauss-Newton CG (5 iterations) using exact VJP + JVP!
            # Solve (J^T J + lam I) d = -J^T r
            lam_cg = 1e-3
            x_cg = [torch.zeros_like(g) for g in g_list]
            r_cg = [-g.clone() for g in g_list]
            p_cg = [rc.clone() for rc in r_cg]
            rs_old = sum(float((rc * rc).sum().item()) for rc in r_cg)
            for _ in range(5):
                if rs_old < 1e-24:
                    break
                _, q_p = jvp_of(cur, p_cg)
                _, jtq, _ = vjp_of(cur, vec_r=q_p)
                ap = [jq + lam_cg * pc for jq, pc in zip(jtq, p_cg)]
                denom = sum(float((pc * apc).sum().item()) for pc, apc in zip(p_cg, ap))
                if denom <= 1e-24:
                    break
                a_cg = rs_old / denom
                x_cg = [xc + a_cg * pc for xc, pc in zip(x_cg, p_cg)]
                r_cg = [rc - a_cg * apc for rc, apc in zip(r_cg, ap)]
                rs_new = sum(float((rc * rc).sum().item()) for rc in r_cg)
                beta = rs_new / max(rs_old, 1e-30)
                p_cg = [rc + beta * pc for rc, pc in zip(r_cg, p_cg)]
                rs_old = rs_new
            dirs = x_cg
        else:
            raise ValueError(mode)

        # Exact forward-mode JVP line search (Lean Theorem h1)
        r_chk, q = jvp_of(cur, dirs)
        rq = float((r_chk * q).sum().item())
        qq = float((q * q).sum().item())
        alpha = (-rq / qq) if (qq > 1e-24 and rq < 0.0) else 0.0

        # Apply BF16 installation with exact F64 error-feedback conservation (Lean Theorem h3)
        idx = 0
        for b in range(1, n_blocks):
            for k in range(len(cur[b])):
                wanted = cur[b][k] + (rem[b][k] if use_error_feedback else 0.0) + alpha * dirs[idx]
                stored = sim.bf16(wanted)
                if use_error_feedback:
                    rem[b][k] = wanted - stored
                cur[b][k] = stored
                idx += 1

        m = _eval_world(world, cur, t_star_h0, l_star_h0, t_star_h1, l_star_h1, st_h0_t, st_h1_t, st_ord_t)
        m['step'] = step
        m['alpha'] = alpha
        m['loss'] = float((r_chk * r_chk).sum().item())
        hist.append(m)
    return hist


def main():
    world = sim.make_multiweight_world(seed=7)
    configs = [
        ('1. Euclidean VJP+JVP (no EF)', 'euclidean_vjp_jvp', False),
        ('2. Euclidean VJP+JVP + F64 EF', 'euclidean_vjp_jvp', True),
        ('3. RMS-Balanced Harmony VJP+JVP + F64 EF', 'rms_balanced_vjp_jvp', True),
        ('4. Matrix-Free GN-CG(5) + JVP + F64 EF', 'gn_cg5', True),
    ]
    print('=' * 108)
    print('LEAN SECTION (h) SIMULATOR: ALL-WEIGHTS (NO FREEZE, NO PROTECTION) VJP+JVP + BF16 ERROR-FEEDBACK')
    print('=' * 108)
    print(f'{"Method":42s} | {"H0 sq%":>7s} | {"H1 sq%":>7s} | {"Right":>7s} | {"Intact":>7s} | {"OrdSpl":>7s} | {"Tot dW%":>7s} | {"Max dW%":>7s}')
    print('-' * 108)
    for label, mode, ef in configs:
        h = run_coupled_method(world, mode, n_steps=15, use_error_feedback=ef)
        f = h[-1]
        print(
            f'{label:42s} | {f["h0_sq"]:6.2f}% | {f["h1_sq"]:6.2f}% | '
            f'{f["h1_right"]:7.4f} | {f["h1_intact"]:7.4f} | {f["ord_spill"]:7.4f} | '
            f'{f["tot_dw_pct"]:6.2f}% | {f["max_dw_pct"]:6.2f}%'
        )
        print('   steps:', ' -> '.join(f's{x["step"]}:H1={x["h1_sq"]:.1f}%' for x in h[::3] + [h[-1]]))


if __name__ == '__main__':
    main()
