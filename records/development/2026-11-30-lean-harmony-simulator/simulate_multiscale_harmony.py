"""Multi-scale Lean Section (h) simulator reproducing real Gemma 4 E2B's 1-element
`layer_output_scale` curvature bottleneck and testing Lean-verified zero-freeze,
zero-protection fixes:
  1. Euclidean VJP+JVP (D = 1) — reproduces real 5090 v1 bottleneck!
  2. Relative-Frobenius-Norm Harmony (D_t = ||W_t||_F^2, exact KKT for min sum ||dW_t||^2 / ||W_t||^2)
  3. Exact Block-Curvature-Balanced Harmony (D_t = ||g_t||^2 / ||J_t g_t||^2, exact per-tensor curvature!)
  4. Unpreconditioned Matrix-Free GN-CG(5)
  5. Relative-Norm-Preconditioned Matrix-Free GN-CG(5) (M = diag(||W_t||_F^2))
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import forward_ad

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.weight_edit import io_influence_path as core

EPS = core.NORM_EPSILON


def bf16(t: torch.Tensor) -> torch.Tensor:
    return core.rounded_bf16_exact(t.float()).double()


def make_multiscale_world(seed: int = 7, D: int = 48, H: int = 192, n_blocks: int = 6):
    """5-block+0a coupled nonlinear BF16 world WITH real Gemma 4's 1-element `layer_output_scale`
    multiplying the full residual stream after every block:
        m_b = s_b * (r_b + g_b * (y_b / rms(y_b)))
    so `s_b` (numel=1, ||s_b||^2=1) vs `g_b` (numel=D, ||g_b||^2=D) vs 2D matrices (numel=D*H=9216)
    reproduces real Gemma 4 E2B's multi-scale Jacobian leverage.
    """
    gen = torch.Generator(device='cpu').manual_seed(seed)
    q_raw = torch.randn((D, D), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(q_raw)
    Q = Q * torch.where(torch.diag(R) >= 0, 1.0, -1.0)[None, :]

    pat_dims = 12
    ord_dims = 12
    u_fault = Q[:, -1]

    spotless = []
    stock = []
    for b in range(n_blocks):
        w_up = torch.randn((D, H), generator=gen, dtype=torch.float64) / math.sqrt(D)
        w_gate = torch.randn((D, H), generator=gen, dtype=torch.float64) / math.sqrt(D)
        w_down = torch.randn((H, D), generator=gen, dtype=torch.float64) / math.sqrt(H)
        g = 1.0 + 0.05 * torch.randn(D, generator=gen, dtype=torch.float64)
        s = torch.ones((1,), dtype=torch.float64)
        w_up = w_up - torch.outer(u_fault, u_fault @ w_up)
        w_gate = w_gate - torch.outer(u_fault, u_fault @ w_gate)
        spotless.append([bf16(w_up), bf16(w_gate), bf16(w_down), bf16(g), bf16(s)])

        su, sg, sd, sgain, sscale = w_up.clone(), w_gate.clone(), w_down.clone(), g.clone(), s.clone()
        if b in (1, 2, 3, 4):
            h_dir = torch.randn(H, generator=gen, dtype=torch.float64)
            h_dir = h_dir / h_dir.norm()
            out_dir = Q[:, :pat_dims] @ torch.randn(pat_dims, generator=gen, dtype=torch.float64)
            out_dir = out_dir / out_dir.norm()
            su = su + 1.8 * torch.outer(u_fault, h_dir)
            sg = sg + 1.2 * torch.outer(u_fault, h_dir)
            sd = sd + 2.2 * torch.outer(h_dir, out_dir)
            sscale = sscale * (1.0 + 0.02 * (1 if b % 2 == 0 else -1))
        stock.append([bf16(su), bf16(sg), bf16(sd), bf16(sgain), bf16(sscale)])

    steps_per = 6
    fault_steps = (2, 3, 4)
    pats = torch.randn((steps_per, pat_dims), generator=gen, dtype=torch.float64)
    ord_pats = torch.randn((steps_per, ord_dims), generator=gen, dtype=torch.float64)

    def sample_cohort(n_wrong: int, n_right: int, ordinary: bool = False):
        rows, is_wrong, is_fault = [], [], []
        for idx in range(n_wrong + n_right):
            w_flag = (idx < n_wrong) and (not ordinary)
            for s_idx in range(steps_per):
                c = torch.zeros(D, dtype=torch.float64)
                if ordinary:
                    c[pat_dims:pat_dims + ord_dims] = ord_pats[s_idx] + 0.15 * torch.randn(ord_dims, generator=gen, dtype=torch.float64)
                    c[:pat_dims] = 0.25 * (pats[s_idx] + 0.2 * torch.randn(pat_dims, generator=gen, dtype=torch.float64))
                else:
                    c[:pat_dims] = pats[s_idx] + 0.14 * torch.randn(pat_dims, generator=gen, dtype=torch.float64)
                    c[pat_dims:pat_dims + ord_dims] = 0.10 * torch.randn(ord_dims, generator=gen, dtype=torch.float64)
                c[pat_dims + ord_dims:D - 1] = 0.06 * torch.randn(D - 1 - pat_dims - ord_dims, generator=gen, dtype=torch.float64)
                if w_flag and s_idx in fault_steps:
                    c[-1] = 0.45 * math.sqrt(D)
                v = Q @ c
                v = v / v.norm().clamp_min(1e-12) * math.sqrt(D)
                rows.append(v)
                is_wrong.append(w_flag)
                is_fault.append(w_flag and (s_idx in fault_steps))
        return torch.stack(rows), np.array(is_wrong, dtype=bool), np.array(is_fault, dtype=bool)

    h0_r0, h0_w, h0_f = sample_cohort(8, 8, ordinary=False)
    h1_r0, h1_w, h1_f = sample_cohort(8, 8, ordinary=False)
    ord_r0, _, _ = sample_cohort(0, 12, ordinary=True)
    return dict(
        D=D, H=H, n_blocks=n_blocks, spotless=spotless, stock=stock,
        h0=(h0_r0, h0_w, h0_f), h1=(h1_r0, h1_w, h1_f), ord_r0=ord_r0,
    )


def forward_multiscale(params, r0: torch.Tensor):
    r = r0.double()
    turns, gains = [], []
    for w_up, w_gate, w_down, g, s in params:
        rms_r = torch.sqrt((r * r).mean(1, keepdim=True) + EPS)
        x = r / rms_r
        u = F.silu(x @ w_gate) * (x @ w_up)
        y = u @ w_down
        rms_y = torch.sqrt((y * y).mean(1, keepdim=True) + EPS)
        m = s * (r + g * (y / rms_y))
        nr = r.norm(dim=1, keepdim=True).clamp_min(1e-12)
        nm = m.norm(dim=1, keepdim=True).clamp_min(1e-12)
        turns.append(m / nm - r / nr)
        gains.append(torch.log(nm[:, 0]) - torch.log(nr[:, 0]))
        r = m
    return turns, gains


def compute_residuals(params, r0, t_star, l_star, fault_mask, n_blocks, s_t, s_l):
    turns, gains = forward_multiscale(params, r0)
    parts = []
    n_f = int(fault_mask.sum())
    inv_n = 1.0 / math.sqrt(float((n_blocks - 1) * n_f))
    for b in range(1, n_blocks):
        et = (turns[b][fault_mask] - t_star[b][fault_mask]) * (inv_n / math.sqrt(s_t[b]))
        el = (gains[b][fault_mask] - l_star[b][fault_mask]) * (inv_n / math.sqrt(s_l[b]))
        parts.append(et.reshape(-1))
        parts.append(el.reshape(-1))
    return torch.cat(parts)


NAMES = ('W_up', 'W_gate', 'W_down', 'norm_g', 'layer_scale')


def eval_world(world, cur, t_star_h0, l_star_h0, t_star_h1, l_star_h1, st_h0_t, st_h1_t, st_ord_t):
    h0_r0, h0_w, h0_f = world['h0']
    h1_r0, h1_w, h1_f = world['h1']
    ord_r0 = world['ord_r0']
    n_blocks = world['n_blocks']
    stock = world['stock']
    with torch.no_grad():
        eh0_t, _ = forward_multiscale(cur, h0_r0)
        eh1_t, _ = forward_multiscale(cur, h1_r0)
        eo_t, _ = forward_multiscale(cur, ord_r0)
    h0_sq, h1_sq, h1_right, ord_rms = [], [], [], []
    h1_c = ~h1_w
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
        o_num = ((eo_t[b] - st_ord_t[b]) ** 2).sum(1).mean().item()
        o_den = (st_ord_t[b] ** 2).sum(1).mean().item()
        ord_rms.append(math.sqrt(o_num / max(o_den, 1e-18)))
    by_kind = {k: [0.0, 0.0] for k in NAMES}
    max_rel, max_name = 0.0, ''
    for b in range(1, n_blocks):
        for k_idx, (pc, ps) in enumerate(zip(cur[b], stock[b])):
            dw2 = float(((pc - ps) ** 2).sum().item())
            w2 = float((ps ** 2).sum().item())
            by_kind[NAMES[k_idx]][0] += dw2
            by_kind[NAMES[k_idx]][1] += w2
            rel = math.sqrt(dw2 / max(w2, 1e-18)) * 100.0
            if rel > max_rel:
                max_rel = rel
                max_name = f'b{b}.{NAMES[k_idx]}'
    w2d_dw = sum(by_kind[k][0] for k in ('W_up', 'W_gate', 'W_down'))
    w2d_w = sum(by_kind[k][1] for k in ('W_up', 'W_gate', 'W_down'))
    s_dw, s_w = by_kind['layer_scale']
    return dict(
        h0_sq=float(np.mean(h0_sq)),
        h1_sq=float(np.mean(h1_sq)),
        h1_right=float(np.mean(h1_right)),
        ord_spill=float(np.mean(ord_rms)),
        w2d_pct=math.sqrt(w2d_dw / max(w2d_w, 1e-18)) * 100.0,
        scale_pct=math.sqrt(s_dw / max(s_w, 1e-18)) * 100.0,
        max_dw_pct=max_rel,
        max_name=max_name,
    )


def run_method(world, mode: str, n_steps: int = 10):
    stock = world['stock']
    h0_r0, h0_w, h0_f = world['h0']
    h1_r0, h1_w, h1_f = world['h1']
    ord_r0 = world['ord_r0']
    n_blocks = world['n_blocks']

    with torch.no_grad():
        st_h0_t, st_h0_l = forward_multiscale(stock, h0_r0)
        st_h1_t, st_h1_l = forward_multiscale(stock, h1_r0)
        st_ord_t, _ = forward_multiscale(stock, ord_r0)

    steps_per = 6
    t_star_h0, l_star_h0, t_star_h1, l_star_h1 = [], [], [], []
    s_t, s_l = {}, {}
    for b in range(n_blocks):
        ts0, ls0 = st_h0_t[b].clone(), st_h0_l[b].clone()
        ts1, ls1 = st_h1_t[b].clone(), st_h1_l[b].clone()
        c0_idx = np.flatnonzero(~h0_w)
        c1_idx = np.flatnonzero(~h1_w)
        sq_t_acc, sq_l_acc = [], []
        for s_idx in range(steps_per):
            c0 = c0_idx[c0_idx % steps_per == s_idx]
            c1 = c1_idx[c1_idx % steps_per == s_idx]
            cm_t0, cm_l0 = st_h0_t[b][c0].mean(0), st_h0_l[b][c0].mean(0)
            cm_t1, cm_l1 = st_h1_t[b][c1].mean(0), st_h1_l[b][c1].mean(0)
            nc = len(c0)
            loo = (nc / (nc - 1.0)) ** 2
            sq_t_acc.append(float((((st_h0_t[b][c0] - cm_t0) ** 2).sum(1).mean().item()) * loo))
            sq_l_acc.append(float((((st_h0_l[b][c0] - cm_l0) ** 2).mean().item()) * loo))
            for idx in np.flatnonzero(h0_f):
                if idx % steps_per == s_idx:
                    ts0[idx], ls0[idx] = cm_t0, cm_l0
            for idx in np.flatnonzero(h1_f):
                if idx % steps_per == s_idx:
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
            out = compute_residuals(duals, h0_r0, t_star_h0, l_star_h0, h0_f, n_blocks, s_t, s_l)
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
        r = compute_residuals(p_copy, h0_r0, t_star_h0, l_star_h0, h0_f, n_blocks, s_t, s_l)
        scalar = (0.5 * (r * r).sum()) if vec_r is None else (r * vec_r).sum()
        grads = torch.autograd.grad(scalar, leaves)
        return r.detach(), [g.detach() for g in grads], leaves

    hist = []
    for step in range(1, n_steps + 1):
        r0_vec, g_list, leaves = vjp_of(cur)
        if mode == 'euclidean_d1':
            dirs = [-g for g in g_list]
        elif mode == 'rel_frob_norm':
            # D_t = ||W_t||_F^2 (exact KKT metric for min sum ||dW_t||_F^2 / ||W_t||_F^2)
            dirs = [-(float((lv.detach() ** 2).sum().item()) * g) for lv, g in zip(leaves, g_list)]
        elif mode == 'rel_frob_norm_sqrt':
            # D_t = ||W_t||_F
            dirs = [-(math.sqrt(max(float((lv.detach() ** 2).sum().item()), 1e-18)) * g) for lv, g in zip(leaves, g_list)]
        elif mode == 'exact_block_curv':
            # Per-tensor exact Rayleigh curvature D_t = ||g_t||^2 / ||J_t g_t||^2
            # (strictly positive diagonal metric -> Lean Theorem h1!)
            d_scales = []
            for ti, g in enumerate(g_list):
                gn2 = float((g * g).sum().item())
                if gn2 <= 1e-30:
                    d_scales.append(0.0)
                    continue
                unit_dirs = [torch.zeros_like(x) for x in g_list]
                unit_dirs[ti] = -g
                _, qt = jvp_of(cur, unit_dirs)
                q2 = float((qt * qt).sum().item())
                d_scales.append(gn2 / max(q2, 1e-30))
            dirs = [-(ds * g) for ds, g in zip(d_scales, g_list)]
        elif mode in ('gn_cg5', 'pcg_relfrob_5'):
            # Matrix-Free (Preconditioned) Gauss-Newton CG (5 iterations)
            # Solving (J^T J) d = -J^T r with SPD preconditioner M = diag(D_t)
            # In PCG, M = I for gn_cg5, or M_t = ||W_t||_F^2 for pcg_relfrob_5 (ZERO ridge!)
            if mode == 'pcg_relfrob_5':
                m_diag = [max(float((lv.detach() ** 2).sum().item()), 1e-12) for lv in leaves]
            else:
                m_diag = [1.0 for _ in leaves]
            x_cg = [torch.zeros_like(g) for g in g_list]
            r_cg = [-g.clone() for g in g_list]
            z_cg = [md * rc for md, rc in zip(m_diag, r_cg)]
            p_cg = [zc.clone() for zc in z_cg]
            rz_old = sum(float((rc * zc).sum().item()) for rc, zc in zip(r_cg, z_cg))
            for _ in range(5):
                if rz_old <= 1e-24:
                    break
                _, q_p = jvp_of(cur, p_cg)
                denom = float((q_p * q_p).sum().item())  # exact p^T (J^T J) p = ||J p||^2!
                if denom <= 1e-24:
                    break
                a_cg = rz_old / denom
                x_cg = [xc + a_cg * pc for xc, pc in zip(x_cg, p_cg)]
                _, jtq, _ = vjp_of(cur, vec_r=q_p)
                r_cg = [rc - a_cg * apc for rc, apc in zip(r_cg, jtq)]
                z_cg = [md * rc for md, rc in zip(m_diag, r_cg)]
                rz_new = sum(float((rc * zc).sum().item()) for rc, zc in zip(r_cg, z_cg))
                beta = rz_new / max(rz_old, 1e-30)
                p_cg = [zc + beta * pc for zc, pc in zip(z_cg, p_cg)]
                rz_old = rz_new
            dirs = x_cg
        else:
            raise ValueError(mode)

        r_chk, q = jvp_of(cur, dirs)
        rq = float((r_chk * q).sum().item())
        qq = float((q * q).sum().item())
        alpha = (-rq / qq) if (qq > 1e-24 and rq < 0.0) else 0.0

        # Nonlinear BF16 backtrack guard (same as production harmony_path.py)
        loss_before = float((r_chk * r_chk).sum().item())
        best_a = 0.0
        for bt in range(12):
            cand_a = alpha * (0.5 ** bt)
            cand = []
            idx = 0
            for b in range(n_blocks):
                if b == 0:
                    cand.append([t.clone() for t in cur[b]])
                else:
                    blk = []
                    for k in range(len(cur[b])):
                        blk.append(bf16(cur[b][k] + rem[b][k] + cand_a * dirs[idx]))
                        idx += 1
                    cand.append(blk)
            with torch.no_grad():
                r_after = compute_residuals(cand, h0_r0, t_star_h0, l_star_h0, h0_f, n_blocks, s_t, s_l)
                loss_after = float((r_after * r_after).sum().item())
            if loss_after < loss_before:
                best_a = cand_a
                break

        idx = 0
        for b in range(1, n_blocks):
            for k in range(len(cur[b])):
                wanted = cur[b][k] + rem[b][k] + best_a * dirs[idx]
                stored = bf16(wanted)
                rem[b][k] = wanted - stored
                cur[b][k] = stored
                idx += 1

        m = eval_world(world, cur, t_star_h0, l_star_h0, t_star_h1, l_star_h1, st_h0_t, st_h1_t, st_ord_t)
        m['step'] = step
        m['alpha'] = best_a
        hist.append(m)
    return hist


def main():
    world = make_multiscale_world(seed=7)
    configs = [
        ('1. Euclidean D=1 (v1 current)', 'euclidean_d1'),
        ('2. Relative-Frob D_t=||W_t||_F^2 (0 RAM)', 'rel_frob_norm'),
        ('3. Exact Block Curv D_t=||g||^2/||Jg||^2', 'exact_block_curv'),
        ('4. Unprecond GN-CG(5) (0 ridge)', 'gn_cg5'),
        ('5. Rel-Frob PCG GN-CG(5) (0 ridge)', 'pcg_relfrob_5'),
    ]
    print('=' * 124)
    print('MULTI-SCALE LEAN SIMULATOR (1-elem layer_output_scale + 1D norm + 2D W_up/W_gate/W_down, NO FREEZE, NO PROTECTION)')
    print('=' * 124)
    print(f'{"Method":42s} | {"H0 sq%":>7s} | {"H1 sq%":>7s} | {"Right":>7s} | {"OrdSpl":>7s} | {"2D dW%":>7s} | {"Scl dW%":>7s} | {"Max Moved":>16s}')
    print('-' * 124)
    for label, mode in configs:
        h = run_method(world, mode, n_steps=10)
        f = h[-1]
        print(
            f'{label:42s} | {f["h0_sq"]:6.2f}% | {f["h1_sq"]:6.2f}% | '
            f'{f["h1_right"]:7.4f} | {f["ord_spill"]:7.4f} | '
            f'{f["w2d_pct"]:6.3f}% | {f["scale_pct"]:6.3f}% | {f["max_dw_pct"]:5.2f}% {f["max_name"]}'
        )
        print('   steps:', ' -> '.join(f's{x["step"]}:H1={x["h1_sq"]:.1f}%' for x in [h[0], h[1], h[2], h[4], h[9]]))


if __name__ == '__main__':
    main()
