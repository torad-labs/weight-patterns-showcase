"""Simulate Lean Section (j): Spotless Correct Manifold (Convex-Hull) + Clean-Resolution-Ball
Projection vs Point-Mean Collapse (`T*_mean`), ALL weights unfrozen, ZERO protection terms!

Reproduces the EXACT mechanism measured on real Clean-60-v2 (`layerwise-harmony-clean60-v1`):
  - Every problem (wrong, right, and ordinary arithmetic) carries high-variance problem-specific
    operand/number coordinates (m, v, digits — 60-90% of ||T*_mean - T_w||^2, matching real
    Clean-60-v2's 55%-95.2% clean variance share).
  - Wrong answers carry a recurring nonlinear capability fault on diverging steps (shared across
    fitted Half 0 and strictly unseen Half 1).
  - Ordinary arithmetic prompts share the exact same operand/number subspace (so collapsing
    operand variance destroys ordinary arithmetic, exactly as seen on Gemma 4 E2B!).

Compares head-to-head (ALL block weights unfrozen, ZERO protection, ZERO intact-step pinning):
  1. Point-Mean Target (`T*_mean`, what `layerwise-harmony-v1` used)
  2. Convex-Hull Projection (`Proj_{conv(C)}(T_w)`, Lean j1-j2, `r_scale = 0.0`)
  3. Convex-Hull + Clean-Resolution-Ball (`Proj_{B(conv(C), r_clean)}(T_w)`, Lean j1-j4,
     `r_scale = 0.5` and `1.0`)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simulate_gemma4_extreme_curv as sim
import simulate_layerwise_fullblock as lw

BF16_EPS = 2.0 ** -7


def proj_simplex_np(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {a >= 0, sum a = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0.0
    rho = int(ind[cond][-1])
    theta = float(cssv[cond][-1]) / float(rho)
    return np.maximum(v - theta, 0.0)


def proj_convex_hull_np(D: np.ndarray, x: np.ndarray, iters: int = 80) -> np.ndarray:
    """Exact accelerated PGD projection of `x` onto `conv(D)` (`D: (K, d)`)."""
    G = D @ D.T
    b = D @ x
    L = float(np.linalg.norm(G, 2)) + 1e-12
    a = np.full(D.shape[0], 1.0 / D.shape[0], dtype=np.float64)
    y = a.copy()
    t = 1.0
    for _ in range(iters):
        grad = G @ y - b
        a_next = proj_simplex_np(y - grad / L)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = a_next + ((t - 1.0) / t_next) * (a_next - a)
        a, t = a_next, t_next
    return a @ D


def make_operand_rich_world(seed: int = 42, n_blocks: int = 8, d: int = 32, h: int = 64):
    """Build a multi-scale Gemma-4-like BF16 cascade with realistic high-variance problem-specific
    operand/number coordinates + a recurring capability fault + shared-operand ordinary arithmetic.
    """
    g = torch.Generator().manual_seed(seed)
    # Stock weights with Gemma-4 extreme multi-scale parameters (s ~ 0.02, norm ~ 128)
    stock = []
    for b in range(n_blocks):
        w_up = sim.bf16(torch.randn(d, h, generator=g, dtype=torch.float64) * (1.0 / math.sqrt(d)))
        w_gate = sim.bf16(torch.randn(d, h, generator=g, dtype=torch.float64) * (1.0 / math.sqrt(d)))
        w_down = sim.bf16(torch.randn(h, d, generator=g, dtype=torch.float64) * (1.0 / math.sqrt(h)))
        norm_g = sim.bf16(torch.full((d,), 128.0, dtype=torch.float64) + 2.0 * torch.randn(d, generator=g, dtype=torch.float64))
        s = sim.bf16(torch.tensor([0.02 + 0.005 * (b % 3)], dtype=torch.float64))
        stock.append([w_up, w_gate, w_down, norm_g, s])

    # Orthonormal subspaces in R^d:
    #   - U_op (8 dims): problem-specific numbers/operands (shared across wrong, right, AND ordinary arithmetic!)
    #   - U_ctx (6 dims): physics problem template context
    #   - U_fault (3 dims): recurring capability fault subspace (ONLY present on diverging wrong steps!)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    U_op = Q[:, :8]
    U_ctx = Q[:, 8:14]
    U_fault = Q[:, 14:17]
    # True selective clean circuit (ground-truth Oracle):
    #   Keep `U_fault` as a clean residual subspace untouched by non-fault neurons 0..56 so
    #   intact & ordinary prompts stay strictly zero on U_fault (Oracle gets IntRMS=0.000, OrdRMS=0.000!).
    P_nonfault = torch.eye(d, dtype=torch.float64) - U_fault @ U_fault.T
    for b in range(n_blocks):
        stock[b][2][:56, :] = sim.bf16(stock[b][2][:56, :] @ P_nonfault)
        stock[b][1][:, 56:] = sim.bf16(U_fault @ torch.randn(3, 8, generator=g, dtype=torch.float64) * 1.2)
        stock[b][0][:, 56:] = sim.bf16(U_fault @ torch.randn(3, 8, generator=g, dtype=torch.float64) * 1.2)
        stock[b][2][56:, :] = sim.bf16(torch.randn(8, 3, generator=g, dtype=torch.float64) @ U_fault.T * 0.4)
    oracle = [[t.clone() for t in blk] for blk in stock]
    for b in range(2, n_blocks):
        # Oracle repairs the capability circuit in blocks 2..n_blocks-1 ONLY on the U_fault-gated neurons!
        delta_gate = U_fault @ torch.randn(3, 8, generator=g, dtype=torch.float64) * 0.8
        delta_down = torch.randn(8, 3, generator=g, dtype=torch.float64) @ U_fault.T * 1.4
        oracle[b][1][:, 56:] = sim.bf16(oracle[b][1][:, 56:] + delta_gate)
        oracle[b][2][56:, :] = sim.bf16(oracle[b][2][56:, :] + delta_down)

    def sample_cohort(n_wrong: int, n_right: int, steps_per: int = 6):
        rows = []
        is_w = []
        is_fault = []
        op_coords = []
        # Wrong answers: steps 0,1,2,4,5 are INTACT (pure operand + ctx), step 3 is DIVERGING (+ U_fault)
        for _ in range(n_wrong):
            op_vec = torch.randn(8, generator=g, dtype=torch.float64) * 1.2
            for si in range(steps_per):
                ctx_vec = torch.randn(6, generator=g, dtype=torch.float64) * 0.35
                step_op = op_vec + torch.randn(8, generator=g, dtype=torch.float64) * 0.3
                r0 = step_op @ U_op.T + ctx_vec @ U_ctx.T
                if si == 3:
                    f_cue = torch.tensor([1.2, 0.9, -0.8], dtype=torch.float64) + 0.15 * torch.randn(3, generator=g, dtype=torch.float64)
                    r0 = r0 + f_cue @ U_fault.T
                    is_fault.append(True)
                else:
                    is_fault.append(False)
                rows.append(r0)
                is_w.append(True)
                op_coords.append(step_op)
        # Right answers: same high-variance operands + ctx; step 3 has the clean descent cue
        for _ in range(n_right):
            op_vec = torch.randn(8, generator=g, dtype=torch.float64) * 1.2
            for si in range(steps_per):
                ctx_vec = torch.randn(6, generator=g, dtype=torch.float64) * 0.35
                step_op = op_vec + torch.randn(8, generator=g, dtype=torch.float64) * 0.3
                r0 = step_op @ U_op.T + ctx_vec @ U_ctx.T
                if si == 3:
                    f_cue = torch.tensor([1.2, 0.9, -0.8], dtype=torch.float64) + 0.15 * torch.randn(3, generator=g, dtype=torch.float64)
                    r0 = r0 + f_cue @ U_fault.T
                rows.append(r0)
                is_w.append(False)
                is_fault.append(False)
                op_coords.append(step_op)
        return torch.stack(rows), np.array(is_w, dtype=bool), np.array(is_fault, dtype=bool), torch.stack(op_coords)

    h0 = sample_cohort(15, 15)
    h1 = sample_cohort(15, 15)
    # Ordinary arithmetic prompts: SAME U_op operand subspace + independent ordinary context (NO U_fault!)
    ord_rows = []
    ord_ops = []
    for _ in range(40):
        op_v = torch.randn(8, generator=g, dtype=torch.float64) * 1.4
        other_v = torch.randn(d - 17, generator=g, dtype=torch.float64) * 0.3
        r0 = op_v @ U_op.T + other_v @ Q[:, 17:].T
        ord_rows.append(r0)
        ord_ops.append(op_v)
    ord_r0 = torch.stack(ord_rows)

    # Stock traces on wrong/intact/ordinary; oracle traces represent spotless correct computation on step 3!
    return dict(
        stock=stock,
        oracle=oracle,
        h0=h0,
        h1=h1,
        ord_r0=ord_r0,
        ord_ops=torch.stack(ord_ops),
        U_op=U_op,
        U_fault=U_fault,
        n_blocks=n_blocks,
        steps_per=6,
    )


def forward_traces(params, r0: torch.Tensor):
    turns, gains, states = [], [], []
    r = r0
    for blk in params:
        r, t, l = lw.block_forward(blk, r)
        turns.append(t)
        gains.append(l)
        states.append(r)
    return turns, gains, states


def build_clean_donors(world, split: str):
    """For wrong answers (Stock) and right answers (Oracle spotless), return Stock traces on W
    and Spotless Oracle traces on C (matching real Clean-60-v2 where C_clean is spotless!)."""
    r0, is_w, is_f, _ = world[split]
    with torch.no_grad():
        st_t, st_l, _ = forward_traces(world['stock'], r0)
        or_t, or_l, _ = forward_traces(world['oracle'], r0)
    # In real Clean-60-v2: wrong answers ran Stock; spotless correct answers ran the correct circuit (oracle).
    # For evaluation ground truth: on wrong answers, the TRUE spotless trace for that EXACT problem's own
    # numbers (m, v) is `or_t[b][is_f]` — which the training algorithm NEVER sees (it only sees the 15 OTHER
    # clean donors `or_t[b][~is_w]`, just like real Clean-60-v2!).
    return st_t, st_l, or_t, or_l


def solve_single_block_gn_with_metric(
    blk_params: list[torch.Tensor],
    blk_rem: list[torch.Tensor],
    r_in: torch.Tensor,
    t_star: torch.Tensor,
    l_star: torch.Tensor,
    fault_mask: np.ndarray,
    s_t: float,
    s_l: float,
    *,
    clean_metric_mask: np.ndarray | None = None,
    beta_mult: float = 1.0,
    use_trace_ratio_beta: bool = True,
    active_indices: tuple[int, ...] = (0, 1, 2, 3, 4),
    cg_iters: int = 8,
    ridge_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    hutch_probes: int = 8,
    seed: int = 7,
) -> tuple[list[torch.Tensor], list[torch.Tensor], float, float]:
    """Lean (i2)-(i4) + (j5) single-block floored Block-Jacobi GN-PCG with Augmented-Residual /
    Clean-Fisher Natural GN (`H_nat = J_w^T J_w + beta * J_c^T J_c + lam * D_floor^-1`, `r_c = 0`),
    where `beta = beta_mult * tr(J_w^T J_w) / tr(J_c^T J_c)` is derived via shared Hutchinson probes.
    """
    if clean_metric_mask is None or not clean_metric_mask.any():
        p_out, e_out, rho_out = lw.solve_single_block_gn(
            blk_params, blk_rem, r_in, t_star, l_star, fault_mask, s_t, s_l,
            active_indices=active_indices, cg_iters=cg_iters,
            ridge_grid=ridge_grid, hutch_probes=hutch_probes, seed=seed,
        )
        return p_out, e_out, rho_out, 0.0
    # Capture base clean turns/gains at `blk_params` ONLY to define the tangent Jacobian J_c
    # (exact Augmented-Residual / Clean Fisher Natural GN: r_c(base) = 0, RHS is strictly -J_w^T r_w!).
    with torch.no_grad():
        _, t_base, l_base = lw.block_forward(blk_params, r_in)
    t_comb = t_star.clone()
    l_comb = l_star.clone()
    t_comb[clean_metric_mask] = t_base[clean_metric_mask]
    l_comb[clean_metric_mask] = l_base[clean_metric_mask]

    n_rows = len(fault_mask)
    fault_idx = np.flatnonzero(fault_mask)
    if len(fault_idx) == 0:
        return [t.clone() for t in blk_params], [e.clone() for e in blk_rem], 1.0, 0.0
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

    def res_fn(params, w_mask, sqrt_beta: float):
        rw = lw.block_residuals(params, r_in, t_comb, l_comb, w_mask, s_t, s_l)
        if sqrt_beta <= 0.0:
            return rw
        rc = lw.block_residuals(params, r_in, t_comb, l_comb, clean_metric_mask, s_t, s_l) * sqrt_beta
        return torch.cat([rw, rc])

    def build_ops(train_mask, sqrt_beta: float):
        def jvp_fn(base_p, dirs):
            with torch.no_grad(), torch.autograd.forward_ad.dual_level():
                duals = []
                d_iter = iter(dirs)
                for i, t in enumerate(base_p):
                    if i in active_indices:
                        duals.append(torch.autograd.forward_ad.make_dual(t.detach(), next(d_iter).detach()))
                    else:
                        duals.append(t.detach())
                out = res_fn(duals, train_mask, sqrt_beta)
                r, q = torch.autograd.forward_ad.unpack_dual(out)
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
            r = res_fn(full, train_mask, sqrt_beta)
            scalar = (0.5 * (r * r).sum()) if vec_r is None else (r * vec_r).sum()
            grads = torch.autograd.grad(scalar, leaves, allow_unused=True)
            return r.detach(), [torch.zeros_like(lv) if g is None else g.detach() for lv, g in zip(leaves, grads)], leaves

        return jvp_fn, vjp_fn

    def estimate_traces_and_metric():
        """Derive dimensionless trace-ratio beta = beta_mult * tr(J_w^T J_w) / tr(J_c^T J_c) AND
        floored Block-Jacobi metric D_t using shared Rademacher Hutchinson probes (Inkling 2 Small)."""
        gen = torch.Generator(device='cpu').manual_seed(seed)
        _, vjp_w = build_ops(fault_mask, 0.0)
        rw0, _, lvs_w = vjp_w(blk_params)
        acc_w = [0.0 for _ in lvs_w]
        for _ in range(hutch_probes):
            vw = torch.where(torch.rand(rw0.shape, generator=gen) < 0.5, -1.0, 1.0).double()
            _, uw, _ = vjp_w(blk_params, vec_r=vw)
            for idx_l, u in enumerate(uw):
                acc_w[idx_l] += float((u * u).sum().item())
        tr_w_list = [a / hutch_probes for a in acc_w]
        tr_w = sum(tr_w_list)

        # Clean-only VJP (`r_c` alone) for exact trace tr(J_c^T J_c)
        def vjp_c(vec_r):
            leaves, full = [], []
            for i, t in enumerate(blk_params):
                if i in active_indices:
                    lv = t.detach().clone().requires_grad_(True)
                    leaves.append(lv); full.append(lv)
                else:
                    full.append(t.detach())
            rc_t = lw.block_residuals(full, r_in, t_comb, l_comb, clean_metric_mask, s_t, s_l)
            grads = torch.autograd.grad((rc_t * vec_r).sum(), leaves, allow_unused=True)
            return [torch.zeros_like(lv) if g is None else g.detach() for lv, g in zip(leaves, grads)]

        with torch.no_grad():
            rc0 = lw.block_residuals(blk_params, r_in, t_comb, l_comb, clean_metric_mask, s_t, s_l)
        acc_c = [0.0 for _ in lvs_w]
        for _ in range(hutch_probes):
            vc = torch.where(torch.rand(rc0.shape, generator=gen) < 0.5, -1.0, 1.0).double()
            uc = vjp_c(vc)
            for idx_l, u in enumerate(uc):
                acc_c[idx_l] += float((u * u).sum().item())
        tr_c_list = [a / hutch_probes for a in acc_c]
        tr_c = sum(tr_c_list)

        if use_trace_ratio_beta and tr_c > 1e-24 and tr_w > 0.0:
            beta_eff = beta_mult * (tr_w / tr_c)
        else:
            beta_eff = beta_mult

        # Combined curvature per tensor: h_t = (tr_w_t + beta_eff * tr_c_t) / numel_t (exact Lean h4!)
        h_bars = [(tw + beta_eff * tc) / max(lv.numel(), 1) for lv, tw, tc in zip(lvs_w, tr_w_list, tr_c_list)]
        pos_h = sorted(h for h in h_bars if h > 0.0 and math.isfinite(h))
        if not pos_h:
            return [0.0 for _ in lvs_w], beta_eff
        median_h = pos_h[len(pos_h) // 2]
        h_floor = (BF16_EPS * BF16_EPS) * median_h
        return [1.0 / max(h, h_floor) for h in h_bars], beta_eff

    def solve_for_ridge(jvp_fn, vjp_fn, g_list, d_metric, lam):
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

    d_shared, beta_eff = estimate_traces_and_metric()
    if not any(d > 0.0 for d in d_shared):
        return [t.clone() for t in blk_params], [e.clone() for e in blk_rem], 1.0, beta_eff
    sqrt_beta = math.sqrt(max(beta_eff, 0.0))

    jvp_all, vjp_all = build_ops(fault_mask, sqrt_beta)
    r_all, g_all, _ = vjp_all(blk_params)

    # 2-fold CV evaluated on held-out fault + clean Fisher drift (Inkling B2)
    base_cv = 0.0
    fold_ops = []
    for tr_m, va_m in fold_masks:
        jvp_fn, vjp_fn = build_ops(tr_m, sqrt_beta)
        _, g_tr, _ = vjp_fn(blk_params)
        with torch.no_grad():
            r_va0 = res_fn(blk_params, va_m, sqrt_beta)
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
                r_va = res_fn(cand, va_m, sqrt_beta)
                cv_loss += float((r_va * r_va).sum().item())
        if cv_loss < best_cv:
            best_cv = cv_loss
            best_lam = lam
    if best_lam is None:
        return [t.clone() for t in blk_params], [e.clone() for e in blk_rem], 1.0, beta_eff

    dx_all = solve_for_ridge(jvp_all, vjp_all, g_all, d_shared, best_lam)
    _, q_all = jvp_all(blk_params, dx_all)
    loss0 = float((r_all * r_all).sum().item())
    for bt in range(8):
        scale = 0.5 ** bt
        cand, cand_rem = apply_bf16_ef(blk_params, blk_rem, dx_all, scale)
        with torch.no_grad():
            r_c = res_fn(cand, fault_mask, sqrt_beta)
            loss_c = float((r_c * r_c).sum().item())
            if loss_c < loss0:
                pred_r = r_all + scale * q_all
                pred_drop = max(loss0 - float((pred_r * pred_r).sum().item()), 1e-24)
                rho = (loss0 - loss_c) / pred_drop
                return cand, cand_rem, rho, beta_eff
    return [t.clone() for t in blk_params], [e.clone() for e in blk_rem], 0.0, beta_eff


def run_mode(world, mode: str, r_scale: float = 1.0, n_passes: int = 3, use_clean_metric: bool = False, beta_mult: float = 1.0, include_all_clean: bool = True):
    stock = world['stock']
    n_blocks = world['n_blocks']
    steps_per = world['steps_per']
    h0_r0, h0_w, h0_f, _ = world['h0']
    h1_r0, h1_w, h1_f, _ = world['h1']
    ord_r0 = world['ord_r0']

    st0_t, st0_l, or0_t, or0_l = build_clean_donors(world, 'h0')
    st1_t, st1_l, or1_t, or1_l = build_clean_donors(world, 'h1')
    with torch.no_grad():
        st_ord_t, _, _ = forward_traces(stock, ord_r0)

    c0_step3 = np.flatnonzero((~h0_w) & (np.arange(len(h0_w)) % steps_per == 3))
    w0_fault = np.flatnonzero(h0_f)
    w1_fault = np.flatnonzero(h1_f)
    w1_intact = np.flatnonzero(h1_w & (~h1_f))
    c1_all = np.flatnonzero(~h1_w)

    # Precompute clean donor sets D_b (15 x d) and LOO clean resolution radius (mean & hull) per block
    clean_D_t = {}
    clean_D_l = {}
    s_t_mean, s_l_mean = {}, {}
    r_hull_t, r_hull_l = {}, {}
    for b in range(n_blocks):
        Dt = or0_t[b][c0_step3].numpy()  # (15, d)
        Dl = or0_l[b][c0_step3].numpy()  # (15,)
        clean_D_t[b] = Dt
        clean_D_l[b] = Dl
        nc = len(Dt)
        loo_s = (nc / (nc - 1.0)) ** 2
        s_t_mean[b] = max(float(((Dt - Dt.mean(0)) ** 2).sum(1).mean() * loo_s), 1e-12)
        s_l_mean[b] = max(float(((Dl - Dl.mean()) ** 2).mean() * loo_s), 1e-12)
        # Exact LOO convex-hull radius on the 15 spotless donors
        h_d_t, h_d_l = [], []
        for j in range(nc):
            others_t = np.delete(Dt, j, axis=0)
            others_l = np.delete(Dl, j, axis=0)
            p_t = proj_convex_hull_np(others_t, Dt[j])
            h_d_t.append(float(np.linalg.norm(Dt[j] - p_t)))
            lo, hi = float(others_l.min()), float(others_l.max())
            dl_j = float(Dl[j])
            h_d_l.append(max(0.0, lo - dl_j, dl_j - hi))
        r_hull_t[b] = float(np.sqrt(np.mean(np.square(h_d_t))))
        # Inkling B3: floor 1D gain LOO hull radius at gain LOO std so 1D gain keeps an honest dead zone!
        r_hull_l[b] = max(float(np.sqrt(np.mean(np.square(h_d_l)))), math.sqrt(s_l_mean[b]))

    cur = [[t.clone() for t in blk] for blk in stock]
    rem = [[torch.zeros_like(t) for t in blk] for blk in stock]
    active_all = (0, 1, 2, 3, 4)

    rows_out = []
    for p in range(1, n_passes + 1):
        with torch.no_grad():
            r_cur, _, _ = lw.block_forward(cur[0], h0_r0)
        rhos = []
        betas = []
        blocks_edited = 0
        for b in range(1, n_blocks):
            with torch.no_grad():
                _, t_cur, l_cur = lw.block_forward(cur[b], r_cur)
            t_star_b = t_cur.clone()
            l_star_b = l_cur.clone()
            mask_b = np.zeros_like(h0_f, dtype=bool)
            Dt = clean_D_t[b]
            Dl = clean_D_l[b]
            if mode == 'mean':
                cm_t = torch.tensor(Dt.mean(0), dtype=torch.float64)
                cm_l = float(Dl.mean())
                for idx in w0_fault:
                    t_star_b[idx] = cm_t
                    l_star_b[idx] = cm_l
                    mask_b[idx] = True
                st_b, sl_b = s_t_mean[b], s_l_mean[b]
            elif mode == 'oracle':
                for idx in w0_fault:
                    t_star_b[idx] = or0_t[b][idx]
                    l_star_b[idx] = or0_l[b][idx]
                    mask_b[idx] = True
                st_b, sl_b = s_t_mean[b], s_l_mean[b]
            elif mode == 'hull_ball':
                rt = r_scale * r_hull_t[b]
                rl = r_scale * r_hull_l[b]
                lo_l, hi_l = float(Dl.min()), float(Dl.max())
                for idx in w0_fault:
                    x_t = t_cur[idx].numpy()
                    p_t = proj_convex_hull_np(Dt, x_t)
                    u_t = x_t - p_t
                    dist_t = float(np.linalg.norm(u_t))
                    # Lean (j3): exact dead-zone tube projection
                    if dist_t > rt:
                        s_t_fac = 1.0 - rt / dist_t
                        t_tube = x_t - s_t_fac * u_t
                        active_t = True
                    else:
                        t_tube = x_t
                        active_t = False
                    x_l = float(l_cur[idx].item())
                    if x_l < lo_l - rl:
                        l_tube = lo_l - rl
                        active_l = True
                    elif x_l > hi_l + rl:
                        l_tube = hi_l + rl
                        active_l = True
                    else:
                        l_tube = x_l
                        active_l = False
                    t_star_b[idx] = torch.tensor(t_tube, dtype=torch.float64)
                    l_star_b[idx] = l_tube
                    if active_t or active_l:
                        mask_b[idx] = True
                # Use true clean LOO scales (s_t_mean, s_l_mean) so 1D gain never blows up 1000x!
                st_b, sl_b = s_t_mean[b], s_l_mean[b]
            else:
                raise ValueError(mode)

            if mask_b.any():
                blocks_edited += 1
                if not use_clean_metric:
                    c_metric_m = None
                elif include_all_clean:
                    c_metric_m = (~h0_w)  # Inkling B1: ALL steps of spotless correct answers (including step 3!)
                else:
                    c_metric_m = (~h0_w) & (np.arange(len(h0_w)) % steps_per != 3)
                cur[b], rem[b], rho_b, beta_b = solve_single_block_gn_with_metric(
                    cur[b], rem[b], r_cur, t_star_b, l_star_b, mask_b, st_b, sl_b,
                    clean_metric_mask=c_metric_m,
                    beta_mult=beta_mult,
                    use_trace_ratio_beta=True,
                    active_indices=active_all,
                    seed=17 + 100 * p + b,
                )
                rhos.append(rho_b)
                betas.append(beta_b)
            with torch.no_grad():
                r_cur, _, _ = lw.block_forward(cur[b], r_cur)

        # Evaluate honestly on strictly UNSEEN Half 1 against the TRUE same-problem Oracle spotless trace!
        with torch.no_grad():
            ed1_t, _, _ = forward_traces(cur, h1_r0)
            ed_ord_t, _, _ = forward_traces(cur, ord_r0)

        # 1. TRUE unseen capability repair: how much of ||ed1 - or1||^2 vs ||st1 - or1||^2 closed on w1_fault
        #    (Note: `or1` has the EXACT SAME problem-specific operands as `st1`, differing ONLY in the capability!)
        base_true = sum(float(((st1_t[b][w1_fault] - or1_t[b][w1_fault]) ** 2).sum().item()) for b in range(2, n_blocks))
        now_true = sum(float(((ed1_t[b][w1_fault] - or1_t[b][w1_fault]) ** 2).sum().item()) for b in range(2, n_blocks))
        true_repair_pct = (1.0 - now_true / max(base_true, 1e-12)) * 100.0

        # 2. Unseen active move vs intact move vs right move vs ordinary arithmetic move (normalized by ||T||)
        act_rms, int_rms, rgt_rms, ord_rms = [], [], [], []
        for b in range(1, n_blocks):
            tn_a = float(torch.sqrt((st1_t[b][w1_fault] ** 2).sum(1).mean()).item())
            tn_i = float(torch.sqrt((st1_t[b][w1_intact] ** 2).sum(1).mean()).item())
            tn_r = float(torch.sqrt((st1_t[b][c1_all] ** 2).sum(1).mean()).item())
            tn_o = float(torch.sqrt((st_ord_t[b] ** 2).sum(1).mean()).item())
            act_rms.append(float(torch.sqrt(((ed1_t[b][w1_fault] - st1_t[b][w1_fault]) ** 2).sum(1).mean()).item()) / max(tn_a, 1e-12))
            int_rms.append(float(torch.sqrt(((ed1_t[b][w1_intact] - st1_t[b][w1_intact]) ** 2).sum(1).mean()).item()) / max(tn_i, 1e-12))
            rgt_rms.append(float(torch.sqrt(((ed1_t[b][c1_all] - st1_t[b][c1_all]) ** 2).sum(1).mean()).item()) / max(tn_r, 1e-12))
            ord_rms.append(float(torch.sqrt(((ed_ord_t[b] - st_ord_t[b]) ** 2).sum(1).mean()).item()) / max(tn_o, 1e-12))

        # 3. Operand/number-identity distortion on ordinary arithmetic (projection onto U_op at final block!)
        U_op = world['U_op']
        op_diff = float(((ed_ord_t[-1] - st_ord_t[-1]) @ U_op).norm(dim=1).mean().item())
        op_orig = float((st_ord_t[-1] @ U_op).norm(dim=1).mean().item())
        op_dist_pct = op_diff / max(op_orig, 1e-12) * 100.0

        # 4. Peak single-tensor dW/W
        max_dw = max(
            float((cur[b][i] - stock[b][i]).norm().item() / max(stock[b][i].norm().item(), 1e-12) * 100.0)
            for b in range(1, n_blocks) for i in active_all
        )
        sel = float(np.median(act_rms) / max(np.median(int_rms), 1e-12))
        rows_out.append(dict(
            pass_idx=p,
            blocks_edited=blocks_edited,
            true_h1_repair_pct=true_repair_pct,
            act_rms=float(np.median(act_rms)),
            int_rms=float(np.median(int_rms)),
            rgt_rms=float(np.median(rgt_rms)),
            ord_rms=float(np.median(ord_rms)),
            sel=sel,
            op_dist_pct=op_dist_pct,
            max_dw=max_dw,
            med_rho=float(np.median(rhos)) if rhos else 1.0,
            med_beta=float(np.median(betas)) if betas else 0.0,
        ))
    return rows_out


def main() -> None:
    seeds = (42, 101, 2026)
    configs = [
        ('1. Point-Mean (D-only, v1)', 'mean', 0.0, False, 1.0, False),
        ('2. Point-Mean + TraceRatio 1.0x', 'mean', 0.0, True, 1.0, True),
        ('3. Hull+1.0*r + TraceRatio 0.5x', 'hull_ball', 1.0, True, 0.5, True),
        ('4. Hull+1.0*r + TraceRatio 1.0x', 'hull_ball', 1.0, True, 1.0, True),
        ('5. Hull+1.0*r + TraceRatio 2.0x', 'hull_ball', 1.0, True, 2.0, True),
        ('6. Hull+1.0*r + TR 1.0x (no-s3)', 'hull_ball', 1.0, True, 1.0, False),
        ('7. Oracle + TraceRatio 1.0x', 'oracle', 0.0, True, 1.0, True),
    ]
    print('=== 3-Seed Mean (seeds=42,101,2026) Pass-2 & Pass-3 — Inkling 2 Small Derived Trace-Ratio Beta ===')
    print(f'{"Method":34s} | {"Pass":>4s} | {"TrueH1Rep":>9s} | {"IntRMS":>6s} | {"Sel":>6s} | {"OrdRMS":>6s} | {"OpDist%":>7s} | {"MaxDW%":>6s} | {"Beta":>5s} | {"Rho":>4s}')
    print('-' * 116)
    worlds = [make_operand_rich_world(seed=s) for s in seeds]
    for label, mode, rs, ucm, bm, all_c in configs:
        per_seed = [run_mode(w, mode, r_scale=rs, n_passes=3, use_clean_metric=ucm, beta_mult=bm, include_all_clean=all_c) for w in worlds]
        for pi in (1, 2):  # Pass 2 and Pass 3
            vals = [ps[pi] for ps in per_seed]
            print(
                f'{label:34s} |  P{pi+1}  | '
                f'{np.mean([v["true_h1_repair_pct"] for v in vals]):+8.2f}% | '
                f'{np.mean([v["int_rms"] for v in vals]):6.3f} | '
                f'{np.mean([v["sel"] for v in vals]):5.2f}x | '
                f'{np.mean([v["ord_rms"] for v in vals]):6.3f} | '
                f'{np.mean([v["op_dist_pct"] for v in vals]):6.2f}% | '
                f'{np.mean([v["max_dw"] for v in vals]):5.2f}% | '
                f'{np.mean([v["med_beta"] for v in vals]):5.2f} | '
                f'{np.mean([v["med_rho"] for v in vals]):4.2f}'
            )
        print('-' * 116)


if __name__ == '__main__':
    main()
