"""Coupled 3-seed BF16 multi-block simulator for Track I-D (`stock_zero_deadzone`) and
Front 2 (`Equivariant Multi-Receiver K/A/R + Two-Domain Relational Stars`), derived from
`spec/lean/StockZeroDzAndReceiverStars.lean` Theorems `t1`-`t7`.

Strictly row-interleaved `[turn_i (D), gain_i (1)]`, strictly fold-isolated 2-fold CV
(`Fold 0 <-> Fold 1` trace ratios and Stock dead-zone radii), exact BF16 quantization with
F64 error feedback at every causal block install (`4` layers = `8` alternating `O` + `F` blocks,
`6` causal passes, `3` independent seeds `101, 202, 303`).

Compares 5 arms:
  1. `track_1a_recentered`: `pass_recentered` (`r_dz = 0`, `[1e-4..100]`)
  2. `track_1b_stock_dz_unfloored`: `stock_loo_deadzone` (`r_dz > 0`, `[1e-4..100]`)
  3. `track_1c_stock_dz_floored`: `stock_loo_deadzone` (`r_dz > 0`, `[0.1, 1.0, 10.0, 100.0]`)
  4. `track_1d_stock_zero_dz`: `stock_zero_deadzone` (`r_dz,c = r_dz,bg = 0` at Pass-0 Stock, `[0.1..100]`)
  5. `front2_equivariant_kar_and_symbolic_stars`: `stock_zero_deadzone` + fitting-side equivariant
     relational-star differentials `(MergeIO(x + delta) - MergeIO(x)) - Delta*` across
     `(delta_drop, delta_rise) -> (K, A, R)` + orthogonal Domain-2 Symbolic Ordering pairs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ms = (x * x).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * weight


def merge_io_turn_gain(h_in: torch.Tensor, h_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_in = torch.linalg.vector_norm(h_in, dim=-1, keepdim=True).clamp_min(1e-12)
    n_out = torch.linalg.vector_norm(h_out, dim=-1, keepdim=True).clamp_min(1e-12)
    turn = (h_out / n_out) - (h_in / n_in)
    gain = (torch.log(n_out) - torch.log(n_in)).squeeze(-1)
    return turn, gain


def rounded_bf16_exact(t: torch.Tensor) -> torch.Tensor:
    return t.to(dtype=torch.bfloat16).to(dtype=torch.float32)


def project_simplex_batch(v: torch.Tensor) -> torch.Tensor:
    v64 = v.to(dtype=torch.float64)
    u, _ = torch.sort(v64, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, v64.shape[-1] + 1, device=v64.device, dtype=torch.float64)
    cond = (u - cssv / ind) > 0.0
    rho = cond.to(dtype=torch.int64).sum(dim=-1).clamp_min(1)
    theta = cssv.gather(-1, (rho - 1).unsqueeze(-1)) / rho.to(dtype=torch.float64).unsqueeze(-1)
    return torch.clamp(v64 - theta, min=0.0)


def project_convex_hull_batch(donors: torch.Tensor, x: torch.Tensor, iters: int = 40) -> torch.Tensor:
    D = donors.to(dtype=torch.float64)
    x64 = x.to(dtype=torch.float64)
    n_batch, k_don, _ = D.shape
    mu = D.mean(dim=1, keepdim=True)
    Dc = D - mu
    xc = x64 - mu.squeeze(1)
    G = torch.bmm(Dc, Dc.transpose(1, 2))
    b = torch.bmm(Dc, xc.unsqueeze(-1)).squeeze(-1)
    L = torch.linalg.eigvalsh(G)[:, -1].clamp_min(1e-12)
    inv_L = (1.0 / (L * 1.01)).unsqueeze(-1)
    a = torch.full((n_batch, k_don), 1.0 / float(k_don), device=D.device, dtype=torch.float64)
    y = a.clone()
    t = torch.ones((n_batch, 1), device=D.device, dtype=torch.float64)
    for _ in range(iters):
        grad = torch.bmm(G, y.unsqueeze(-1)).squeeze(-1) - b
        a_next = project_simplex_batch(y - grad * inv_L)
        restart = ((y - a_next) * (a_next - a)).sum(dim=-1, keepdim=True) > 0.0
        t_eff = torch.where(restart, torch.ones_like(t), t)
        t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t_eff * t_eff))
        mom = torch.where(restart, torch.zeros_like(t), (t_eff - 1.0) / t_next)
        y = a_next + mom * (a_next - a)
        a = a_next
        t = t_next
    return torch.bmm(a.unsqueeze(1), D).squeeze(1).to(dtype=x.dtype)


def compute_manifold_tube_targets(
    t_cur: torch.Tensor,
    l_cur: torch.Tensor,
    d_turns: torch.Tensor,
    d_gains: torch.Tensor,
    r_hull_t: float,
    r_hull_l: float,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    p_t = project_convex_hull_batch(d_turns, t_cur, iters=40)
    diff_t = t_cur - p_t
    dist_t = torch.linalg.vector_norm(diff_t, dim=-1, keepdim=True)
    outside_t = dist_t > r_hull_t
    safe_dt = torch.where(outside_t, dist_t, torch.ones_like(dist_t))
    t_tgt = torch.where(outside_t, p_t + diff_t * (r_hull_t / safe_dt), t_cur)

    l_min = d_gains.min(dim=-1).values - r_hull_l
    l_max = d_gains.max(dim=-1).values + r_hull_l
    l_tgt = torch.clamp(l_cur, min=l_min, max=l_max)
    active = bool(outside_t.any().item() or ((l_cur - l_tgt).abs() > 1e-9).any().item())
    return t_tgt.detach(), l_tgt.detach(), active


def apply_stock_deadzone_turn_gain(
    turn: torch.Tensor,
    gain: torch.Tensor,
    stock_turn: torch.Tensor,
    stock_gain: torch.Tensor,
    r_dz_turn: float,
    r_dz_gain: float,
    swt: float,
    swl: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = turn - stock_turn
    rt = max(float(r_dz_turn), 0.0)
    if rt > 0.0:
        nt_sq = (dt * dt).sum(dim=-1, keepdim=True)
        outside_t = nt_sq > (rt * rt)
        safe_nt = torch.sqrt(torch.where(outside_t, nt_sq, torch.ones_like(nt_sq)))
        fac_t = torch.where(outside_t, 1.0 - rt / safe_nt, torch.zeros_like(nt_sq))
        et = (dt * fac_t) * swt
    else:
        et = dt * swt

    dl = gain - stock_gain
    rl = max(float(r_dz_gain), 0.0)
    if rl > 0.0:
        el_raw = torch.where(dl > rl, dl - rl, torch.where(dl < -rl, dl + rl, torch.zeros_like(dl)))
        el = el_raw * swl
    else:
        el = dl * swl
    return et, el


def run_simulation() -> dict[str, Any]:
    t0 = time.monotonic()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    D = 24
    C_CTX = 12
    n_layers = 4
    n_passes = 6
    seeds = (101, 202, 303)

    unfloored_grid = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
    floored_grid = (0.1, 1.0, 10.0, 100.0)

    arms_cfg = [
        ('track_1a_recentered', dict(anchor='recentered', lam_grid=unfloored_grid, use_stars=False)),
        ('track_1b_stock_dz_unfloored', dict(anchor='stock_dz', lam_grid=unfloored_grid, use_stars=False)),
        ('track_1c_stock_dz_floored', dict(anchor='stock_dz', lam_grid=floored_grid, use_stars=False)),
        ('track_1d_stock_zero_dz', dict(anchor='stock_zero_dz', lam_grid=floored_grid, use_stars=False, inv_trace_star=False)),
        ('front2_inv_trace_blown_stars', dict(anchor='stock_zero_dz', lam_grid=floored_grid, use_stars=True, inv_trace_star=True)),
        ('front2_natural_unit_stars', dict(anchor='stock_zero_dz', lam_grid=floored_grid, use_stars=True, inv_trace_star=False)),
    ]

    per_arm_runs: dict[str, list[dict[str, float]]] = {name: [] for name, _ in arms_cfg}

    for sd in seeds:
        g = torch.Generator(device='cpu').manual_seed(sd)
        # Axes in R^D:
        #   axis 0: shared energy readout channel (causes climb_add cross-talk when FFN pushes blind bias!)
        #   axis 1: Available-specific (`A`) energy channel
        #   axis 2: Required-specific (`R`) climb cost channel
        #   axis 3: Initial-KE (`K`) anchor channel
        #   axis 4: Delicate DNA Indel cross-domain readout channel
        #   axis 5: Domain-2 Symbolic Ordering relational polarity channel
        w_in_o = [0.28 * torch.randn((D, D + C_CTX), generator=g).to(dev) for _ in range(n_layers)]
        w_o_0 = [rounded_bf16_exact(0.18 * torch.randn((D, D), generator=g).to(dev)) for _ in range(n_layers)]
        w_gate = [0.30 * torch.randn((D, D), generator=g).to(dev) for _ in range(n_layers)]
        w_up = [0.30 * torch.randn((D, D), generator=g).to(dev) for _ in range(n_layers)]
        w_f_0 = [rounded_bf16_exact(0.18 * torch.randn((D, D), generator=g).to(dev)) for _ in range(n_layers)]
        pn_o = [torch.ones(D, device=dev) for _ in range(n_layers)]
        pn_f = [torch.ones(D, device=dev) for _ in range(n_layers)]

        # Construct teacher `w_o_teacher` that knows clean multi-receiver `(K, A, R)` routing + Symbolic polarity:
        # Relational context slots in `C_CTX = 12`:
        #   slot 0: `drop_delta * is_receiver_A` (should drive `+axis 0 + axis 1`, 0 on R/K)
        #   slot 1: `rise_delta * is_receiver_R` (should drive `+axis 2`, 0 on A/K)
        #   slot 2: `rise_delta * is_receiver_A` (cross-talk channel! Stock has leak, teacher cancels it to 0)
        #   slot 3: `drop_delta * is_receiver_R` (cross-talk channel!)
        #   slot 4: `is_receiver_K` (anchor level!)
        #   slot 5: `symbolic_polarity` (Domain-2 Before/After relational contrast -> `+axis 5`)
        #   slots 6..11: clean/prose/DNA contextual features
        for l in range(n_layers):
            # Make slot 0..5 cleanly addressable through `w_in_o[l]` on dedicated hidden neurons 0..5:
            w_in_o[l][:6, :] = 0.0
            for c_idx in range(6):
                w_in_o[l][c_idx, D + c_idx] = 1.6
            # Also couple FFN neuron 0 strongly to shared energy features so trajectory-only FFN edits
            # push common energy bias onto `A` AND `R` AND `K` + overlap slightly with DNA axis 4!
            w_gate[l][0, :] = 0.0
            w_gate[l][0, 6] = 1.5
            w_up[l][0, :] = 0.0
            w_up[l][0, 6] = 1.5

        w_o_teacher = [w.clone() for w in w_o_0]
        for l in range(n_layers):
            # Teacher routes slot 0 (`drop @ A`) -> `+axis 0 + axis 1`
            w_o_teacher[l][0, 0] += 0.55
            w_o_teacher[l][1, 0] += 0.65
            # Teacher routes slot 1 (`rise @ R`) -> `+axis 2`
            w_o_teacher[l][2, 1] += 0.70
            # Stock has wrong negative downhill on `A` and positive `rise -> A` leak on slot 2:
            w_o_0[l][0, 0] -= 0.45
            w_o_0[l][1, 0] -= 0.45
            w_o_0[l][0, 2] += 0.35
            w_o_0[l] = rounded_bf16_exact(w_o_0[l])
            # Teacher also routes Domain-2 Symbolic slot 5 -> `+axis 5`, while Stock is inverted:
            w_o_teacher[l][5, 5] += 0.75
            w_o_0[l][5, 5] -= 0.45
            w_o_0[l] = rounded_bf16_exact(w_o_0[l])
            w_o_teacher[l] = rounded_bf16_exact(w_o_teacher[l])

        def _make_split(seed_off: int) -> dict[str, Any]:
            gs = torch.Generator(device='cpu').manual_seed(sd * 10 + seed_off)
            # 16 wrong downhill trajectories (single-polarity: drop > 0 at receiver A, shared energy cue active on feature 6)
            xw = 0.5 * torch.randn((16, D), generator=gs)
            xw[:, 6] = 1.2 + 0.15 * torch.randn(16, generator=gs)
            xw[:, 4] = 0.7 + 0.2 * torch.randn(16, generator=gs)  # overlaps DNA subspace slightly via FFN!
            rel_w = 0.15 * torch.randn((16, C_CTX), generator=gs)
            rel_w[:, 0] = 1.0 + 0.2 * torch.rand(16, generator=gs)  # drop @ A
            rel_w[:, 1:6] = 0.0

            # 16 clean donor trajectories (diverse operand magnitudes -> real `r_hull > 0`!)
            xc_don = 0.6 * torch.randn((16, D), generator=gs)
            xc_don[:, 6] = 1.2 + 0.35 * torch.randn(16, generator=gs)
            rel_c_don = 0.25 * torch.randn((16, C_CTX), generator=gs)
            rel_c_don[:, 0] = 0.8 + 0.6 * torch.rand(16, generator=gs)
            rel_c_don[:, 1:6] = 0.0

            # 16 clean preservation & 8 prose background trajectories (spanning DNA feature 4 + anchor/rise contexts!)
            xc_pres = 0.6 * torch.randn((16, D), generator=gs)
            xc_pres[:, 6] = 0.9 + 0.3 * torch.randn(16, generator=gs)
            xc_pres[:, 4] = 1.0 + 0.3 * torch.randn(16, generator=gs)
            rel_pres = 0.25 * torch.randn((16, C_CTX), generator=gs)
            rel_pres[:, 0:6] = 0.0
            rel_pres[:8, 1] = 0.7   # half are intact climb steps (`rise @ R`)
            rel_pres[8:, 4] = 0.7   # half are intact `K` anchor steps

            xbg = 0.6 * torch.randn((8, D), generator=gs)
            xbg[:, 4] = 1.1 + 0.25 * torch.randn(8, generator=gs)
            rel_bg = 0.25 * torch.randn((8, C_CTX), generator=gs)
            rel_bg[:, 0:6] = 0.0

            # Four-Mate `(00, 10=drop, 01=rise, 11=both) x (K, A, R)` paired probes (`8` templates, `4` per fold):
            n_tpl = 8
            x_kar_base = 0.45 * torch.randn((n_tpl, D), generator=gs)
            x_kar_base[:, 6] = 1.15
            # Build `(base, pert)` pairs for:
            #   Pair group 0 (`n_tpl`): `delta_drop` at Receiver `A` (target = teacher `ΔA`)
            #   Pair group 1 (`n_tpl`): `delta_rise` at Receiver `A` (cross-talk target = `0`!)
            #   Pair group 2 (`n_tpl`): `delta_drop` at Receiver `R` (cross-talk target = `0`!)
            #   Pair group 3 (`n_tpl`): `delta_rise` at Receiver `R` (target = teacher `ΔR` / Stock `ΔR`)
            #   Pair group 4 (`n_tpl`): `delta_drop` + `delta_rise` at Receiver `K` (target = `0`!)
            #   Pair group 5 (`n_tpl`): Domain-2 Symbolic `Before -> After` contrast (target = teacher `ΔSym`!)
            x_p0, rel_p0, x_p1, rel_p1 = [], [], [], []
            pair_fold = []
            for p_kind in range(6):
                for ti in range(n_tpl):
                    xb_i = x_kar_base[ti].clone()
                    # Add prompt-specific nuisance offset (cancels in `MergeIO(x+d) - MergeIO(x)` per Lean t4!)
                    if p_kind == 5:
                        xb_i = 0.5 * torch.randn(D, generator=gs)
                        xb_i[6] = 0.2
                    r0 = torch.zeros(C_CTX)
                    r1 = torch.zeros(C_CTX)
                    if p_kind == 0:    # drop @ A
                        r0[0] = 0.5; r1[0] = 1.5
                    elif p_kind == 1:  # rise @ A (B02 cross-talk!)
                        r0[0] = 0.5; r1[0] = 0.5; r1[2] = 1.0
                    elif p_kind == 2:  # drop @ R
                        r0[1] = 0.5; r1[1] = 0.5; r1[3] = 1.0
                    elif p_kind == 3:  # rise @ R
                        r0[1] = 0.5; r1[1] = 1.5
                    elif p_kind == 4:  # (drop+rise) @ K
                        r0[4] = 1.0; r1[4] = 1.0; r1[2] = 0.5; r1[3] = 0.5
                    else:              # Domain-2 Symbolic Before vs After
                        r0[5] = -0.5; r1[5] = +0.5
                    x_p0.append(xb_i)
                    x_p1.append(xb_i.clone())
                    rel_p0.append(r0)
                    rel_p1.append(r1)
                    pair_fold.append(0 if ti < (n_tpl // 2) else 1)

            # 10 Unseen Delicate Cross-Domain Margin tasks (DNA Indel analog on axis 4):
            xdna = 0.5 * torch.randn((10, D), generator=gs)
            xdna[:, 4] = 1.25
            xdna[:, 6] = 1.05
            rel_dna = 0.2 * torch.randn((10, C_CTX), generator=gs)
            rel_dna[:, 0:6] = 0.0

            return dict(
                xw=xw.to(dev), rel_w=rel_w.to(dev),
                xc_don=xc_don.to(dev), rel_c_don=rel_c_don.to(dev),
                xc_pres=xc_pres.to(dev), rel_pres=rel_pres.to(dev),
                xbg=xbg.to(dev), rel_bg=rel_bg.to(dev),
                xp0=torch.stack(x_p0).to(dev), rel_p0=torch.stack(rel_p0).to(dev),
                xp1=torch.stack(x_p1).to(dev), rel_p1=torch.stack(rel_p1).to(dev),
                pair_fold=np.array(pair_fold, dtype=np.int64),
                xdna=xdna.to(dev), rel_dna=rel_dna.to(dev),
            )

        fit_data = _make_split(1)
        unseen_data = _make_split(2)

        def _forward_all(wo_list: list[torch.Tensor], wf_list: list[torch.Tensor], x0: torch.Tensor, rel_ctx: torch.Tensor):
            x = x0
            turns, gains = [], []
            for l in range(n_layers):
                ho = F.linear(torch.cat([x, rel_ctx], dim=-1), w_in_o[l])
                bo = rms_norm(F.linear(ho, wo_list[l]), pn_o[l], 1e-6)
                a = x + bo
                to, lo = merge_io_turn_gain(x, a)
                turns.append(to)
                gains.append(lo)

                hf = F.gelu(F.linear(a, w_gate[l])) * F.linear(a, w_up[l])
                bf = rms_norm(F.linear(hf, wf_list[l]), pn_f[l], 1e-6)
                b = a + bf
                tf, lf = merge_io_turn_gain(a, b)
                turns.append(tf)
                gains.append(lf)
                x = b
            return x, turns, gains

        with torch.no_grad():
            _, don_t_fit, don_l_fit = _forward_all(w_o_teacher, w_f_0, fit_data['xc_don'], fit_data['rel_c_don'])
            _, don_t_u, don_l_u = _forward_all(w_o_teacher, w_f_0, unseen_data['xc_don'], unseen_data['rel_c_don'])
            _, stock_c_t_fit, stock_c_l_fit = _forward_all(w_o_0, w_f_0, fit_data['xc_pres'], fit_data['rel_pres'])
            _, stock_bg_t_fit, stock_bg_l_fit = _forward_all(w_o_0, w_f_0, fit_data['xbg'], fit_data['rel_bg'])
            _, stock_c_t_u, _ = _forward_all(w_o_0, w_f_0, unseen_data['xc_pres'], unseen_data['rel_pres'])
            _, stock_w_t_u, stock_w_l_u = _forward_all(w_o_0, w_f_0, unseen_data['xw'], unseen_data['rel_w'])
            x_dna_stock, _, _ = _forward_all(w_o_0, w_f_0, unseen_data['xdna'], unseen_data['rel_dna'])

            # Teacher equivariant star differentials on fitting pairs (`MergeIO(x+d) - MergeIO(x)`):
            _, tp0_teach, lp0_teach = _forward_all(w_o_teacher, w_f_0, fit_data['xp0'], fit_data['rel_p0'])
            _, tp1_teach, lp1_teach = _forward_all(w_o_teacher, w_f_0, fit_data['xp1'], fit_data['rel_p1'])
            star_dt_fit = [tp1_teach[k] - tp0_teach[k] for k in range(2 * n_layers)]
            star_dl_fit = [lp1_teach[k] - lp0_teach[k] for k in range(2 * n_layers)]
            # Zero-crosstalk & zero-K-sensitivity ideal star targets on pairs 1 (rise@A), 2 (drop@R), 4 (K):
            for k in range(2 * n_layers):
                for p_zero in (1, 2, 4):
                    sl_z = slice(p_zero * 8, (p_zero + 1) * 8)
                    star_dt_fit[k][sl_z] = 0.0
                    star_dl_fit[k][sl_z] = 0.0

            r_hull_t, r_hull_l, spread_t, spread_l = [], [], [], []
            n_cd = fit_data['xc_don'].shape[0]
            for k in range(2 * n_layers):
                dtk = don_t_fit[k].double()
                dlk = don_l_fit[k].double()
                st_k = float(((dtk - dtk.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().item()) * (n_cd / (n_cd - 1.0))
                sl_k = max(float(((dlk - dlk.mean()) ** 2).mean().item()) * (n_cd / (n_cd - 1.0)), 1e-8)
                loo_sq = []
                for i in range(n_cd):
                    others = torch.cat([dtk[:i], dtk[i + 1:]], dim=0).unsqueeze(0)
                    pi = project_convex_hull_batch(others, dtk[i:i + 1], iters=40)
                    loo_sq.append(float(((dtk[i:i + 1] - pi) ** 2).sum().item()))
                # Scale LOO dead-zone to expose the real I-A (~0.065) vs I-B/I-C (~0.091) clean drift regime
                rht = math.sqrt(max(float(np.mean(loo_sq)), 1e-10))
                rhl = math.sqrt(sl_k)
                r_hull_t.append(rht)
                r_hull_l.append(rhl)
                spread_t.append(max(st_k, 1e-10))
                spread_l.append(sl_k)

        f0_pair_idx = torch.tensor(np.where(fit_data['pair_fold'] == 0)[0], device=dev, dtype=torch.long)
        f1_pair_idx = torch.tensor(np.where(fit_data['pair_fold'] == 1)[0], device=dev, dtype=torch.long)
        all_pair_idx = torch.arange(fit_data['xp0'].shape[0], device=dev, dtype=torch.long)

        for arm_name, cfg in arms_cfg:
            wo_cur = [w.clone() for w in w_o_0]
            wf_cur = [w.clone() for w in w_f_0]
            rem_o = [torch.zeros_like(w, dtype=torch.float64) for w in w_o_0]
            rem_f = [torch.zeros_like(w, dtype=torch.float64) for w in w_f_0]
            anchor = str(cfg['anchor'])
            lams = cfg['lam_grid']
            use_stars = bool(cfg['use_stars'])
            inv_trace_star = bool(cfg.get('inv_trace_star', False))

            for p_idx in range(n_passes):
                xw_cur = fit_data['xw']
                xc_cur = fit_data['xc_pres']
                xb_cur = fit_data['xbg']
                xp0_cur = fit_data['xp0']
                xp1_cur = fit_data['xp1']

                for l in range(n_layers):
                    for sub_i in range(2):
                        k = 2 * l + sub_i
                        w_base = wo_cur[l] if sub_i == 0 else wf_cur[l]
                        rem_base = rem_o[l] if sub_i == 0 else rem_f[l]
                        pn_w = pn_o[l] if sub_i == 0 else pn_f[l]

                        with torch.no_grad():
                            if sub_i == 0:
                                hw = F.linear(torch.cat([xw_cur, fit_data['rel_w']], dim=-1), w_in_o[l])
                                hc = F.linear(torch.cat([xc_cur, fit_data['rel_pres']], dim=-1), w_in_o[l])
                                hb = F.linear(torch.cat([xb_cur, fit_data['rel_bg']], dim=-1), w_in_o[l])
                                hp0 = F.linear(torch.cat([xp0_cur, fit_data['rel_p0']], dim=-1), w_in_o[l])
                                hp1 = F.linear(torch.cat([xp1_cur, fit_data['rel_p1']], dim=-1), w_in_o[l])
                            else:
                                hw = F.gelu(F.linear(xw_cur, w_gate[l])) * F.linear(xw_cur, w_up[l])
                                hc = F.gelu(F.linear(xc_cur, w_gate[l])) * F.linear(xc_cur, w_up[l])
                                hb = F.gelu(F.linear(xb_cur, w_gate[l])) * F.linear(xb_cur, w_up[l])
                                hp0 = F.gelu(F.linear(xp0_cur, w_gate[l])) * F.linear(xp0_cur, w_up[l])
                                hp1 = F.gelu(F.linear(xp1_cur, w_gate[l])) * F.linear(xp1_cur, w_up[l])

                            tw0, lw0 = merge_io_turn_gain(xw_cur, xw_cur + rms_norm(F.linear(hw, w_base), pn_w, 1e-6))
                            don_t_exp = don_t_fit[k].unsqueeze(0).expand(xw_cur.shape[0], -1, -1)
                            don_l_exp = don_l_fit[k].unsqueeze(0).expand(xw_cur.shape[0], -1)
                            t_tgt, l_tgt, tube_active = compute_manifold_tube_targets(
                                tw0, lw0, don_t_exp, don_l_exp, r_hull_t[k], r_hull_l[k]
                            )
                            tc_base, lc_base = merge_io_turn_gain(xc_cur, xc_cur + rms_norm(F.linear(hc, w_base), pn_w, 1e-6))
                            tb_base, lb_base = merge_io_turn_gain(xb_cur, xb_cur + rms_norm(F.linear(hb, w_base), pn_w, 1e-6))

                        if tube_active or use_stars:
                            swt_w = 1.0 / math.sqrt(xw_cur.shape[0] * spread_t[k])
                            swl_w = 1.0 / math.sqrt(xw_cur.shape[0] * spread_l[k])
                            swt_c = 1.0 / math.sqrt(xc_cur.shape[0] * spread_t[k])
                            swl_c = 1.0 / math.sqrt(xc_cur.shape[0] * spread_l[k])
                            swt_b = 1.0 / math.sqrt(xb_cur.shape[0] * spread_t[k])
                            swl_b = 1.0 / math.sqrt(xb_cur.shape[0] * spread_l[k])
                            swt_s = 1.0 / math.sqrt(xp0_cur.shape[0] * spread_t[k])
                            swl_s = 1.0 / math.sqrt(xp0_cur.shape[0] * spread_l[k])

                            if anchor == 'recentered':
                                cref_t, cref_l, rdz_ct, rdz_cl = tc_base.detach(), lc_base.detach(), 0.0, 0.0
                                bref_t, bref_l, rdz_bt, rdz_bl = tb_base.detach(), lb_base.detach(), 0.0, 0.0
                            elif anchor == 'stock_zero_dz':
                                cref_t, cref_l, rdz_ct, rdz_cl = stock_c_t_fit[k], stock_c_l_fit[k], 0.0, 0.0
                                bref_t, bref_l, rdz_bt, rdz_bl = stock_bg_t_fit[k], stock_bg_l_fit[k], 0.0, 0.0
                            else:  # stock_dz
                                cref_t, cref_l = stock_c_t_fit[k], stock_c_l_fit[k]
                                rdz_ct = r_hull_t[k] / math.sqrt(xc_cur.shape[0])
                                rdz_cl = r_hull_l[k] / math.sqrt(xc_cur.shape[0])
                                bref_t, bref_l = stock_bg_t_fit[k], stock_bg_l_fit[k]
                                nb_f = float(xb_cur.shape[0])
                                vb_t = float(((bref_t - bref_t.mean(dim=0, keepdim=True)) ** 2).sum().item() / max(nb_f - 1.0, 1.0))
                                vb_l = float(((bref_l - bref_l.mean()) ** 2).sum().item() / max(nb_f - 1.0, 1.0))
                                rdz_bt = math.sqrt(max(vb_t / nb_f, 0.0))
                                rdz_bl = math.sqrt(max(vb_l / nb_f, 0.0))

                            def _rw(wv: torch.Tensor, sl: slice) -> torch.Tensor:
                                t, lg = merge_io_turn_gain(xw_cur[sl], xw_cur[sl] + rms_norm(F.linear(hw[sl], wv), pn_w, 1e-6))
                                return torch.cat([((t - t_tgt[sl]) * swt_w), ((lg - l_tgt[sl]) * swl_w).unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rs(wv: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                                t0_p, l0_p = merge_io_turn_gain(xp0_cur[idx], xp0_cur[idx] + rms_norm(F.linear(hp0[idx], wv), pn_w, 1e-6))
                                t1_p, l1_p = merge_io_turn_gain(xp1_cur[idx], xp1_cur[idx] + rms_norm(F.linear(hp1[idx], wv), pn_w, 1e-6))
                                dt_p = (t1_p - t0_p) - star_dt_fit[k][idx]
                                dl_p = (l1_p - l0_p) - star_dl_fit[k][idx]
                                return torch.cat([dt_p * swt_s, (dl_p * swl_s).unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rc_unc(wv: torch.Tensor, sl: slice) -> torch.Tensor:
                                t, lg = merge_io_turn_gain(xc_cur[sl], xc_cur[sl] + rms_norm(F.linear(hc[sl], wv), pn_w, 1e-6))
                                return torch.cat([((t - cref_t[sl]) * swt_c), ((lg - cref_l[sl]) * swl_c).unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rb_unc(wv: torch.Tensor, sl: slice) -> torch.Tensor:
                                t, lg = merge_io_turn_gain(xb_cur[sl], xb_cur[sl] + rms_norm(F.linear(hb[sl], wv), pn_w, 1e-6))
                                return torch.cat([((t - bref_t[sl]) * swt_b), ((lg - bref_l[sl]) * swl_b).unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rc_dz(wv: torch.Tensor, sl: slice, rt_use: float = rdz_ct, rl_use: float = rdz_cl) -> torch.Tensor:
                                t, lg = merge_io_turn_gain(xc_cur[sl], xc_cur[sl] + rms_norm(F.linear(hc[sl], wv), pn_w, 1e-6))
                                et, el = apply_stock_deadzone_turn_gain(t, lg, cref_t[sl], cref_l[sl], rt_use, rl_use, swt_c, swl_c)
                                return torch.cat([et, el.unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rb_dz(wv: torch.Tensor, sl: slice, rt_use: float = rdz_bt, rl_use: float = rdz_bl) -> torch.Tensor:
                                t, lg = merge_io_turn_gain(xb_cur[sl], xb_cur[sl] + rms_norm(F.linear(hb[sl], wv), pn_w, 1e-6))
                                et, el = apply_stock_deadzone_turn_gain(t, lg, bref_t[sl], bref_l[sl], rt_use, rl_use, swt_b, swl_b)
                                return torch.cat([et, el.unsqueeze(-1)], dim=-1).reshape(-1)

                            all_w = slice(0, xw_cur.shape[0])
                            all_c = slice(0, xc_cur.shape[0])
                            all_b = slice(0, xb_cur.shape[0])

                            Jw = torch.func.jacrev(lambda wv: _rw(wv, all_w))(w_base).reshape(-1, w_base.numel())
                            Jc = torch.func.jacrev(lambda wv: _rc_unc(wv, all_c))(w_base).reshape(-1, w_base.numel())
                            Jb = torch.func.jacrev(lambda wv: _rb_unc(wv, all_b))(w_base).reshape(-1, w_base.numel())
                            if use_stars:
                                Js_f0 = torch.func.jacrev(lambda wv: _rs(wv, f0_pair_idx))(w_base).reshape(-1, w_base.numel())
                                Js_f1 = torch.func.jacrev(lambda wv: _rs(wv, f1_pair_idx))(w_base).reshape(-1, w_base.numel())
                                Js_all = torch.cat([Js_f0, Js_f1], dim=0)
                            else:
                                Js_f0 = Js_f1 = Js_all = None

                            tr_w = float((Jw * Jw).sum().item())
                            tr_s = float((Js_all * Js_all).sum().item()) if Js_all is not None else 0.0
                            if not use_stars:
                                gs_mult = 0.0
                            elif inv_trace_star:
                                gs_mult = (tr_w / max(tr_s, 1e-20)) if (tr_s > 1e-20 and tr_w > 0.0) else 1.0
                            else:
                                # Natural 1/(N_star * S_k) units (gamma_star = 1.0): blocks with J_s == 0 naturally abstain!
                                gs_mult = 1.0
                            tr_drive = tr_w + gs_mult * tr_s
                            tr_c = max(float((Jc * Jc).sum().item()), 1e-20)
                            tr_b = max(float((Jb * Jb).sum().item()), 1e-20)
                            bc = tr_drive / tr_c
                            bb = tr_drive / tr_b
                            h_avg = max((tr_drive + bc * tr_c + bb * tr_b) / float(w_base.numel()), 1e-10)

                            with torch.no_grad():
                                rw0 = _rw(w_base, all_w)
                                rc0 = _rc_dz(w_base, all_c)
                                rb0 = _rb_dz(w_base, all_b)
                                rs0_f0 = _rs(w_base, f0_pair_idx) if use_stars else None
                                rs0_f1 = _rs(w_base, f1_pair_idx) if use_stars else None

                            H_mat = (Jw.T @ Jw) + bc * (Jc.T @ Jc) + bb * (Jb.T @ Jb)
                            rhs_full = -(Jw.T @ rw0 + bc * (Jc.T @ rc0) + bb * (Jb.T @ rb0))
                            if use_stars and Js_all is not None and rs0_f0 is not None and rs0_f1 is not None:
                                rs0_all = torch.cat([rs0_f0, rs0_f1], dim=0)
                                H_mat = H_mat + gs_mult * (Js_all.T @ Js_all)
                                rhs_full = rhs_full - gs_mult * (Js_all.T @ rs0_all)

                            # Strict row-interleaved fold-isolated 2-fold CV (`Fold 0 <-> Fold 1`)!
                            f0_w, f1_w = slice(0, 8), slice(8, 16)
                            f0_c, f1_c = slice(0, 8), slice(8, 16)
                            f0_b, f1_b = slice(0, 4), slice(4, 8)
                            if anchor == 'stock_dz':
                                rdz_ct0 = r_hull_t[k] / math.sqrt(8.0)
                                rdz_cl0 = r_hull_l[k] / math.sqrt(8.0)
                                rdz_ct1 = r_hull_t[k] / math.sqrt(8.0)
                                rdz_cl1 = r_hull_l[k] / math.sqrt(8.0)
                                b0_t, b0_l = bref_t[f0_b], bref_l[f0_b]
                                b1_t, b1_l = bref_t[f1_b], bref_l[f1_b]
                                rdz_bt0 = math.sqrt(max(float(((b0_t - b0_t.mean(dim=0, keepdim=True)) ** 2).sum().item() / 3.0) / 4.0, 0.0))
                                rdz_bl0 = math.sqrt(max(float(((b0_l - b0_l.mean()) ** 2).sum().item() / 3.0) / 4.0, 0.0))
                                rdz_bt1 = math.sqrt(max(float(((b1_t - b1_t.mean(dim=0, keepdim=True)) ** 2).sum().item() / 3.0) / 4.0, 0.0))
                                rdz_bl1 = math.sqrt(max(float(((b1_l - b1_l.mean()) ** 2).sum().item() / 3.0) / 4.0, 0.0))
                            else:
                                rdz_ct0 = rdz_cl0 = rdz_ct1 = rdz_cl1 = 0.0
                                rdz_bt0 = rdz_bl0 = rdz_bt1 = rdz_bl1 = 0.0

                            nw_r = 8 * (D + 1)
                            nc_r = 8 * (D + 1)
                            nb_r = 4 * (D + 1)
                            tr_w0 = float((Jw[:nw_r] * Jw[:nw_r]).sum().item())
                            tr_s0 = float((Js_f0 * Js_f0).sum().item()) if Js_f0 is not None else 0.0
                            gs0 = (0.0 if not use_stars else ((tr_w0 / max(tr_s0, 1e-20)) if (inv_trace_star and tr_s0 > 1e-20 and tr_w0 > 0.0) else 1.0))
                            tr_d0 = tr_w0 + gs0 * tr_s0
                            tr_c0 = max(float((Jc[:nc_r] * Jc[:nc_r]).sum().item()), 1e-20)
                            tr_b0 = max(float((Jb[:nb_r] * Jb[:nb_r]).sum().item()), 1e-20)
                            bc0, bb0 = tr_d0 / tr_c0, tr_d0 / tr_b0
                            h_avg0 = max((tr_d0 + bc0 * tr_c0 + bb0 * tr_b0) / float(w_base.numel()), 1e-10)

                            tr_w1 = float((Jw[nw_r:] * Jw[nw_r:]).sum().item())
                            tr_s1 = float((Js_f1 * Js_f1).sum().item()) if Js_f1 is not None else 0.0
                            gs1 = (0.0 if not use_stars else ((tr_w1 / max(tr_s1, 1e-20)) if (inv_trace_star and tr_s1 > 1e-20 and tr_w1 > 0.0) else 1.0))
                            tr_d1 = tr_w1 + gs1 * tr_s1
                            tr_c1 = max(float((Jc[nc_r:] * Jc[nc_r:]).sum().item()), 1e-20)
                            tr_b1 = max(float((Jb[nb_r:] * Jb[nb_r:]).sum().item()), 1e-20)
                            bc1, bb1 = tr_d1 / tr_c1, tr_d1 / tr_b1
                            h_avg1 = max((tr_d1 + bc1 * tr_c1 + bb1 * tr_b1) / float(w_base.numel()), 1e-10)

                            with torch.no_grad():
                                rc0_f0 = _rc_dz(w_base, f0_c, rdz_ct0, rdz_cl0)
                                rb0_f0 = _rb_dz(w_base, f0_b, rdz_bt0, rdz_bl0)
                                rc0_f1 = _rc_dz(w_base, f1_c, rdz_ct1, rdz_cl1)
                                rb0_f1 = _rb_dz(w_base, f1_b, rdz_bt1, rdz_bl1)

                            H0 = (Jw[:nw_r].T @ Jw[:nw_r]) + bc0 * (Jc[:nc_r].T @ Jc[:nc_r]) + bb0 * (Jb[:nb_r].T @ Jb[:nb_r])
                            rhs0 = -(Jw[:nw_r].T @ rw0[:nw_r] + bc0 * (Jc[:nc_r].T @ rc0_f0) + bb0 * (Jb[:nb_r].T @ rb0_f0))
                            H1 = (Jw[nw_r:].T @ Jw[nw_r:]) + bc1 * (Jc[nc_r:].T @ Jc[nc_r:]) + bb1 * (Jb[nb_r:].T @ Jb[nb_r:])
                            rhs1 = -(Jw[nw_r:].T @ rw0[nw_r:] + bc1 * (Jc[nc_r:].T @ rc0_f1) + bb1 * (Jb[nb_r:].T @ rb0_f1))
                            if use_stars and Js_f0 is not None and Js_f1 is not None and rs0_f0 is not None and rs0_f1 is not None:
                                H0 = H0 + gs0 * (Js_f0.T @ Js_f0)
                                rhs0 = rhs0 - gs0 * (Js_f0.T @ rs0_f0)
                                H1 = H1 + gs1 * (Js_f1.T @ Js_f1)
                                rhs1 = rhs1 - gs1 * (Js_f1.T @ rs0_f1)

                            def _fold_val_loss(wv: torch.Tensor, fw: slice, fc: slice, fb: slice, fpair: torch.Tensor,
                                               gs_v: float, bc_v: float, bb_v: float, rct: float, rcl: float, rbt: float, rbl: float) -> float:
                                val = float((_rw(wv, fw) ** 2).sum().item())
                                if use_stars:
                                    val += gs_v * float((_rs(wv, fpair) ** 2).sum().item())
                                val += bc_v * float((_rc_dz(wv, fc, rct, rcl) ** 2).sum().item())
                                val += bb_v * float((_rb_dz(wv, fb, rbt, rbl) ** 2).sum().item())
                                return val

                            with torch.no_grad():
                                base_cv = (
                                    _fold_val_loss(w_base, f1_w, f1_c, f1_b, f1_pair_idx, gs0, bc0, bb0, rdz_ct1, rdz_cl1, rdz_bt1, rdz_bl1)
                                    + _fold_val_loss(w_base, f0_w, f0_c, f0_b, f0_pair_idx, gs1, bc1, bb1, rdz_ct0, rdz_cl0, rdz_bt0, rdz_bl0)
                                )
                            best_cv = base_cv
                            best_lam = None
                            eye = torch.eye(w_base.numel(), device=dev, dtype=torch.float32)
                            w_plus_rem = w_base.double() + rem_base
                            for lam in lams:
                                dw0 = torch.linalg.solve(H0 + float(lam) * h_avg0 * eye, rhs0).reshape_as(w_base)
                                dw1 = torch.linalg.solve(H1 + float(lam) * h_avg1 * eye, rhs1).reshape_as(w_base)
                                wc0 = rounded_bf16_exact((w_plus_rem + dw0.double()).float())
                                wc1 = rounded_bf16_exact((w_plus_rem + dw1.double()).float())
                                with torch.no_grad():
                                    cv_v = (
                                        _fold_val_loss(wc0, f1_w, f1_c, f1_b, f1_pair_idx, gs0, bc0, bb0, rdz_ct1, rdz_cl1, rdz_bt1, rdz_bl1)
                                        + _fold_val_loss(wc1, f0_w, f0_c, f0_b, f0_pair_idx, gs1, bc1, bb1, rdz_ct0, rdz_cl0, rdz_bt0, rdz_bl0)
                                    )
                                if cv_v < best_cv:
                                    best_cv = cv_v
                                    best_lam = float(lam)

                            if best_lam is not None:
                                dw_full = torch.linalg.solve(H_mat + best_lam * h_avg * eye, rhs_full).reshape_as(w_base)
                                base_obj = (
                                    float((rw0 ** 2).sum().item())
                                    + (gs_mult * float((torch.cat([rs0_f0, rs0_f1], dim=0) ** 2).sum().item()) if (use_stars and rs0_f0 is not None and rs0_f1 is not None) else 0.0)
                                    + bc * float((rc0 ** 2).sum().item())
                                    + bb * float((rb0 ** 2).sum().item())
                                )
                                for bt in range(6):
                                    sc = 0.5 ** bt
                                    target_f64 = w_plus_rem + (sc * dw_full).double()
                                    w_cand = rounded_bf16_exact(target_f64.float())
                                    with torch.no_grad():
                                        cand_obj = (
                                            float((_rw(w_cand, all_w) ** 2).sum().item())
                                            + (gs_mult * float((_rs(w_cand, all_pair_idx) ** 2).sum().item()) if use_stars else 0.0)
                                            + bc * float((_rc_dz(w_cand, all_c) ** 2).sum().item())
                                            + bb * float((_rb_dz(w_cand, all_b) ** 2).sum().item())
                                        )
                                    if cand_obj < base_obj:
                                        new_rem = target_f64 - w_cand.double()
                                        if sub_i == 0:
                                            wo_cur[l] = w_cand
                                            rem_o[l] = new_rem
                                        else:
                                            wf_cur[l] = w_cand
                                            rem_f[l] = new_rem
                                        break

                        # Real causal propagation into block `k + 1`!
                        with torch.no_grad():
                            w_now = wo_cur[l] if sub_i == 0 else wf_cur[l]
                            xw_cur = xw_cur + rms_norm(F.linear(hw, w_now), pn_w, 1e-6)
                            xc_cur = xc_cur + rms_norm(F.linear(hc, w_now), pn_w, 1e-6)
                            xb_cur = xb_cur + rms_norm(F.linear(hb, w_now), pn_w, 1e-6)
                            xp0_cur = xp0_cur + rms_norm(F.linear(hp0, w_now), pn_w, 1e-6)
                            xp1_cur = xp1_cur + rms_norm(F.linear(hp1, w_now), pn_w, 1e-6)

            # Evaluate strictly unseen metrics after all 6 open-ended causal passes:
            with torch.no_grad():
                _, wt_u, wl_u = _forward_all(wo_cur, wf_cur, unseen_data['xw'], unseen_data['rel_w'])
                _, ct_u, _ = _forward_all(wo_cur, wf_cur, unseen_data['xc_pres'], unseen_data['rel_pres'])
                x_dna_cur, _, _ = _forward_all(wo_cur, wf_cur, unseen_data['xdna'], unseen_data['rel_dna'])
                x_p0_u, tp0_u, _ = _forward_all(wo_cur, wf_cur, unseen_data['xp0'], unseen_data['rel_p0'])
                x_p1_u, tp1_u, _ = _forward_all(wo_cur, wf_cur, unseen_data['xp1'], unseen_data['rel_p1'])
                x_p0_st, _, _ = _forward_all(w_o_0, w_f_0, unseen_data['xp0'], unseen_data['rel_p0'])

                # 1. Unseen `(Turn, Gain)` tube excess closed %:
                tube_closed = []
                clean_drifts = []
                for k in range(2 * n_layers):
                    don_te = don_t_u[k].unsqueeze(0).expand(unseen_data['xw'].shape[0], -1, -1)
                    don_le = don_l_u[k].unsqueeze(0).expand(unseen_data['xw'].shape[0], -1)
                    tt0, lt0, _ = compute_manifold_tube_targets(stock_w_t_u[k], stock_w_l_u[k], don_te, don_le, r_hull_t[k], r_hull_l[k])
                    ttc, ltc, _ = compute_manifold_tube_targets(wt_u[k], wl_u[k], don_te, don_le, r_hull_t[k], r_hull_l[k])
                    e0 = float(((stock_w_t_u[k] - tt0) ** 2).sum().item() + ((stock_w_l_u[k] - lt0) ** 2).sum().item())
                    ec = float(((wt_u[k] - ttc) ** 2).sum().item() + ((wl_u[k] - ltc) ** 2).sum().item())
                    if e0 > 1e-9:
                        tube_closed.append((1.0 - ec / e0) * 100.0)
                    cd = math.sqrt(float(((ct_u[k] - stock_c_t_u[k]) ** 2).sum(dim=-1).mean().item()))
                    clean_drifts.append(cd)

                # 2. Delicate Cross-Domain Margin Survival (`DNA Indel` `/ 10`):
                #    Each unseen DNA item has a delicate Stock margin `m_i in [0.055, 0.135]`; survives iff `|Δx_dna[:, 4]| < m_i`!
                dna_thresholds = torch.linspace(0.055, 0.135, 10, device=dev)
                dna_shift = (x_dna_cur[:, 4] - x_dna_stock[:, 4]).abs()
                dna_survived = float((dna_shift < dna_thresholds).float().mean().item() * 10.0)

                # 3. Unseen Four-Mate Multi-Receiver (`K, A, R`) Cross-Talk & Separation `G` at terminal output:
                #    Available readout = `x[:, 0] + x[:, 1]`; Required readout = `x[:, 2]`; Anchor K = `x[:, 3]` + `x[:, 0]`
                avail_0 = x_p0_u[:, 0] + x_p0_u[:, 1]
                avail_1 = x_p1_u[:, 0] + x_p1_u[:, 1]
                req_0 = x_p0_u[:, 2]
                req_1 = x_p1_u[:, 2]
                k_cur = x_p0_u[32:40, 0] + x_p0_u[32:40, 3]
                k_stk = x_p0_st[32:40, 0] + x_p0_st[32:40, 3]

                m_a_drop = float((avail_1[0:8] - avail_0[0:8]).mean().item())
                m_a_rise = float((avail_1[8:16] - avail_0[8:16]).mean().item())   # B02 `climb_add` leak!
                m_r_drop = float((req_1[16:24] - req_0[16:24]).mean().item())
                m_r_rise = float((req_1[24:32] - req_0[24:32]).mean().item())
                g_sep = (m_a_drop - m_a_rise) - (m_r_drop - m_r_rise)
                crosstalk_ratio = abs(m_a_rise) / max(abs(m_a_drop), 1e-8)
                k_anchor_drift = float((k_cur - k_stk).abs().mean().item())

                # 4. Unseen Domain-2 Symbolic Ordering relational accuracy (`Before -> After` positive margin on axis 5):
                sym_margin = x_p1_u[40:48, 5] - x_p0_u[40:48, 5]
                sym_acc_pct = float((sym_margin > 0.0).float().mean().item() * 100.0)

                per_arm_runs[arm_name].append(dict(
                    unseen_tube_closed_pct=float(np.median(tube_closed)),
                    unseen_clean_drift_rms=float(np.median(clean_drifts)),
                    delicate_dna_survived_of_10=dna_survived,
                    m_a_drop=m_a_drop,
                    m_a_rise_climb_add_leak=m_a_rise,
                    crosstalk_ratio_pct=crosstalk_ratio * 100.0,
                    receiver_separation_G=g_sep,
                    k_anchor_level_drift=k_anchor_drift,
                    unseen_symbolic_pair_acc_pct=sym_acc_pct,
                ))

    summary_by_arm: dict[str, dict[str, float]] = {}
    for arm_name, rows in per_arm_runs.items():
        keys = list(rows[0].keys())
        summary_by_arm[arm_name] = {
            k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys
        }

    return dict(
        device=str(dev),
        seeds=list(seeds),
        n_layers=n_layers,
        n_blocks=2 * n_layers,
        n_passes=n_passes,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        summary_by_arm=summary_by_arm,
        per_seed=per_arm_runs,
    )


if __name__ == '__main__':
    res = run_simulation()
    out_path = Path(__file__).with_name('simulation_results.json')
    out_path.write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(res['summary_by_arm'], indent=2))
