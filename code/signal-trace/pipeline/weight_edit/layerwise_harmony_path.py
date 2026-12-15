"""Layer-by-layer causal full-block Harmony solver matching Lean Sections (a)-(j).

Strictly computation-only (zero tokens, zero vocab, zero answer-text parsing, zero DTW,
zero pass caps, zero frozen weights inside editable blocks, zero separate protection terms):
  - Causal forward sweep (`0a -> 0f -> 1a -> 1f -> ... -> 34a -> 34f`):
      * Block `0a` (`blk.0.attn_*`) and `token_embd.weight` stay untouched so Control C1
        (`0a == 0.0`) holds identically on every pass.
      * Every editable FFN block `L.f` (`0f..34f`) unfreezes ALL 5 participating weights:
        `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`, `post_ffw_norm`.
      * Every editable Attention block `L.a` (`1a..34a`) unfreezes ALL participating weights of
        layer `L`'s attention (`attn_norm`, `attn_q`, `attn_q_norm`, `attn_output`,
        `post_attention_norm`, plus `attn_k`, `attn_v`, `attn_k_norm` when `L < keys_from`)
        together with the 4 preceding-layer bridge weights feeding `L.a`
        (`blk.{L-1}.{inp_gate, proj, post_norm, layer_output_scale}`).
      * After each block installs its BF16-rounded weights (Lean h3 exact F64 error feedback),
        its REAL nonlinear output propagates causally into the next block (Lean i1), eliminating
        simultaneous cross-layer overshoot and updating shared K/V at `13a`/`14a` before `15a..34a`.
  - Per-block solver (Lean h4, i2, i3, i4):
      * Floored Block-Jacobi curvature metric `D_t = 1 / max(h_t, eps_bf16^2 * median_h)` estimated
        once per block via `K` seeded Rademacher Hutchinson probes and reused across CV folds.
      * 2-fold answer-isolated CV selects dimensionless ridge `lam` for the scale-invariant
        metric-regularized Gauss-Newton system `(J^T J + lam * D^-1) d = -J^T r`, solved via
        `D`-preconditioned CG (`J^T (J p)` using exact forward-mode JVP + reverse-mode VJP).
      * Unconditional exact nonlinear BF16-installed line search with decrease guard and
        nonlinear trust ratio `rho = (loss0 - loss_c) / predicted_drop`.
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
from torch.autograd import forward_ad
import torch.nn.functional as F

from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.gemma4_trace_graph import (
    BF16ErrorFeedbackState,
    Gemma4TraceModel,
    apply_rope,
    gelu_exact,
    rms_norm,
    tensor_group_of,
)

BF16_EPS = 2.0 ** -7
DEFAULT_RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
TENSOR_SCOPES = ('full_block_523', 'core69_output_only')
CLEAN_BG_ANCHOR_MODES = ('pass_recentered', 'stock_loo_deadzone', 'stock_zero_deadzone')


@dataclass
class LayerwiseBlockTarget:
    """Wrong-only diverging-step trace target for one `(member, block)` pair."""
    member_id: str
    member_index: int
    block_pos: int                 # 0..69 (2*layer + {0:attn, 1:ffn})
    seq_positions: torch.Tensor    # (K,) int64 positions in full token sequence
    omega: torch.Tensor            # (K,) float32 equal-per-wrong-answer step weights (sum over W = 1)
    sqrt_wt_turn: torch.Tensor     # (K, 1) float32 sqrt(omega / S_T)
    sqrt_wt_gain: torch.Tensor     # (K,) float32 sqrt(omega / S_L)
    stock_turn: torch.Tensor       # (K, D) float32 Stock W0 turn at block
    target_turn: torch.Tensor      # (K, D) float32 spotless matched C_clean donor turn T*
    target_gain: torch.Tensor      # (K,) float32 spotless matched C_clean donor gain L*
    donor_global_rows: np.ndarray | None = None  # (K, n_c) int64 matched spotless donor rows for Lean (j)


@dataclass
class LayerwiseManifoldRadii:
    """Per-block spotless LOO spread & convex-hull resolution radii (Lean Section j)."""
    spread_t: float
    spread_l: float
    r_hull_turn: float
    r_hull_gain: float


@dataclass(frozen=True)
class StockDeadZoneRadii:
    """Per-block Stock-anchored dead-zone radii for Clean and Prose Background (Lean Section r9)."""
    r_dz_clean_turn: float
    r_dz_clean_gain: float
    r_dz_bg_turn: float
    r_dz_bg_gain: float


def apply_stock_deadzone_turn_gain(
    turn: torch.Tensor,
    gain: torch.Tensor,
    stock_turn: torch.Tensor,
    stock_gain: torch.Tensor,
    r_dz_turn: float,
    r_dz_gain: float,
    swt: float | torch.Tensor,
    swl: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Moreau Euclidean-ball / interval Stock dead-zone residuals (Lean Section r9).

    - Turn (`R^D`): `dt = turn - stock_turn`, `e_T^dz = dt * max(0, 1 - r_dz_turn / ||dt||_2) * swt`.
    - Gain (`R^1`): `dl = gain - stock_gain`, `e_L^dz = deadzone(dl, 0, r_dz_gain) * swl`.
    Safe against `0/0` subgradient NaNs at `dt == 0` under both primal and autograd evaluation.
    """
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


def compute_stock_deadzone_radii_table(
    *,
    order: Sequence[tuple[int, int, str]],
    radii_by_pos: Mapping[int, LayerwiseManifoldRadii] | None,
    n_clean_subset: int,
    stock_bg_dir: Path | None = None,
    bg_members_full: Sequence[Mapping[str, Any]] | None = None,
    bg_subset_indices: Sequence[int] | None = None,
    width: int = 1536,
    zero_deadzone: bool = False,
) -> dict[int, StockDeadZoneRadii]:
    """Compute per-block Stock-anchored dead-zone radii `(r_dz_clean, r_dz_bg)` (Lean r9a-b, t1-t3).

    When `zero_deadzone=True` (`clean_bg_anchor_mode="stock_zero_deadzone"`, Track I-D, Lean t1-t3),
    returns exact zero radii `(0.0, 0.0, 0.0, 0.0)` at every block so Clean and Prose-8 residuals
    exert immediate quadratic restoring curvature around immutable Pass-0 Stock while keeping the
    dead-zone convex-hull manifold tube solely on the diverging wrong target `r_w`.

    Otherwise (`zero_deadzone=False`, `clean_bg_anchor_mode="stock_loo_deadzone"`, Tracks I-B/I-C):
    - Clean cohort-scaled per-step LOO hull residual scale (`Clean-60-v2` Stock Half-0 baseline;
      cohort-averaged LOO convex-hull thickness across `N_c` clean trajectories, not a
      sampling-confidence SE claim):
      `r_dz_clean_turn(k) = r_hull_turn(k) / sqrt(N_c)`,
      `r_dz_clean_gain(k) = r_hull_gain(k) / sqrt(N_c)`.
    - Ordinary-prose between-document Stock mean scale (`background-anchor-8.json`;
      experimental per-step dead-zone radius, not a sampling-confidence SE claim):
      `r_dz_bg_turn(k) = sqrt(V_bg_T(k) / N_bg)`,
      `r_dz_bg_gain(k) = sqrt(V_bg_L(k) / N_bg)`,
      where `V_bg(k)` is the unbiased sample variance across the `N_bg` document-mean Stock
      turns/gains in `bg_subset_indices`.
    """
    if zero_deadzone:
        return {int(pos_i): StockDeadZoneRadii(0.0, 0.0, 0.0, 0.0) for pos_i, _, _ in order}
    nc_eff = max(int(n_clean_subset), 1)
    inv_sqrt_nc = 1.0 / math.sqrt(float(nc_eff))

    bg_list = list(bg_members_full) if bg_members_full is not None else []
    bg_sub = [int(i) for i in bg_subset_indices] if bg_subset_indices is not None else list(range(len(bg_list)))
    has_bg_disk = bool(stock_bg_dir is not None and bg_list and len(bg_sub) >= 2)
    bg_offsets: list[tuple[int, int]] = []
    bg_steps_tot = 0
    bg_q_tot = 0
    if bg_list:
        for m in bg_list:
            s_i = int(m['steps'])
            bg_offsets.append((bg_steps_tot, bg_steps_tot + s_i))
            bg_steps_tot += s_i
            bg_q_tot += int(m['question'])

    out: dict[int, StockDeadZoneRadii] = {}
    for pos_i, layer_i, kind_i in order:
        p = int(pos_i)
        if p == 0:
            out[0] = StockDeadZoneRadii(0.0, 0.0, 0.0, 0.0)
            continue
        rad = radii_by_pos.get(p) if radii_by_pos is not None else None
        rc_t = (float(rad.r_hull_turn) * inv_sqrt_nc) if rad is not None else 0.0
        rc_l = (float(rad.r_hull_gain) * inv_sqrt_nc) if rad is not None else 0.0

        rb_t = 0.0
        rb_l = 0.0
        if has_bg_disk:
            assert stock_bg_dir is not None
            t_path = stock_bg_dir / f'turn-{kind_i}-{layer_i}.f32'
            l_path = stock_bg_dir / f'gain-{kind_i}-{layer_i}.f32'
            t_mm = np.memmap(t_path, dtype='<f4', mode='r', shape=(bg_steps_tot + bg_q_tot, width))
            l_mm = np.memmap(l_path, dtype='<f4', mode='r', shape=(bg_steps_tot + bg_q_tot,))
            doc_t = []
            doc_l = []
            for bi in bg_sub:
                sb, eb = bg_offsets[bi]
                doc_t.append(np.asarray(t_mm[sb:eb], dtype=np.float64).mean(axis=0))
                doc_l.append(float(np.asarray(l_mm[sb:eb], dtype=np.float64).mean()))
            del t_mm, l_mm
            doc_t_arr = np.stack(doc_t, axis=0)
            doc_l_arr = np.asarray(doc_l, dtype=np.float64)
            n_sub = float(len(bg_sub))
            vt = float(np.sum((doc_t_arr - doc_t_arr.mean(axis=0, keepdims=True)) ** 2) / (n_sub - 1.0))
            vl = float(np.sum((doc_l_arr - doc_l_arr.mean()) ** 2) / (n_sub - 1.0))
            rb_t = math.sqrt(max(vt / n_sub, 0.0))
            rb_l = math.sqrt(max(vl / n_sub, 0.0))

        out[p] = StockDeadZoneRadii(
            r_dz_clean_turn=rc_t,
            r_dz_clean_gain=rc_l,
            r_dz_bg_turn=rb_t,
            r_dz_bg_gain=rb_l,
        )
    return out


def project_simplex_batch(v: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection onto the probability simplex `{a >= 0, sum a = 1}` for `(N, K)` float64."""
    v64 = v.to(dtype=torch.float64)
    u, _ = torch.sort(v64, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, v64.shape[-1] + 1, device=v64.device, dtype=torch.float64)
    cond = (u - cssv / ind) > 0.0
    rho = cond.to(dtype=torch.int64).sum(dim=-1).clamp_min(1)  # (N,)
    gather_idx = (rho - 1).unsqueeze(-1)
    theta = cssv.gather(-1, gather_idx) / rho.to(dtype=torch.float64).unsqueeze(-1)
    return torch.clamp(v64 - theta, min=0.0)


def project_convex_hull_batch(
    donors: torch.Tensor,
    x: torch.Tensor,
    *,
    iters: int = 80,
) -> torch.Tensor:
    """Exact batched accelerated PGD projection of `x: (N, D)` onto `conv(donors)` (`donors: (N, K, D)`).

    Matches Lean Theorems `(j1)` and `(j2)` (unique projection, fixed point on `conv(C)`,
    firm non-expansiveness). Runs in float64 on GPU/CPU in ~2 ms for `(266, 15, 1536)`.
    """
    D = donors.to(dtype=torch.float64)
    x64 = x.to(dtype=torch.float64)
    n_batch, k_don, _ = D.shape
    if n_batch == 0:
        return x64.clone()
    # Exact translation invariance on simplex {sum a_k = 1}: center by donor mean to remove common-mode conditioning.
    mu = D.mean(dim=1, keepdim=True)                     # (N, 1, D)
    Dc = D - mu                                          # (N, K, D)
    xc = x64 - mu.squeeze(1)                             # (N, D)
    G = torch.bmm(Dc, Dc.transpose(1, 2))                # (N, K, K) symmetric PSD Gram matrix
    b = torch.bmm(Dc, xc.unsqueeze(-1)).squeeze(-1)      # (N, K)
    # Exact largest eigenvalue L = ||G||_2 (K <= 15 => < 0.2 ms batched, immune to symmetric nullspaces!)
    eigvals = torch.linalg.eigvalsh(G)
    L = eigvals[:, -1].clamp_min(1e-12)
    inv_L = (1.0 / (L * 1.01)).unsqueeze(-1)             # (N, 1)

    a = torch.full((n_batch, k_don), 1.0 / float(k_don), device=D.device, dtype=torch.float64)
    y = a.clone()
    t = torch.ones((n_batch, 1), device=D.device, dtype=torch.float64)
    for _ in range(int(iters)):
        grad = torch.bmm(G, y.unsqueeze(-1)).squeeze(-1) - b
        a_next = project_simplex_batch(y - grad * inv_L)
        # O'Donoghue-Candes adaptive gradient restart prevents FISTA ripple near boundaries
        restart = ((y - a_next) * (a_next - a)).sum(dim=-1, keepdim=True) > 0.0
        t_eff = torch.where(restart, torch.ones_like(t), t)
        t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t_eff * t_eff))
        mom = torch.where(restart, torch.zeros_like(t), (t_eff - 1.0) / t_next)
        y = a_next + mom * (a_next - a)
        a = a_next
        t = t_next
    return torch.bmm(a.unsqueeze(1), D).squeeze(1)       # (N, D) float64


def compute_manifold_tube_targets(
    cur_turn: torch.Tensor,
    cur_gain: torch.Tensor,
    donor_turns: torch.Tensor,
    donor_gains: torch.Tensor,
    r_hull_turn: float,
    r_hull_gain: float,
    *,
    hull_iters: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute Lean Theorem `(j3)` exact dead-zone convex-hull + resolution-ball tube targets.

    - Turn: `p = Proj_{conv(D_t)}(cur_turn)`, `u = cur_turn - p`, `d = ||u||`.
      If `d <= r_hull_turn`: `t_tube = cur_turn` (residual 0 — already inside spotless resolution!).
      If `d > r_hull_turn`: `t_tube = p + (r_hull_turn / d) * u` (lands strictly on boundary sphere!).
    - Gain (1D): convex hull is `[min(D_l), max(D_l)]`, dilated by `r_hull_gain = max(r_loo, sqrt(S_L))`.
    """
    with torch.no_grad():
        x_t = cur_turn.to(dtype=torch.float64)
        p_t = project_convex_hull_batch(donor_turns, x_t, iters=hull_iters)
        u_t = x_t - p_t
        dist_t = u_t.norm(dim=-1, keepdim=True)  # (N, 1)
        rt = max(float(r_hull_turn), 0.0)
        outside_t = dist_t > rt
        s_fac = torch.where(outside_t, 1.0 - rt / dist_t.clamp_min(1e-12), torch.zeros_like(dist_t))
        t_tube = (x_t - s_fac * u_t).to(dtype=torch.float32)

        x_l = cur_gain.to(dtype=torch.float64)
        dl64 = donor_gains.to(dtype=torch.float64)
        rl = max(float(r_hull_gain), 0.0)
        lo_l = dl64.min(dim=-1).values - rl
        hi_l = dl64.max(dim=-1).values + rl
        l_tube = torch.clamp(x_l, min=lo_l, max=hi_l).to(dtype=torch.float32)
        outside_l = (x_l < lo_l) | (x_l > hi_l)

        n_tot = max(int(x_t.shape[0]), 1)
        n_act_t = int(outside_t.sum().item())
        n_act_l = int(outside_l.sum().item())
        n_act_any = int((outside_t.squeeze(-1) | outside_l).sum().item())
        diag = dict(
            tube_active_turn_frac=round(n_act_t / n_tot, 4),
            tube_active_gain_frac=round(n_act_l / n_tot, 4),
            tube_active_any_frac=round(n_act_any / n_tot, 4),
            mean_hull_dist=round(float(dist_t.mean().item()), 6),
            r_hull_turn=round(rt, 6),
            r_hull_gain=round(rl, 6),
        )
        return t_tube, l_tube, diag


def block_participating_tensors(
    model: Gemma4TraceModel,
    layer: int,
    kind: str,
    *,
    tensor_scope: str = 'full_block_523',
) -> tuple[str, ...]:
    """Return all disjoint participating weight tensors for block `(layer, kind)` under `tensor_scope`.

    `0a` returns `()` so Control C1 (`0a == 0.0`) holds identically.
    - `full_block_523`: all 523 participating layer weights across `0f..34f` (including preceding bridge/scale).
    - `core69_output_only`: the 69 2D sublayer output projections (`blk.L.attn_output.weight` for `1a..34a`
      and `blk.L.ffn_down.weight` for `0f..34f`; zero PLE bridges, zero 1D norm/scale gains, zero inner Q/K/V or gate/up).
    """
    if tensor_scope not in TENSOR_SCOPES:
        raise ValueError(f'unknown tensor_scope: {tensor_scope!r} (expected one of {TENSOR_SCOPES})')
    if tensor_scope == 'core69_output_only':
        if kind == 'attention':
            if layer == 0:
                return ()
            candidates = [f'blk.{layer}.attn_output.weight']
        elif kind in ('ffn', 'feedforward'):
            candidates = [f'blk.{layer}.ffn_down.weight']
        else:
            raise ValueError(f'unknown block kind: {kind!r}')
        return tuple(
            name for name in candidates
            if name in model.entry_by_name and model.entry_by_name[name].eligible
        )

    if kind == 'attention':
        if layer == 0:
            return ()
        candidates = [
            f'blk.{layer - 1}.inp_gate.weight',
            f'blk.{layer - 1}.proj.weight',
            f'blk.{layer - 1}.post_norm.weight',
            f'blk.{layer - 1}.layer_output_scale.weight',
            f'blk.{layer}.attn_norm.weight',
            f'blk.{layer}.attn_q.weight',
        ]
        if layer < model.keys_from:
            candidates.extend((
                f'blk.{layer}.attn_k.weight',
                f'blk.{layer}.attn_v.weight',
                f'blk.{layer}.attn_k_norm.weight',
            ))
        candidates.extend((
            f'blk.{layer}.attn_q_norm.weight',
            f'blk.{layer}.attn_output.weight',
            f'blk.{layer}.post_attention_norm.weight',
        ))
    elif kind in ('ffn', 'feedforward'):
        candidates = [
            f'blk.{layer}.ffn_norm.weight',
            f'blk.{layer}.ffn_gate.weight',
            f'blk.{layer}.ffn_up.weight',
            f'blk.{layer}.ffn_down.weight',
            f'blk.{layer}.post_ffw_norm.weight',
        ]
    else:
        raise ValueError(f'unknown block kind: {kind!r}')

    return tuple(
        name for name in candidates
        if name in model.entry_by_name and model.entry_by_name[name].eligible
    )


def _ffn_pre_down(
    model: Gemma4TraceModel,
    layer: int,
    attn_out: torch.Tensor,
) -> torch.Tensor:
    """Exact pre-`ffn_down` GeGLU hidden state when `ffn_norm`, `ffn_gate`, and `ffn_up` are held fixed."""
    p = f'blk.{layer}'
    f = rms_norm(attn_out, model.w(f'{p}.ffn_norm.weight'), model.norm_eps)
    return gelu_exact(F.linear(f, model.w(f'{p}.ffn_gate.weight'))) * F.linear(f, model.w(f'{p}.ffn_up.weight'))


def _attn_pre_output_at_positions(
    model: Gemma4TraceModel,
    layer: int,
    x_sub: torch.Tensor,
    positions: torch.Tensor,
    length: int,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Exact pre-`attn_output` attention value mix at `positions` when `attn_norm`, `Q/K/V`, and `q_norm` are held fixed."""
    p = f'blk.{layer}'
    n = model.head_width(layer)
    k_len = int(positions.shape[0])
    cos, sin = model.rotation(layer, length)
    cos_sub = cos.index_select(0, positions)
    sin_sub = sin.index_select(0, positions)
    mask_sub = model.causal_mask(layer, length).index_select(0, positions)
    h = rms_norm(x_sub, model.w(f'{p}.attn_norm.weight'), model.norm_eps)
    q_proj = F.linear(h, model.w(f'{p}.attn_q.weight')).view(k_len, model.heads, n)
    q = apply_rope(
        rms_norm(q_proj, model.w(f'{p}.attn_q_norm.weight'), model.norm_eps),
        cos_sub[:, None, :],
        sin_sub[:, None, :],
    )
    scores = torch.einsum('thd,sd->hts', q, k).masked_fill(mask_sub[None, :, :], float('-inf'))
    return torch.einsum('hts,sd->thd', torch.softmax(scores, dim=-1), v).reshape(k_len, model.heads * n)


def _merge_io_turn_gain(inc: torch.Tensor, mrg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable MergeIO `(turn, log_gain)` matching Lean Section (a) and `harmony_path`."""
    nh = inc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    nm = mrg.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    turn = mrg / nm - inc / nh
    gain = torch.log(nm.squeeze(-1)) - torch.log(nh.squeeze(-1))
    return turn, gain


def canonical_half0_cv_fold_mask(fit_members: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Canonical alternating 2-fold split of Half 0 (`Fold 0 = 8W+8C`, `Fold 1 = 7W+7C`)."""
    correct_fit = np.array([bool(m['correct']) for m in fit_members], dtype=bool)
    cv_half = np.zeros(len(fit_members), dtype=bool)
    for grp in (~correct_fit, correct_fit):
        cv_half[np.flatnonzero(grp)[::2]] = True
    return cv_half


def build_layerwise_wrong_only_targets(
    *,
    stock_baseline_dir: Path,
    fit_members: Sequence[Mapping[str, Any]],
    order: Sequence[tuple[int, int, str]],
    device: torch.device,
    loc_full: Mapping[str, Any] | None = None,
    compute_manifold_radii: bool = False,
    radii_out: dict[int, LayerwiseManifoldRadii] | None = None,
    hull_loo_stride: int = 5,
    hull_iters: int = 80,
    member_subset_indices: Sequence[int] | None = None,
) -> tuple[dict[int, list[LayerwiseBlockTarget]], dict[str, Any]]:
    """Build exact wrong-only Clean-60-v2 per-block targets (ZERO protection terms).

    When `compute_manifold_radii=True`, also computes exact per-block spotless LOO convex-hull
    resolution radii `(r_hull_turn, r_hull_gain)` (Lean Section j, with 1D gain floored at
    `sqrt(spread_l)`) and stores them in `radii_out` and `meta['block_stats']`.

    When `member_subset_indices` is supplied (e.g., Fold 0 or Fold 1 of Half 0), runs step
    localization, donor matching, spread estimation, and LOO convex-hull radii strictly inside
    that subset with zero out-of-subset leakage, while mapping `donor_global_rows` back to
    `stock_baseline_dir` global row indices.
    """
    full_counts = [int(m['steps']) for m in fit_members]
    steps_total_full = sum(full_counts)
    q_total_full = sum(int(m['question']) for m in fit_members)
    full_offsets: list[tuple[int, int]] = []
    ptr = 0
    for cnt_i in full_counts:
        full_offsets.append((ptr, ptr + cnt_i))
        ptr += cnt_i

    if member_subset_indices is None:
        sub_idx = list(range(len(fit_members)))
        local_to_global = np.arange(steps_total_full, dtype=np.int64)
    else:
        sub_idx = [int(i) for i in member_subset_indices]
        if not sub_idx:
            raise ValueError('member_subset_indices must be non-empty')
        local_to_global = np.concatenate([
            np.arange(full_offsets[i][0], full_offsets[i][1], dtype=np.int64)
            for i in sub_idx
        ])

    sub_members = [fit_members[i] for i in sub_idx]
    correct_fit = np.array([bool(m['correct']) for m in sub_members], dtype=bool)
    fit_counts = [int(m['steps']) for m in sub_members]
    steps_total = sum(fit_counts)
    n_blocks = len(order)
    width = 1536

    if loc_full is None:
        t_all = np.empty((steps_total, n_blocks, width), dtype=np.float32)
        for pos_i, layer_i, kind_i in order:
            t_path = stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32'
            t_arr = np.memmap(t_path, dtype='<f4', mode='r', shape=(steps_total_full + q_total_full, width))
            t_all[:, pos_i, :] = np.asarray(t_arr[local_to_global], dtype=np.float32)
        loc_full = core.localize_cohort_steps(t_all, fit_counts, correct_fit, device=device)
        del t_all

    offsets = loc_full['offsets']
    donors = np.asarray(loc_full['donor_global_rows'], dtype=np.int64)
    gamma = np.asarray(loc_full['gamma'], dtype=np.float64)
    if gamma.ndim != 1 or len(gamma) != steps_total:
        raise ValueError(f'expected 1D gamma of length {steps_total}, got {gamma.shape}')

    c_members = [i for i, ok in enumerate(correct_fit) if ok]
    w_members = [i for i, ok in enumerate(correct_fit) if not ok]
    n_c = len(c_members)
    if n_c < 2 or donors.shape[1] != n_c:
        raise ValueError(f'expected n_c >= 2 matching donors.shape[1]={donors.shape[1]}, got {n_c}')
    loo_scale = ((n_c / (n_c - 1.0)) ** 2) / float(n_c)

    c_rows_parts = []
    c_wt_parts = []
    c_loo_rows_parts = []
    c_loo_don_parts = []
    c_loo_wt_parts = []
    stride = max(int(hull_loo_stride), 1)
    for c_slot, ci in enumerate(c_members):
        sw, ew = offsets[ci]
        cnt = ew - sw
        c_rows_parts.append(np.arange(sw, ew, dtype=np.int64))
        c_wt_parts.append(np.full(cnt, 1.0 / float(n_c * cnt), dtype=np.float64))
        if compute_manifold_radii:
            sub_rows = np.arange(sw, ew, stride, dtype=np.int64)
            # Leave-own-clean-answer-out donors: drop any donor in [sw, ew)
            sub_don_full = donors[sub_rows]  # (M, n_c)
            loo_rows = []
            for r_i in range(len(sub_rows)):
                row_d = sub_don_full[r_i]
                other = row_d[(row_d < sw) | (row_d >= ew)]
                if len(other) == n_c - 1:
                    loo_rows.append(other)
                else:
                    # Fallback: drop own slot index
                    loo_rows.append(np.delete(row_d, c_slot))
            c_loo_rows_parts.append(sub_rows)
            c_loo_don_parts.append(np.stack(loo_rows, axis=0))
            c_loo_wt_parts.append(np.full(len(sub_rows), 1.0 / float(n_c * len(sub_rows)), dtype=np.float64))
    c_step_rows = np.concatenate(c_rows_parts)
    c_step_wt = np.concatenate(c_wt_parts)
    c_don = donors[c_step_rows]
    if compute_manifold_radii:
        c_loo_rows = np.concatenate(c_loo_rows_parts)
        c_loo_don = np.concatenate(c_loo_don_parts, axis=0)
        c_loo_wt = np.concatenate(c_loo_wt_parts)
        c_loo_wt = c_loo_wt / max(float(c_loo_wt.sum()), 1e-12)

    active_by_w: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for wi in w_members:
        sw, ew = offsets[wi]
        g_sub = gamma[sw:ew]
        local_idx = np.flatnonzero(g_sub > 0.0)
        if len(local_idx) == 0:
            continue
        g_pos = g_sub[local_idx]
        g_sum = float(g_pos.sum())
        if g_sum <= 0.0:
            continue
        active_by_w[wi] = (local_idx, (sw + local_idx).astype(np.int64), g_pos / g_sum)

    n_w_active = max(len(active_by_w), 1)
    targets_by_pos: dict[int, list[LayerwiseBlockTarget]] = {int(pos_i): [] for pos_i, _, _ in order}
    block_stats: list[dict[str, Any]] = []
    total_units = 0

    for pos_i, layer_i, kind_i in order:
        mat_name = f'{layer_i}{"a" if kind_i == "attention" else "f"}'
        if int(pos_i) == 0:
            block_stats.append(dict(
                position=0,
                matrix=mat_name,
                wrong_units=0,
                spread_t=0.0,
                spread_l=0.0,
                note='control_c1_0a_untouched',
            ))
            continue

        t_path = stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32'
        l_path = stock_baseline_dir / f'gain-{kind_i}-{layer_i}.f32'
        o_ts_mm = np.memmap(t_path, dtype='<f4', mode='r', shape=(steps_total_full + q_total_full, width))
        o_ls_mm = np.memmap(l_path, dtype='<f4', mode='r', shape=(steps_total_full + q_total_full,))
        o_ts_full = np.asarray(o_ts_mm[:steps_total_full], dtype=np.float32)
        o_ls_full = np.asarray(o_ls_mm[:steps_total_full], dtype=np.float32)
        o_ts = o_ts_full if member_subset_indices is None else o_ts_full[local_to_global]
        o_ls = o_ls_full if member_subset_indices is None else o_ls_full[local_to_global]
        del o_ts_mm, o_ls_mm, o_ts_full, o_ls_full

        c_d_t = o_ts[c_don]
        c_d_l = o_ls[c_don]
        c_mu_t = c_d_t.mean(axis=1, keepdims=True)
        c_mu_l = c_d_l.mean(axis=1, keepdims=True)
        var_t_row = np.sum((c_d_t - c_mu_t) ** 2, axis=(1, 2), dtype=np.float64) * loo_scale
        var_l_row = np.sum((c_d_l - c_mu_l) ** 2, axis=1, dtype=np.float64) * loo_scale
        spread_t = max(float(np.sum(c_step_wt * var_t_row)), 1e-12)
        spread_l = max(float(np.sum(c_step_wt * var_l_row)), 1e-12)
        del c_d_t, c_d_l, c_mu_t, c_mu_l

        r_hull_turn = 0.0
        r_hull_gain = math.sqrt(spread_l)
        if compute_manifold_radii:
            with torch.no_grad():
                # Compute batched LOO convex-hull RMS radius in chunks of 512 on `device`
                sq_t_parts = []
                sq_l_parts = []
                for start_i in range(0, len(c_loo_rows), 512):
                    sl = slice(start_i, start_i + 512)
                    x_t_dev = torch.from_numpy(o_ts[c_loo_rows[sl]]).to(device=device, dtype=torch.float64)
                    d_t_dev = torch.from_numpy(o_ts[c_loo_don[sl]]).to(device=device, dtype=torch.float64)
                    p_t_dev = project_convex_hull_batch(d_t_dev, x_t_dev, iters=hull_iters)
                    sq_t_parts.append(((x_t_dev - p_t_dev) ** 2).sum(dim=-1).cpu().numpy())
                    x_l_np = o_ls[c_loo_rows[sl]].astype(np.float64)
                    d_l_np = o_ls[c_loo_don[sl]].astype(np.float64)
                    lo_np = d_l_np.min(axis=-1)
                    hi_np = d_l_np.max(axis=-1)
                    dl_exc = np.maximum(0.0, np.maximum(lo_np - x_l_np, x_l_np - hi_np))
                    sq_l_parts.append(dl_exc ** 2)
                sq_t_all = np.concatenate(sq_t_parts)
                sq_l_all = np.concatenate(sq_l_parts)
                r_hull_turn = math.sqrt(max(float(np.sum(c_loo_wt * sq_t_all)), 1e-12))
                r_hull_loo_l = math.sqrt(max(float(np.sum(c_loo_wt * sq_l_all)), 0.0))
                # Inkling B3: floor 1D gain LOO hull radius at gain LOO std so 1D gain keeps a real dead zone!
                r_hull_gain = max(r_hull_loo_l, math.sqrt(spread_l))
            if radii_out is not None:
                radii_out[int(pos_i)] = LayerwiseManifoldRadii(
                    spread_t=spread_t,
                    spread_l=spread_l,
                    r_hull_turn=r_hull_turn,
                    r_hull_gain=r_hull_gain,
                )

        blk_units = 0
        for wi in w_members:
            if wi not in active_by_w:
                continue
            local_idx, g_rows, norm_g = active_by_w[wi]
            m = sub_members[wi]
            q_len = int(m['question'])
            w_don = donors[g_rows]
            t_star = o_ts[w_don].mean(axis=1).astype(np.float32)
            l_star = o_ls[w_don].mean(axis=1).astype(np.float32)
            t_stock = o_ts[g_rows].astype(np.float32)
            omega = (norm_g / float(n_w_active)).astype(np.float64)
            sw_t = np.sqrt(omega / spread_t).astype(np.float32)[:, None]
            sw_l = np.sqrt(omega / spread_l).astype(np.float32)
            seq_pos = (q_len + local_idx).astype(np.int64)
            w_don_global = w_don.copy() if member_subset_indices is None else local_to_global[w_don].copy()
            targets_by_pos[int(pos_i)].append(LayerwiseBlockTarget(
                member_id=str(m['id']),
                member_index=int(sub_idx[wi]),
                block_pos=int(pos_i),
                seq_positions=torch.from_numpy(seq_pos),
                omega=torch.from_numpy(omega.astype(np.float32)),
                sqrt_wt_turn=torch.from_numpy(sw_t),
                sqrt_wt_gain=torch.from_numpy(sw_l),
                stock_turn=torch.from_numpy(t_stock),
                target_turn=torch.from_numpy(t_star),
                target_gain=torch.from_numpy(l_star),
                donor_global_rows=w_don_global,
            ))
            blk_units += len(local_idx)

        total_units += blk_units
        bstat = dict(
            position=int(pos_i),
            matrix=mat_name,
            wrong_units=blk_units,
            spread_t=round(spread_t, 8),
            spread_l=round(spread_l, 8),
        )
        if compute_manifold_radii:
            bstat['r_hull_turn'] = round(r_hull_turn, 6)
            bstat['r_hull_gain'] = round(r_hull_gain, 6)
        block_stats.append(bstat)

    meta = dict(
        wrong_members=len(active_by_w),
        correct_donors=n_c,
        diverging_blocks=sum(1 for b in block_stats if b['wrong_units'] > 0),
        total_trajectory_units=total_units,
        protection_rows=0,
        tau_emerge=round(float(loc_full['tau_emerge']), 6),
        c_emerge=round(float(loc_full['C_emerge']), 6),
        active_steps=int((gamma > 0.0).sum()),
        block_stats=block_stats,
    )
    return targets_by_pos, meta


def build_strict_fold_isolated_targets(
    *,
    stock_baseline_dir: Path,
    fit_members: Sequence[Mapping[str, Any]],
    order: Sequence[tuple[int, int, str]],
    device: torch.device,
    compute_manifold_radii: bool = True,
    hull_loo_stride: int = 5,
    hull_iters: int = 80,
) -> dict[str, Any]:
    """Build strictly fold-isolated wrong targets & LOO convex-hull radii for Fold 0 and Fold 1.

    Fold 0 (`cv_half == True`, `8W + 8C`) and Fold 1 (`cv_half == False`, `7W + 7C`) each run
    independent `localize_cohort_steps`, independent clean-donor matching, and independent LOO
    manifold radii `(r_hull_turn, r_hull_gain)` with zero cross-fold leakage.
    """
    cv_half = canonical_half0_cv_fold_mask(fit_members)
    f0_fit_idx = [i for i, flag in enumerate(cv_half) if bool(flag)]
    f1_fit_idx = [i for i, flag in enumerate(cv_half) if not bool(flag)]

    radii_f0: dict[int, LayerwiseManifoldRadii] = {}
    targets_f0, meta_f0 = build_layerwise_wrong_only_targets(
        stock_baseline_dir=stock_baseline_dir,
        fit_members=fit_members,
        order=order,
        device=device,
        loc_full=None,
        compute_manifold_radii=compute_manifold_radii,
        radii_out=radii_f0 if compute_manifold_radii else None,
        hull_loo_stride=hull_loo_stride,
        hull_iters=hull_iters,
        member_subset_indices=f0_fit_idx,
    )

    radii_f1: dict[int, LayerwiseManifoldRadii] = {}
    targets_f1, meta_f1 = build_layerwise_wrong_only_targets(
        stock_baseline_dir=stock_baseline_dir,
        fit_members=fit_members,
        order=order,
        device=device,
        loc_full=None,
        compute_manifold_radii=compute_manifold_radii,
        radii_out=radii_f1 if compute_manifold_radii else None,
        hull_loo_stride=hull_loo_stride,
        hull_iters=hull_iters,
        member_subset_indices=f1_fit_idx,
    )

    return dict(
        cv_half_mask=[bool(x) for x in cv_half],
        fold0=dict(
            fit_indices=f0_fit_idx,
            targets_by_pos=targets_f0,
            radii_by_pos=radii_f0,
            meta=meta_f0,
        ),
        fold1=dict(
            fit_indices=f1_fit_idx,
            targets_by_pos=targets_f1,
            radii_by_pos=radii_f1,
            meta=meta_f1,
        ),
    )


def _measure_block_path_metrics(
    turns_by_item: Sequence[torch.Tensor],
    items: Sequence[LayerwiseBlockTarget],
) -> dict[str, float]:
    """Compute exact localized 3-trace metrics (`path_gap_rms`, `proj`, `sq_closed_pct`, `orth_rms`)."""
    gap_sq = 0.0
    proj_num = 0.0
    err_sq = 0.0
    moves_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for cur_t, bt in zip(turns_by_item, items):
        cur64 = cur_t.detach().to('cpu', dtype=torch.float64)
        st64 = bt.stock_turn.to(dtype=torch.float64)
        tg64 = bt.target_turn.to(dtype=torch.float64)
        om64 = bt.omega.to(dtype=torch.float64)
        gap = tg64 - st64
        move = cur64 - st64
        err = cur64 - tg64
        gap_sq += float((om64 * (gap * gap).sum(dim=-1)).sum().item())
        proj_num += float((om64 * (move * gap).sum(dim=-1)).sum().item())
        err_sq += float((om64 * (err * err).sum(dim=-1)).sum().item())
        moves_list.append((move, gap, om64))
    gap_rms = math.sqrt(max(gap_sq, 0.0))
    if gap_sq <= 1e-18:
        return dict(path_gap_rms=0.0, path_wrong_proj=0.0, path_sq_closed_pct=0.0, path_orth_rms=0.0)
    proj = proj_num / gap_sq
    sq_closed = (1.0 - err_sq / gap_sq) * 100.0
    orth_sq = 0.0
    for move, gap, om64 in moves_list:
        orth = move - proj * gap
        orth_sq += float((om64 * (orth * orth).sum(dim=-1)).sum().item())
    return dict(
        path_gap_rms=round(gap_rms, 5),
        path_wrong_proj=round(proj, 4),
        path_sq_closed_pct=round(sq_closed, 2),
        path_orth_rms=round(math.sqrt(max(orth_sq, 0.0)), 5),
    )


def _floored_metric_from_curvatures(
    avg_curv: Mapping[str, float],
    names: Sequence[str],
    eps_bf16: float = BF16_EPS,
) -> tuple[dict[str, float], float, float]:
    """Lean Theorem (i4): `D_t = 1 / max(h_t, eps_bf16^2 * median_h)` so ridge `lam / D_t` never vanishes."""
    pos_h = sorted(
        float(avg_curv[n]) for n in names
        if math.isfinite(float(avg_curv.get(n, 0.0))) and float(avg_curv.get(n, 0.0)) > 0.0
    )
    if not pos_h:
        return {n: 0.0 for n in names}, 0.0, 0.0
    median_h = pos_h[len(pos_h) // 2]
    h_floor = (eps_bf16 * eps_bf16) * median_h
    metric: dict[str, float] = {}
    for n in names:
        h = float(avg_curv.get(n, 0.0))
        if not math.isfinite(h) or h < 0.0:
            h = 0.0
        metric[n] = 1.0 / max(h, h_floor)
    return metric, median_h, h_floor


def solve_single_block_harmony(
    *,
    block_name: str,
    block_tensors: Sequence[str],
    model: Gemma4TraceModel,
    ef_state: BF16ErrorFeedbackState,
    eval_residuals: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
    member_indices: Sequence[int],
    eval_clean_chunks: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None,
    clean_indices: Sequence[int] = (),
    clean_microbatch: int = 5,
    clean_fisher_beta_mult: float = 1.0,
    eval_bg_chunks: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None,
    bg_indices: Sequence[int] = (),
    bg_microbatch: int = 4,
    bg_fisher_beta_mult: float = 1.0,
    eval_clean_dz_chunks: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None,
    eval_bg_dz_chunks: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None,
    isolated_cv_folds: Sequence[Mapping[str, Any]] | None = None,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    cg_iters: int = 8,
    hutch_probes: int = 8,
    hutch_seed: int = 20261201,
    max_backtracks: int = 8,
) -> tuple[dict[str, torch.Tensor] | None, float, dict[str, Any]]:
    """Solve ONE block with its participating weights unfrozen via Lean (h4, i2-i4, j5, m7, r9).

    - `eval_residuals(override, subset_indices)` returns `(res_chunks, turns_list)` for the
      requested wrong member subset indices.
    - When `eval_clean_chunks` and/or `eval_bg_chunks` are supplied (`r_c(base) == 0`,
      `r_bg(base) == 0` identically), forms the Multi-Context Augmented-Residual Fisher Natural
      Gauss-Newton operator (Lean j5, InfluenceOrganization m7):
      `H_nat = J_w^T J_w + beta_eff * J_c^T J_c + beta_bg_eff * J_bg^T J_bg + lam * D_floor^-1`,
      with dimensionless trace ratios `beta_eff = clean_fisher_beta_mult * tr(J_w^T J_w) / tr(J_c^T J_c)`
      and `beta_bg_eff = bg_fisher_beta_mult * tr(J_w^T J_w) / tr(J_bg^T J_bg)` derived from the
      same seeded Rademacher Hutchinson probes (zero arbitrary constants, zero intact-wrong pinning).
    - When `eval_clean_dz_chunks` and/or `eval_bg_dz_chunks` are also supplied
      (`clean_bg_anchor_mode="stock_loo_deadzone"`, Lean r9a-b), keeps the full unclipped
      `H_nat` operator on the LHS while adding the exact Moreau Euclidean-ball / interval
      dead-zone gradients `beta_eff * J_c^T r_c^dz + beta_bg_eff * J_bg^T r_bg^dz` (gradient of
      `0.5 * J_dz(W_k)`, half the sum of squared residuals `F` in Lean r9b) to the RHS. Lean r9b
      bounds the linearized fixed-projection Gauss-Newton surrogate, while exact post-BF16
      nonlinear evaluation (`lc_tot < loss0`) enforces true rounded nonlinear descent.
    - When `isolated_cv_folds` is supplied (`strict_fold_isolated_cv=True`), each CV fold trains
      using strictly fold-isolated wrong localization/donors/radii, fold-isolated Stock dead-zone
      radii, fold-isolated clean/background Fisher curvature, and fold-isolated Hutchinson trace
      ratios, and validates strictly on the held-out fold.
    Returns `(direction_cpu_or_None, accepted_scale, diagnostics)`.
    """
    t0 = time.monotonic()
    dev = model.device
    names = tuple(block_tensors)
    all_idx = tuple(int(i) for i in member_indices)
    clean_idx = tuple(int(i) for i in clean_indices) if eval_clean_chunks is not None else ()
    has_clean = bool(eval_clean_chunks is not None and len(clean_idx) > 0 and clean_fisher_beta_mult > 0.0)
    mb_c = max(int(clean_microbatch), 1)

    bg_idx = tuple(int(i) for i in bg_indices) if eval_bg_chunks is not None else ()
    has_bg = bool(eval_bg_chunks is not None and len(bg_idx) > 0 and bg_fisher_beta_mult > 0.0)
    mb_bg = max(int(bg_microbatch), 1)

    def _batch_indices(idxs: Sequence[int], mb: int) -> tuple[tuple[int, ...], ...]:
        tup = tuple(int(i) for i in idxs)
        return tuple(tup[i:i + mb] for i in range(0, len(tup), mb)) if tup else ()

    clean_batches = _batch_indices(clean_idx, mb_c) if has_clean else ()
    bg_batches = _batch_indices(bg_idx, mb_bg) if has_bg else ()
    c_loss_fn = eval_clean_dz_chunks if eval_clean_dz_chunks is not None else eval_clean_chunks
    bg_loss_fn = eval_bg_dz_chunks if eval_bg_dz_chunks is not None else eval_bg_chunks

    if not names or not all_idx:
        return None, 0.0, dict(
            block=block_name,
            accepted=False,
            reason='no_active_tensors_or_members',
            block_seconds=0.0,
        )

    # Pin this single block's weights + F64 error-feedback base on GPU once (~30-220 MB peak VRAM).
    base_dev = {n: model.w(n).detach() for n in names}
    base_plus_rem_dev = ef_state.pin_block_base_plus_rem(names, dev)

    def _base_leaves_on_dev(requires_grad: bool = False) -> dict[str, torch.Tensor]:
        return {
            n: base_dev[n].clone().requires_grad_(requires_grad)
            for n in names
        }

    def _vjp_w_fn(
        w_eval_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
        subset: Sequence[int],
        vec_chunks: Sequence[torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        leaves = _base_leaves_on_dev(requires_grad=True)
        leaf_tuple = tuple(leaves[n] for n in names)
        chunks, _ = w_eval_fn(leaves, subset)
        if vec_chunks is None:
            scalar = sum(0.5 * c.double().square().sum() for c in chunks)
        else:
            scalar = sum((c.double() * v.to(device=c.device, dtype=torch.float64)).sum() for c, v in zip(chunks, vec_chunks))
        grads = torch.autograd.grad(scalar, leaf_tuple, allow_unused=True)
        g_dict: dict[str, torch.Tensor] = {}
        for n, lv, grd in zip(names, leaf_tuple, grads):
            g_dict[n] = torch.zeros_like(lv, dtype=torch.float64) if grd is None else grd.detach().to(dtype=torch.float64)
        return [c.detach() for c in chunks], g_dict

    def _jvp_w_fn(
        w_eval_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
        subset: Sequence[int],
        dirs_dev: Mapping[str, torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        with torch.no_grad(), forward_ad.dual_level():
            duals = {
                n: forward_ad.make_dual(
                    base_dev[n],
                    dirs_dev[n].detach().to(device=dev, dtype=torch.float32),
                )
                for n in names
            }
            chunks, _ = w_eval_fn(duals, subset)
            r_list, q_list = [], []
            for c in chunks:
                primal, tangent = forward_ad.unpack_dual(c)
                r_list.append(primal.detach())
                q_list.append(torch.zeros_like(primal) if tangent is None else tangent.detach())
            return r_list, q_list

    def _vjp_batches_fn(
        chunks_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]],
        batches: Sequence[Sequence[int]],
        vec_by_batch: Sequence[Sequence[torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """Exact micro-batched `J^T v` across spotless clean or ordinary-background sequences."""
        g_acc = {n: torch.zeros_like(base_dev[n], dtype=torch.float64) for n in names}
        for sub_b, v_chunks in zip(batches, vec_by_batch):
            leaves = _base_leaves_on_dev(requires_grad=True)
            leaf_tuple = tuple(leaves[n] for n in names)
            chunks = chunks_fn(leaves, sub_b)
            scalar = sum((c.double() * v.to(device=c.device, dtype=torch.float64)).sum() for c, v in zip(chunks, v_chunks))
            grads = torch.autograd.grad(scalar, leaf_tuple, allow_unused=True)
            for n, grd in zip(names, grads):
                if grd is not None:
                    g_acc[n] = g_acc[n] + grd.detach().to(dtype=torch.float64)
        return g_acc

    def _jvp_batches_fn(
        chunks_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]],
        batches: Sequence[Sequence[int]],
        dirs_dev: Mapping[str, torch.Tensor],
    ) -> list[list[torch.Tensor]]:
        """Exact micro-batched `J p` across spotless clean or ordinary-background sequences."""
        q_by_batch: list[list[torch.Tensor]] = []
        with torch.no_grad(), forward_ad.dual_level():
            duals = {
                n: forward_ad.make_dual(
                    base_dev[n],
                    dirs_dev[n].detach().to(device=dev, dtype=torch.float32),
                )
                for n in names
            }
            for sub_b in batches:
                chunks = chunks_fn(duals, sub_b)
                q_list = []
                for c in chunks:
                    primal, tangent = forward_ad.unpack_dual(c)
                    q_list.append(torch.zeros_like(primal) if tangent is None else tangent.detach())
                q_by_batch.append(q_list)
        return q_by_batch

    def _loss_w_fn(
        w_eval_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
        override: Mapping[str, torch.Tensor] | None,
        subset: Sequence[int],
    ) -> float:
        if not subset:
            return 0.0
        with torch.no_grad():
            chunks, _ = w_eval_fn(base_dev if override is None else override, subset)
            return float(sum(c.double().square().sum().item() for c in chunks))

    def _loss_batches_fn(
        chunks_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None,
        batches: Sequence[Sequence[int]],
        override: Mapping[str, torch.Tensor] | None,
    ) -> float:
        if chunks_fn is None or not batches:
            return 0.0
        ov = base_dev if override is None else override
        tot = 0.0
        with torch.no_grad():
            for sub_b in batches:
                chunks = chunks_fn(ov, sub_b)
                tot += float(sum(c.double().square().sum().item() for c in chunks))
        return tot

    def _estimate_fisher_system(
        w_eval_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
        w_sub: Sequence[int],
        c_batches_sys: Sequence[Sequence[int]],
        bg_batches_sys: Sequence[Sequence[int]],
        seed_val: int,
        c_dz_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None,
        bg_dz_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        if not w_sub:
            return dict(
                active=False,
                reason='empty_wrong_subset',
                loss0=0.0,
                loss0_wrong=0.0,
                loss0_clean=0.0,
                loss0_bg=0.0,
                grad_norm_sq=0.0,
                beta_c=0.0,
                beta_bg=0.0,
            )
        r_sys, g_w_sys = _vjp_w_fn(w_eval_fn, w_sub, vec_chunks=None)
        loss_w_sys = float(sum(c.double().square().sum().item() for c in r_sys))
        gnorm_w_sq = float(sum(g_w_sys[n].square().sum().item() for n in names))

        r_c_dz_b: list[list[torch.Tensor]] = []
        loss_c_dz_raw = 0.0
        if c_dz_fn is not None and has_clean and c_batches_sys:
            with torch.no_grad():
                r_c_dz_b = [[c.detach() for c in c_dz_fn(base_dev, cb)] for cb in c_batches_sys]
                loss_c_dz_raw = float(sum(c.double().square().sum().item() for bl in r_c_dz_b for c in bl))

        r_bg_dz_b: list[list[torch.Tensor]] = []
        loss_bg_dz_raw = 0.0
        if bg_dz_fn is not None and has_bg and bg_batches_sys:
            with torch.no_grad():
                r_bg_dz_b = [[c.detach() for c in bg_dz_fn(base_dev, bb)] for bb in bg_batches_sys]
                loss_bg_dz_raw = float(sum(c.double().square().sum().item() for bl in r_bg_dz_b for c in bl))

        if c_dz_fn is None and bg_dz_fn is None:
            if not (math.isfinite(loss_w_sys) and loss_w_sys > 0.0 and gnorm_w_sq > 1e-24):
                return dict(
                    active=False,
                    reason='zero_gradient_or_residual',
                    loss0=loss_w_sys,
                    loss0_wrong=loss_w_sys,
                    loss0_clean=0.0,
                    loss0_bg=0.0,
                    grad_norm_sq=gnorm_w_sq,
                    beta_c=0.0,
                    beta_bg=0.0,
                )
        elif not (
            math.isfinite(loss_w_sys)
            and math.isfinite(loss_c_dz_raw)
            and math.isfinite(loss_bg_dz_raw)
            and (loss_w_sys > 0.0 or loss_c_dz_raw > 0.0 or loss_bg_dz_raw > 0.0)
        ):
            return dict(
                active=False,
                reason='zero_gradient_or_residual',
                loss0=loss_w_sys,
                loss0_wrong=loss_w_sys,
                loss0_clean=0.0,
                loss0_bg=0.0,
                grad_norm_sq=gnorm_w_sq,
                beta_c=0.0,
                beta_bg=0.0,
            )

        gen_sys = torch.Generator(device='cpu').manual_seed(int(seed_val))
        tr_w_acc = {n: 0.0 for n in names}
        for _ in range(int(hutch_probes)):
            v_chunks = [
                torch.where(torch.rand(c.shape, generator=gen_sys, dtype=torch.float32) < 0.5, -1.0, 1.0)
                for c in r_sys
            ]
            _, u_dict = _vjp_w_fn(w_eval_fn, w_sub, vec_chunks=v_chunks)
            for n in names:
                val = float(u_dict[n].square().sum().item())
                if not math.isfinite(val):
                    raise ValueError(f'non-finite Hutchinson probe in {block_name}/{n}')
                tr_w_acc[n] += val
        tr_w_by_t = {n: tr_w_acc[n] / float(hutch_probes) for n in names}
        tr_w_tot = sum(tr_w_by_t.values())

        beta_c_sys = 0.0
        tr_c_by_t = {n: 0.0 for n in names}
        tr_c_tot = 0.0
        if has_clean and c_batches_sys:
            assert eval_clean_chunks is not None
            with torch.no_grad():
                c_shapes = [[c.shape for c in eval_clean_chunks(base_dev, cb)] for cb in c_batches_sys]
            tr_c_acc = {n: 0.0 for n in names}
            for _ in range(int(hutch_probes)):
                v_by_b = [
                    [torch.where(torch.rand(shp, generator=gen_sys, dtype=torch.float32) < 0.5, -1.0, 1.0) for shp in sl]
                    for sl in c_shapes
                ]
                u_c = _vjp_batches_fn(eval_clean_chunks, c_batches_sys, v_by_b)
                for n in names:
                    val = float(u_c[n].square().sum().item())
                    if not math.isfinite(val):
                        raise ValueError(f'non-finite clean Hutchinson probe in {block_name}/{n}')
                    tr_c_acc[n] += val
            tr_c_by_t = {n: tr_c_acc[n] / float(hutch_probes) for n in names}
            tr_c_tot = sum(tr_c_by_t.values())
            if tr_c_tot > 1e-24 and tr_w_tot > 0.0:
                beta_c_sys = float(clean_fisher_beta_mult) * (tr_w_tot / tr_c_tot)

        beta_bg_sys = 0.0
        tr_bg_by_t = {n: 0.0 for n in names}
        tr_bg_tot = 0.0
        if has_bg and bg_batches_sys:
            assert eval_bg_chunks is not None
            with torch.no_grad():
                bg_shapes = [[c.shape for c in eval_bg_chunks(base_dev, bb)] for bb in bg_batches_sys]
            tr_bg_acc = {n: 0.0 for n in names}
            for _ in range(int(hutch_probes)):
                v_by_b = [
                    [torch.where(torch.rand(shp, generator=gen_sys, dtype=torch.float32) < 0.5, -1.0, 1.0) for shp in sl]
                    for sl in bg_shapes
                ]
                u_bg = _vjp_batches_fn(eval_bg_chunks, bg_batches_sys, v_by_b)
                for n in names:
                    val = float(u_bg[n].square().sum().item())
                    if not math.isfinite(val):
                        raise ValueError(f'non-finite background Hutchinson probe in {block_name}/{n}')
                    tr_bg_acc[n] += val
            tr_bg_by_t = {n: tr_bg_acc[n] / float(hutch_probes) for n in names}
            tr_bg_tot = sum(tr_bg_by_t.values())
            if tr_bg_tot > 1e-24 and tr_w_tot > 0.0:
                beta_bg_sys = float(bg_fisher_beta_mult) * (tr_w_tot / tr_bg_tot)

        # Moreau exact joint gradient `g_joint = J_w^T r_w + beta_c * J_{c,unc}^T r_c^dz + beta_bg * J_{bg,unc}^T r_bg^dz` (Lean r9b).
        g_joint = {n: g_w_sys[n].clone() for n in names}
        if c_dz_fn is not None and beta_c_sys > 0.0 and loss_c_dz_raw > 0.0:
            assert eval_clean_chunks is not None
            g_c_dz = _vjp_batches_fn(eval_clean_chunks, c_batches_sys, r_c_dz_b)
            for n in names:
                g_joint[n] = g_joint[n] + beta_c_sys * g_c_dz[n]
        if bg_dz_fn is not None and beta_bg_sys > 0.0 and loss_bg_dz_raw > 0.0:
            assert eval_bg_chunks is not None
            g_bg_dz = _vjp_batches_fn(eval_bg_chunks, bg_batches_sys, r_bg_dz_b)
            for n in names:
                g_joint[n] = g_joint[n] + beta_bg_sys * g_bg_dz[n]

        loss0_c = beta_c_sys * loss_c_dz_raw
        loss0_bg = beta_bg_sys * loss_bg_dz_raw
        loss_sys = loss_w_sys + loss0_c + loss0_bg
        gnorm_sq = float(sum(g_joint[n].square().sum().item() for n in names))
        if not (math.isfinite(loss_sys) and loss_sys > 0.0 and gnorm_sq > 1e-24):
            return dict(
                active=False,
                reason='zero_gradient_or_residual',
                loss0=loss_sys,
                loss0_wrong=loss_w_sys,
                loss0_clean=loss0_c,
                loss0_bg=loss0_bg,
                grad_norm_sq=gnorm_sq,
                beta_c=beta_c_sys,
                beta_bg=beta_bg_sys,
            )

        avg_curv_sys = {
            n: (tr_w_by_t[n] + beta_c_sys * tr_c_by_t[n] + beta_bg_sys * tr_bg_by_t[n])
            / float(max(model.weights[n].numel(), 1))
            for n in names
        }
        d_met_sys, med_h_sys, h_fl_sys = _floored_metric_from_curvatures(avg_curv_sys, names)
        if not any(v > 0.0 for v in d_met_sys.values()):
            return dict(
                active=False,
                reason='zero_block_curvature',
                loss0=loss_sys,
                loss0_wrong=loss_w_sys,
                loss0_clean=loss0_c,
                loss0_bg=loss0_bg,
                grad_norm_sq=gnorm_sq,
                beta_c=beta_c_sys,
                beta_bg=beta_bg_sys,
            )
        inv_d_sys = {n: (1.0 / d_met_sys[n] if d_met_sys[n] > 0.0 else 0.0) for n in names}
        return dict(
            active=True,
            r_w=r_sys,
            r_c_dz=r_c_dz_b,
            r_bg_dz=r_bg_dz_b,
            g_w=g_joint,
            loss0=loss_sys,
            loss0_wrong=loss_w_sys,
            loss0_clean=loss0_c,
            loss0_bg=loss0_bg,
            grad_norm_sq=gnorm_sq,
            tr_w_total=tr_w_tot,
            tr_c_total=tr_c_tot,
            tr_bg_total=tr_bg_tot,
            beta_c=beta_c_sys,
            beta_bg=beta_bg_sys,
            d_metric=d_met_sys,
            inv_d=inv_d_sys,
            median_h=med_h_sys,
            h_floor=h_fl_sys,
        )

    def _solve_pcg_sys(
        *,
        w_eval_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
        subset: Sequence[int],
        g_sub: Mapping[str, torch.Tensor],
        lam: float,
        d_met_use: Mapping[str, float],
        inv_d_use: Mapping[str, float],
        c_batches_use: Sequence[Sequence[int]],
        beta_c_use: float,
        bg_batches_use: Sequence[Sequence[int]],
        beta_bg_use: float,
    ) -> tuple[dict[str, torch.Tensor], int]:
        """Solve `(J_w^T J_w + beta_c * J_c^T J_c + beta_bg * J_bg^T J_bg + lam * D_floor^-1) x = -g_w` via D-PCG."""
        x = {n: torch.zeros_like(g_sub[n]) for n in names}
        rc = {n: -g_sub[n].clone() for n in names}
        zc = {n: d_met_use[n] * rc[n] for n in names}
        pc = {n: zc[n].clone() for n in names}
        rz_old = float(sum((rc[n] * zc[n]).sum().item() for n in names))
        rz_init = rz_old
        iters_used = 0
        for it in range(int(cg_iters)):
            if rz_old <= max(1e-24, 1e-6 * rz_init):
                break
            _, q_w = _jvp_w_fn(w_eval_fn, subset, pc)
            _, jtq = _vjp_w_fn(w_eval_fn, subset, vec_chunks=q_w)
            ap = {n: jtq[n] + (lam * inv_d_use[n]) * pc[n] for n in names}
            if beta_c_use > 0.0 and c_batches_use:
                assert eval_clean_chunks is not None
                q_c_b = _jvp_batches_fn(eval_clean_chunks, c_batches_use, pc)
                jtq_c = _vjp_batches_fn(eval_clean_chunks, c_batches_use, q_c_b)
                for n in names:
                    ap[n] = ap[n] + beta_c_use * jtq_c[n]
            if beta_bg_use > 0.0 and bg_batches_use:
                assert eval_bg_chunks is not None
                q_bg_b = _jvp_batches_fn(eval_bg_chunks, bg_batches_use, pc)
                jtq_bg = _vjp_batches_fn(eval_bg_chunks, bg_batches_use, q_bg_b)
                for n in names:
                    ap[n] = ap[n] + beta_bg_use * jtq_bg[n]
            denom = float(sum((pc[n] * ap[n]).sum().item() for n in names))
            if not math.isfinite(denom) or denom <= 1e-24:
                break
            a_cg = rz_old / denom
            for n in names:
                x[n] = x[n] + a_cg * pc[n]
                rc[n] = rc[n] - a_cg * ap[n]
                zc[n] = d_met_use[n] * rc[n]
            rz_new = float(sum((rc[n] * zc[n]).sum().item() for n in names))
            iters_used = it + 1
            if not math.isfinite(rz_new) or rz_new <= max(1e-24, 1e-6 * rz_init):
                break
            beta_cg = rz_new / max(rz_old, 1e-30)
            for n in names:
                pc[n] = zc[n] + beta_cg * pc[n]
            rz_old = rz_new
        return x, iters_used

    # 1. Full-block wrong + Stock-deadzone gradient + Lean (h4)/(i4)/(j5)/(m7)/(r9b) Hutchinson traces & floored metric.
    full_sys = _estimate_fisher_system(
        eval_residuals,
        all_idx,
        clean_batches,
        bg_batches,
        hutch_seed,
        c_dz_fn=eval_clean_dz_chunks,
        bg_dz_fn=eval_bg_dz_chunks,
    )
    if not full_sys['active']:
        del base_plus_rem_dev
        return None, 0.0, dict(
            block=block_name,
            accepted=False,
            reason=full_sys['reason'],
            loss_before=full_sys['loss0'],
            loss_before_wrong=full_sys['loss0_wrong'],
            loss_before_clean=full_sys['loss0_clean'],
            loss_before_bg=full_sys['loss0_bg'],
            grad_norm_sq=full_sys['grad_norm_sq'],
            block_seconds=round(time.monotonic() - t0, 3),
        )

    r_all = full_sys['r_w']
    r_c_dz_all = full_sys['r_c_dz']
    r_bg_dz_all = full_sys['r_bg_dz']
    g_all = full_sys['g_w']
    loss0 = float(full_sys['loss0'])
    loss0_wrong = float(full_sys['loss0_wrong'])
    loss0_clean = float(full_sys['loss0_clean'])
    loss0_bg = float(full_sys['loss0_bg'])
    beta_eff = float(full_sys['beta_c'])
    beta_bg_eff = float(full_sys['beta_bg'])
    tr_w_total = float(full_sys['tr_w_total'])
    tr_c_total = float(full_sys['tr_c_total'])
    tr_bg_total = float(full_sys['tr_bg_total'])
    d_metric = full_sys['d_metric']
    inv_d = full_sys['inv_d']
    median_h = float(full_sys['median_h'])
    h_floor = float(full_sys['h_floor'])

    # 2. 2-fold answer-isolated CV over dimensionless ridge grid `ridge_grid`.
    best_lam: float | None = None
    best_cv_w = 0.0
    best_cv_c = 0.0
    best_cv_bg = 0.0
    cv_summary: list[dict[str, float]] = []

    if isolated_cv_folds is not None:
        if len(isolated_cv_folds) != 2:
            raise ValueError(f'expected 2 isolated_cv_folds, got {len(isolated_cv_folds)}')
        for fspec in isolated_cv_folds:
            if not fspec['train_w_indices'] or not fspec['val_w_indices']:
                del base_plus_rem_dev
                return None, 0.0, dict(
                    block=block_name,
                    accepted=False,
                    reason='single_fold_only_no_recurrence',
                    loss_before=round(loss0, 6),
                    loss_before_wrong=round(loss0_wrong, 6),
                    loss_before_clean=round(loss0_clean, 6),
                    loss_before_bg=round(loss0_bg, 6),
                    beta_eff=round(beta_eff, 5),
                    beta_bg_eff=round(beta_bg_eff, 5),
                    block_seconds=round(time.monotonic() - t0, 3),
                )

        # Estimate strictly fold-isolated Fisher systems on Fold 0 and Fold 1 (zero cross-fold leakage!).
        fold_runtimes = []
        for f_i, fspec in enumerate(isolated_cv_folds):
            c_tr_b = _batch_indices(fspec.get('train_c_indices', ()), mb_c) if has_clean else ()
            c_va_b = _batch_indices(fspec.get('val_c_indices', ()), mb_c) if has_clean else ()
            bg_tr_b = _batch_indices(fspec.get('train_bg_indices', ()), mb_bg) if has_bg else ()
            bg_va_b = _batch_indices(fspec.get('val_bg_indices', ()), mb_bg) if has_bg else ()
            tr_c_dz_fn = fspec.get('train_c_dz_eval', eval_clean_dz_chunks)
            va_c_dz_fn = fspec.get('val_c_dz_eval', eval_clean_dz_chunks)
            tr_bg_dz_fn = fspec.get('train_bg_dz_eval', eval_bg_dz_chunks)
            va_bg_dz_fn = fspec.get('val_bg_dz_eval', eval_bg_dz_chunks)
            sys_tr = _estimate_fisher_system(
                fspec['train_w_eval'],
                fspec['train_w_indices'],
                c_tr_b,
                bg_tr_b,
                int(hutch_seed) + 100003 * (f_i + 1),
                c_dz_fn=tr_c_dz_fn,
                bg_dz_fn=tr_bg_dz_fn,
            )
            base_va_w = _loss_w_fn(fspec['val_w_eval'], None, fspec['val_w_indices'])
            fold_runtimes.append(dict(
                spec=fspec,
                sys_tr=sys_tr,
                c_tr_b=c_tr_b,
                c_va_b=c_va_b,
                bg_tr_b=bg_tr_b,
                bg_va_b=bg_va_b,
                va_c_dz_fn=va_c_dz_fn,
                va_bg_dz_fn=va_bg_dz_fn,
                va_c_fn=(va_c_dz_fn if va_c_dz_fn is not None else eval_clean_chunks),
                va_bg_fn=(va_bg_dz_fn if va_bg_dz_fn is not None else eval_bg_chunks),
                val_weight=float(fspec.get('val_weight', 0.5)),
                base_va_w=base_va_w,
                base_va_c=0.0,
                base_va_bg=0.0,
            ))

        # Each fold validates using the HELD-OUT fold's own dead-zone radii & trace ratios (`sys_tr` of opposite fold!).
        for f_i, fr in enumerate(fold_runtimes):
            other_sys = fold_runtimes[1 - f_i]['sys_tr']
            sys_tr = fr['sys_tr']
            beta_c_va = float(other_sys['beta_c']) if other_sys['active'] else float(sys_tr['beta_c'])
            beta_bg_va = float(other_sys['beta_bg']) if other_sys['active'] else float(sys_tr['beta_bg'])
            if fr['va_c_dz_fn'] is not None and beta_c_va > 0.0 and fr['c_va_b']:
                fr['base_va_c'] = beta_c_va * _loss_batches_fn(fr['va_c_dz_fn'], fr['c_va_b'], None)
            if fr['va_bg_dz_fn'] is not None and beta_bg_va > 0.0 and fr['bg_va_b']:
                fr['base_va_bg'] = beta_bg_va * _loss_batches_fn(fr['va_bg_dz_fn'], fr['bg_va_b'], None)

        base_cv = sum(
            fr['val_weight'] * (fr['base_va_w'] + fr['base_va_c'] + fr['base_va_bg'])
            for fr in fold_runtimes
        )
        best_cv = base_cv
        if any(fr['sys_tr']['active'] for fr in fold_runtimes):
            for lam in ridge_grid:
                cv_w = 0.0
                cv_c = 0.0
                cv_bg = 0.0
                for f_i, fr in enumerate(fold_runtimes):
                    other_sys = fold_runtimes[1 - f_i]['sys_tr']
                    sys_tr = fr['sys_tr']
                    fspec = fr['spec']
                    vw = fr['val_weight']
                    beta_c_va = float(other_sys['beta_c']) if other_sys['active'] else float(sys_tr['beta_c'])
                    beta_bg_va = float(other_sys['beta_bg']) if other_sys['active'] else float(sys_tr['beta_bg'])
                    if sys_tr['active']:
                        dx_f, _ = _solve_pcg_sys(
                            w_eval_fn=fspec['train_w_eval'],
                            subset=fspec['train_w_indices'],
                            g_sub=sys_tr['g_w'],
                            lam=float(lam),
                            d_met_use=sys_tr['d_metric'],
                            inv_d_use=sys_tr['inv_d'],
                            c_batches_use=fr['c_tr_b'],
                            beta_c_use=float(sys_tr['beta_c']),
                            bg_batches_use=fr['bg_tr_b'],
                            beta_bg_use=float(sys_tr['beta_bg']),
                        )
                        cand = ef_state.preview_tensors_fast(base_plus_rem_dev, dx_f, 1.0, names=names)
                        cv_w += vw * _loss_w_fn(fspec['val_w_eval'], cand, fspec['val_w_indices'])
                        if beta_c_va > 0.0 and fr['c_va_b']:
                            cv_c += vw * beta_c_va * _loss_batches_fn(fr['va_c_fn'], fr['c_va_b'], cand)
                        if beta_bg_va > 0.0 and fr['bg_va_b']:
                            cv_bg += vw * beta_bg_va * _loss_batches_fn(fr['va_bg_fn'], fr['bg_va_b'], cand)
                        del dx_f, cand
                    else:
                        cv_w += vw * fr['base_va_w']
                        cv_c += vw * fr['base_va_c']
                        cv_bg += vw * fr['base_va_bg']
                cv_tot = cv_w + cv_c + cv_bg
                cv_summary.append(dict(
                    lam=float(lam),
                    cv_loss=round(cv_tot, 6),
                    cv_wrong=round(cv_w, 6),
                    cv_clean=round(cv_c, 6),
                    cv_bg=round(cv_bg, 6),
                ))
                if math.isfinite(cv_tot) and cv_tot < best_cv:
                    best_cv = cv_tot
                    best_cv_w = cv_w
                    best_cv_c = cv_c
                    best_cv_bg = cv_bg
                    best_lam = float(lam)
    elif len(all_idx) >= 2:
        folds = [
            (all_idx[1::2], all_idx[0::2]),
            (all_idx[0::2], all_idx[1::2]),
        ]
        n_all_f = float(len(all_idx))
        g_extra_dz = {n: g_all[n] - full_sys.get('g_w', g_all)[n] for n in names}
        if eval_clean_dz_chunks is not None or eval_bg_dz_chunks is not None:
            # `g_all` = `g_w_full + beta_eff * g_c_dz + beta_bg_eff * g_bg_dz`; extract `beta * g_dz` cleanly:
            _, g_w_full_only = _vjp_w_fn(eval_residuals, all_idx, vec_chunks=None)
            g_extra_dz = {n: g_all[n] - g_w_full_only[n] for n in names}
        fold_grads = []
        base_cv_w = 0.0
        for tr_sub, va_sub in folds:
            _, g_tr_w = _vjp_w_fn(eval_residuals, tr_sub, vec_chunks=None)
            tr_frac_i = len(tr_sub) / n_all_f
            va_frac_i = len(va_sub) / n_all_f
            g_tr = {n: g_tr_w[n] + tr_frac_i * g_extra_dz[n] for n in names}
            base_cv_w += _loss_w_fn(eval_residuals, None, va_sub)
            fold_grads.append((tr_sub, va_sub, g_tr, tr_frac_i, va_frac_i))
        base_cv = base_cv_w + loss0_clean + loss0_bg

        best_cv = base_cv
        for lam in ridge_grid:
            cv_w = 0.0
            cv_c = 0.0
            cv_bg = 0.0
            for tr_sub, va_sub, g_tr, tr_frac, va_frac in fold_grads:
                dx_f, _ = _solve_pcg_sys(
                    w_eval_fn=eval_residuals,
                    subset=tr_sub,
                    g_sub=g_tr,
                    lam=float(lam) * tr_frac,
                    d_met_use=d_metric,
                    inv_d_use=inv_d,
                    c_batches_use=clean_batches,
                    beta_c_use=beta_eff * tr_frac,
                    bg_batches_use=bg_batches,
                    beta_bg_use=beta_bg_eff * tr_frac,
                )
                cand = ef_state.preview_tensors_fast(base_plus_rem_dev, dx_f, 1.0, names=names)
                cv_w += _loss_w_fn(eval_residuals, cand, va_sub)
                if beta_eff > 0.0:
                    cv_c += va_frac * beta_eff * _loss_batches_fn(c_loss_fn, clean_batches, cand)
                if beta_bg_eff > 0.0:
                    cv_bg += va_frac * beta_bg_eff * _loss_batches_fn(bg_loss_fn, bg_batches, cand)
                del dx_f, cand
            cv_tot = cv_w + cv_c + cv_bg
            cv_summary.append(dict(
                lam=float(lam),
                cv_loss=round(cv_tot, 6),
                cv_wrong=round(cv_w, 6),
                cv_clean=round(cv_c, 6),
                cv_bg=round(cv_bg, 6),
            ))
            if math.isfinite(cv_tot) and cv_tot < best_cv:
                best_cv = cv_tot
                best_cv_w = cv_w
                best_cv_c = cv_c
                best_cv_bg = cv_bg
                best_lam = float(lam)
    else:
        best_lam = float(ridge_grid[len(ridge_grid) // 2])
        base_cv = loss0
        best_cv = loss0
        best_cv_w = loss0_wrong
        best_cv_c = loss0_clean
        best_cv_bg = loss0_bg

    if best_lam is None:
        del base_plus_rem_dev
        return None, 0.0, dict(
            block=block_name,
            accepted=False,
            reason='no_cv_improvement',
            loss_before=round(loss0, 6),
            loss_before_wrong=round(loss0_wrong, 6),
            loss_before_clean=round(loss0_clean, 6),
            loss_before_bg=round(loss0_bg, 6),
            base_cv_loss=round(base_cv, 6),
            beta_eff=round(beta_eff, 5),
            beta_bg_eff=round(beta_bg_eff, 5),
            median_h=median_h,
            h_floor=h_floor,
            cv_summary=cv_summary,
            block_seconds=round(time.monotonic() - t0, 3),
        )

    # 3. Full-block refit at CV-selected `best_lam` + unconditional exact nonlinear BF16 line search + trust ratio `rho`.
    dx_all, cg_used = _solve_pcg_sys(
        w_eval_fn=eval_residuals,
        subset=all_idx,
        g_sub=g_all,
        lam=best_lam,
        d_met_use=d_metric,
        inv_d_use=inv_d,
        c_batches_use=clean_batches,
        beta_c_use=beta_eff,
        bg_batches_use=bg_batches,
        beta_bg_use=beta_bg_eff,
    )
    _, q_w_all = _jvp_w_fn(eval_residuals, all_idx, dx_all)
    q_c_batches: list[list[torch.Tensor]] = []
    q_c_all_sq = 0.0
    if beta_eff > 0.0 and clean_batches:
        assert eval_clean_chunks is not None
        q_c_batches = _jvp_batches_fn(eval_clean_chunks, clean_batches, dx_all)
        q_c_all_sq = float(sum(q.double().square().sum().item() for bl in q_c_batches for q in bl))
    q_bg_batches: list[list[torch.Tensor]] = []
    q_bg_all_sq = 0.0
    if beta_bg_eff > 0.0 and bg_batches:
        assert eval_bg_chunks is not None
        q_bg_batches = _jvp_batches_fn(eval_bg_chunks, bg_batches, dx_all)
        q_bg_all_sq = float(sum(q.double().square().sum().item() for bl in q_bg_batches for q in bl))

    accepted_scale = 0.0
    loss_after_w = loss0_wrong
    loss_after_c = loss0_clean
    loss_after_bg = loss0_bg
    loss_after_tot = loss0
    rho = 0.0
    backtracks = 0
    for bt in range(int(max_backtracks)):
        scale = 0.5 ** bt
        cand = ef_state.preview_tensors_fast(base_plus_rem_dev, dx_all, scale, names=names)
        lc_w = _loss_w_fn(eval_residuals, cand, all_idx)
        lc_c = (beta_eff * _loss_batches_fn(c_loss_fn, clean_batches, cand)) if beta_eff > 0.0 else 0.0
        lc_bg = (beta_bg_eff * _loss_batches_fn(bg_loss_fn, bg_batches, cand)) if beta_bg_eff > 0.0 else 0.0
        lc_tot = lc_w + lc_c + lc_bg
        del cand
        if math.isfinite(lc_tot) and lc_tot < loss0:
            pred_w_sq = float(sum((r_i.double() + scale * q_i.double()).square().sum().item() for r_i, q_i in zip(r_all, q_w_all)))
            if r_c_dz_all and q_c_batches:
                pred_c_sq = float(sum(
                    (r_ij.double() + scale * q_ij.double()).square().sum().item()
                    for r_bl, q_bl in zip(r_c_dz_all, q_c_batches)
                    for r_ij, q_ij in zip(r_bl, q_bl)
                ))
            else:
                pred_c_sq = (scale * scale) * q_c_all_sq
            if r_bg_dz_all and q_bg_batches:
                pred_bg_sq = float(sum(
                    (r_ij.double() + scale * q_ij.double()).square().sum().item()
                    for r_bl, q_bl in zip(r_bg_dz_all, q_bg_batches)
                    for r_ij, q_ij in zip(r_bl, q_bl)
                ))
            else:
                pred_bg_sq = (scale * scale) * q_bg_all_sq
            pred_tot_sq = pred_w_sq + beta_eff * pred_c_sq + beta_bg_eff * pred_bg_sq
            pred_drop = max(loss0 - pred_tot_sq, 1e-24)
            rho = (loss0 - lc_tot) / pred_drop
            accepted_scale = scale
            loss_after_w = lc_w
            loss_after_c = lc_c
            loss_after_bg = lc_bg
            loss_after_tot = lc_tot
            backtracks = bt
            break

    dx_cpu = {n: dx_all[n].detach().cpu() for n in names}
    del dx_all, base_plus_rem_dev

    if accepted_scale <= 0.0:
        return None, 0.0, dict(
            block=block_name,
            accepted=False,
            reason='bf16_line_search_no_decrease',
            best_lam=best_lam,
            beta_eff=round(beta_eff, 5),
            beta_bg_eff=round(beta_bg_eff, 5),
            cg_iters_used=cg_used,
            loss_before=round(loss0, 6),
            loss_before_wrong=round(loss0_wrong, 6),
            loss_before_clean=round(loss0_clean, 6),
            loss_before_bg=round(loss0_bg, 6),
            median_h=median_h,
            h_floor=h_floor,
            block_seconds=round(time.monotonic() - t0, 3),
        )

    return dx_cpu, accepted_scale, dict(
        block=block_name,
        accepted=True,
        best_lam=best_lam,
        beta_eff=round(beta_eff, 5),
        beta_bg_eff=round(beta_bg_eff, 5),
        tr_w_total=round(tr_w_total, 4),
        tr_c_total=round(tr_c_total, 4),
        tr_bg_total=round(tr_bg_total, 4),
        cg_iters_used=cg_used,
        backtracks=backtracks,
        scale_accepted=accepted_scale,
        loss_before=round(loss0, 6),
        loss_before_wrong=round(loss0_wrong, 6),
        loss_before_clean=round(loss0_clean, 6),
        loss_before_bg=round(loss0_bg, 6),
        loss_after=round(loss_after_tot, 6),
        loss_after_wrong=round(loss_after_w, 6),
        loss_after_clean=round(loss_after_c, 6),
        loss_after_bg=round(loss_after_bg, 6),
        loss_drop_pct=round((1.0 - loss_after_tot / max(loss0, 1e-24)) * 100.0, 3),
        trust_ratio_rho=round(rho, 4),
        base_cv_loss=round(base_cv, 6),
        best_cv_loss=round(best_cv, 6),
        best_cv_wrong=round(best_cv_w, 6),
        best_cv_clean=round(best_cv_c, 6),
        best_cv_bg=round(best_cv_bg, 6),
        median_h=median_h,
        h_floor=h_floor,
        tensors_in_block=len(names),
        block_seconds=round(time.monotonic() - t0, 3),
    )


def run_causal_layerwise_pass(
    *,
    pass_idx: int,
    model: Gemma4TraceModel,
    ef_state: BF16ErrorFeedbackState,
    working_model: Path,
    wrong_members: Sequence[Mapping[str, Any]],
    order: Sequence[tuple[int, int, str]],
    targets_by_pos: Mapping[int, Sequence[LayerwiseBlockTarget]],
    load_member_merges: Callable[[str], tuple[list[np.ndarray], list[np.ndarray]]],
    build_jsonl_path: Path,
    on_block_done: Callable[[int, str, dict[str, Any]], None] | None = None,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    cg_iters: int = 8,
    hutch_probes: int = 8,
    hutch_seed_base: int = 20261201,
    target_mode: str = 'point_mean',
    tensor_scope: str = 'full_block_523',
    stock_baseline_dir: Path | None = None,
    steps_total: int = 0,
    q_total: int = 0,
    radii_by_pos: Mapping[int, LayerwiseManifoldRadii] | None = None,
    clean_members: Sequence[Mapping[str, Any]] | None = None,
    load_clean_merges: Callable[[str], tuple[list[np.ndarray], list[np.ndarray]]] | None = None,
    clean_fisher_beta_mult: float = 1.0,
    clean_microbatch: int = 5,
    bg_members: Sequence[Mapping[str, Any]] | None = None,
    load_bg_merges: Callable[[str], tuple[list[np.ndarray], list[np.ndarray]]] | None = None,
    bg_fisher_beta_mult: float = 1.0,
    bg_microbatch: int = 4,
    strict_fold_isolated_cv: bool = False,
    fold_isolated_targets: Mapping[str, Any] | None = None,
    hull_iters: int = 80,
    clean_bg_anchor_mode: str = 'pass_recentered',
    fit_members_full: Sequence[Mapping[str, Any]] | None = None,
    stock_bg_dir: Path | None = None,
    dz_radii_by_pos: Mapping[int, StockDeadZoneRadii] | None = None,
    fold0_dz_radii_by_pos: Mapping[int, StockDeadZoneRadii] | None = None,
    fold1_dz_radii_by_pos: Mapping[int, StockDeadZoneRadii] | None = None,
) -> dict[str, Any]:
    """Execute ONE full causal layer-by-layer pass (`0a -> 0f -> 1a -> ... -> 34f`).

    - Re-anchors from fresh native pass-start merges (zero cross-pass rebase drift).
    - Leaves `0a` and `token_embd` untouched (`0a == 0.0` exact Control C1).
    - Supports `tensor_scope in ('full_block_523', 'core69_output_only')`.
    - Supports both `target_mode='point_mean'` (v1) and `target_mode='manifold_tube'` (Lean j1-j4:
      exact convex-hull + clean-resolution-ball projection, ZERO mode collapse to centroid).
    - Supports `clean_bg_anchor_mode in ('pass_recentered', 'stock_loo_deadzone', 'stock_zero_deadzone')`:
        * `'pass_recentered'` (Track I-A): `r_c(base) = 0, r_bg(base) = 0` around pass-start/block-entry.
        * `'stock_loo_deadzone'` (Tracks I-B/I-C, Lean r9a-b): full unclipped `H_nat` majorized Gauss-Newton
          with Moreau Euclidean-ball / interval dead-zone residuals around immutable Pass-0 Stock
          `(t_stock_c, l_stock_c)` and `(t_stock_bg, l_stock_bg)`.
        * `'stock_zero_deadzone'` (Track I-D, Lean t1-t3): exact zero-dead-zone (`r_dz = 0`) quadratic
          Gauss-Newton anchoring of Clean and Prose-8 around immutable Pass-0 Stock while keeping the
          dead-zone convex-hull manifold tube solely on the diverging wrong target `r_w`.
    - When `strict_fold_isolated_cv=True`, runs 2-fold CV with strictly fold-isolated step localization,
      fold-isolated donor hulls/radii, fold-isolated Stock dead-zone radii, fold-isolated clean/background
      Fisher curvature, and fold-isolated Hutchinson trace ratios.
    """
    t_pass = time.monotonic()
    dev = model.device
    width = int(model.width)
    if tensor_scope not in TENSOR_SCOPES:
        raise ValueError(f'unknown tensor_scope: {tensor_scope!r}')
    if clean_bg_anchor_mode not in CLEAN_BG_ANCHOR_MODES:
        raise ValueError(f'unknown clean_bg_anchor_mode: {clean_bg_anchor_mode!r}')
    use_stock_dz = str(clean_bg_anchor_mode) in ('stock_loo_deadzone', 'stock_zero_deadzone')
    use_manifold = str(target_mode) == 'manifold_tube'
    if use_manifold and (stock_baseline_dir is None or radii_by_pos is None or steps_total <= 0):
        raise ValueError('target_mode="manifold_tube" requires stock_baseline_dir, radii_by_pos, and steps_total')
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
    clean_indices = list(range(n_clean))
    clean_f0_indices = [ci for ci in range(n_clean) if ci % 2 == 0]
    clean_f1_indices = [ci for ci in range(n_clean) if ci % 2 == 1]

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

    clean_stock_slices: list[tuple[int, int]] = []
    bg_stock_slices: list[tuple[int, int]] = []
    bg_steps_total_disk = 0
    bg_q_total_disk = 0
    if use_stock_dz:
        if dz_radii_by_pos is None:
            raise ValueError(f'clean_bg_anchor_mode={clean_bg_anchor_mode!r} requires dz_radii_by_pos')
        if strict_fold_isolated_cv and (fold0_dz_radii_by_pos is None or fold1_dz_radii_by_pos is None):
            raise ValueError(f'strict_fold_isolated_cv with {clean_bg_anchor_mode!r} requires fold0/fold1_dz_radii_by_pos')
        if use_clean:
            if stock_baseline_dir is None or fit_members_full is None or steps_total <= 0:
                raise ValueError(f'{clean_bg_anchor_mode!r} with clean_members requires stock_baseline_dir, fit_members_full, steps_total')
            slice_by_id: dict[str, tuple[int, int]] = {}
            ptr_c = 0
            for fm in fit_members_full:
                s_len = int(fm['steps'])
                slice_by_id[str(fm['id'])] = (ptr_c, ptr_c + s_len)
                ptr_c += s_len
            if ptr_c != steps_total:
                raise ValueError(f'fit_members_full steps sum {ptr_c} != steps_total {steps_total}')
            for ci, cid in enumerate(clean_ids):
                if cid not in slice_by_id:
                    raise ValueError(f'clean member {cid!r} missing from fit_members_full')
                sc, ec = slice_by_id[cid]
                if ec - sc != int(clean_list[ci]['steps']):
                    raise ValueError(f'clean member {cid!r} step count mismatch: {ec - sc} vs {clean_list[ci]["steps"]}')
                clean_stock_slices.append((sc, ec))
        if use_bg:
            if stock_bg_dir is None:
                raise ValueError(f'{clean_bg_anchor_mode!r} with bg_members requires stock_bg_dir')
            for bm in bg_list:
                s_b = int(bm['steps'])
                bg_stock_slices.append((bg_steps_total_disk, bg_steps_total_disk + s_b))
                bg_steps_total_disk += s_b
                bg_q_total_disk += int(bm['question'])

    def _load_stock_clean_block(layer_i: int, kind_i: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
        assert stock_baseline_dir is not None
        t_mm = np.memmap(
            stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32',
            dtype='<f4',
            mode='r',
            shape=(steps_total + q_total, width),
        )
        l_mm = np.memmap(
            stock_baseline_dir / f'gain-{kind_i}-{layer_i}.f32',
            dtype='<f4',
            mode='r',
            shape=(steps_total + q_total,),
        )
        out_c: list[tuple[torch.Tensor, torch.Tensor]] = []
        for sc, ec in clean_stock_slices:
            out_c.append((
                torch.from_numpy(np.array(t_mm[sc:ec], dtype=np.float32, copy=True)).to(dev),
                torch.from_numpy(np.array(l_mm[sc:ec], dtype=np.float32, copy=True)).to(dev),
            ))
        del t_mm, l_mm
        return out_c

    def _load_stock_bg_block(layer_i: int, kind_i: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
        assert stock_bg_dir is not None
        tot_bg = bg_steps_total_disk + bg_q_total_disk
        t_mm = np.memmap(stock_bg_dir / f'turn-{kind_i}-{layer_i}.f32', dtype='<f4', mode='r', shape=(tot_bg, width))
        l_mm = np.memmap(stock_bg_dir / f'gain-{kind_i}-{layer_i}.f32', dtype='<f4', mode='r', shape=(tot_bg,))
        out_b: list[tuple[torch.Tensor, torch.Tensor]] = []
        for sb, eb in bg_stock_slices:
            out_b.append((
                torch.from_numpy(np.array(t_mm[sb:eb], dtype=np.float32, copy=True)).to(dev),
                torch.from_numpy(np.array(l_mm[sb:eb], dtype=np.float32, copy=True)).to(dev),
            ))
        del t_mm, l_mm
        return out_b

    # Keep per-member `x_cur` (causal frontier), `per_cur` (fixed per-layer inputs), and shared KV caches.
    x_cur: list[torch.Tensor] = []
    per_cur: list[torch.Tensor] = []
    nat_merges_cache: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    x_cur_c: list[torch.Tensor] = []
    per_cur_c: list[torch.Tensor] = []
    nat_merges_c: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    x_cur_bg: list[torch.Tensor] = []
    per_cur_bg: list[torch.Tensor] = []
    nat_merges_bg: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    def _get_nat_layer(m_idx: int, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mid = member_ids[m_idx]
        nat_in, nat_out = nat_merges_cache[mid]
        i = 3 * layer
        return (
            torch.from_numpy(np.array(nat_in[i], dtype=np.float32, copy=True)),      # l_out-(L-1) or inp0
            torch.from_numpy(np.array(nat_out[i], dtype=np.float32, copy=True)),     # attn_out-L
            torch.from_numpy(np.array(nat_out[i + 1], dtype=np.float32, copy=True)), # pe_in-L
            torch.from_numpy(np.array(nat_out[i + 2], dtype=np.float32, copy=True)), # pe_out-L
        )

    def _get_nat_layer_c(c_idx: int, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mid = clean_ids[c_idx]
        nat_in, nat_out = nat_merges_c[mid]
        i = 3 * layer
        return (
            torch.from_numpy(np.array(nat_in[i], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i + 1], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i + 2], dtype=np.float32, copy=True)),
        )

    def _get_nat_layer_bg(b_idx: int, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mid = bg_ids[b_idx]
        nat_in, nat_out = nat_merges_bg[mid]
        i = 3 * layer
        return (
            torch.from_numpy(np.array(nat_in[i], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i + 1], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(nat_out[i + 2], dtype=np.float32, copy=True)),
        )

    # Load pass-start native merges (memmap-backed) for wrong, spotless clean, and ordinary-background sequences
    # and initialize the causal frontier at 0a's exact untouched output!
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
    norm_scale_shares: list[float] = []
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

    def _load_block_donors(layer_i: int, kind_i: str, blk_targets: Sequence[LayerwiseBlockTarget]) -> tuple[torch.Tensor, torch.Tensor]:
        assert stock_baseline_dir is not None
        t_path = stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32'
        l_path = stock_baseline_dir / f'gain-{kind_i}-{layer_i}.f32'
        o_ts_mm = np.memmap(t_path, dtype='<f4', mode='r', shape=(steps_total + q_total, width))
        o_ls_mm = np.memmap(l_path, dtype='<f4', mode='r', shape=(steps_total + q_total,))
        d_rows = np.concatenate([bt.donor_global_rows for bt in blk_targets], axis=0)
        d_turns = torch.from_numpy(np.asarray(o_ts_mm[d_rows], dtype=np.float32)).to(dev)
        d_gains = torch.from_numpy(np.asarray(o_ls_mm[d_rows], dtype=np.float32)).to(dev)
        del o_ts_mm, o_ls_mm
        return d_turns, d_gains

    for pos_i, layer_i, kind_i in order:
        mat_name = f'{layer_i}{"a" if kind_i == "attention" else "f"}'

        # Block 0a: untouched Control C1 (0a == 0.0 exact).
        if pos_i == 0:
            if 0 in (model.keys_from - 2, model.keys_from - 1):
                with torch.no_grad():
                    for mi in range(n_wrong):
                        nat_in0, _, _, _ = _get_nat_layer(mi, 0)
                        k0, v0 = model.keys(0, nat_in0.to(dev), len(tokens_by_m[mi]))
                        kv0 = (k0.detach().cpu(), v0.detach().cpu())
                        base_kv_cache[mi][0] = kv0
                        live_kv_cache[mi][0] = kv0
                    for ci in range(n_clean):
                        nat_in0c, _, _, _ = _get_nat_layer_c(ci, 0)
                        k0c, v0c = model.keys(0, nat_in0c.to(dev), len(clean_tokens[ci]))
                        kv0c = (k0c.detach().cpu(), v0c.detach().cpu())
                        base_kv_cache_c[ci][0] = kv0c
                        live_kv_cache_c[ci][0] = kv0c
                    for bi in range(n_bg):
                        nat_in0b, _, _, _ = _get_nat_layer_bg(bi, 0)
                        k0b, v0b = model.keys(0, nat_in0b.to(dev), len(bg_tokens[bi]))
                        kv0b = (k0b.detach().cpu(), v0b.detach().cpu())
                        base_kv_cache_bg[bi][0] = kv0b
                        live_kv_cache_bg[bi][0] = kv0b
            row0 = dict(
                pass_idx=pass_idx,
                position=0,
                layer=0,
                kind='attention',
                matrix='0a',
                written=False,
                path_gap_rms=0.0,
                pre_path_wrong_proj=0.0,
                post_path_wrong_proj=0.0,
                post_path_sq_closed_pct=0.0,
                post_path_orth_rms=0.0,
                post_path_corr_proj=1.0,
                post_corr_drift_rms=0.0,
                post_bg_drift_rms=0.0,
                dw_over_w_pct=0.0,
                changed_values=0,
                tensors_in_block=0,
                note='control_c1_0a_untouched',
            )
            _emit_row(0, '0a', row0)
            continue

        blk_targets = list(targets_by_pos.get(pos_i, ()))
        blk_tensors = block_participating_tensors(model, layer_i, kind_i, tensor_scope=tensor_scope)
        target_m_indices = [idx_by_mid[bt.member_id] for bt in blk_targets]
        target_by_mi = {idx_by_mid[bt.member_id]: bt for bt in blk_targets}
        rad = radii_by_pos[pos_i] if (radii_by_pos is not None and pos_i in radii_by_pos) else None
        tube_diag: dict[str, float] = {}
        post_clean_drift_rms = 0.0
        post_bg_drift_rms = 0.0

        if kind_i in ('ffn', 'feedforward'):
            # --- FFN BLOCK `L.f` ---
            is_core69_ffn = blk_tensors == (f'blk.{layer_i}.ffn_down.weight',)
            w_post_ffw = model.w(f'blk.{layer_i}.post_ffw_norm.weight').detach() if is_core69_ffn else None
            down_name = f'blk.{layer_i}.ffn_down.weight'

            def _prepare_ffn_wrong_eval(
                t_items: Sequence[LayerwiseBlockTarget],
                rad_item: LayerwiseManifoldRadii | None,
            ) -> tuple[
                Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
                list[int],
                list[torch.Tensor],
                dict[str, float],
            ]:
                a_list: list[torch.Tensor] = []
                nf_list: list[torch.Tensor] = []
                cf_list: list[torch.Tensor] = []
                act_list: list[torch.Tensor] = []
                boff_list: list[torch.Tensor] = []
                pt_list: list[torch.Tensor] = []
                pl_list: list[torch.Tensor] = []
                with torch.no_grad():
                    w_d0 = model.w(down_name) if is_core69_ffn else None
                    for bt in t_items:
                        mi = idx_by_mid[bt.member_id]
                        _, nat_a, nat_f, _ = _get_nat_layer(mi, layer_i)
                        pos_t = bt.seq_positions
                        a_sub = x_cur[mi].index_select(0, pos_t).to(dev)
                        na_sub = nat_a.index_select(0, pos_t).to(dev)
                        nf_sub = nat_f.index_select(0, pos_t).to(dev)
                        comp_f_sub = (na_sub + model.feed_forward(layer_i, na_sub)).detach()
                        if is_core69_ffn:
                            assert w_d0 is not None and w_post_ffw is not None
                            act_sub = _ffn_pre_down(model, layer_i, a_sub).detach()
                            base_off = (nf_sub + a_sub - comp_f_sub).detach()
                            b_pre = base_off + rms_norm(F.linear(act_sub, w_d0), w_post_ffw, model.norm_eps)
                            act_list.append(act_sub)
                            boff_list.append(base_off)
                        else:
                            b_pre = nf_sub + (a_sub + model.feed_forward(layer_i, a_sub) - comp_f_sub)
                        t_pre, l_pre = _merge_io_turn_gain(a_sub, b_pre)
                        a_list.append(a_sub)
                        nf_list.append(nf_sub)
                        cf_list.append(comp_f_sub)
                        pt_list.append(t_pre.detach())
                        pl_list.append(l_pre.detach())

                tdiag_local: dict[str, float] = {}
                if use_manifold and rad_item is not None and t_items:
                    d_turns_dev, d_gains_dev = _load_block_donors(layer_i, kind_i, t_items)
                    sizes_w = [int(t.shape[0]) for t in pt_list]
                    t_tube_cat, l_tube_cat, tdiag_local = compute_manifold_tube_targets(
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
                else:
                    tt_k = [bt.target_turn.to(dev) for bt in t_items]
                    tl_k = [bt.target_gain.to(dev) for bt in t_items]

                m_idxs = [idx_by_mid[bt.member_id] for bt in t_items]
                if is_core69_ffn:
                    fast_by_mi = {
                        idx_by_mid[bt.member_id]: (
                            a_list[k],
                            boff_list[k],
                            act_list[k],
                            bt.sqrt_wt_turn.to(dev),
                            bt.sqrt_wt_gain.to(dev),
                            tt_k[k],
                            tl_k[k],
                        )
                        for k, bt in enumerate(t_items)
                    }

                    def _eval_ffn_fast(
                        override: Mapping[str, torch.Tensor] | None,
                        subset: Sequence[int],
                    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
                        assert w_post_ffw is not None
                        w_down = model.w(down_name, override)
                        et_parts: list[torch.Tensor] = []
                        el_parts: list[torch.Tensor] = []
                        turns_split: list[torch.Tensor] = []
                        for mi in subset:
                            a_s, boff_s, act_s, swt_s, swl_s, tt_s, tl_s = fast_by_mi[mi]
                            b_s = boff_s + rms_norm(F.linear(act_s, w_down), w_post_ffw, model.norm_eps)
                            t_s, l_s = _merge_io_turn_gain(a_s, b_s)
                            et_parts.append((t_s - tt_s) * swt_s)
                            el_parts.append((l_s - tl_s) * swl_s)
                            turns_split.append(t_s)
                        return [torch.cat(et_parts, dim=0), torch.cat(el_parts, dim=0)], turns_split

                    return _eval_ffn_fast, m_idxs, pt_list, tdiag_local

                full_by_mi = {
                    idx_by_mid[bt.member_id]: (
                        a_list[k],
                        nf_list[k],
                        cf_list[k],
                        bt.sqrt_wt_turn.to(dev),
                        bt.sqrt_wt_gain.to(dev),
                        tt_k[k],
                        tl_k[k],
                    )
                    for k, bt in enumerate(t_items)
                }

                def _eval_ffn_full(
                    override: Mapping[str, torch.Tensor] | None,
                    subset: Sequence[int],
                ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
                    a_cat = torch.cat([full_by_mi[mi][0] for mi in subset], dim=0)
                    nf_cat = torch.cat([full_by_mi[mi][1] for mi in subset], dim=0)
                    cf_cat = torch.cat([full_by_mi[mi][2] for mi in subset], dim=0)
                    swt_cat = torch.cat([full_by_mi[mi][3] for mi in subset], dim=0)
                    swl_cat = torch.cat([full_by_mi[mi][4] for mi in subset], dim=0)
                    tt_cat = torch.cat([full_by_mi[mi][5] for mi in subset], dim=0)
                    tl_cat = torch.cat([full_by_mi[mi][6] for mi in subset], dim=0)
                    b_cat = nf_cat + (a_cat + model.feed_forward(layer_i, a_cat, override) - cf_cat)
                    turn_cat, gain_cat = _merge_io_turn_gain(a_cat, b_cat)
                    et = (turn_cat - tt_cat) * swt_cat
                    el = (gain_cat - tl_cat) * swl_cat
                    sizes = [int(full_by_mi[mi][0].shape[0]) for mi in subset]
                    turns_split = list(torch.split(turn_cat, sizes, dim=0))
                    return [et, el], turns_split

                return _eval_ffn_full, m_idxs, pt_list, tdiag_local

            _eval_ffn, target_m_indices, pre_turns_list, tube_diag = _prepare_ffn_wrong_eval(blk_targets, rad)
            pre_metrics = _measure_block_path_metrics(pre_turns_list, blk_targets)

            skip_no_targets = not blk_targets
            skip_inside_tube = bool(use_manifold and tube_diag and tube_diag.get('tube_active_any_frac', 1.0) == 0.0)
            spread_t_c = (
                rad.spread_t
                if rad is not None
                else (
                    float(blk_targets[0].omega[0].item() / max(float(blk_targets[0].sqrt_wt_turn[0, 0].item()) ** 2, 1e-18))
                    if blk_targets else 1.0
                )
            )
            spread_l_c = (
                rad.spread_l
                if rad is not None
                else (
                    float(blk_targets[0].omega[0].item() / max(float(blk_targets[0].sqrt_wt_gain[0].item()) ** 2, 1e-18))
                    if blk_targets else 1.0
                )
            )

            # Clean-Fisher spotless setup for FFN (`r_c(base) == 0` identically!)
            clean_ffn_by_ci: dict[int, tuple[Any, ...]] = {}
            eval_clean_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            if use_clean and not skip_no_targets and not skip_inside_tube:
                with torch.no_grad():
                    w_d0 = model.w(down_name) if is_core69_ffn else None
                    for ci in range(n_clean):
                        _, nat_ac, nat_fc, _ = _get_nat_layer_c(ci, layer_i)
                        pos_c = clean_resp_pos[ci]
                        a_sc = x_cur_c[ci].index_select(0, pos_c).to(dev)
                        na_sc = nat_ac.index_select(0, pos_c).to(dev)
                        nf_sc = nat_fc.index_select(0, pos_c).to(dev)
                        cf_sc = (na_sc + model.feed_forward(layer_i, na_sc)).detach()
                        om_c = 1.0 / float(n_clean * max(int(pos_c.numel()), 1))
                        swt_c = math.sqrt(om_c / max(spread_t_c, 1e-12))
                        swl_c = math.sqrt(om_c / max(spread_l_c, 1e-12))
                        if is_core69_ffn:
                            assert w_d0 is not None and w_post_ffw is not None
                            act_sc = _ffn_pre_down(model, layer_i, a_sc).detach()
                            boff_sc = (nf_sc + a_sc - cf_sc).detach()
                            b_bc = boff_sc + rms_norm(F.linear(act_sc, w_d0), w_post_ffw, model.norm_eps)
                            bt_c, bl_c = _merge_io_turn_gain(a_sc, b_bc)
                            clean_ffn_by_ci[ci] = (a_sc, boff_sc, act_sc, bt_c.detach(), bl_c.detach(), swt_c, swl_c)
                        else:
                            b_bc = nf_sc + (a_sc + model.feed_forward(layer_i, a_sc) - cf_sc)
                            bt_c, bl_c = _merge_io_turn_gain(a_sc, b_bc)
                            clean_ffn_by_ci[ci] = (a_sc, nf_sc, cf_sc, bt_c.detach(), bl_c.detach(), swt_c, swl_c)

                if is_core69_ffn:
                    def _eval_clean_ffn(
                        override: Mapping[str, torch.Tensor] | None,
                        c_sub: Sequence[int],
                    ) -> list[torch.Tensor]:
                        assert w_post_ffw is not None
                        w_down = model.w(down_name, override)
                        chunks_out: list[torch.Tensor] = []
                        for ci in c_sub:
                            a_sc, boff_sc, act_sc, bt_c, bl_c, swt_c, swl_c = clean_ffn_by_ci[ci]
                            b_c = boff_sc + rms_norm(F.linear(act_sc, w_down), w_post_ffw, model.norm_eps)
                            tc, lc = _merge_io_turn_gain(a_sc, b_c)
                            chunks_out.append((tc - bt_c) * swt_c)
                            chunks_out.append((lc - bl_c) * swl_c)
                        return chunks_out
                else:
                    def _eval_clean_ffn(
                        override: Mapping[str, torch.Tensor] | None,
                        c_sub: Sequence[int],
                    ) -> list[torch.Tensor]:
                        a_cat = torch.cat([clean_ffn_by_ci[ci][0] for ci in c_sub], dim=0)
                        nf_cat = torch.cat([clean_ffn_by_ci[ci][1] for ci in c_sub], dim=0)
                        cf_cat = torch.cat([clean_ffn_by_ci[ci][2] for ci in c_sub], dim=0)
                        bt_cat = torch.cat([clean_ffn_by_ci[ci][3] for ci in c_sub], dim=0)
                        bl_cat = torch.cat([clean_ffn_by_ci[ci][4] for ci in c_sub], dim=0)
                        swt_cat = torch.cat([
                            torch.full((int(clean_ffn_by_ci[ci][0].shape[0]), 1), clean_ffn_by_ci[ci][5], device=dev, dtype=torch.float32)
                            for ci in c_sub
                        ], dim=0)
                        swl_cat = torch.cat([
                            torch.full((int(clean_ffn_by_ci[ci][0].shape[0]),), clean_ffn_by_ci[ci][6], device=dev, dtype=torch.float32)
                            for ci in c_sub
                        ], dim=0)
                        b_cat = nf_cat + (a_cat + model.feed_forward(layer_i, a_cat, override) - cf_cat)
                        tc, lc = _merge_io_turn_gain(a_cat, b_cat)
                        return [(tc - bt_cat) * swt_cat, (lc - bl_cat) * swl_cat]

                eval_clean_fn = _eval_clean_ffn

            eval_clean_dz_ffn_full: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            eval_clean_dz_ffn_f0: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            eval_clean_dz_ffn_f1: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            clean_dz_active_frac = 0.0
            if use_stock_dz and eval_clean_fn is not None:
                assert dz_radii_by_pos is not None
                stock_c_blk = _load_stock_clean_block(layer_i, kind_i)
                dz_full_c = dz_radii_by_pos[pos_i]
                with torch.no_grad():
                    tot_c_steps = 0
                    act_c_steps = 0
                    for ci in range(n_clean):
                        bt_cur_c, bl_cur_c = clean_ffn_by_ci[ci][3], clean_ffn_by_ci[ci][4]
                        st_tc, st_lc = stock_c_blk[ci]
                        out_t_c = ((bt_cur_c - st_tc).norm(dim=-1) > dz_full_c.r_dz_clean_turn)
                        out_l_c = ((bl_cur_c - st_lc).abs() > dz_full_c.r_dz_clean_gain)
                        tot_c_steps += int(bt_cur_c.shape[0])
                        act_c_steps += int((out_t_c | out_l_c).sum().item())
                    if tot_c_steps > 0:
                        clean_dz_active_frac = round(act_c_steps / float(tot_c_steps), 4)

                def _make_clean_dz_ffn(dz_r: StockDeadZoneRadii) -> Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]]:
                    rt_c = dz_r.r_dz_clean_turn
                    rl_c = dz_r.r_dz_clean_gain
                    if is_core69_ffn:
                        def _fn_fast(override: Mapping[str, torch.Tensor] | None, c_sub: Sequence[int]) -> list[torch.Tensor]:
                            assert w_post_ffw is not None
                            w_down = model.w(down_name, override)
                            chunks_out: list[torch.Tensor] = []
                            for ci in c_sub:
                                a_sc, boff_sc, act_sc, _, _, swt_c, swl_c = clean_ffn_by_ci[ci]
                                st_tc, st_lc = stock_c_blk[ci]
                                b_c = boff_sc + rms_norm(F.linear(act_sc, w_down), w_post_ffw, model.norm_eps)
                                tc, lc = _merge_io_turn_gain(a_sc, b_c)
                                et_c, el_c = apply_stock_deadzone_turn_gain(tc, lc, st_tc, st_lc, rt_c, rl_c, swt_c, swl_c)
                                chunks_out.append(et_c)
                                chunks_out.append(el_c)
                            return chunks_out
                        return _fn_fast

                    def _fn_full(override: Mapping[str, torch.Tensor] | None, c_sub: Sequence[int]) -> list[torch.Tensor]:
                        a_cat = torch.cat([clean_ffn_by_ci[ci][0] for ci in c_sub], dim=0)
                        nf_cat = torch.cat([clean_ffn_by_ci[ci][1] for ci in c_sub], dim=0)
                        cf_cat = torch.cat([clean_ffn_by_ci[ci][2] for ci in c_sub], dim=0)
                        st_t_cat = torch.cat([stock_c_blk[ci][0] for ci in c_sub], dim=0)
                        st_l_cat = torch.cat([stock_c_blk[ci][1] for ci in c_sub], dim=0)
                        swt_cat = torch.cat([
                            torch.full((int(clean_ffn_by_ci[ci][0].shape[0]), 1), clean_ffn_by_ci[ci][5], device=dev, dtype=torch.float32)
                            for ci in c_sub
                        ], dim=0)
                        swl_cat = torch.cat([
                            torch.full((int(clean_ffn_by_ci[ci][0].shape[0]),), clean_ffn_by_ci[ci][6], device=dev, dtype=torch.float32)
                            for ci in c_sub
                        ], dim=0)
                        b_cat = nf_cat + (a_cat + model.feed_forward(layer_i, a_cat, override) - cf_cat)
                        tc, lc = _merge_io_turn_gain(a_cat, b_cat)
                        et_c, el_c = apply_stock_deadzone_turn_gain(tc, lc, st_t_cat, st_l_cat, rt_c, rl_c, swt_cat, swl_cat)
                        return [et_c, el_c]
                    return _fn_full

                eval_clean_dz_ffn_full = _make_clean_dz_ffn(dz_full_c)
                if strict_fold_isolated_cv:
                    assert fold0_dz_radii_by_pos is not None and fold1_dz_radii_by_pos is not None
                    eval_clean_dz_ffn_f0 = _make_clean_dz_ffn(fold0_dz_radii_by_pos[pos_i])
                    eval_clean_dz_ffn_f1 = _make_clean_dz_ffn(fold1_dz_radii_by_pos[pos_i])

            # Ordinary-Prose Background-Fisher setup for FFN (`r_bg(base) == 0` identically!)
            bg_ffn_by_bi: dict[int, tuple[Any, ...]] = {}
            eval_bg_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            if use_bg and not skip_no_targets and not skip_inside_tube:
                with torch.no_grad():
                    w_d0 = model.w(down_name) if is_core69_ffn else None
                    for bi in range(n_bg):
                        _, nat_ab, nat_fb, _ = _get_nat_layer_bg(bi, layer_i)
                        pos_b = bg_resp_pos[bi]
                        a_sb = x_cur_bg[bi].index_select(0, pos_b).to(dev)
                        na_sb = nat_ab.index_select(0, pos_b).to(dev)
                        nf_sb = nat_fb.index_select(0, pos_b).to(dev)
                        cf_sb = (na_sb + model.feed_forward(layer_i, na_sb)).detach()
                        om_b = 1.0 / float(n_bg * max(int(pos_b.numel()), 1))
                        swt_b = math.sqrt(om_b / max(spread_t_c, 1e-12))
                        swl_b = math.sqrt(om_b / max(spread_l_c, 1e-12))
                        if is_core69_ffn:
                            assert w_d0 is not None and w_post_ffw is not None
                            act_sb = _ffn_pre_down(model, layer_i, a_sb).detach()
                            boff_sb = (nf_sb + a_sb - cf_sb).detach()
                            b_bb = boff_sb + rms_norm(F.linear(act_sb, w_d0), w_post_ffw, model.norm_eps)
                            bt_b, bl_b = _merge_io_turn_gain(a_sb, b_bb)
                            bg_ffn_by_bi[bi] = (a_sb, boff_sb, act_sb, bt_b.detach(), bl_b.detach(), swt_b, swl_b)
                        else:
                            b_bb = nf_sb + (a_sb + model.feed_forward(layer_i, a_sb) - cf_sb)
                            bt_b, bl_b = _merge_io_turn_gain(a_sb, b_bb)
                            bg_ffn_by_bi[bi] = (a_sb, nf_sb, cf_sb, bt_b.detach(), bl_b.detach(), swt_b, swl_b)

                if is_core69_ffn:
                    def _eval_bg_ffn(
                        override: Mapping[str, torch.Tensor] | None,
                        b_sub: Sequence[int],
                    ) -> list[torch.Tensor]:
                        assert w_post_ffw is not None
                        w_down = model.w(down_name, override)
                        chunks_out: list[torch.Tensor] = []
                        for bi in b_sub:
                            a_sb, boff_sb, act_sb, bt_b, bl_b, swt_b, swl_b = bg_ffn_by_bi[bi]
                            b_b = boff_sb + rms_norm(F.linear(act_sb, w_down), w_post_ffw, model.norm_eps)
                            tb, lb = _merge_io_turn_gain(a_sb, b_b)
                            chunks_out.append((tb - bt_b) * swt_b)
                            chunks_out.append((lb - bl_b) * swl_b)
                        return chunks_out
                else:
                    def _eval_bg_ffn(
                        override: Mapping[str, torch.Tensor] | None,
                        b_sub: Sequence[int],
                    ) -> list[torch.Tensor]:
                        a_cat = torch.cat([bg_ffn_by_bi[bi][0] for bi in b_sub], dim=0)
                        nf_cat = torch.cat([bg_ffn_by_bi[bi][1] for bi in b_sub], dim=0)
                        cf_cat = torch.cat([bg_ffn_by_bi[bi][2] for bi in b_sub], dim=0)
                        bt_cat = torch.cat([bg_ffn_by_bi[bi][3] for bi in b_sub], dim=0)
                        bl_cat = torch.cat([bg_ffn_by_bi[bi][4] for bi in b_sub], dim=0)
                        swt_cat = torch.cat([
                            torch.full((int(bg_ffn_by_bi[bi][0].shape[0]), 1), bg_ffn_by_bi[bi][5], device=dev, dtype=torch.float32)
                            for bi in b_sub
                        ], dim=0)
                        swl_cat = torch.cat([
                            torch.full((int(bg_ffn_by_bi[bi][0].shape[0]),), bg_ffn_by_bi[bi][6], device=dev, dtype=torch.float32)
                            for bi in b_sub
                        ], dim=0)
                        b_cat = nf_cat + (a_cat + model.feed_forward(layer_i, a_cat, override) - cf_cat)
                        tb, lb = _merge_io_turn_gain(a_cat, b_cat)
                        return [(tb - bt_cat) * swt_cat, (lb - bl_cat) * swl_cat]

                eval_bg_fn = _eval_bg_ffn

            eval_bg_dz_ffn_full: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            eval_bg_dz_ffn_f0: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            eval_bg_dz_ffn_f1: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            bg_dz_active_frac = 0.0
            if use_stock_dz and eval_bg_fn is not None:
                assert dz_radii_by_pos is not None
                stock_b_blk = _load_stock_bg_block(layer_i, kind_i)
                dz_full_b = dz_radii_by_pos[pos_i]
                with torch.no_grad():
                    tot_b_steps = 0
                    act_b_steps = 0
                    for bi in range(n_bg):
                        bt_cur_b, bl_cur_b = bg_ffn_by_bi[bi][3], bg_ffn_by_bi[bi][4]
                        st_tb, st_lb = stock_b_blk[bi]
                        out_t_b = ((bt_cur_b - st_tb).norm(dim=-1) > dz_full_b.r_dz_bg_turn)
                        out_l_b = ((bl_cur_b - st_lb).abs() > dz_full_b.r_dz_bg_gain)
                        tot_b_steps += int(bt_cur_b.shape[0])
                        act_b_steps += int((out_t_b | out_l_b).sum().item())
                    if tot_b_steps > 0:
                        bg_dz_active_frac = round(act_b_steps / float(tot_b_steps), 4)

                def _make_bg_dz_ffn(dz_r: StockDeadZoneRadii) -> Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]]:
                    rt_b = dz_r.r_dz_bg_turn
                    rl_b = dz_r.r_dz_bg_gain
                    if is_core69_ffn:
                        def _fn_fast(override: Mapping[str, torch.Tensor] | None, b_sub: Sequence[int]) -> list[torch.Tensor]:
                            assert w_post_ffw is not None
                            w_down = model.w(down_name, override)
                            chunks_out: list[torch.Tensor] = []
                            for bi in b_sub:
                                a_sb, boff_sb, act_sb, _, _, swt_b, swl_b = bg_ffn_by_bi[bi]
                                st_tb, st_lb = stock_b_blk[bi]
                                b_b = boff_sb + rms_norm(F.linear(act_sb, w_down), w_post_ffw, model.norm_eps)
                                tb, lb = _merge_io_turn_gain(a_sb, b_b)
                                et_b, el_b = apply_stock_deadzone_turn_gain(tb, lb, st_tb, st_lb, rt_b, rl_b, swt_b, swl_b)
                                chunks_out.append(et_b)
                                chunks_out.append(el_b)
                            return chunks_out
                        return _fn_fast

                    def _fn_full(override: Mapping[str, torch.Tensor] | None, b_sub: Sequence[int]) -> list[torch.Tensor]:
                        a_cat = torch.cat([bg_ffn_by_bi[bi][0] for bi in b_sub], dim=0)
                        nf_cat = torch.cat([bg_ffn_by_bi[bi][1] for bi in b_sub], dim=0)
                        cf_cat = torch.cat([bg_ffn_by_bi[bi][2] for bi in b_sub], dim=0)
                        st_t_cat = torch.cat([stock_b_blk[bi][0] for bi in b_sub], dim=0)
                        st_l_cat = torch.cat([stock_b_blk[bi][1] for bi in b_sub], dim=0)
                        swt_cat = torch.cat([
                            torch.full((int(bg_ffn_by_bi[bi][0].shape[0]), 1), bg_ffn_by_bi[bi][5], device=dev, dtype=torch.float32)
                            for bi in b_sub
                        ], dim=0)
                        swl_cat = torch.cat([
                            torch.full((int(bg_ffn_by_bi[bi][0].shape[0]),), bg_ffn_by_bi[bi][6], device=dev, dtype=torch.float32)
                            for bi in b_sub
                        ], dim=0)
                        b_cat = nf_cat + (a_cat + model.feed_forward(layer_i, a_cat, override) - cf_cat)
                        tb, lb = _merge_io_turn_gain(a_cat, b_cat)
                        et_b, el_b = apply_stock_deadzone_turn_gain(tb, lb, st_t_cat, st_l_cat, rt_b, rl_b, swt_cat, swl_cat)
                        return [et_b, el_b]
                    return _fn_full

                eval_bg_dz_ffn_full = _make_bg_dz_ffn(dz_full_b)
                if strict_fold_isolated_cv:
                    assert fold0_dz_radii_by_pos is not None and fold1_dz_radii_by_pos is not None
                    eval_bg_dz_ffn_f0 = _make_bg_dz_ffn(fold0_dz_radii_by_pos[pos_i])
                    eval_bg_dz_ffn_f1 = _make_bg_dz_ffn(fold1_dz_radii_by_pos[pos_i])

            isolated_folds_ffn: list[dict[str, Any]] | None = None
            if strict_fold_isolated_cv and not skip_no_targets and not skip_inside_tube:
                assert fold_isolated_targets is not None
                f0_info = fold_isolated_targets['fold0']
                f1_info = fold_isolated_targets['fold1']
                f0_t = list(f0_info['targets_by_pos'].get(pos_i, ()))
                f1_t = list(f1_info['targets_by_pos'].get(pos_i, ()))
                f0_r = f0_info['radii_by_pos'].get(pos_i) if f0_info.get('radii_by_pos') else None
                f1_r = f1_info['radii_by_pos'].get(pos_i) if f1_info.get('radii_by_pos') else None
                eval_w_f0, idx_w_f0, _, _ = _prepare_ffn_wrong_eval(f0_t, f0_r)
                eval_w_f1, idx_w_f1, _, _ = _prepare_ffn_wrong_eval(f1_t, f1_r)
                n_w_both = max(len(idx_w_f0) + len(idx_w_f1), 1)
                isolated_folds_ffn = [
                    dict(
                        train_w_eval=eval_w_f0,
                        train_w_indices=idx_w_f0,
                        val_w_eval=eval_w_f1,
                        val_w_indices=idx_w_f1,
                        train_c_indices=clean_f0_indices,
                        val_c_indices=clean_f1_indices,
                        train_bg_indices=bg_f0_indices,
                        val_bg_indices=bg_f1_indices,
                        train_c_dz_eval=eval_clean_dz_ffn_f0,
                        val_c_dz_eval=eval_clean_dz_ffn_f1,
                        train_bg_dz_eval=eval_bg_dz_ffn_f0,
                        val_bg_dz_eval=eval_bg_dz_ffn_f1,
                        val_weight=float(len(idx_w_f1)) / float(n_w_both),
                    ),
                    dict(
                        train_w_eval=eval_w_f1,
                        train_w_indices=idx_w_f1,
                        val_w_eval=eval_w_f0,
                        val_w_indices=idx_w_f0,
                        train_c_indices=clean_f1_indices,
                        val_c_indices=clean_f0_indices,
                        train_bg_indices=bg_f1_indices,
                        val_bg_indices=bg_f0_indices,
                        train_c_dz_eval=eval_clean_dz_ffn_f1,
                        val_c_dz_eval=eval_clean_dz_ffn_f0,
                        train_bg_dz_eval=eval_bg_dz_ffn_f1,
                        val_bg_dz_eval=eval_bg_dz_ffn_f0,
                        val_weight=float(len(idx_w_f0)) / float(n_w_both),
                    ),
                ]

            if skip_no_targets or skip_inside_tube:
                dx_cpu, scale = None, 0.0
                sdiag = dict(
                    block=mat_name,
                    accepted=False,
                    reason='no_diverging_targets' if skip_no_targets else 'inside_clean_resolution_tube',
                    block_seconds=0.0,
                )
            else:
                dx_cpu, scale, sdiag = solve_single_block_harmony(
                    block_name=mat_name,
                    block_tensors=blk_tensors,
                    model=model,
                    ef_state=ef_state,
                    eval_residuals=_eval_ffn,
                    member_indices=target_m_indices,
                    eval_clean_chunks=eval_clean_fn,
                    clean_indices=clean_indices if eval_clean_fn is not None else (),
                    clean_microbatch=clean_microbatch,
                    clean_fisher_beta_mult=clean_fisher_beta_mult,
                    eval_bg_chunks=eval_bg_fn,
                    bg_indices=bg_indices if eval_bg_fn is not None else (),
                    bg_microbatch=bg_microbatch,
                    bg_fisher_beta_mult=bg_fisher_beta_mult,
                    eval_clean_dz_chunks=eval_clean_dz_ffn_full,
                    eval_bg_dz_chunks=eval_bg_dz_ffn_full,
                    isolated_cv_folds=isolated_folds_ffn,
                    ridge_grid=ridge_grid,
                    cg_iters=cg_iters,
                    hutch_probes=hutch_probes,
                    hutch_seed=hutch_seed_base + 1000 * pass_idx + pos_i,
                )

            full_comp_f: list[torch.Tensor] = []
            full_comp_f_c: list[torch.Tensor] = []
            full_comp_f_bg: list[torch.Tensor] = []
            with torch.no_grad():
                for mi in range(n_wrong):
                    _, nat_a, _, _ = _get_nat_layer(mi, layer_i)
                    na_dev = nat_a.to(dev)
                    full_comp_f.append((na_dev + model.feed_forward(layer_i, na_dev)).detach().cpu())
                    del na_dev
                for ci in range(n_clean):
                    _, nat_ac, _, _ = _get_nat_layer_c(ci, layer_i)
                    na_dev = nat_ac.to(dev)
                    full_comp_f_c.append((na_dev + model.feed_forward(layer_i, na_dev)).detach().cpu())
                    del na_dev
                for bi in range(n_bg):
                    _, nat_ab, _, _ = _get_nat_layer_bg(bi, layer_i)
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

            post_turns_by_mi: dict[int, torch.Tensor] = {}
            c_step_drift_sq = 0.0
            c_step_wt_sum = 0.0
            bg_step_drift_sq = 0.0
            bg_step_wt_sum = 0.0
            with torch.no_grad():
                for mi in range(n_wrong):
                    _, _, nat_f, _ = _get_nat_layer(mi, layer_i)
                    a_dev = x_cur[mi].to(dev)
                    nf_dev = nat_f.to(dev)
                    cf_dev = full_comp_f[mi].to(dev)
                    b_dev = nf_dev + (a_dev + model.feed_forward(layer_i, a_dev) - cf_dev)
                    if mi in target_by_mi:
                        pos_dev = target_by_mi[mi].seq_positions.to(dev)
                        t_post, _ = _merge_io_turn_gain(
                            a_dev.index_select(0, pos_dev),
                            b_dev.index_select(0, pos_dev),
                        )
                        post_turns_by_mi[mi] = t_post.detach().cpu()
                    x_cur[mi] = b_dev.detach().cpu()
                    del a_dev, nf_dev, cf_dev, b_dev
                for ci in range(n_clean):
                    _, _, nat_fc, _ = _get_nat_layer_c(ci, layer_i)
                    a_dev = x_cur_c[ci].to(dev)
                    nf_dev = nat_fc.to(dev)
                    cf_dev = full_comp_f_c[ci].to(dev)
                    b_dev = nf_dev + (a_dev + model.feed_forward(layer_i, a_dev) - cf_dev)
                    if ci in clean_ffn_by_ci:
                        pos_dev = clean_resp_pos[ci].to(dev)
                        t_post_c, _ = _merge_io_turn_gain(a_dev.index_select(0, pos_dev), b_dev.index_select(0, pos_dev))
                        bt_c = clean_ffn_by_ci[ci][3]
                        om_c = 1.0 / float(n_clean * max(int(pos_dev.numel()), 1))
                        c_step_drift_sq += om_c * float((t_post_c - bt_c).double().square().sum().item())
                        c_step_wt_sum += om_c * float(int(pos_dev.numel()))
                    x_cur_c[ci] = b_dev.detach().cpu()
                    del a_dev, nf_dev, cf_dev, b_dev
                for bi in range(n_bg):
                    _, _, nat_fb, _ = _get_nat_layer_bg(bi, layer_i)
                    a_dev = x_cur_bg[bi].to(dev)
                    nf_dev = nat_fb.to(dev)
                    cf_dev = full_comp_f_bg[bi].to(dev)
                    b_dev = nf_dev + (a_dev + model.feed_forward(layer_i, a_dev) - cf_dev)
                    if bi in bg_ffn_by_bi:
                        pos_dev = bg_resp_pos[bi].to(dev)
                        t_post_b, _ = _merge_io_turn_gain(a_dev.index_select(0, pos_dev), b_dev.index_select(0, pos_dev))
                        bt_b = bg_ffn_by_bi[bi][3]
                        om_b = 1.0 / float(n_bg * max(int(pos_dev.numel()), 1))
                        bg_step_drift_sq += om_b * float((t_post_b - bt_b).double().square().sum().item())
                        bg_step_wt_sum += om_b * float(int(pos_dev.numel()))
                    x_cur_bg[bi] = b_dev.detach().cpu()
                    del a_dev, nf_dev, cf_dev, b_dev

            if c_step_wt_sum > 1e-18:
                post_clean_drift_rms = round(math.sqrt(c_step_drift_sq / c_step_wt_sum), 5)
            if bg_step_wt_sum > 1e-18:
                post_bg_drift_rms = round(math.sqrt(bg_step_drift_sq / bg_step_wt_sum), 5)
            del full_comp_f, full_comp_f_c, full_comp_f_bg, clean_ffn_by_ci, bg_ffn_by_bi, isolated_folds_ffn
            del eval_clean_dz_ffn_full, eval_clean_dz_ffn_f0, eval_clean_dz_ffn_f1
            del eval_bg_dz_ffn_full, eval_bg_dz_ffn_f0, eval_bg_dz_ffn_f1
            post_metrics = _measure_block_path_metrics(
                [post_turns_by_mi[idx_by_mid[bt.member_id]] for bt in blk_targets],
                blk_targets,
            )

        else:
            # --- ATTENTION BLOCK `L.a` (`1a..34a`) ---
            prev_l = layer_i - 1
            is_kv_producer = layer_i < model.keys_from
            is_core69_attn = blk_tensors == (f'blk.{layer_i}.attn_output.weight',)
            w_post_attn = model.w(f'blk.{layer_i}.post_attention_norm.weight').detach() if is_core69_attn else None
            attn_out_name = f'blk.{layer_i}.attn_output.weight'

            nat_p_out_list: list[torch.Tensor] = []
            comp_p_list: list[torch.Tensor] = []
            exit_prev_list: list[torch.Tensor] = []
            nat_in_a_list: list[torch.Tensor] = []
            nat_out_a_list: list[torch.Tensor] = []
            comp_a_list: list[torch.Tensor] = []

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
            with torch.no_grad():
                w_scale_prev = model.w(f'blk.{prev_l}.layer_output_scale.weight')
                for mi in range(n_wrong):
                    _, _, nat_f_prev, nat_p_prev = _get_nat_layer(mi, prev_l)
                    nat_in_a, nat_out_a, _, _ = _get_nat_layer(mi, layer_i)
                    nf_p_dev = nat_f_prev.to(dev)
                    np_p_dev = nat_p_prev.to(dev)
                    p_l_dev = per_cur[mi][:, prev_l, :].to(dev)
                    comp_p = (nf_p_dev + model.third(prev_l, nf_p_dev, p_l_dev)).detach()
                    exit_prev = (np_p_dev * w_scale_prev).detach()

                    na_in_dev = nat_in_a.to(dev)
                    seq_len = len(tokens_by_m[mi])
                    if is_kv_producer:
                        kb, vb = model.keys(layer_i, na_in_dev, seq_len)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            base_kv_cache[mi][layer_i] = (kb.detach().cpu(), vb.detach().cpu())
                    else:
                        src_l = model.keys_of(layer_i)
                        kb_cpu, vb_cpu = base_kv_cache[mi][src_l]
                        kb, vb = kb_cpu.to(dev), vb_cpu.to(dev)
                    comp_a = (na_in_dev + model.attention(layer_i, na_in_dev, seq_len, kb, vb)).detach()

                    nat_p_out_list.append(nat_p_prev)
                    comp_p_list.append(comp_p.cpu())
                    exit_prev_list.append(exit_prev.cpu())
                    nat_in_a_list.append(nat_in_a)
                    nat_out_a_list.append(nat_out_a)
                    comp_a_list.append(comp_a.cpu())
                    del nf_p_dev, np_p_dev, p_l_dev, comp_p, exit_prev, na_in_dev, kb, vb, comp_a

                for ci in range(n_clean):
                    _, _, nat_f_pc, nat_p_pc = _get_nat_layer_c(ci, prev_l)
                    nat_in_ac, nat_out_ac, _, _ = _get_nat_layer_c(ci, layer_i)
                    nf_p_dev = nat_f_pc.to(dev)
                    np_p_dev = nat_p_pc.to(dev)
                    p_l_dev = per_cur_c[ci][:, prev_l, :].to(dev)
                    comp_p = (nf_p_dev + model.third(prev_l, nf_p_dev, p_l_dev)).detach()
                    exit_prev = (np_p_dev * w_scale_prev).detach()

                    na_in_dev = nat_in_ac.to(dev)
                    seq_len_c = len(clean_tokens[ci])
                    if is_kv_producer:
                        kb, vb = model.keys(layer_i, na_in_dev, seq_len_c)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            base_kv_cache_c[ci][layer_i] = (kb.detach().cpu(), vb.detach().cpu())
                    else:
                        src_l = model.keys_of(layer_i)
                        kb_cpu, vb_cpu = base_kv_cache_c[ci][src_l]
                        kb, vb = kb_cpu.to(dev), vb_cpu.to(dev)
                    comp_a = (na_in_dev + model.attention(layer_i, na_in_dev, seq_len_c, kb, vb)).detach()

                    nat_p_out_c.append(nat_p_pc)
                    comp_p_c.append(comp_p.cpu())
                    exit_prev_c.append(exit_prev.cpu())
                    nat_in_a_c.append(nat_in_ac)
                    nat_out_a_c.append(nat_out_ac)
                    comp_a_c.append(comp_a.cpu())
                    del nf_p_dev, np_p_dev, p_l_dev, comp_p, exit_prev, na_in_dev, kb, vb, comp_a

                for bi in range(n_bg):
                    _, _, nat_f_pb, nat_p_pb = _get_nat_layer_bg(bi, prev_l)
                    nat_in_ab, nat_out_ab, _, _ = _get_nat_layer_bg(bi, layer_i)
                    nf_p_dev = nat_f_pb.to(dev)
                    np_p_dev = nat_p_pb.to(dev)
                    p_l_dev = per_cur_bg[bi][:, prev_l, :].to(dev)
                    comp_p = (nf_p_dev + model.third(prev_l, nf_p_dev, p_l_dev)).detach()
                    exit_prev = (np_p_dev * w_scale_prev).detach()

                    na_in_dev = nat_in_ab.to(dev)
                    seq_len_b = len(bg_tokens[bi])
                    if is_kv_producer:
                        kb, vb = model.keys(layer_i, na_in_dev, seq_len_b)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            base_kv_cache_bg[bi][layer_i] = (kb.detach().cpu(), vb.detach().cpu())
                    else:
                        src_l = model.keys_of(layer_i)
                        kb_cpu, vb_cpu = base_kv_cache_bg[bi][src_l]
                        kb, vb = kb_cpu.to(dev), vb_cpu.to(dev)
                    comp_a = (na_in_dev + model.attention(layer_i, na_in_dev, seq_len_b, kb, vb)).detach()

                    nat_p_out_bg.append(nat_p_pb)
                    comp_p_bg.append(comp_p.cpu())
                    exit_prev_bg.append(exit_prev.cpu())
                    nat_in_a_bg.append(nat_in_ab)
                    nat_out_a_bg.append(nat_out_ab)
                    comp_a_bg.append(comp_a.cpu())
                    del nf_p_dev, np_p_dev, p_l_dev, comp_p, exit_prev, na_in_dev, kb, vb, comp_a

            def _attn_member_forward(
                override: Mapping[str, torch.Tensor] | None,
                *,
                x_m: torch.Tensor,
                per_m: torch.Tensor,
                nat_p_out_m: torch.Tensor,
                comp_p_m: torch.Tensor,
                exit_prev_m: torch.Tensor,
                nat_in_a_m: torch.Tensor,
                nat_out_a_m: torch.Tensor,
                comp_a_m: torch.Tensor,
                kv_cache_m: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
                pos_cpu: torch.Tensor,
                pos_dev: torch.Tensor,
                seq_len: int,
                s_w: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if is_kv_producer:
                    b_prev = x_m.to(dev)
                    p_prev = per_m[:, prev_l, :].to(dev)
                    c_prev = nat_p_out_m.to(dev) + (b_prev + model.third(prev_l, b_prev, p_prev, override) - comp_p_m.to(dev))
                    x_l = nat_in_a_m.to(dev) + (c_prev * s_w - exit_prev_m.to(dev))
                    k_l, v_l = model.keys(layer_i, x_l, seq_len, override)
                    x_sub = x_l.index_select(0, pos_dev)
                    a_sub = nat_out_a_m.to(dev).index_select(0, pos_dev) + (
                        x_sub
                        + model.attention_at_positions(layer_i, x_sub, pos_dev, seq_len, k_l, v_l, override)
                        - comp_a_m.to(dev).index_select(0, pos_dev)
                    )
                else:
                    b_sub = x_m.index_select(0, pos_cpu).to(dev)
                    p_sub = per_m[:, prev_l, :].index_select(0, pos_cpu).to(dev)
                    c_sub = nat_p_out_m.index_select(0, pos_cpu).to(dev) + (
                        b_sub + model.third(prev_l, b_sub, p_sub, override) - comp_p_m.index_select(0, pos_cpu).to(dev)
                    )
                    x_sub = nat_in_a_m.index_select(0, pos_cpu).to(dev) + (
                        c_sub * s_w - exit_prev_m.index_select(0, pos_cpu).to(dev)
                    )
                    src_l = model.keys_of(layer_i)
                    k_cpu, v_cpu = kv_cache_m[src_l]
                    k_l, v_l = k_cpu.to(dev), v_cpu.to(dev)
                    a_sub = nat_out_a_m.index_select(0, pos_cpu).to(dev) + (
                        x_sub
                        + model.attention_at_positions(layer_i, x_sub, pos_dev, seq_len, k_l, v_l, override)
                        - comp_a_m.index_select(0, pos_cpu).to(dev)
                    )
                return _merge_io_turn_gain(x_sub, a_sub)

            def _attn_precache_member_sub(
                *,
                x_m: torch.Tensor,
                per_m: torch.Tensor,
                nat_p_out_m: torch.Tensor,
                comp_p_m: torch.Tensor,
                exit_prev_m: torch.Tensor,
                nat_in_a_m: torch.Tensor,
                nat_out_a_m: torch.Tensor,
                comp_a_m: torch.Tensor,
                kv_cache_m: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
                pos_cpu: torch.Tensor,
                pos_dev: torch.Tensor,
                seq_len: int,
                s_w0: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                """Precompute `(x_sub, mixed_sub, base_offset_a)` once when only `attn_output.weight` varies (0-ULP exact)."""
                if is_kv_producer:
                    b_prev = x_m.to(dev)
                    p_prev = per_m[:, prev_l, :].to(dev)
                    c_prev = nat_p_out_m.to(dev) + (b_prev + model.third(prev_l, b_prev, p_prev) - comp_p_m.to(dev))
                    x_l = nat_in_a_m.to(dev) + (c_prev * s_w0 - exit_prev_m.to(dev))
                    k_l, v_l = model.keys(layer_i, x_l, seq_len)
                    x_sub = x_l.index_select(0, pos_dev).detach()
                    nat_out_sub = nat_out_a_m.to(dev).index_select(0, pos_dev)
                    comp_a_sub = comp_a_m.to(dev).index_select(0, pos_dev)
                else:
                    b_sub = x_m.index_select(0, pos_cpu).to(dev)
                    p_sub = per_m[:, prev_l, :].index_select(0, pos_cpu).to(dev)
                    c_sub = nat_p_out_m.index_select(0, pos_cpu).to(dev) + (
                        b_sub + model.third(prev_l, b_sub, p_sub) - comp_p_m.index_select(0, pos_cpu).to(dev)
                    )
                    x_sub = (nat_in_a_m.index_select(0, pos_cpu).to(dev) + (
                        c_sub * s_w0 - exit_prev_m.index_select(0, pos_cpu).to(dev)
                    )).detach()
                    src_l = model.keys_of(layer_i)
                    k_cpu, v_cpu = kv_cache_m[src_l]
                    k_l, v_l = k_cpu.to(dev), v_cpu.to(dev)
                    nat_out_sub = nat_out_a_m.index_select(0, pos_cpu).to(dev)
                    comp_a_sub = comp_a_m.index_select(0, pos_cpu).to(dev)
                mixed_sub = _attn_pre_output_at_positions(model, layer_i, x_sub, pos_dev, seq_len, k_l, v_l).detach()
                base_off_a = (nat_out_sub + x_sub - comp_a_sub).detach()
                return x_sub, mixed_sub, base_off_a

            def _prepare_attn_wrong_eval(
                t_items: Sequence[LayerwiseBlockTarget],
                rad_item: LayerwiseManifoldRadii | None,
            ) -> tuple[
                Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], tuple[list[torch.Tensor], list[torch.Tensor]]],
                list[int],
                list[torch.Tensor],
                dict[str, float],
            ]:
                pt_a: list[torch.Tensor] = []
                pl_a: list[torch.Tensor] = []
                precache_a: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                with torch.no_grad():
                    s_w0 = model.w(f'blk.{prev_l}.layer_output_scale.weight')
                    w_ao0 = model.w(attn_out_name) if is_core69_attn else None
                    for bt in t_items:
                        mi = idx_by_mid[bt.member_id]
                        pos_dev_bt = bt.seq_positions.to(dev)
                        if is_core69_attn:
                            assert w_ao0 is not None and w_post_attn is not None
                            x_s, mx_s, boff_a = _attn_precache_member_sub(
                                x_m=x_cur[mi], per_m=per_cur[mi],
                                nat_p_out_m=nat_p_out_list[mi], comp_p_m=comp_p_list[mi],
                                exit_prev_m=exit_prev_list[mi], nat_in_a_m=nat_in_a_list[mi],
                                nat_out_a_m=nat_out_a_list[mi], comp_a_m=comp_a_list[mi],
                                kv_cache_m=live_kv_cache[mi],
                                pos_cpu=bt.seq_positions, pos_dev=pos_dev_bt,
                                seq_len=len(tokens_by_m[mi]), s_w0=s_w0,
                            )
                            a_s = boff_a + rms_norm(F.linear(mx_s, w_ao0), w_post_attn, model.norm_eps)
                            t_pre, l_pre = _merge_io_turn_gain(x_s, a_s)
                            precache_a.append((x_s, mx_s, boff_a))
                        else:
                            t_pre, l_pre = _attn_member_forward(
                                None,
                                x_m=x_cur[mi], per_m=per_cur[mi],
                                nat_p_out_m=nat_p_out_list[mi], comp_p_m=comp_p_list[mi],
                                exit_prev_m=exit_prev_list[mi], nat_in_a_m=nat_in_a_list[mi],
                                nat_out_a_m=nat_out_a_list[mi], comp_a_m=comp_a_list[mi],
                                kv_cache_m=live_kv_cache[mi],
                                pos_cpu=bt.seq_positions, pos_dev=pos_dev_bt,
                                seq_len=len(tokens_by_m[mi]), s_w=s_w0,
                            )
                        pt_a.append(t_pre.detach())
                        pl_a.append(l_pre.detach())

                tdiag_local: dict[str, float] = {}
                if use_manifold and rad_item is not None and t_items:
                    d_turns_dev, d_gains_dev = _load_block_donors(layer_i, kind_i, t_items)
                    sizes_w = [int(t.shape[0]) for t in pt_a]
                    t_tube_cat, l_tube_cat, tdiag_local = compute_manifold_tube_targets(
                        torch.cat(pt_a, dim=0),
                        torch.cat(pl_a, dim=0),
                        d_turns_dev,
                        d_gains_dev,
                        rad_item.r_hull_turn,
                        rad_item.r_hull_gain,
                        hull_iters=hull_iters,
                    )
                    del d_turns_dev, d_gains_dev
                    tt_k = list(torch.split(t_tube_cat, sizes_w, dim=0))
                    tl_k = list(torch.split(l_tube_cat, sizes_w, dim=0))
                else:
                    tt_k = [bt.target_turn.to(dev) for bt in t_items]
                    tl_k = [bt.target_gain.to(dev) for bt in t_items]

                m_idxs = [idx_by_mid[bt.member_id] for bt in t_items]
                if is_core69_attn:
                    fast_a_by_mi = {
                        idx_by_mid[bt.member_id]: (
                            precache_a[k][0],
                            precache_a[k][1],
                            precache_a[k][2],
                            bt.sqrt_wt_turn.to(dev),
                            bt.sqrt_wt_gain.to(dev),
                            tt_k[k],
                            tl_k[k],
                        )
                        for k, bt in enumerate(t_items)
                    }

                    def _eval_attn_fast(
                        override: Mapping[str, torch.Tensor] | None,
                        subset: Sequence[int],
                    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
                        assert w_post_attn is not None
                        w_ao = model.w(attn_out_name, override)
                        chunks_out: list[torch.Tensor] = []
                        turns_out: list[torch.Tensor] = []
                        for mi in subset:
                            x_s, mx_s, boff_a, swt, swl, tt, tl = fast_a_by_mi[mi]
                            a_s = boff_a + rms_norm(F.linear(mx_s, w_ao), w_post_attn, model.norm_eps)
                            turn_sub, gain_sub = _merge_io_turn_gain(x_s, a_s)
                            chunks_out.append((turn_sub - tt) * swt)
                            chunks_out.append((gain_sub - tl) * swl)
                            turns_out.append(turn_sub)
                        return chunks_out, turns_out

                    return _eval_attn_fast, m_idxs, pt_a, tdiag_local

                t_by_mi_sub = {idx_by_mid[bt.member_id]: bt for bt in t_items}
                meta_a_by_mi = {
                    idx_by_mid[bt.member_id]: (
                        bt.seq_positions.to(dev),
                        bt.sqrt_wt_turn.to(dev),
                        bt.sqrt_wt_gain.to(dev),
                        tt_k[k],
                        tl_k[k],
                    )
                    for k, bt in enumerate(t_items)
                }

                def _eval_attn_full(
                    override: Mapping[str, torch.Tensor] | None,
                    subset: Sequence[int],
                ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
                    chunks_out: list[torch.Tensor] = []
                    turns_out: list[torch.Tensor] = []
                    s_w = model.w(f'blk.{prev_l}.layer_output_scale.weight', override)
                    for mi in subset:
                        pos_dev_m, swt, swl, tt, tl = meta_a_by_mi[mi]
                        turn_sub, gain_sub = _attn_member_forward(
                            override,
                            x_m=x_cur[mi], per_m=per_cur[mi],
                            nat_p_out_m=nat_p_out_list[mi], comp_p_m=comp_p_list[mi],
                            exit_prev_m=exit_prev_list[mi], nat_in_a_m=nat_in_a_list[mi],
                            nat_out_a_m=nat_out_a_list[mi], comp_a_m=comp_a_list[mi],
                            kv_cache_m=live_kv_cache[mi],
                            pos_cpu=t_by_mi_sub[mi].seq_positions, pos_dev=pos_dev_m,
                            seq_len=len(tokens_by_m[mi]), s_w=s_w,
                        )
                        chunks_out.append((turn_sub - tt) * swt)
                        chunks_out.append((gain_sub - tl) * swl)
                        turns_out.append(turn_sub)
                    return chunks_out, turns_out

                return _eval_attn_full, m_idxs, pt_a, tdiag_local

            _eval_attn, target_m_indices, pre_turns_a, tube_diag = _prepare_attn_wrong_eval(blk_targets, rad)
            pre_metrics = _measure_block_path_metrics(pre_turns_a, blk_targets)

            skip_no_targets = not blk_targets
            skip_inside_tube = bool(use_manifold and tube_diag and tube_diag.get('tube_active_any_frac', 1.0) == 0.0)
            spread_t_c = (
                rad.spread_t
                if rad is not None
                else (
                    float(blk_targets[0].omega[0].item() / max(float(blk_targets[0].sqrt_wt_turn[0, 0].item()) ** 2, 1e-18))
                    if blk_targets else 1.0
                )
            )
            spread_l_c = (
                rad.spread_l
                if rad is not None
                else (
                    float(blk_targets[0].omega[0].item() / max(float(blk_targets[0].sqrt_wt_gain[0].item()) ** 2, 1e-18))
                    if blk_targets else 1.0
                )
            )

            # Clean-Fisher spotless setup for Attention (`r_c(base) == 0`!)
            clean_attn_base: dict[int, tuple[Any, ...]] = {}
            eval_clean_attn_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            if use_clean and not skip_no_targets and not skip_inside_tube:
                with torch.no_grad():
                    s_w0 = model.w(f'blk.{prev_l}.layer_output_scale.weight')
                    w_ao0 = model.w(attn_out_name) if is_core69_attn else None
                    for ci in range(n_clean):
                        pos_cpu_c = clean_resp_pos[ci]
                        pos_dev_c = pos_cpu_c.to(dev)
                        om_c = 1.0 / float(n_clean * max(int(pos_cpu_c.numel()), 1))
                        swt_c = math.sqrt(om_c / max(spread_t_c, 1e-12))
                        swl_c = math.sqrt(om_c / max(spread_l_c, 1e-12))
                        if is_core69_attn:
                            assert w_ao0 is not None and w_post_attn is not None
                            x_sc, mx_sc, boff_ac = _attn_precache_member_sub(
                                x_m=x_cur_c[ci], per_m=per_cur_c[ci],
                                nat_p_out_m=nat_p_out_c[ci], comp_p_m=comp_p_c[ci],
                                exit_prev_m=exit_prev_c[ci], nat_in_a_m=nat_in_a_c[ci],
                                nat_out_a_m=nat_out_a_c[ci], comp_a_m=comp_a_c[ci],
                                kv_cache_m=live_kv_cache_c[ci],
                                pos_cpu=pos_cpu_c, pos_dev=pos_dev_c,
                                seq_len=len(clean_tokens[ci]), s_w0=s_w0,
                            )
                            a_sc = boff_ac + rms_norm(F.linear(mx_sc, w_ao0), w_post_attn, model.norm_eps)
                            bt_c, bl_c = _merge_io_turn_gain(x_sc, a_sc)
                            clean_attn_base[ci] = (pos_dev_c, bt_c.detach(), bl_c.detach(), swt_c, swl_c, x_sc, mx_sc, boff_ac)
                        else:
                            bt_c, bl_c = _attn_member_forward(
                                None,
                                x_m=x_cur_c[ci], per_m=per_cur_c[ci],
                                nat_p_out_m=nat_p_out_c[ci], comp_p_m=comp_p_c[ci],
                                exit_prev_m=exit_prev_c[ci], nat_in_a_m=nat_in_a_c[ci],
                                nat_out_a_m=nat_out_a_c[ci], comp_a_m=comp_a_c[ci],
                                kv_cache_m=live_kv_cache_c[ci],
                                pos_cpu=pos_cpu_c, pos_dev=pos_dev_c,
                                seq_len=len(clean_tokens[ci]), s_w=s_w0,
                            )
                            clean_attn_base[ci] = (pos_dev_c, bt_c.detach(), bl_c.detach(), swt_c, swl_c)

                if is_core69_attn:
                    def _eval_clean_attn(
                        override: Mapping[str, torch.Tensor] | None,
                        c_sub: Sequence[int],
                    ) -> list[torch.Tensor]:
                        assert w_post_attn is not None
                        w_ao = model.w(attn_out_name, override)
                        chunks_out: list[torch.Tensor] = []
                        for ci in c_sub:
                            _, bt_c, bl_c, swt_c, swl_c, x_sc, mx_sc, boff_ac = clean_attn_base[ci]
                            a_sc = boff_ac + rms_norm(F.linear(mx_sc, w_ao), w_post_attn, model.norm_eps)
                            tc, lc = _merge_io_turn_gain(x_sc, a_sc)
                            chunks_out.append((tc - bt_c) * swt_c)
                            chunks_out.append((lc - bl_c) * swl_c)
                        return chunks_out
                else:
                    def _eval_clean_attn(
                        override: Mapping[str, torch.Tensor] | None,
                        c_sub: Sequence[int],
                    ) -> list[torch.Tensor]:
                        chunks_out: list[torch.Tensor] = []
                        s_w = model.w(f'blk.{prev_l}.layer_output_scale.weight', override)
                        for ci in c_sub:
                            pos_dev_c, bt_c, bl_c, swt_c, swl_c = clean_attn_base[ci]
                            tc, lc = _attn_member_forward(
                                override,
                                x_m=x_cur_c[ci], per_m=per_cur_c[ci],
                                nat_p_out_m=nat_p_out_c[ci], comp_p_m=comp_p_c[ci],
                                exit_prev_m=exit_prev_c[ci], nat_in_a_m=nat_in_a_c[ci],
                                nat_out_a_m=nat_out_a_c[ci], comp_a_m=comp_a_c[ci],
                                kv_cache_m=live_kv_cache_c[ci],
                                pos_cpu=clean_resp_pos[ci], pos_dev=pos_dev_c,
                                seq_len=len(clean_tokens[ci]), s_w=s_w,
                            )
                            chunks_out.append((tc - bt_c) * swt_c)
                            chunks_out.append((lc - bl_c) * swl_c)
                        return chunks_out

                eval_clean_attn_fn = _eval_clean_attn

            eval_clean_dz_attn_full: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            eval_clean_dz_attn_f0: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            eval_clean_dz_attn_f1: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            clean_dz_active_frac = 0.0
            if use_stock_dz and eval_clean_attn_fn is not None:
                assert dz_radii_by_pos is not None
                stock_ca_blk = _load_stock_clean_block(layer_i, kind_i)
                dz_full_ca = dz_radii_by_pos[pos_i]
                with torch.no_grad():
                    tot_ca_steps = 0
                    act_ca_steps = 0
                    for ci in range(n_clean):
                        bt_cur_c, bl_cur_c = clean_attn_base[ci][1], clean_attn_base[ci][2]
                        st_tc, st_lc = stock_ca_blk[ci]
                        out_t_c = ((bt_cur_c - st_tc).norm(dim=-1) > dz_full_ca.r_dz_clean_turn)
                        out_l_c = ((bl_cur_c - st_lc).abs() > dz_full_ca.r_dz_clean_gain)
                        tot_ca_steps += int(bt_cur_c.shape[0])
                        act_ca_steps += int((out_t_c | out_l_c).sum().item())
                    if tot_ca_steps > 0:
                        clean_dz_active_frac = round(act_ca_steps / float(tot_ca_steps), 4)

                def _make_clean_dz_attn(dz_r: StockDeadZoneRadii) -> Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]]:
                    rt_c = dz_r.r_dz_clean_turn
                    rl_c = dz_r.r_dz_clean_gain
                    if is_core69_attn:
                        def _fn_fast(override: Mapping[str, torch.Tensor] | None, c_sub: Sequence[int]) -> list[torch.Tensor]:
                            assert w_post_attn is not None
                            w_ao = model.w(attn_out_name, override)
                            chunks_out: list[torch.Tensor] = []
                            for ci in c_sub:
                                _, _, _, swt_c, swl_c, x_sc, mx_sc, boff_ac = clean_attn_base[ci]
                                st_tc, st_lc = stock_ca_blk[ci]
                                a_sc = boff_ac + rms_norm(F.linear(mx_sc, w_ao), w_post_attn, model.norm_eps)
                                tc, lc = _merge_io_turn_gain(x_sc, a_sc)
                                et_c, el_c = apply_stock_deadzone_turn_gain(tc, lc, st_tc, st_lc, rt_c, rl_c, swt_c, swl_c)
                                chunks_out.append(et_c)
                                chunks_out.append(el_c)
                            return chunks_out
                        return _fn_fast

                    def _fn_full(override: Mapping[str, torch.Tensor] | None, c_sub: Sequence[int]) -> list[torch.Tensor]:
                        chunks_out: list[torch.Tensor] = []
                        s_w = model.w(f'blk.{prev_l}.layer_output_scale.weight', override)
                        for ci in c_sub:
                            pos_dev_c, _, _, swt_c, swl_c = clean_attn_base[ci]
                            st_tc, st_lc = stock_ca_blk[ci]
                            tc, lc = _attn_member_forward(
                                override,
                                x_m=x_cur_c[ci], per_m=per_cur_c[ci],
                                nat_p_out_m=nat_p_out_c[ci], comp_p_m=comp_p_c[ci],
                                exit_prev_m=exit_prev_c[ci], nat_in_a_m=nat_in_a_c[ci],
                                nat_out_a_m=nat_out_a_c[ci], comp_a_m=comp_a_c[ci],
                                kv_cache_m=live_kv_cache_c[ci],
                                pos_cpu=clean_resp_pos[ci], pos_dev=pos_dev_c,
                                seq_len=len(clean_tokens[ci]), s_w=s_w,
                            )
                            et_c, el_c = apply_stock_deadzone_turn_gain(tc, lc, st_tc, st_lc, rt_c, rl_c, swt_c, swl_c)
                            chunks_out.append(et_c)
                            chunks_out.append(el_c)
                        return chunks_out
                    return _fn_full

                eval_clean_dz_attn_full = _make_clean_dz_attn(dz_full_ca)
                if strict_fold_isolated_cv:
                    assert fold0_dz_radii_by_pos is not None and fold1_dz_radii_by_pos is not None
                    eval_clean_dz_attn_f0 = _make_clean_dz_attn(fold0_dz_radii_by_pos[pos_i])
                    eval_clean_dz_attn_f1 = _make_clean_dz_attn(fold1_dz_radii_by_pos[pos_i])

            # Ordinary-Prose Background-Fisher setup for Attention (`r_bg(base) == 0`!)
            bg_attn_base: dict[int, tuple[Any, ...]] = {}
            eval_bg_attn_fn: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            if use_bg and not skip_no_targets and not skip_inside_tube:
                with torch.no_grad():
                    s_w0 = model.w(f'blk.{prev_l}.layer_output_scale.weight')
                    w_ao0 = model.w(attn_out_name) if is_core69_attn else None
                    for bi in range(n_bg):
                        pos_cpu_b = bg_resp_pos[bi]
                        pos_dev_b = pos_cpu_b.to(dev)
                        om_b = 1.0 / float(n_bg * max(int(pos_cpu_b.numel()), 1))
                        swt_b = math.sqrt(om_b / max(spread_t_c, 1e-12))
                        swl_b = math.sqrt(om_b / max(spread_l_c, 1e-12))
                        if is_core69_attn:
                            assert w_ao0 is not None and w_post_attn is not None
                            x_sb, mx_sb, boff_ab = _attn_precache_member_sub(
                                x_m=x_cur_bg[bi], per_m=per_cur_bg[bi],
                                nat_p_out_m=nat_p_out_bg[bi], comp_p_m=comp_p_bg[bi],
                                exit_prev_m=exit_prev_bg[bi], nat_in_a_m=nat_in_a_bg[bi],
                                nat_out_a_m=nat_out_a_bg[bi], comp_a_m=comp_a_bg[bi],
                                kv_cache_m=live_kv_cache_bg[bi],
                                pos_cpu=pos_cpu_b, pos_dev=pos_dev_b,
                                seq_len=len(bg_tokens[bi]), s_w0=s_w0,
                            )
                            a_sb = boff_ab + rms_norm(F.linear(mx_sb, w_ao0), w_post_attn, model.norm_eps)
                            bt_b, bl_b = _merge_io_turn_gain(x_sb, a_sb)
                            bg_attn_base[bi] = (pos_dev_b, bt_b.detach(), bl_b.detach(), swt_b, swl_b, x_sb, mx_sb, boff_ab)
                        else:
                            bt_b, bl_b = _attn_member_forward(
                                None,
                                x_m=x_cur_bg[bi], per_m=per_cur_bg[bi],
                                nat_p_out_m=nat_p_out_bg[bi], comp_p_m=comp_p_bg[bi],
                                exit_prev_m=exit_prev_bg[bi], nat_in_a_m=nat_in_a_bg[bi],
                                nat_out_a_m=nat_out_a_bg[bi], comp_a_m=comp_a_bg[bi],
                                kv_cache_m=live_kv_cache_bg[bi],
                                pos_cpu=pos_cpu_b, pos_dev=pos_dev_b,
                                seq_len=len(bg_tokens[bi]), s_w=s_w0,
                            )
                            bg_attn_base[bi] = (pos_dev_b, bt_b.detach(), bl_b.detach(), swt_b, swl_b)

                if is_core69_attn:
                    def _eval_bg_attn(
                        override: Mapping[str, torch.Tensor] | None,
                        b_sub: Sequence[int],
                    ) -> list[torch.Tensor]:
                        assert w_post_attn is not None
                        w_ao = model.w(attn_out_name, override)
                        chunks_out: list[torch.Tensor] = []
                        for bi in b_sub:
                            _, bt_b, bl_b, swt_b, swl_b, x_sb, mx_sb, boff_ab = bg_attn_base[bi]
                            a_sb = boff_ab + rms_norm(F.linear(mx_sb, w_ao), w_post_attn, model.norm_eps)
                            tb, lb = _merge_io_turn_gain(x_sb, a_sb)
                            chunks_out.append((tb - bt_b) * swt_b)
                            chunks_out.append((lb - bl_b) * swl_b)
                        return chunks_out
                else:
                    def _eval_bg_attn(
                        override: Mapping[str, torch.Tensor] | None,
                        b_sub: Sequence[int],
                    ) -> list[torch.Tensor]:
                        chunks_out: list[torch.Tensor] = []
                        s_w = model.w(f'blk.{prev_l}.layer_output_scale.weight', override)
                        for bi in b_sub:
                            pos_dev_b, bt_b, bl_b, swt_b, swl_b = bg_attn_base[bi]
                            tb, lb = _attn_member_forward(
                                override,
                                x_m=x_cur_bg[bi], per_m=per_cur_bg[bi],
                                nat_p_out_m=nat_p_out_bg[bi], comp_p_m=comp_p_bg[bi],
                                exit_prev_m=exit_prev_bg[bi], nat_in_a_m=nat_in_a_bg[bi],
                                nat_out_a_m=nat_out_a_bg[bi], comp_a_m=comp_a_bg[bi],
                                kv_cache_m=live_kv_cache_bg[bi],
                                pos_cpu=bg_resp_pos[bi], pos_dev=pos_dev_b,
                                seq_len=len(bg_tokens[bi]), s_w=s_w,
                            )
                            chunks_out.append((tb - bt_b) * swt_b)
                            chunks_out.append((lb - bl_b) * swl_b)
                        return chunks_out

                eval_bg_attn_fn = _eval_bg_attn

            eval_bg_dz_attn_full: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            eval_bg_dz_attn_f0: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            eval_bg_dz_attn_f1: Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]] | None = None
            bg_dz_active_frac = 0.0
            if use_stock_dz and eval_bg_attn_fn is not None:
                assert dz_radii_by_pos is not None
                stock_ba_blk = _load_stock_bg_block(layer_i, kind_i)
                dz_full_ba = dz_radii_by_pos[pos_i]
                with torch.no_grad():
                    tot_ba_steps = 0
                    act_ba_steps = 0
                    for bi in range(n_bg):
                        bt_cur_b, bl_cur_b = bg_attn_base[bi][1], bg_attn_base[bi][2]
                        st_tb, st_lb = stock_ba_blk[bi]
                        out_t_b = ((bt_cur_b - st_tb).norm(dim=-1) > dz_full_ba.r_dz_bg_turn)
                        out_l_b = ((bl_cur_b - st_lb).abs() > dz_full_ba.r_dz_bg_gain)
                        tot_ba_steps += int(bt_cur_b.shape[0])
                        act_ba_steps += int((out_t_b | out_l_b).sum().item())
                    if tot_ba_steps > 0:
                        bg_dz_active_frac = round(act_ba_steps / float(tot_ba_steps), 4)

                def _make_bg_dz_attn(dz_r: StockDeadZoneRadii) -> Callable[[Mapping[str, torch.Tensor] | None, Sequence[int]], list[torch.Tensor]]:
                    rt_b = dz_r.r_dz_bg_turn
                    rl_b = dz_r.r_dz_bg_gain
                    if is_core69_attn:
                        def _fn_fast(override: Mapping[str, torch.Tensor] | None, b_sub: Sequence[int]) -> list[torch.Tensor]:
                            assert w_post_attn is not None
                            w_ao = model.w(attn_out_name, override)
                            chunks_out: list[torch.Tensor] = []
                            for bi in b_sub:
                                _, _, _, swt_b, swl_b, x_sb, mx_sb, boff_ab = bg_attn_base[bi]
                                st_tb, st_lb = stock_ba_blk[bi]
                                a_sb = boff_ab + rms_norm(F.linear(mx_sb, w_ao), w_post_attn, model.norm_eps)
                                tb, lb = _merge_io_turn_gain(x_sb, a_sb)
                                et_b, el_b = apply_stock_deadzone_turn_gain(tb, lb, st_tb, st_lb, rt_b, rl_b, swt_b, swl_b)
                                chunks_out.append(et_b)
                                chunks_out.append(el_b)
                            return chunks_out
                        return _fn_fast

                    def _fn_full(override: Mapping[str, torch.Tensor] | None, b_sub: Sequence[int]) -> list[torch.Tensor]:
                        chunks_out: list[torch.Tensor] = []
                        s_w = model.w(f'blk.{prev_l}.layer_output_scale.weight', override)
                        for bi in b_sub:
                            pos_dev_b, _, _, swt_b, swl_b = bg_attn_base[bi]
                            st_tb, st_lb = stock_ba_blk[bi]
                            tb, lb = _attn_member_forward(
                                override,
                                x_m=x_cur_bg[bi], per_m=per_cur_bg[bi],
                                nat_p_out_m=nat_p_out_bg[bi], comp_p_m=comp_p_bg[bi],
                                exit_prev_m=exit_prev_bg[bi], nat_in_a_m=nat_in_a_bg[bi],
                                nat_out_a_m=nat_out_a_bg[bi], comp_a_m=comp_a_bg[bi],
                                kv_cache_m=live_kv_cache_bg[bi],
                                pos_cpu=bg_resp_pos[bi], pos_dev=pos_dev_b,
                                seq_len=len(bg_tokens[bi]), s_w=s_w,
                            )
                            et_b, el_b = apply_stock_deadzone_turn_gain(tb, lb, st_tb, st_lb, rt_b, rl_b, swt_b, swl_b)
                            chunks_out.append(et_b)
                            chunks_out.append(el_b)
                        return chunks_out
                    return _fn_full

                eval_bg_dz_attn_full = _make_bg_dz_attn(dz_full_ba)
                if strict_fold_isolated_cv:
                    assert fold0_dz_radii_by_pos is not None and fold1_dz_radii_by_pos is not None
                    eval_bg_dz_attn_f0 = _make_bg_dz_attn(fold0_dz_radii_by_pos[pos_i])
                    eval_bg_dz_attn_f1 = _make_bg_dz_attn(fold1_dz_radii_by_pos[pos_i])

            isolated_folds_attn: list[dict[str, Any]] | None = None
            if strict_fold_isolated_cv and not skip_no_targets and not skip_inside_tube:
                assert fold_isolated_targets is not None
                f0_info = fold_isolated_targets['fold0']
                f1_info = fold_isolated_targets['fold1']
                f0_t = list(f0_info['targets_by_pos'].get(pos_i, ()))
                f1_t = list(f1_info['targets_by_pos'].get(pos_i, ()))
                f0_r = f0_info['radii_by_pos'].get(pos_i) if f0_info.get('radii_by_pos') else None
                f1_r = f1_info['radii_by_pos'].get(pos_i) if f1_info.get('radii_by_pos') else None
                eval_w_f0, idx_w_f0, _, _ = _prepare_attn_wrong_eval(f0_t, f0_r)
                eval_w_f1, idx_w_f1, _, _ = _prepare_attn_wrong_eval(f1_t, f1_r)
                n_w_both = max(len(idx_w_f0) + len(idx_w_f1), 1)
                isolated_folds_attn = [
                    dict(
                        train_w_eval=eval_w_f0,
                        train_w_indices=idx_w_f0,
                        val_w_eval=eval_w_f1,
                        val_w_indices=idx_w_f1,
                        train_c_indices=clean_f0_indices,
                        val_c_indices=clean_f1_indices,
                        train_bg_indices=bg_f0_indices,
                        val_bg_indices=bg_f1_indices,
                        train_c_dz_eval=eval_clean_dz_attn_f0,
                        val_c_dz_eval=eval_clean_dz_attn_f1,
                        train_bg_dz_eval=eval_bg_dz_attn_f0,
                        val_bg_dz_eval=eval_bg_dz_attn_f1,
                        val_weight=float(len(idx_w_f1)) / float(n_w_both),
                    ),
                    dict(
                        train_w_eval=eval_w_f1,
                        train_w_indices=idx_w_f1,
                        val_w_eval=eval_w_f0,
                        val_w_indices=idx_w_f0,
                        train_c_indices=clean_f1_indices,
                        val_c_indices=clean_f0_indices,
                        train_bg_indices=bg_f1_indices,
                        val_bg_indices=bg_f0_indices,
                        train_c_dz_eval=eval_clean_dz_attn_f1,
                        val_c_dz_eval=eval_clean_dz_attn_f0,
                        train_bg_dz_eval=eval_bg_dz_attn_f1,
                        val_bg_dz_eval=eval_bg_dz_attn_f0,
                        val_weight=float(len(idx_w_f0)) / float(n_w_both),
                    ),
                ]

            if skip_no_targets or skip_inside_tube:
                dx_cpu, scale = None, 0.0
                sdiag = dict(
                    block=mat_name,
                    accepted=False,
                    reason='no_diverging_targets' if skip_no_targets else 'inside_clean_resolution_tube',
                    block_seconds=0.0,
                )
            else:
                dx_cpu, scale, sdiag = solve_single_block_harmony(
                    block_name=mat_name,
                    block_tensors=blk_tensors,
                    model=model,
                    ef_state=ef_state,
                    eval_residuals=_eval_attn,
                    member_indices=target_m_indices,
                    eval_clean_chunks=eval_clean_attn_fn,
                    clean_indices=clean_indices if eval_clean_attn_fn is not None else (),
                    clean_microbatch=clean_microbatch,
                    clean_fisher_beta_mult=clean_fisher_beta_mult,
                    eval_bg_chunks=eval_bg_attn_fn,
                    bg_indices=bg_indices if eval_bg_attn_fn is not None else (),
                    bg_microbatch=bg_microbatch,
                    bg_fisher_beta_mult=bg_fisher_beta_mult,
                    eval_clean_dz_chunks=eval_clean_dz_attn_full,
                    eval_bg_dz_chunks=eval_bg_dz_attn_full,
                    isolated_cv_folds=isolated_folds_attn,
                    ridge_grid=ridge_grid,
                    cg_iters=cg_iters,
                    hutch_probes=hutch_probes,
                    hutch_seed=hutch_seed_base + 1000 * pass_idx + pos_i,
                )

            install_diag = dict(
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

            post_turns_by_mi = {}
            c_step_drift_sq = 0.0
            c_step_wt_sum = 0.0
            bg_step_drift_sq = 0.0
            bg_step_wt_sum = 0.0
            with torch.no_grad():
                s_w = model.w(f'blk.{prev_l}.layer_output_scale.weight')
                for mi in range(n_wrong):
                    seq_len = len(tokens_by_m[mi])
                    b_prev = x_cur[mi].to(dev)
                    p_prev = per_cur[mi][:, prev_l, :].to(dev)
                    c_prev = nat_p_out_list[mi].to(dev) + (
                        b_prev + model.third(prev_l, b_prev, p_prev) - comp_p_list[mi].to(dev)
                    )
                    x_l = nat_in_a_list[mi].to(dev) + (c_prev * s_w - exit_prev_list[mi].to(dev))
                    if is_kv_producer:
                        k_l, v_l = model.keys(layer_i, x_l, seq_len)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            live_kv_cache[mi][layer_i] = (k_l.detach().cpu(), v_l.detach().cpu())
                    else:
                        src_l = model.keys_of(layer_i)
                        k_cpu, v_cpu = live_kv_cache[mi][src_l]
                        k_l, v_l = k_cpu.to(dev), v_cpu.to(dev)
                    a_l = nat_out_a_list[mi].to(dev) + (
                        x_l + model.attention(layer_i, x_l, seq_len, k_l, v_l) - comp_a_list[mi].to(dev)
                    )
                    if mi in target_by_mi:
                        pos_dev = target_by_mi[mi].seq_positions.to(dev)
                        t_post, _ = _merge_io_turn_gain(
                            x_l.index_select(0, pos_dev),
                            a_l.index_select(0, pos_dev),
                        )
                        post_turns_by_mi[mi] = t_post.detach().cpu()
                    x_cur[mi] = a_l.detach().cpu()
                    del b_prev, p_prev, c_prev, x_l, k_l, v_l, a_l

                for ci in range(n_clean):
                    seq_len_c = len(clean_tokens[ci])
                    b_prev = x_cur_c[ci].to(dev)
                    p_prev = per_cur_c[ci][:, prev_l, :].to(dev)
                    c_prev = nat_p_out_c[ci].to(dev) + (
                        b_prev + model.third(prev_l, b_prev, p_prev) - comp_p_c[ci].to(dev)
                    )
                    x_l = nat_in_a_c[ci].to(dev) + (c_prev * s_w - exit_prev_c[ci].to(dev))
                    if is_kv_producer:
                        k_l, v_l = model.keys(layer_i, x_l, seq_len_c)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            live_kv_cache_c[ci][layer_i] = (k_l.detach().cpu(), v_l.detach().cpu())
                    else:
                        src_l = model.keys_of(layer_i)
                        k_cpu, v_cpu = live_kv_cache_c[ci][src_l]
                        k_l, v_l = k_cpu.to(dev), v_cpu.to(dev)
                    a_l = nat_out_a_c[ci].to(dev) + (
                        x_l + model.attention(layer_i, x_l, seq_len_c, k_l, v_l) - comp_a_c[ci].to(dev)
                    )
                    if ci in clean_attn_base:
                        pos_dev_c = clean_attn_base[ci][0]
                        bt_c = clean_attn_base[ci][1]
                        t_post_c, _ = _merge_io_turn_gain(x_l.index_select(0, pos_dev_c), a_l.index_select(0, pos_dev_c))
                        om_c = 1.0 / float(n_clean * max(int(pos_dev_c.numel()), 1))
                        c_step_drift_sq += om_c * float((t_post_c - bt_c).double().square().sum().item())
                        c_step_wt_sum += om_c * float(int(pos_dev_c.numel()))
                    x_cur_c[ci] = a_l.detach().cpu()
                    del b_prev, p_prev, c_prev, x_l, k_l, v_l, a_l

                for bi in range(n_bg):
                    seq_len_b = len(bg_tokens[bi])
                    b_prev = x_cur_bg[bi].to(dev)
                    p_prev = per_cur_bg[bi][:, prev_l, :].to(dev)
                    c_prev = nat_p_out_bg[bi].to(dev) + (
                        b_prev + model.third(prev_l, b_prev, p_prev) - comp_p_bg[bi].to(dev)
                    )
                    x_l = nat_in_a_bg[bi].to(dev) + (c_prev * s_w - exit_prev_bg[bi].to(dev))
                    if is_kv_producer:
                        k_l, v_l = model.keys(layer_i, x_l, seq_len_b)
                        if layer_i in (model.keys_from - 2, model.keys_from - 1):
                            live_kv_cache_bg[bi][layer_i] = (k_l.detach().cpu(), v_l.detach().cpu())
                    else:
                        src_l = model.keys_of(layer_i)
                        k_cpu, v_cpu = live_kv_cache_bg[bi][src_l]
                        k_l, v_l = k_cpu.to(dev), v_cpu.to(dev)
                    a_l = nat_out_a_bg[bi].to(dev) + (
                        x_l + model.attention(layer_i, x_l, seq_len_b, k_l, v_l) - comp_a_bg[bi].to(dev)
                    )
                    if bi in bg_attn_base:
                        pos_dev_b = bg_attn_base[bi][0]
                        bt_b = bg_attn_base[bi][1]
                        t_post_b, _ = _merge_io_turn_gain(x_l.index_select(0, pos_dev_b), a_l.index_select(0, pos_dev_b))
                        om_b = 1.0 / float(n_bg * max(int(pos_dev_b.numel()), 1))
                        bg_step_drift_sq += om_b * float((t_post_b - bt_b).double().square().sum().item())
                        bg_step_wt_sum += om_b * float(int(pos_dev_b.numel()))
                    x_cur_bg[bi] = a_l.detach().cpu()
                    del b_prev, p_prev, c_prev, x_l, k_l, v_l, a_l

            if c_step_wt_sum > 1e-18:
                post_clean_drift_rms = round(math.sqrt(c_step_drift_sq / c_step_wt_sum), 5)
            if bg_step_wt_sum > 1e-18:
                post_bg_drift_rms = round(math.sqrt(bg_step_drift_sq / bg_step_wt_sum), 5)
            del nat_p_out_list, comp_p_list, exit_prev_list, nat_in_a_list, nat_out_a_list, comp_a_list
            del nat_p_out_c, comp_p_c, exit_prev_c, nat_in_a_c, nat_out_a_c, comp_a_c, clean_attn_base
            del nat_p_out_bg, comp_p_bg, exit_prev_bg, nat_in_a_bg, nat_out_a_bg, comp_a_bg, bg_attn_base, isolated_folds_attn
            del eval_clean_dz_attn_full, eval_clean_dz_attn_f0, eval_clean_dz_attn_f1
            del eval_bg_dz_attn_full, eval_bg_dz_attn_f0, eval_bg_dz_attn_f1
            post_metrics = _measure_block_path_metrics(
                [post_turns_by_mi[idx_by_mid[bt.member_id]] for bt in blk_targets],
                blk_targets,
            )
            if model.windowed[layer_i]:
                windowed_moves.append(float(post_metrics['path_sq_closed_pct']))
            else:
                global_moves.append(float(post_metrics['path_sq_closed_pct']))

        gs = install_diag.get('group_summary') or {}
        ns_share = float((gs.get('norms') or {}).get('dw_norm_share', 0.0)) + float(
            (gs.get('layer_output_scale') or {}).get('dw_norm_share', 0.0)
        )
        if written:
            norm_scale_shares.append(ns_share)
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
            dw_over_w_pct=install_diag['total_dw_over_w_pct'],
            max_tensor_dw_over_w_pct=install_diag['max_tensor_dw_over_w_pct'],
            max_tensor_name=install_diag['max_tensor_name'],
            norm_scale_dw_share=round(ns_share, 4),
            tensors_changed=int(install_diag['tensors_changed']),
            changed_values=int(install_diag['total_changed_values']),
            tensors_in_block=len(blk_tensors),
            best_lam=sdiag.get('best_lam'),
            beta_eff=sdiag.get('beta_eff', 0.0),
            beta_bg_eff=sdiag.get('beta_bg_eff', 0.0),
            best_cv_wrong=sdiag.get('best_cv_wrong'),
            best_cv_clean=sdiag.get('best_cv_clean'),
            best_cv_bg=sdiag.get('best_cv_bg'),
            trust_ratio_rho=sdiag.get('trust_ratio_rho'),
            cg_iters_used=sdiag.get('cg_iters_used', 0),
            backtracks=sdiag.get('backtracks', 0),
            block_seconds=sdiag.get('block_seconds', 0.0),
            solver_reason=sdiag.get('reason', 'accepted' if written else 'unchanged'),
            **tube_diag,
            **dz_extra,
        )
        _emit_row(pos_i, mat_name, row)
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    nat_merges_cache.clear()
    nat_merges_c.clear()
    nat_merges_bg.clear()
    del x_cur, per_cur, base_kv_cache, live_kv_cache
    del x_cur_c, per_cur_c, base_kv_cache_c, live_kv_cache_c
    del x_cur_bg, per_cur_bg, base_kv_cache_bg, live_kv_cache_bg
    if dev.type == 'cuda':
        torch.cuda.empty_cache()

    pass_seconds = round(time.monotonic() - t_pass, 2)
    return dict(
        pass_idx=pass_idx,
        target_mode=str(target_mode),
        tensor_scope=str(tensor_scope),
        clean_bg_anchor_mode=str(clean_bg_anchor_mode),
        clean_fisher_enabled=use_clean,
        bg_fisher_enabled=use_bg,
        strict_fold_isolated_cv=bool(strict_fold_isolated_cv),
        dz_restoring_blocks=dz_restoring_blocks,
        median_beta_eff=round(float(np.median(betas_seen)), 5) if betas_seen else 0.0,
        median_beta_bg_eff=round(float(np.median(bg_betas_seen)), 5) if bg_betas_seen else 0.0,
        blocks_written=blocks_written,
        total_tensors_changed=total_tensors_changed,
        total_changed_values=total_changed_values,
        max_error_feedback_conservation_err=max_ef_err,
        median_norm_scale_dw_share=round(float(np.median(norm_scale_shares)), 4) if norm_scale_shares else 0.0,
        max_norm_scale_dw_share=round(float(max(norm_scale_shares)), 4) if norm_scale_shares else 0.0,
        median_windowed_attn_sq_closed_pct=round(float(np.median(windowed_moves)), 2) if windowed_moves else 0.0,
        median_global_attn_sq_closed_pct=round(float(np.median(global_moves)), 2) if global_moves else 0.0,
        pass_seconds=pass_seconds,
        block_records=block_records,
    )
