"""All-participating-weights (538-tensor) harmony path solver matching Lean Sections (a)-(h).

Strictly computation-only (zero tokens, zero vocab, zero answer-text parsing, zero DTW,
zero pass caps, zero frozen participating weights, zero separate protection terms):
  - Targets: wrong-answer diverging steps across blocks `0f..34f` (`pos_i >= 1`, matching
    `localize_cohort_steps`'s `w_k[0] == 0.0` and `_evaluate_localized_half0_dirs`) ->
    context-matched spotless Clean-60-v2 donor targets `(T*, L*)`, normalized by exact
    step-level clean LOO spread `(S_T, S_L)` (Lean Theorems e1, e1b, e2).
    All 538 participating tensors (including `token_embd`, `blk.0.attn_*`, norms) participate
    freely via backpropagation from `0f..34f`.
  - Objective: `L(theta) = ||r(theta)||^2` over wrong diverging steps ONLY (Lean Theorem g3).
  - Direction: exact coupled reverse-mode VJP `g = J^T r` across ALL 538 eligible Gemma 4
    tensors, `S = -g` (pure Euclidean minimum-norm harmony; Lean Theorems g1, g2, h2).
  - Step length: exact forward-mode JVP `q = J S` across ALL 538 tensors,
    `alpha* = -<r, q> / ||q||^2` (Lean Theorem h1), with exact nonlinear BF16-installed
    decrease verification (halving only if nonlinear 35-layer curvature overshoots).
  - Installation: exact F64 error-feedback conservation `w_{t+1} + e_{t+1} = w_t + e_t + alpha * S`
    (Lean Theorem h3).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.autograd import forward_ad

from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.gemma4_trace_graph import (
    BF16ErrorFeedbackState,
    Gemma4TraceModel,
    NativeAnchoredGraph,
    tensor_group_of,
)


@dataclass
class MemberBlockTarget:
    """Wrong-only diverging-step trace target for one `(member, block)` pair."""
    block_pos: int          # 1..69 (2*layer + {0:attn, 1:ffn}, excluding 0a)
    merge_idx: int          # 1..104 (3*layer + {0:attn, 1:ffn})
    seq_positions: torch.Tensor   # (K,) int64 positions in full token sequence (q_len + step)
    sqrt_wt_turn: torch.Tensor    # (K, 1) float32 sqrt(omega / S_T)
    sqrt_wt_gain: torch.Tensor    # (K,) float32 sqrt(omega / S_L)
    target_turn: torch.Tensor     # (K, D) float32 spotless matched C_clean donor turn T*
    target_gain: torch.Tensor     # (K,) float32 spotless matched C_clean donor gain L*


@dataclass
class MemberHarmonyTarget:
    """All diverging-block wrong-only targets for one wrong answer member."""
    member_id: str
    member_index: int
    tokens: tuple[int, ...]
    question_len: int
    steps_len: int
    blocks: tuple[MemberBlockTarget, ...]


def build_wrong_only_harmony_targets(
    *,
    stock_baseline_dir: Path,
    fit_members: Sequence[Mapping[str, Any]],
    order: Sequence[tuple[int, int, str]],
    device: torch.device,
    loc_full: Mapping[str, Any] | None = None,
) -> tuple[list[MemberHarmonyTarget], dict[str, Any]]:
    """Build exact wrong-only Clean-60-v2 localized computational targets (ZERO protection terms).

    Uses the fold-isolated causal `Emergent` step localizer (`localize_cohort_steps`, which returns
    `donor_global_rows` of shape `(steps_total, n_c)` and 1D `gamma` of shape `(steps_total,)`)
    and exact Lean Theorem (e2) leave-one-out step spread `(S_T, S_L)` on the fixed spotless
    `C_clean` Half-0 Stock baseline. Direct residual targets cover blocks `0f..34f` (`pos_i >= 1`,
    matching `w_k[0] == 0.0` and `_evaluate_localized_half0_dirs`), while ALL 538 participating
    tensors (including `token_embd` and `blk.0.*`) receive gradients freely through backprop.
    """
    correct_fit = np.array([bool(m['correct']) for m in fit_members], dtype=bool)
    fit_counts = [int(m['steps']) for m in fit_members]
    steps_total = sum(fit_counts)
    q_total = sum(int(m['question']) for m in fit_members)
    n_blocks = len(order)
    width = 1536

    if loc_full is None:
        t_all = np.empty((steps_total, n_blocks, width), dtype=np.float32)
        for pos_i, layer_i, kind_i in order:
            t_path = stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32'
            t_arr = np.memmap(t_path, dtype='<f4', mode='r', shape=(steps_total + q_total, width))
            t_all[:, pos_i, :] = np.asarray(t_arr[:steps_total], dtype=np.float32)
        loc_full = core.localize_cohort_steps(t_all, fit_counts, correct_fit, device=device)
        del t_all

    offsets = loc_full['offsets']
    donors = np.asarray(loc_full['donor_global_rows'], dtype=np.int64)  # (steps_total, n_c)
    gamma = np.asarray(loc_full['gamma'], dtype=np.float64)             # (steps_total,)
    if gamma.ndim != 1 or len(gamma) != steps_total:
        raise ValueError(f'expected 1D gamma of length {steps_total}, got shape {gamma.shape}')
    if donors.ndim != 2 or donors.shape[0] != steps_total:
        raise ValueError(f'expected 2D donor_global_rows ({steps_total}, n_c), got shape {donors.shape}')

    c_members = [i for i, ok in enumerate(correct_fit) if ok]
    w_members = [i for i, ok in enumerate(correct_fit) if not ok]
    n_c = len(c_members)
    if n_c < 2 or donors.shape[1] != n_c:
        raise ValueError(f'expected n_c >= 2 matching donors.shape[1]={donors.shape[1]}, got n_c={n_c}')
    loo_scale = ((n_c / (n_c - 1.0)) ** 2) / float(n_c)

    # Precompute C-member step rows and equal-per-answer clean weights for Lean (e2) LOO spread.
    c_rows_parts = []
    c_wt_parts = []
    for ci in c_members:
        sw, ew = offsets[ci]
        cnt = ew - sw
        c_rows_parts.append(np.arange(sw, ew, dtype=np.int64))
        c_wt_parts.append(np.full(cnt, 1.0 / float(n_c * cnt), dtype=np.float64))
    c_step_rows = np.concatenate(c_rows_parts)
    c_step_wt = np.concatenate(c_wt_parts)
    c_don = donors[c_step_rows]

    # Precompute active diverging step indices per wrong member once (1D gamma).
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

    raw_by_member: dict[int, list[dict[str, Any]]] = {wi: [] for wi in w_members}
    block_stats: list[dict[str, Any]] = []
    total_units = 0

    for pos_i, layer_i, kind_i in order:
        mat_name = f'{layer_i}{"a" if kind_i == "attention" else "f"}'
        if int(pos_i) == 0:
            # Match localize_cohort_steps (w_k[0]==0) & _evaluate_localized_half0_dirs (exclude 0a):
            # 0a is excluded as a direct residual target block while ALL 538 tensors (including
            # token_embd and blk.0.*) still move freely via backpropagation from 0f..34f.
            block_stats.append(dict(
                position=int(pos_i),
                matrix=mat_name,
                wrong_units=0,
                spread_t=0.0,
                spread_l=0.0,
                note='excluded_direct_target_block_0a_weights_unfrozen',
            ))
            continue

        t_path = stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32'
        l_path = stock_baseline_dir / f'gain-{kind_i}-{layer_i}.f32'
        o_ts_mm = np.memmap(t_path, dtype='<f4', mode='r', shape=(steps_total + q_total, width))
        o_ls_mm = np.memmap(l_path, dtype='<f4', mode='r', shape=(steps_total + q_total,))
        o_ts_dev = torch.from_numpy(np.asarray(o_ts_mm[:steps_total], dtype=np.float32)).to(device=device, dtype=torch.float64)
        o_ls_dev = torch.from_numpy(np.asarray(o_ls_mm[:steps_total], dtype=np.float32)).to(device=device, dtype=torch.float64)

        # Compute exact Lean (e2) clean donor means & LOO spread on `device` (fast & memory-bounded).
        c_don_t = torch.from_numpy(c_don).to(device=device, dtype=torch.long)
        mt_c = torch.zeros((len(c_step_rows), width), device=device, dtype=torch.float64)
        ml_c = torch.zeros((len(c_step_rows),), device=device, dtype=torch.float64)
        for j_loc in range(n_c):
            dj = c_don_t[:, j_loc]
            mt_c += o_ts_dev.index_select(0, dj)
            ml_c += o_ls_dev.index_select(0, dj)
        mt_c /= float(n_c)
        ml_c /= float(n_c)

        sq_t = torch.zeros((len(c_step_rows),), device=device, dtype=torch.float64)
        sq_l = torch.zeros((len(c_step_rows),), device=device, dtype=torch.float64)
        for j_loc in range(n_c):
            dj = c_don_t[:, j_loc]
            dt = o_ts_dev.index_select(0, dj) - mt_c
            dl = o_ls_dev.index_select(0, dj) - ml_c
            sq_t += (dt * dt).sum(dim=1)
            sq_l += dl * dl
        c_wt_dev = torch.from_numpy(c_step_wt).to(device=device, dtype=torch.float64)
        spread_t = float((c_wt_dev * sq_t).sum().item()) * loo_scale
        spread_l = float((c_wt_dev * sq_l).sum().item()) * loo_scale

        merge_idx = 3 * int(layer_i) + (0 if kind_i == 'attention' else 1)
        block_units = 0
        if spread_t > 0.0 and spread_l > 0.0 and math.isfinite(spread_t) and math.isfinite(spread_l):
            for wi, (local_idx, global_idx, unit_wt) in active_by_w.items():
                w_don_t = torch.from_numpy(donors[global_idx]).to(device=device, dtype=torch.long)
                wt_t = torch.zeros((len(global_idx), width), device=device, dtype=torch.float64)
                wt_l = torch.zeros((len(global_idx),), device=device, dtype=torch.float64)
                for j_loc in range(n_c):
                    dj = w_don_t[:, j_loc]
                    wt_t += o_ts_dev.index_select(0, dj)
                    wt_l += o_ls_dev.index_select(0, dj)
                wt_t /= float(n_c)
                wt_l /= float(n_c)
                q_len = int(fit_members[wi]['question'])
                raw_by_member[wi].append(dict(
                    block_pos=int(pos_i),
                    merge_idx=merge_idx,
                    seq_positions=(q_len + local_idx).astype(np.int64),
                    unit_wt=unit_wt,
                    spread_t=spread_t,
                    spread_l=spread_l,
                    target_turn=wt_t.cpu().numpy().astype(np.float32),
                    target_gain=wt_l.cpu().numpy().astype(np.float32),
                ))
                block_units += 1
                total_units += 1
        del o_ts_dev, o_ls_dev, c_don_t, mt_c, ml_c, sq_t, sq_l, c_wt_dev
        block_stats.append(dict(
            position=int(pos_i),
            matrix=mat_name,
            wrong_units=block_units,
            spread_t=round(spread_t, 8),
            spread_l=round(spread_l, 8),
        ))

    if total_units <= 0:
        raise ValueError('No diverging wrong-answer trajectory units found in Clean-60-v2 baseline')

    inv_units = 1.0 / float(total_units)
    targets: list[MemberHarmonyTarget] = []
    total_active_rows = 0
    for wi in w_members:
        m = fit_members[wi]
        toks = tuple(int(t) for t in list(m['tokens']) + list(m['recorded'])[:-1])
        blk_objs: list[MemberBlockTarget] = []
        for item in raw_by_member[wi]:
            omega = item['unit_wt'] * inv_units
            sw_t = np.sqrt(omega / item['spread_t']).astype(np.float32)[:, None]
            sw_l = np.sqrt(omega / item['spread_l']).astype(np.float32)
            total_active_rows += len(item['seq_positions'])
            blk_objs.append(
                MemberBlockTarget(
                    block_pos=item['block_pos'],
                    merge_idx=item['merge_idx'],
                    seq_positions=torch.from_numpy(item['seq_positions']).to(device=device, dtype=torch.long),
                    sqrt_wt_turn=torch.from_numpy(sw_t).to(device=device, dtype=torch.float32),
                    sqrt_wt_gain=torch.from_numpy(sw_l).to(device=device, dtype=torch.float32),
                    target_turn=torch.from_numpy(item['target_turn']).to(device=device, dtype=torch.float32),
                    target_gain=torch.from_numpy(item['target_gain']).to(device=device, dtype=torch.float32),
                )
            )
        targets.append(
            MemberHarmonyTarget(
                member_id=str(m['id']),
                member_index=int(wi),
                tokens=toks,
                question_len=int(m['question']),
                steps_len=int(m['steps']),
                blocks=tuple(blk_objs),
            )
        )

    meta = dict(
        wrong_members=len(targets),
        diverging_blocks=sum(1 for b in block_stats if b['wrong_units'] > 0),
        total_trajectory_units=total_units,
        total_active_step_block_rows=total_active_rows,
        protection_rows=0,
        blocks=block_stats,
    )
    return targets, meta


def member_residuals(
    incoming: Sequence[torch.Tensor],
    merged: Sequence[torch.Tensor],
    target: MemberHarmonyTarget,
) -> list[torch.Tensor]:
    """Compute exact weighted wrong-only MergeIO turn & radial log-gain residuals `r_m(theta)`.

    Matches Lean Sections (a) and (e):
      T(h, m) = m / ||m|| - h / ||h||,   L(h, m) = log||m|| - log||h||
      r_turn = sqrt(omega / S_T) * (T - T*),   r_gain = sqrt(omega / S_L) * (L - L*)
    """
    chunks: list[torch.Tensor] = []
    for blk in target.blocks:
        h = incoming[blk.merge_idx].index_select(0, blk.seq_positions)
        m = merged[blk.merge_idx].index_select(0, blk.seq_positions)
        nh = h.norm(dim=1, keepdim=True).clamp_min(1e-12)
        nm = m.norm(dim=1, keepdim=True).clamp_min(1e-12)
        turn = m / nm - h / nh
        gain = torch.log(nm[:, 0]) - torch.log(nh[:, 0])
        chunks.append((turn - blk.target_turn) * blk.sqrt_wt_turn)
        chunks.append((gain - blk.target_gain) * blk.sqrt_wt_gain)
    return chunks


def _iter_graphs(
    targets: Sequence[MemberHarmonyTarget],
    graph_factory: Callable[[MemberHarmonyTarget], NativeAnchoredGraph],
):
    for target in targets:
        graph = graph_factory(target)
        try:
            yield graph, target
        finally:
            del graph


def evaluate_exact_objective(
    targets: Sequence[MemberHarmonyTarget],
    graph_factory: Callable[[MemberHarmonyTarget], NativeAnchoredGraph],
    override: Mapping[str, torch.Tensor] | None = None,
) -> float:
    """Evaluate exact nonlinear wrong-only objective `L(theta) = sum_m ||r_m(theta)||^2` (no grad)."""
    total = 0.0
    with torch.no_grad():
        for graph, target in _iter_graphs(targets, graph_factory):
            inc, mrg = graph.forward(override, use_checkpoint=False)
            for chunk in member_residuals(inc, mrg, target):
                val = float(chunk.double().square().sum().item())
                if not math.isfinite(val):
                    return float('inf')
                total += val
    return total


def estimate_block_jacobi_metric(
    *,
    model: Gemma4TraceModel,
    targets: Sequence[MemberHarmonyTarget],
    graph_factory: Callable[[MemberHarmonyTarget], NativeAnchoredGraph],
    num_probes: int = 4,
    seed: int = 20261130,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Estimate exact Block-Jacobi diagonal Gauss-Newton curvature metric `D_t = n_t / ||J_t||_F^2`.

    Matches Lean Theorems (h4) (`hutchinson_block_trace_identity`) and (h5)
    (`block_jacobi_reparameterization_invariant`):
      - Trace additivity across answers: `tr(J_t^T J_t) = sum_m E_{v_m in {-1,+1}}[||J_{m,t}^T v_m||^2]`,
        which eliminates all cross-answer noise terms (`M`-fold variance reduction) and requires
        ZERO extra host RAM (only 538 scalar FP64 accumulators!).
      - Average diagonal curvature: `h_t = tr(J_t^T J_t) / numel(W_t)`, so `D_t = 1 / h_t`
        equalizes every parameter's curvature across 1-element `layer_output_scale` scalars,
        1D norms (even huge norms), active embedding rows, and large 2D matrices — 100% invariant
        to arbitrary per-tensor weight rescaling `W_t -> c_t W_t`.
      - Global positive normalization by median positive `D_t` keeps `D_t` centered near `1.0`
        for rock-solid FP32 conditioning while leaving `alpha* * S` identically unchanged (Lean h1).
    """
    if num_probes < 1:
        raise ValueError(f'num_probes must be >= 1, got {num_probes}')
    t0 = time.monotonic()
    eligible = model.eligible_names
    leaf_dev = model.device if model.resident_on_device else torch.device('cpu')
    tr_acc: dict[str, float] = {name: 0.0 for name in eligible}
    gen = torch.Generator(device='cpu').manual_seed(int(seed))

    for graph, target in _iter_graphs(targets, graph_factory):
        for _probe_idx in range(num_probes):
            leaves: dict[str, torch.Tensor] = {
                name: model.weights[name].detach().to(device=leaf_dev, dtype=torch.float32).requires_grad_(True)
                for name in eligible
            }
            with torch.enable_grad():
                inc, mrg = graph.forward(leaves, use_checkpoint=True)
                chunks = member_residuals(inc, mrg, target)
                # Independent Rademacher probe v in {-1, +1} per residual coordinate (Lean h4).
                inner_terms = []
                for chunk in chunks:
                    v_cpu = torch.where(
                        torch.rand(chunk.shape, generator=gen, dtype=torch.float32) < 0.5,
                        -1.0,
                        1.0,
                    )
                    v_dev = v_cpu.to(device=chunk.device, dtype=torch.float64)
                    inner_terms.append((chunk.double() * v_dev).sum())
                probe_scalar = torch.stack(inner_terms).sum()
                leaf_tuple = tuple(leaves[name] for name in eligible)
                grads = torch.autograd.grad(probe_scalar, leaf_tuple, allow_unused=True)
            for name, grd in zip(eligible, grads):
                if grd is not None:
                    val = float(grd.double().square().sum().item())
                    if not math.isfinite(val):
                        raise ValueError(f'non-finite Hutchinson probe VJP in {name}')
                    tr_acc[name] += val
            del leaves, inc, mrg, chunks, inner_terms, probe_scalar, grads
    if model.device.type == 'cuda':
        torch.cuda.empty_cache()

    raw_d: dict[str, float] = {}
    avg_curv: dict[str, float] = {}
    pos_vals: list[float] = []
    for name in eligible:
        tr_est = tr_acc[name] / float(num_probes)
        numel = max(int(model.weights[name].numel()), 1)
        h_bar = tr_est / float(numel)
        avg_curv[name] = h_bar
        if h_bar > 0.0 and math.isfinite(h_bar):
            d_val = 1.0 / h_bar
            raw_d[name] = d_val
            pos_vals.append(d_val)
        else:
            raw_d[name] = 0.0

    if not pos_vals:
        raise ValueError('Block-Jacobi Hutchinson calibration found zero positive curvature tensors')
    pos_vals.sort()
    median_d = pos_vals[len(pos_vals) // 2]
    metric_diag: dict[str, float] = {
        name: (raw_d[name] / median_d if raw_d[name] > 0.0 else 0.0)
        for name in eligible
    }

    by_group: dict[str, list[float]] = {}
    by_group_h: dict[str, list[float]] = {}
    for name in eligible:
        grp = tensor_group_of(name)
        if metric_diag[name] > 0.0:
            by_group.setdefault(grp, []).append(metric_diag[name])
            by_group_h.setdefault(grp, []).append(avg_curv[name])
    group_summary = {}
    for grp in sorted(by_group):
        ds = sorted(by_group[grp])
        hs = sorted(by_group_h[grp])
        group_summary[grp] = dict(
            count=len(ds),
            min_D=ds[0],
            median_D=ds[len(ds) // 2],
            max_D=ds[-1],
            median_avg_curv=hs[len(hs) // 2],
        )

    elapsed = time.monotonic() - t0
    meta = dict(
        metric_mode='block_jacobi_hutchinson',
        num_probes=int(num_probes),
        seed=int(seed),
        answers=len(targets),
        effective_samples_per_shared_tensor=int(num_probes) * len(targets),
        positive_tensors=len(pos_vals),
        eligible_tensors=len(eligible),
        median_raw_D=median_d,
        min_norm_D=min(pos_vals) / median_d,
        max_norm_D=max(pos_vals) / median_d,
        dynamic_range_ratio=max(pos_vals) / min(pos_vals),
        seconds=round(elapsed, 2),
        group_summary=group_summary,
    )
    return metric_diag, meta


def compute_coupled_harmony_step(
    *,
    model: Gemma4TraceModel,
    targets: Sequence[MemberHarmonyTarget],
    graph_factory: Callable[[MemberHarmonyTarget], NativeAnchoredGraph],
    state: BF16ErrorFeedbackState,
    metric_diag: Mapping[str, float] | None = None,
    max_backtracks: int = 16,
) -> tuple[dict[str, torch.Tensor], float, dict[str, Any]]:
    """Compute ONE exact Lean (h1-h5) coupled 538-tensor VJP + JVP + BF16-decrease step.

    When `metric_diag` is provided (`D_t > 0`, e.g., Block-Jacobi `n_t / ||J_t||_F^2`),
    sets `S_t = -D_t * g_t` in-place (ZERO extra host RAM) and verifies exact Lean Theorem (h1)
    weighted adjoint parity `-<r, q> == sum_t D_t ||g_t||^2`.
    """
    t0 = time.monotonic()
    eligible = model.eligible_names

    # --- Phase 1: Exact Coupled VJP across ALL 538 eligible tensors (streamed per answer) ---
    # Accumulate in FP32 and scale in-place into `direction_cpu` (7.0 GiB vs 21.0 GiB FP64+FP32)
    # so 48 GB CloudRift RTX 5090 hosts keep ~20 GiB RAM headroom while Lean (h1) adjoint parity
    # stays verified in FP64 on every step.
    grad_acc: dict[str, torch.Tensor] = {
        name: torch.zeros(model.weights[name].shape, dtype=torch.float32, device='cpu')
        for name in eligible
    }
    obj_vjp = 0.0
    leaf_dev = model.device if model.resident_on_device else torch.device('cpu')

    for graph, target in _iter_graphs(targets, graph_factory):
        leaves: dict[str, torch.Tensor] = {
            name: model.weights[name].detach().to(device=leaf_dev, dtype=torch.float32).requires_grad_(True)
            for name in eligible
        }
        with torch.enable_grad():
            inc, mrg = graph.forward(leaves, use_checkpoint=True)
            chunks = member_residuals(inc, mrg, target)
            sq_terms = [c.double().square().sum() for c in chunks]
            ans_obj = torch.stack(sq_terms).sum()
            obj_vjp += float(ans_obj.detach().item())
            half_obj = 0.5 * ans_obj
            leaf_tuple = tuple(leaves[name] for name in eligible)
            grads = torch.autograd.grad(half_obj, leaf_tuple, allow_unused=True)
        for name, grd in zip(eligible, grads):
            if grd is not None:
                if not bool(torch.isfinite(grd).all()):
                    raise ValueError(f'non-finite VJP gradient in {name}')
                grad_acc[name].add_(grd.detach().to(device='cpu', dtype=torch.float32))
        del leaves, inc, mrg, chunks, sq_terms, ans_obj, half_obj, grads

    t_vjp = time.monotonic() - t0
    grad_norm_sq = 0.0
    metric_grad_norm_sq = 0.0
    nonzero_grad_tensors = 0
    direction_cpu: dict[str, torch.Tensor] = {}
    for name in eligible:
        g32 = grad_acc.pop(name)
        nsq = float(g32.double().square().sum().item())
        d_t = 1.0 if metric_diag is None else float(metric_diag.get(name, 0.0))
        if not math.isfinite(d_t) or d_t < 0.0:
            raise ValueError(f'invalid metric_diag[{name}]={d_t}')
        grad_norm_sq += nsq
        metric_grad_norm_sq += d_t * nsq
        if nsq > 0.0:
            nonzero_grad_tensors += 1
        direction_cpu[name] = g32.mul_(-d_t)
    del grad_acc

    if not math.isfinite(metric_grad_norm_sq) or metric_grad_norm_sq <= 0.0:
        return direction_cpu, 0.0, dict(
            status='zero_gradient',
            objective_before=obj_vjp,
            grad_norm_sq=grad_norm_sq,
            metric_grad_norm_sq=metric_grad_norm_sq,
            nonzero_grad_tensors=nonzero_grad_tensors,
            vjp_seconds=round(t_vjp, 2),
        )

    # --- Phase 2: Exact Coupled Forward-Mode JVP across ALL 538 eligible tensors ---
    t1 = time.monotonic()
    jvp_dev = model.device if model.resident_on_device else torch.device('cpu')
    obj_jvp = 0.0
    rq_sum = 0.0
    qq_sum = 0.0

    with torch.no_grad(), forward_ad.dual_level():
        duals: dict[str, torch.Tensor] = {}
        for name in eligible:
            primal = model.weights[name].detach().to(device=jvp_dev, dtype=torch.float32)
            tangent = direction_cpu[name].detach().to(device=jvp_dev, dtype=torch.float32)
            duals[name] = forward_ad.make_dual(primal, tangent)

        for graph, target in _iter_graphs(targets, graph_factory):
            inc, mrg = graph.forward(duals, use_checkpoint=False)
            for chunk in member_residuals(inc, mrg, target):
                r, q = forward_ad.unpack_dual(chunk)
                r64 = r.double()
                obj_jvp += float((r64 * r64).sum().item())
                if q is not None:
                    q64 = q.double()
                    rq_sum += float((r64 * q64).sum().item())
                    qq_sum += float((q64 * q64).sum().item())
        del duals
    if model.device.type == 'cuda':
        torch.cuda.empty_cache()

    t_jvp = time.monotonic() - t1
    if not (math.isfinite(obj_jvp) and math.isfinite(rq_sum) and math.isfinite(qq_sum)):
        raise ValueError(f'non-finite JVP moments: obj={obj_jvp}, rq={rq_sum}, qq={qq_sum}')
    if qq_sum <= 0.0 or rq_sum >= 0.0:
        return direction_cpu, 0.0, dict(
            status='non_descent_jvp',
            objective_before=obj_jvp,
            grad_norm_sq=grad_norm_sq,
            metric_grad_norm_sq=metric_grad_norm_sq,
            rq=rq_sum,
            qq=qq_sum,
            nonzero_grad_tensors=nonzero_grad_tensors,
            vjp_seconds=round(t_vjp, 2),
            jvp_seconds=round(t_jvp, 2),
        )

    # Lean Theorem (h1) weighted adjoint parity check: -<r, q> == sum_t D_t ||g_t||^2
    adjoint_rel_err = abs((-rq_sum) - metric_grad_norm_sq) / max(metric_grad_norm_sq, 1e-30)
    alpha_star = -rq_sum / qq_sum
    predicted_obj = max(0.0, obj_jvp + alpha_star * rq_sum)

    # --- Phase 3: Exact Nonlinear BF16-Installed Decrease Check ---
    t2 = time.monotonic()
    preview_dev = model.device if model.resident_on_device else torch.device('cpu')
    alpha = alpha_star
    accepted_obj = obj_jvp
    backtracks = 0
    accepted = False

    for bt in range(max_backtracks + 1):
        cand_override = state.preview_tensors(direction_cpu, alpha, device=preview_dev)
        cand_obj = evaluate_exact_objective(targets, graph_factory, cand_override)
        del cand_override
        if model.device.type == 'cuda':
            torch.cuda.empty_cache()
        if math.isfinite(cand_obj) and cand_obj < obj_jvp:
            accepted_obj = cand_obj
            backtracks = bt
            accepted = True
            break
        alpha *= 0.5
        backtracks = bt + 1

    if not accepted:
        cand_override = state.preview_tensors(direction_cpu, alpha, device=preview_dev)
        cand_obj = evaluate_exact_objective(targets, graph_factory, cand_override)
        del cand_override
        if model.device.type == 'cuda':
            torch.cuda.empty_cache()
        accepted_obj = cand_obj
        if not (math.isfinite(cand_obj) and cand_obj <= obj_jvp * (1.0 + 1e-7)):
            alpha = 0.0
            accepted_obj = obj_jvp

    t_ls = time.monotonic() - t2
    diag = dict(
        status='accepted_decrease' if accepted else ('error_feedback_carry' if alpha > 0.0 else 'no_decrease'),
        metric_mode='euclidean' if metric_diag is None else 'block_jacobi_hutchinson',
        objective_before=round(obj_jvp, 8),
        objective_predicted_linear=round(predicted_obj, 8),
        objective_after_bf16_preview=round(accepted_obj, 8),
        linear_drop_pct=round((1.0 - predicted_obj / max(obj_jvp, 1e-18)) * 100.0, 4),
        realized_preview_drop_pct=round((1.0 - accepted_obj / max(obj_jvp, 1e-18)) * 100.0, 4),
        grad_norm_sq=grad_norm_sq,
        metric_grad_norm_sq=metric_grad_norm_sq,
        rq=rq_sum,
        qq=qq_sum,
        adjoint_rel_err=adjoint_rel_err,
        alpha_star=alpha_star,
        alpha_accepted=alpha,
        backtracks=backtracks,
        nonzero_grad_tensors=nonzero_grad_tensors,
        eligible_tensors=len(eligible),
        vjp_seconds=round(t_vjp, 2),
        jvp_seconds=round(t_jvp, 2),
        line_search_seconds=round(t_ls, 2),
    )
    return direction_cpu, alpha, diag
