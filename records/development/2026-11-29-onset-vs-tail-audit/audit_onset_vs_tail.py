#!/usr/bin/env python3
"""Pure-computation Onset-vs-Tail & Weight-Ratio audit on Clean-60-v2 (+ v6 build comparison).

Zero tokens or answer text are read. Splits each wrong trace's active `Emergent` steps
strictly by computational trajectory position relative to its first threshold crossing
`t_onset = min { t : z_emerge(t) > tau_emerge }`:
  - `intact_pre_onset`:  t < t_onset (all steps before first crossing)
  - `pre_onset_5`:       max(0, t_onset - 5) <= t < t_onset
  - `first_crossing_1`:  t == t_onset (exact fork onset step)
  - `onset_window_5`:    active steps with t_onset <= t <= t_onset + 4
  - `mid_window_6_20`:   active steps with t_onset + 5 <= t <= t_onset + 19
  - `tail_gt20`:         active steps with t >= t_onset + 20
  - `all_active`:        all active steps (gamma > 0)

Also measures:
  1. Exact Clean-60-v2 Half-0 `gc_turn`, `sigma_turn`, gated-out matrices (`G <= 2C`),
     `ask_turn_rms` (at step_scale=1.0), and `stay_w_perp / w_perp` ratios across all 69
     non-control matrices, compared side-by-side against `v6` (`build.jsonl`).
  2. Exact `v7` Pass-2 (`pass-2/eval-half0`) onset vs mid vs tail closure on Clean-60-v2.
  3. Onset-only (`onset_window_5`) vs all-active `gc_turn` & signal-to-chance ratio on Clean-60-v2.
  4. Active-W vs matched-C-donor turn cosine similarity across depth bands (`0f-7f`, `8a-14f`,
     `15a-28f`, `29a-34f`) showing where shared-direction cancellation (Run C) acts strongest.

Read-only on `studies/04-round-2-overlap/`. Never touches `reserved-40*`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.io_influence_experiment import load_cohort, split_halves
from pipeline.weight_edit.io_influence_ops import matrices

OUT_DIR = Path(__file__).resolve().parent
V6_BUILD_JSONL = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-localized/build.jsonl'
CLEAN60_ORIG_H0 = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline'
CLEAN60_V7_P2_H0 = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/pass-2/eval-half0'
CLEAN60_DECL = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json'


def _read_turns(base_dir: Path, order: list[tuple[int, int, str]], rows: int, steps_total: int) -> np.ndarray:
    out = np.empty((steps_total, len(order), 1536), dtype=np.float32)
    for pos, layer, kind in order:
        arr = np.fromfile(base_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
        if arr.shape[0] != rows:
            raise ValueError(f'{base_dir}/turn-{kind}-{layer}.f32: rows {arr.shape[0]} != {rows}')
        out[:, pos, :] = arr[:steps_total]
    return out


def _read_single(base_dir: Path, kind: str, layer: int, rows: int, steps_total: int) -> np.ndarray:
    arr = np.fromfile(base_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
    if arr.shape[0] != rows:
        raise ValueError(f'{base_dir}/turn-{kind}-{layer}.f32: rows {arr.shape[0]} != {rows}')
    return arr[:steps_total].astype(np.float64, copy=False)


def _summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return dict(n=0, median=0.0, q1=0.0, q3=0.0, mean=0.0, min=0.0, max=0.0)
    return dict(
        n=int(arr.size),
        median=float(np.median(arr)),
        q1=float(np.percentile(arr, 25)),
        q3=float(np.percentile(arr, 75)),
        mean=float(np.mean(arr)),
        min=float(np.min(arr)),
        max=float(np.max(arr)),
    )


def _build_buckets(
    offsets: list[tuple[int, int]],
    right_mask: np.ndarray,
    gamma: np.ndarray,
    z_emerge: np.ndarray,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    bucket_rows: dict[str, list[int]] = {
        'intact_pre_onset': [],
        'pre_onset_5': [],
        'first_crossing_1': [],
        'onset_window_5': [],
        'mid_window_6_20': [],
        'tail_gt20': [],
        'all_active': [],
        'intact_post_onset': [],
    }
    bucket_wts: dict[str, list[float]] = {k: [] for k in bucket_rows}
    trace_info: list[dict[str, Any]] = []

    def _add(name: str, rows_g: np.ndarray, weights: np.ndarray | None = None) -> None:
        if len(rows_g) == 0:
            return
        if weights is None or float(weights.sum()) <= 0.0:
            w = np.full(len(rows_g), 1.0 / len(rows_g), dtype=np.float64)
        else:
            w = weights / float(weights.sum())
        bucket_rows[name].extend(rows_g.tolist())
        bucket_wts[name].extend(w.tolist())

    for mi, (sm, em) in enumerate(offsets):
        if right_mask[mi]:
            continue
        gw = gamma[sm:em]
        zw = z_emerge[sm:em]
        n_steps = em - sm
        act_loc = np.flatnonzero(gw > 0.0)
        if len(act_loc) == 0:
            trace_info.append(dict(member_idx=mi, steps=n_steps, active_steps=0, t_onset=None))
            continue

        t0 = int(act_loc[0])
        t_peak = int(np.argmax(zw))
        onset_mask = (act_loc >= t0) & (act_loc <= t0 + 4)
        mid_mask = (act_loc >= t0 + 5) & (act_loc <= t0 + 19)
        tail_mask = act_loc >= t0 + 20

        pre_all = np.arange(0, t0, dtype=np.int64)
        pre_5 = np.arange(max(0, t0 - 5), t0, dtype=np.int64)
        intact_post = np.flatnonzero((gw <= 0.0) & (np.arange(n_steps) > t0))

        _add('intact_pre_onset', sm + pre_all)
        _add('pre_onset_5', sm + pre_5)
        _add('first_crossing_1', np.array([sm + t0], dtype=np.int64))
        _add('onset_window_5', sm + act_loc[onset_mask], gw[act_loc[onset_mask]])
        _add('mid_window_6_20', sm + act_loc[mid_mask], gw[act_loc[mid_mask]])
        _add('tail_gt20', sm + act_loc[tail_mask], gw[act_loc[tail_mask]])
        _add('all_active', sm + act_loc, gw[act_loc])
        _add('intact_post_onset', sm + intact_post)

        trace_info.append(
            dict(
                member_idx=mi,
                steps=n_steps,
                active_steps=int(len(act_loc)),
                t_onset=t0,
                t_onset_frac=round(t0 / max(n_steps, 1), 4),
                t_peak=t_peak,
                t_peak_offset=t_peak - t0,
                peak_z=round(float(zw[t_peak]), 4),
                onset_z=round(float(zw[t0]), 4),
                n_onset_5=int(onset_mask.sum()),
                n_mid_6_20=int(mid_mask.sum()),
                n_tail_gt20=int(tail_mask.sum()),
                span_steps=int(act_loc[-1] - t0 + 1),
            )
        )

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k in bucket_rows:
        r = np.asarray(bucket_rows[k], dtype=np.int64)
        w = np.asarray(bucket_wts[k], dtype=np.float64)
        if w.size > 0 and float(w.sum()) > 0.0:
            w = w / float(w.sum())
        out[k] = (r, w)
    return out, trace_info


def _compute_weight_ratio(orig_t: np.ndarray, loc_h0: dict[str, Any], *, max_offset_from_onset: int | None = None) -> dict[str, float]:
    offsets = loc_h0['offsets']
    c_m = loc_h0['c_m']
    w_m = loc_h0['w_m']
    n_c = len(c_m)
    gamma = np.asarray(loc_h0['gamma'], dtype=np.float64)
    donors = np.asarray(loc_h0['donor_global_rows'], dtype=np.int64)

    diffs = []
    act_rows = []
    act_wts = []
    for wi in w_m:
        sw, ew = offsets[wi]
        gw = gamma[sw:ew]
        act_loc = np.flatnonzero(gw > 0.0)
        if len(act_loc) > 0:
            if max_offset_from_onset is not None:
                t0 = int(act_loc[0])
                act_loc = act_loc[act_loc <= t0 + max_offset_from_onset]
            if len(act_loc) == 0:
                continue
            g_sum = float(gw[act_loc].sum())
            wt = gw[act_loc] / g_sum
            rows_g = sw + act_loc
            tw_i = np.sum(wt[:, None] * orig_t[rows_g], axis=0)
            tc_rows = orig_t[donors[rows_g]].mean(axis=1)
            tc_i = np.sum(wt[:, None] * tc_rows, axis=0)
            diffs.append(tc_i - tw_i)
            act_rows.extend(rows_g.tolist())
            act_wts.extend(wt.tolist())

    n_w_act = len(diffs)
    act_rows_arr = np.asarray(act_rows, dtype=np.int64)
    act_wts_arr = np.asarray(act_wts, dtype=np.float64) / float(max(n_w_act, 1))
    act_wts_arr /= float(act_wts_arr.sum())
    t_donors_act = orig_t[donors[act_rows_arr]].mean(axis=1)

    diffs_mat = np.stack(diffs, axis=0)
    mean_diff = diffs_mat.mean(axis=0)
    G_loc = float(np.sum(mean_diff * mean_diff))

    donor_stage = np.empty((n_c, orig_t.shape[1]), dtype=np.float64)
    act_donors = donors[act_rows_arr]
    for j in range(n_c):
        donor_stage[j] = np.sum(act_wts_arr[:, None] * orig_t[act_donors[:, j]], axis=0)

    s_w_sq = float(np.var(diffs_mat, axis=0, ddof=1).sum())
    C_Tc_loc = float(np.var(donor_stage, axis=0, ddof=1).sum() / n_c)
    C_Tw_loc = s_w_sq / n_w_act
    C_loc = C_Tc_loc + C_Tw_loc
    S_loc = s_w_sq + C_Tc_loc
    gc = G_loc / max(C_loc, 1e-18)
    sig = max(0.0, 1.0 - C_loc / max(G_loc, 1e-18)) if G_loc > 2.0 * C_loc else 0.0

    c_ans = np.stack([orig_t[offsets[ci][0]:offsets[ci][1]].mean(axis=0) for ci in c_m], axis=0)
    C_Tc_whole = float(np.var(c_ans, axis=0, ddof=1).sum() / n_c)

    tw_act = orig_t[act_rows_arr]
    tc_act = t_donors_act
    gap_act = tc_act - tw_act
    raw_gap_rms = math.sqrt(max(float(np.sum(act_wts_arr * np.sum(gap_act * gap_act, axis=1))), 0.0))
    delta = sig * gamma[act_rows_arr, None] * gap_act
    ask_rms = math.sqrt(max(float(np.sum(act_wts_arr * np.sum(delta * delta, axis=1))), 0.0))

    # Cosine overlap between active W turn and its matched Stock C donor turn
    wn = np.linalg.norm(tw_act, axis=1)
    cn = np.linalg.norm(tc_act, axis=1)
    cos_wc = float(np.sum(act_wts_arr * (np.sum(tw_act * tc_act, axis=1) / np.maximum(wn * cn, 1e-12))))

    w_perp = (1.0 / max(S_loc, 1e-12)) if sig > 0.0 else 0.0
    stay_w = 1.0 / max(C_loc, 1e-12)
    c_mean_w = 1.0 / max(C_Tc_whole, 1e-12)

    return dict(
        gc_turn=gc,
        sigma_turn=sig,
        active_gated_in=1.0 if sig > 0.0 else 0.0,
        raw_gap_rms=raw_gap_rms,
        ask_turn_rms_ss1=ask_rms,
        cos_w_donor=cos_wc,
        stay_over_active_single=(stay_w / w_perp) if w_perp > 0.0 else float('inf'),
        stay3_plus_cmean_over_active=((3.0 * stay_w + c_mean_w) / w_perp) if w_perp > 0.0 else float('inf'),
        c_mean_over_stay=c_mean_w / stay_w,
        S_loc=S_loc,
        C_loc=C_loc,
    )


def _summarize_weight_ratios(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gated_in = [r for r in rows if r['active_gated_in'] > 0.5]
    gated_out = [r['matrix'] for r in rows if r['active_gated_in'] <= 0.5]
    return dict(
        matrices_total=len(rows),
        matrices_gated_in=len(gated_in),
        matrices_gated_out=gated_out,
        gc_turn=_summary([r['gc_turn'] for r in rows]),
        sigma_turn=_summary([r['sigma_turn'] for r in rows]),
        raw_gap_rms=_summary([r['raw_gap_rms'] for r in rows]),
        ask_turn_rms_ss1=_summary([r['ask_turn_rms_ss1'] for r in rows]),
        cos_w_donor=_summary([r['cos_w_donor'] for r in rows]),
        stay_over_active_single=_summary([r['stay_over_active_single'] for r in gated_in]),
        stay3_plus_cmean_over_active=_summary([r['stay3_plus_cmean_over_active'] for r in gated_in]),
        c_mean_over_stay=_summary([r['c_mean_over_stay'] for r in rows]),
    )


def _load_v6_build_summary() -> dict[str, Any]:
    rows = [json.loads(line) for line in V6_BUILD_JSONL.read_text().splitlines() if line.strip()]
    non0 = [r for r in rows if int(r['position']) > 0]
    gated_in = [r for r in non0 if float(r['sigma_turn']) > 0.0]
    gated_out = [r['matrix'] for r in non0 if float(r['sigma_turn']) <= 0.0]
    return dict(
        matrices_total=len(non0),
        matrices_gated_in=len(gated_in),
        matrices_gated_out=gated_out,
        gc_turn=_summary([float(r['gc_turn']) for r in non0]),
        sigma_turn=_summary([float(r['sigma_turn']) for r in non0]),
        ask_turn_rms_ss1=_summary([float(r['ask_turn_rms']) for r in non0]),
        dw_over_w_pct=_summary([float(r['dw_over_w_pct']) for r in non0]),
        post_corr_drift_rms=_summary([float(r['post_corr_drift_rms']) for r in non0]),
    )


def main() -> None:
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    t_start = time.monotonic()

    decl = json.loads(CLEAN60_DECL.read_text())
    members, index = load_cohort(decl)
    h0_m, _ = split_halves(members)
    order = list(matrices(index['layers']))
    steps = np.array([m['steps'] for m in h0_m], dtype=np.int64)
    total = int(steps.sum())
    rows = int(total + sum(m['question'] for m in h0_m))
    right = np.array([m['correct'] for m in h0_m], dtype=bool)

    t0 = time.monotonic()
    t_h0 = _read_turns(CLEAN60_ORIG_H0, order, rows, total)
    loc_h0 = core.localize_cohort_steps(t_h0, steps.tolist(), right, device=dev)
    del t_h0
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    loc_sec = time.monotonic() - t0

    buckets_h0, info_h0 = _build_buckets(loc_h0['offsets'], right, loc_h0['gamma'], loc_h0['z_emerge'])
    donors_h0 = np.asarray(loc_h0['donor_global_rows'], dtype=np.int64)
    bnames = list(buckets_h0.keys())

    all_ratio_rows: list[dict[str, Any]] = []
    onset5_ratio_rows: list[dict[str, Any]] = []
    v7_p2_store: dict[str, dict[str, list[float]]] = {
        b: {k: [] for k in ('gap_rms', 'wrong_proj', 'sq_closed_pct', 'corr_proj', 'net_sep_closed', 'step_rms_move')}
        for b in bnames
    }
    depth_cos: dict[str, list[float]] = {'early_0f_7f': [], 'spill_8a_14f': [], 'mid_15a_28f': [], 'late_29a_34f': []}
    depth_gc: dict[str, list[float]] = {k: [] for k in depth_cos}
    depth_ask: dict[str, list[float]] = {k: [] for k in depth_cos}

    for pos, layer, kind in order:
        if pos == 0:
            continue
        mat = f'{layer}{"a" if kind == "attention" else "f"}'
        oh0 = _read_single(CLEAN60_ORIG_H0, kind, layer, rows, total)
        eh0 = _read_single(CLEAN60_V7_P2_H0, kind, layer, rows, total)

        r_all = _compute_weight_ratio(oh0, loc_h0)
        r_all['matrix'] = mat
        all_ratio_rows.append(r_all)

        r_on = _compute_weight_ratio(oh0, loc_h0, max_offset_from_onset=4)
        r_on['matrix'] = mat
        onset5_ratio_rows.append(r_on)

        bkey = (
            'early_0f_7f' if layer <= 7
            else ('spill_8a_14f' if layer <= 14 else ('mid_15a_28f' if layer <= 28 else 'late_29a_34f'))
        )
        depth_cos[bkey].append(r_all['cos_w_donor'])
        depth_gc[bkey].append(r_all['gc_turn'])
        depth_ask[bkey].append(r_all['ask_turn_rms_ss1'])

        for b in bnames:
            brows, bwts = buckets_h0[b]
            if len(brows) == 0:
                continue
            tw_o = oh0[brows]
            tw_e = eh0[brows]
            d_idx = donors_h0[brows]
            n_c_loc = d_idx.shape[1]
            tc_o = np.zeros_like(tw_o)
            tc_e = np.zeros_like(tw_e)
            for j_c in range(n_c_loc):
                dj = d_idx[:, j_c]
                tc_o += oh0[dj]
                tc_e += eh0[dj]
            tc_o /= float(n_c_loc)
            tc_e /= float(n_c_loc)

            gap = tc_o - tw_o
            dw = tw_e - tw_o
            dc = tc_e - tc_o
            rem = tw_e - tc_o

            gap_sq = float(np.sum(bwts * np.sum(gap * gap, axis=1)))
            move_sq = float(np.sum(bwts * np.sum(dw * dw, axis=1)))
            rem_sq = float(np.sum(bwts * np.sum(rem * rem, axis=1)))

            v7_p2_store[b]['gap_rms'].append(math.sqrt(max(gap_sq, 0.0)))
            v7_p2_store[b]['step_rms_move'].append(math.sqrt(max(move_sq, 0.0)))
            if gap_sq > 1e-18:
                w_proj = float(np.sum(bwts * np.sum(dw * gap, axis=1))) / gap_sq
                c_proj = 1.0 + float(np.sum(bwts * np.sum(dc * gap, axis=1))) / gap_sq
                v7_p2_store[b]['wrong_proj'].append(w_proj)
                v7_p2_store[b]['sq_closed_pct'].append((1.0 - rem_sq / gap_sq) * 100.0)
                v7_p2_store[b]['corr_proj'].append(c_proj)
                v7_p2_store[b]['net_sep_closed'].append(w_proj - (c_proj - 1.0))

    v6_sum = _load_v6_build_summary()
    c60_all_sum = _summarize_weight_ratios(all_ratio_rows)
    c60_on5_sum = _summarize_weight_ratios(onset5_ratio_rows)

    report = dict(
        format='onset-vs-tail-pure-computation-audit/2',
        device=str(dev),
        localization_seconds=round(loc_sec, 2),
        elapsed_seconds=round(time.monotonic() - t_start, 2),
        tau_emerge_clean60_h0=float(loc_h0['tau_emerge']),
        v6_old60_build_summary=v6_sum,
        clean60_v2_all_active_weight_ratios=c60_all_sum,
        clean60_v2_onset5_weight_ratios=c60_on5_sum,
        clean60_v2_depth_profile={
            bk: dict(
                cos_w_donor_med=_summary(depth_cos[bk])['median'],
                gc_turn_med=_summary(depth_gc[bk])['median'],
                ask_ss1_med=_summary(depth_ask[bk])['median'],
            )
            for bk in depth_cos
        },
        clean60_v2_half0_trace_info=info_h0,
        clean60_v2_v7_pass2_buckets={
            b: dict(
                steps=int(len(buckets_h0[b][0])),
                metrics={m: _summary(vals) for m, vals in v7_p2_store[b].items()},
            )
            for b in bnames
        },
    )
    out_path = OUT_DIR / 'onset-vs-tail-report.json'
    out_path.write_text(json.dumps(report, indent=1) + '\n')

    # Print crisp terminal tables
    tot_act = len(buckets_h0['all_active'][0])
    n_on5 = len(buckets_h0['onset_window_5'][0])
    n_mid = len(buckets_h0['mid_window_6_20'][0])
    n_tail = len(buckets_h0['tail_gt20'][0])
    print(f'=== CLEAN-60-V2 HALF-0 ACTIVE STEP COMPOSITION (total={tot_act}, 15 wrong traces, zero tokens) ===')
    print(f'  onset [0..+4]:   {n_on5:4d} ({n_on5/max(tot_act,1)*100:5.1f}%)')
    print(f'  mid   [+5..+19]: {n_mid:4d} ({n_mid/max(tot_act,1)*100:5.1f}%)')
    print(f'  tail  [>=+20]:   {n_tail:4d} ({n_tail/max(tot_act,1)*100:5.1f}%)')
    onset_fracs = [t['t_onset_frac'] for t in info_h0 if t.get('t_onset') is not None]
    peak_offs = [t['t_peak_offset'] for t in info_h0 if t.get('t_onset') is not None]
    spans = [t['span_steps'] for t in info_h0 if t.get('t_onset') is not None]
    print(
        f'  t_onset_frac median={np.median(onset_fracs):.3f} (range {min(onset_fracs):.3f}..{max(onset_fracs):.3f}), '
        f'peak_offset median={np.median(peak_offs):.1f} steps, span median={np.median(spans):.1f} steps'
    )

    print('\n=== WEIGHT RATIOS & GATING AT STEP_SCALE=1.0 (OLD-60 v6 vs CLEAN-60-V2 ALL vs ONSET-5) ===')
    print(
        f"Old-60 (v6)     | gated_in={v6_sum['matrices_gated_in']:2d}/69 | gc={v6_sum['gc_turn']['median']:5.2f} "
        f"| sigma={v6_sum['sigma_turn']['median']:.3f} | ask_ss1={v6_sum['ask_turn_rms_ss1']['median']:.4f} | dW/W={v6_sum['dw_over_w_pct']['median']:.3f}%"
    )
    for lbl, wr in (('Clean-60 (all)', c60_all_sum), ('Clean-60 (on5)', c60_on5_sum)):
        print(
            f"{lbl:15s} | gated_in={wr['matrices_gated_in']:2d}/69 | gc={wr['gc_turn']['median']:5.2f} "
            f"| sigma={wr['sigma_turn']['median']:.3f} | ask_ss1={wr['ask_turn_rms_ss1']['median']:.4f} "
            f"| stay/act={wr['stay_over_active_single']['median']:5.1f}x | (3*stay+cm)/act={wr['stay3_plus_cmean_over_active']['median']:5.1f}x "
            f"| cos(W,C)={wr['cos_w_donor']['median']:.3f}"
        )
        if wr['matrices_gated_out']:
            print(f"  gated_out ({len(wr['matrices_gated_out'])}): {', '.join(wr['matrices_gated_out'])}")

    print('\n=== CLEAN-60-V2 DEPTH PROFILE (cos(W_act, C_donor) & gc_turn & ask_ss1) ===')
    for bk, d in report['clean60_v2_depth_profile'].items():
        print(f"  {bk:14s} | cos(W,C)={d['cos_w_donor_med']:.4f} | gc={d['gc_turn_med']:5.2f} | ask_ss1={d['ask_ss1_med']:.4f}")

    print('\n=== CLEAN-60-V2 v7 PASS-2 BUCKET CLOSURE (69 MATRICES MEDIAN) ===')
    for b, d in report['clean60_v2_v7_pass2_buckets'].items():
        m = d['metrics']
        print(
            f"{b:18s} | steps={d['steps']:4d} | gap={m['gap_rms']['median']:.4f} "
            f"| proj={m['wrong_proj']['median']*100:+6.1f}% | sq_closed={m['sq_closed_pct']['median']:+6.1f}% "
            f"| net_sep={m['net_sep_closed']['median']*100:+6.1f}% | move_rms={m['step_rms_move']['median']:.4f}"
        )
    print(f'\nWrote {out_path} in {report["elapsed_seconds"]}s')


if __name__ == '__main__':
    main()
