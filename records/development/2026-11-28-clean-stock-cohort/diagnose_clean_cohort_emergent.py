"""Capture identical-token Stock 70-matrix traces on the eye-audited `Clean-60` cohort
(`30` every-piece-clean `C_clean` + `30` matched greedy `W_clean`, alternating `Half 0 = 15C+15W`
and `Half 1 = 15C+15W`) and run the exact `io-influence-path/6` `Emergent` localization +
`0a` word-predictability + `S_loc` donor-variance diagnostic vs Old `Cohort-60`.

Zero disk bloat: raw `stream.f32` and `turns.npy` are cleaned up after extraction so
free disk stays > 100 GiB. Only compact metadata, exact `observe-stream` token IDs, and
diagnostic metrics are retained.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.acquisition.export_stream_traces import export_case
from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.a2 import save

OUT = Path(__file__).resolve().parent
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
M70_LIST = [3 * L + o for L in range(35) for o in (0, 1)]
MATRIX_NAMES = [f'{L}{"a" if o == 0 else "f"}' for L in range(35) for o in (0, 1)]


def now_ct() -> str:
    return datetime.now(ZoneInfo('America/Chicago')).isoformat()


def _wrong_coef_ols(y: np.ndarray, p0: np.ndarray, wrong: np.ndarray) -> float:
    x = np.column_stack([np.ones(len(y)), p0, wrong.astype(np.float64)])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(beta[2])


def _auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def capture_stock_turns_70(cohort: list[dict]) -> tuple[np.ndarray, list[int], list[dict]]:
    """Run Stock `observe-stream ... capture residual` in 10-case batches on GPU 0 using
    exact `teacher_tokens` (when present) or `teacher_text = content + '<turn|>'`.
    Returns `(turns_70 [N_steps, 70, 1536] float32, step_counts, token_records)`.
    """
    tmp_root = OUT / '_tmp_trace_capture'
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True)

    observer = RECORDERS / 'observe-stream'
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', GGML_CUDA_DISABLE_FUSION='1')
    read_through(ORIGINAL_MODEL)

    all_turns: list[np.ndarray] = []
    step_counts: list[int] = []
    token_records: list[dict] = []
    t_all = time.monotonic()

    try:
        for off in range(0, len(cohort), 10):
            batch = cohort[off:off + 10]
            b_idx = off // 10 + 1
            raw_dir = tmp_root / f'raw-b{b_idx:02d}'
            exp_dir = tmp_root / f'exp-b{b_idx:02d}'
            cases_path = tmp_root / f'cases-b{b_idx:02d}.json'
            payload = []
            for m in batch:
                entry = dict(id=m['id'], prompt=m['prompt'])
                if m.get('recorded_tokens'):
                    entry['teacher_tokens'] = [int(t) for t in m['recorded_tokens']]
                else:
                    txt = m['content']
                    if not txt.endswith('<turn|>'):
                        txt = txt + '<turn|>'
                    entry['teacher_text'] = txt
                payload.append(entry)
            cases_path.write_text(json.dumps(payload) + '\n')

            cmd = [str(observer), str(ORIGINAL_MODEL), str(raw_dir), str(cases_path), str(BACKENDS), 'capture', 'residual', 'stream']
            lock_path = Path(f'/run/user/{os.getuid()}/gpu0.lock')
            with lock_path.open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                t0 = time.monotonic()
                with (tmp_root / f'b{b_idx:02d}.out').open('w') as so, (tmp_root / f'b{b_idx:02d}.err').open('w') as se:
                    subprocess.run(cmd, env=env, stdout=so, stderr=se, check=True)
                secs = round(time.monotonic() - t0, 1)

            for m in batch:
                c_raw = raw_dir / m['id']
                c_exp = exp_dir / m['id']
                export_case(c_raw, c_exp)
                res = json.loads((c_raw / 'result.json').read_text())
                case_j = json.loads((c_raw / 'case.json').read_text())
                T_all = np.load(c_exp / 'turns.npy')  # [steps, 105, 1536]
                T_70 = np.ascontiguousarray(T_all[:, M70_LIST, :], dtype=np.float32)
                n_s = int(T_70.shape[0])
                rec_toks = [int(s['selected']) for s in res['steps']]
                prompt_toks = [int(t) for t in case_j['tokens']]
                if len(rec_toks) != n_s:
                    raise RuntimeError(f"{m['id']}: steps {n_s} != recorded_tokens {len(rec_toks)}")
                if len(prompt_toks) != int(res['prompt_tokens']):
                    raise RuntimeError(f"{m['id']}: case tokens {len(prompt_toks)} != prompt_tokens {res['prompt_tokens']}")
                all_turns.append(T_70)
                step_counts.append(n_s)
                token_records.append(dict(
                    id=m['id'],
                    correct=bool(m['correct']),
                    half=int(m['half']),
                    layout=m.get('layout'),
                    prompt_tokens=int(res['prompt_tokens']),
                    question_positions=len(prompt_toks) - 1,
                    tokens=prompt_toks,
                    steps=n_s,
                    recorded_tokens=rec_toks,
                    teacher_completed=bool(res.get('teacher_completed', True)),
                ))
                del T_all
            shutil.rmtree(raw_dir, ignore_errors=True)
            shutil.rmtree(exp_dir, ignore_errors=True)
            print(f'  [CAPTURE batch {b_idx}/6] {secs:.1f}s (cum {len(step_counts)}/{len(cohort)} traces)', flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    turns_cat = np.concatenate(all_turns, axis=0)
    print(f'[CAPTURE COMPLETE] shape={turns_cat.shape} ({turns_cat.nbytes / 1e9:.2f} GB) in {time.monotonic() - t_all:.1f}s', flush=True)
    return turns_cat, step_counts, token_records


def compute_word_share_metrics(
    turns_h0: np.ndarray,
    steps_h0: list[int],
    corr_h0: np.ndarray,
    turns_h1: np.ndarray,
    steps_h1: list[int],
    corr_h1: np.ndarray,
) -> dict:
    """Compute exact `gap_share_beyond_words` (same OLS formula as `io_influence_experiment.py`)
    on both Half 0 (in-sample axis) and Half 1 (using Half-0 axis, zero Half-1 leakage).
    """
    def _member_means(turns: np.ndarray, counts: list[int]) -> np.ndarray:
        out = np.empty((len(counts), turns.shape[1], turns.shape[2]), dtype=np.float64)
        cur = 0
        for i, s in enumerate(counts):
            out[i] = turns[cur:cur + s].astype(np.float64).mean(axis=0)
            cur += s
        return out

    m0 = _member_means(turns_h0, steps_h0)  # [30, 70, 1536]
    m1 = _member_means(turns_h1, steps_h1)  # [30, 70, 1536]

    out = {}
    for h_name, mh, ch in (('half0', m0, corr_h0), ('half1', m1, corr_h1)):
        wrong_h = ~ch
        # Fit axis strictly on Half 0 (matches `io_influence_experiment.py`)
        shares, seps, p0_vec = [], [], None
        for k in range(70):
            w_bar = m0[~corr_h0, k, :].mean(axis=0)
            c_bar = m0[corr_h0, k, :].mean(axis=0)
            g = c_bar - w_bar
            gg = float(g @ g)
            pos = (mh[:, k, :] - w_bar) @ g / max(gg, 1e-18)
            sep = float(pos[ch].mean() - pos[wrong_h].mean())
            if k == 0:
                p0_vec = pos.copy()
            else:
                seps.append(sep)
                if abs(sep) > 1e-12:
                    shares.append(float(_wrong_coef_ols(pos, p0_vec, wrong_h) / (-sep)))
        out[h_name] = dict(
            gap_share_beyond_words_median=float(np.median(shares)),
            gap_share_beyond_words_q1=float(np.percentile(shares, 25)),
            gap_share_beyond_words_q3=float(np.percentile(shares, 75)),
            original_separation_median=float(np.median(seps)),
            original_separation_q1=float(np.percentile(seps, 25)),
            original_separation_q3=float(np.percentile(seps, 75)),
        )
    return out


def compute_localized_donor_stats(
    turns_h0: np.ndarray,
    loc_h0: dict,
    turns_h1: np.ndarray,
    ext_h1: dict,
    corr_h1: np.ndarray,
) -> dict:
    """Measure per-matrix localized donor variance `S_loc` (`C_{C,loc}`) and donor-matched
    active `W -> C` gap norm & SNR across matrices `1..69` on Half 0 and unseen Half 1.
    """
    h0_off = loc_h0['offsets']
    h1_off = ext_h1['eval_offsets']
    w_m0 = loc_h0['w_m']
    w_m1 = [i for i in range(len(corr_h1)) if not corr_h1[i]]

    # Active wrong steps in Half 0 and Half 1
    act0 = np.flatnonzero(loc_h0['gamma'] > 0.0)
    h1_w_mask = np.zeros(turns_h1.shape[0], dtype=bool)
    for wi in w_m1:
        s, e = h1_off[wi]
        h1_w_mask[s:e] = True
    act1 = np.flatnonzero((ext_h1['gamma_all'] > 0.0) & h1_w_mask)

    drows0 = loc_h0['donor_global_rows'][act0]  # [n_act0, n_C]
    drows1 = ext_h1['donor_fit_rows'][act1]     # [n_act1, n_C]

    sloc0_list, gap0_list, snr0_list = [], [], []
    sloc1_list, gap1_list, snr1_list = [], [], []
    for k in range(1, 70):
        tk0 = turns_h0[:, k, :].astype(np.float64)
        tk1 = turns_h1[:, k, :].astype(np.float64)
        if len(act0) > 0:
            don0 = tk0[drows0]  # [n_act0, n_C, D]
            mu0 = don0.mean(axis=1)  # [n_act0, D]
            var0 = ((don0 - mu0[:, None, :]) ** 2).sum(axis=2).mean(axis=1)  # per-step trace variance
            diff0 = ((mu0 - tk0[act0]) ** 2).sum(axis=1)
            sloc0_list.append(float(var0.mean()))
            gap0_list.append(float(diff0.mean()))
            snr0_list.append(float(diff0.mean() / max(var0.mean(), 1e-18)))
        if len(act1) > 0:
            don1 = tk0[drows1]
            mu1 = don1.mean(axis=1)
            var1 = ((don1 - mu1[:, None, :]) ** 2).sum(axis=2).mean(axis=1)
            diff1 = ((mu1 - tk1[act1]) ** 2).sum(axis=1)
            sloc1_list.append(float(var1.mean()))
            gap1_list.append(float(diff1.mean()))
            snr1_list.append(float(diff1.mean() / max(var1.mean(), 1e-18)))

    return dict(
        half0=dict(
            active_w_steps=int(len(act0)),
            s_loc_median=float(np.median(sloc0_list)) if sloc0_list else None,
            gap_sq_median=float(np.median(gap0_list)) if gap0_list else None,
            donor_snr_median=float(np.median(snr0_list)) if snr0_list else None,
        ),
        half1=dict(
            active_w_steps=int(len(act1)),
            s_loc_median=float(np.median(sloc1_list)) if sloc1_list else None,
            gap_sq_median=float(np.median(gap1_list)) if gap1_list else None,
            donor_snr_median=float(np.median(snr1_list)) if snr1_list else None,
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', default='clean-60-cohort.json')
    ap.add_argument('--tokens-out', default='clean-60-observe-tokens.json')
    ap.add_argument('--diag-out', default='clean-60-emergent-diagnostic.json')
    args = ap.parse_args()

    cohort_path = OUT / args.cohort
    cohort = json.loads(cohort_path.read_text())
    if len(cohort) != 60:
        raise ValueError(f'Expected 60 cohort entries, got {len(cohort)}')

    print(f'=== Capturing 70-matrix identical-token Stock traces on {args.cohort} ({len(cohort)} answers) ===', flush=True)
    turns_all, steps_all, tok_recs = capture_stock_turns_70(cohort)
    save(OUT / args.tokens_out, tok_recs)

    # Split into Half 0 (30: 15C + 15W) and Half 1 (30: 15C + 15W)
    offsets = []
    cur = 0
    for s in steps_all:
        offsets.append((cur, cur + s))
        cur += s
    h0_idx = [i for i, m in enumerate(cohort) if int(m['half']) == 0]
    h1_idx = [i for i, m in enumerate(cohort) if int(m['half']) == 1]
    assert len(h0_idx) == 30 and len(h1_idx) == 30

    turns_h0 = np.concatenate([turns_all[offsets[i][0]:offsets[i][1]] for i in h0_idx], axis=0)
    turns_h1 = np.concatenate([turns_all[offsets[i][0]:offsets[i][1]] for i in h1_idx], axis=0)
    steps_h0 = [steps_all[i] for i in h0_idx]
    steps_h1 = [steps_all[i] for i in h1_idx]
    corr_h0 = np.array([bool(cohort[i]['correct']) for i in h0_idx], dtype=bool)
    corr_h1 = np.array([bool(cohort[i]['correct']) for i in h1_idx], dtype=bool)
    del turns_all

    print('=== Running io-influence-path/6 Emergent localization (Half 0 fit -> unseen Half 1 score) ===', flush=True)
    t0 = time.monotonic()
    ext_h1 = core.score_external_steps_with_localizer(
        turns_h0, steps_h0, corr_h0, turns_h1, steps_h1, device=DEVICE,
    )
    loc_h0 = ext_h1['fit_loc']
    loc_secs = round(time.monotonic() - t0, 2)

    tau = float(loc_h0['tau_emerge'])
    c_emerge = float(loc_h0['C_emerge'])

    def _peak_report(z_arr: np.ndarray, offs: list[tuple[int, int]], c_mask: np.ndarray, ids: list[str]) -> dict:
        c_peaks, w_peaks, per_member = [], [], []
        for idx, (s, e) in enumerate(offs):
            z_sub = z_arr[s:e]
            pk = float(np.maximum(0.0, z_sub).max())
            n_act = int((z_sub > tau).sum())
            (c_peaks if c_mask[idx] else w_peaks).append(pk)
            per_member.append(dict(
                id=ids[idx], correct=bool(c_mask[idx]), steps=int(e - s),
                peak_z_emerge=round(pk, 5), active_steps=n_act, above_tau=bool(pk > tau),
            ))
        c_p = np.array(c_peaks)
        w_p = np.array(w_peaks)
        return dict(
            auroc=round(_auroc(w_p, c_p), 5),
            w_detected=int((w_p > tau).sum()),
            w_total=int(len(w_p)),
            c_false_alarms=int((c_p > tau).sum()),
            c_total=int(len(c_p)),
            w_peak_median=round(float(np.median(w_p)), 5),
            w_peak_mean=round(float(np.mean(w_p)), 5),
            c_peak_median=round(float(np.median(c_p)), 5),
            c_peak_mean=round(float(np.mean(c_p)), 5),
            w_active_steps=int(sum(r['active_steps'] for r in per_member if not r['correct'])),
            w_total_steps=int(sum(r['steps'] for r in per_member if not r['correct'])),
            c_active_steps=int(sum(r['active_steps'] for r in per_member if r['correct'])),
            c_total_steps=int(sum(r['steps'] for r in per_member if r['correct'])),
            members=per_member,
        )

    h0_rep = _peak_report(loc_h0['z_emerge'], loc_h0['offsets'], corr_h0, [cohort[i]['id'] for i in h0_idx])
    h1_rep = _peak_report(ext_h1['z_emerge'], ext_h1['eval_offsets'], corr_h1, [cohort[i]['id'] for i in h1_idx])

    top10 = [
        dict(
            position=int(k), matrix=MATRIX_NAMES[k],
            snr_sq=round(float(loc_h0['w_k'][k]), 4),
            weight=round(float(loc_h0['w_norm'][k]), 5),
        )
        for k in np.argsort(-loc_h0['w_k'])[:10].tolist() if k > 0
    ]

    word_share = compute_word_share_metrics(turns_h0, steps_h0, corr_h0, turns_h1, steps_h1, corr_h1)
    donor_stats = compute_localized_donor_stats(turns_h0, loc_h0, turns_h1, ext_h1, corr_h1)

    # Load Old Cohort-60 baseline numbers from committed records for exact comparison
    old_loc = json.loads((ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-localized/result.json').read_text())
    old_base = json.loads((ROOT / 'records/development/2026-11-28-localized-identical-tokens-baseline/iter3-baseline.json').read_text())

    report = dict(
        completed_at=now_ct(),
        localization_seconds=loc_secs,
        clean60=dict(
            tau_emerge=round(tau, 6),
            C_emerge=round(c_emerge, 6),
            half0_peaks=h0_rep,
            unseen_half1_peaks=h1_rep,
            top10_snr_merges=top10,
            word_share=word_share,
            donor_stats=donor_stats,
        ),
        old_cohort60_reference=dict(
            source_localized='studies/04-round-2-overlap/runs/io-influence-path-localized/result.json',
            source_baseline='records/development/2026-11-28-localized-identical-tokens-baseline/iter3-baseline.json',
            half0_gap_share_beyond_words_median=old_loc['identical_tokens_evaluation']['summary_matrices_1_69']['half0']['gap_share_beyond_words']['median'],
            half1_gap_share_beyond_words_median=old_loc['identical_tokens_evaluation']['summary_matrices_1_69']['half1']['gap_share_beyond_words']['median'],
            old_stock_half0_localization=old_base.get('stock_half0_localization', {}),
        ),
    )
    save(OUT / args.diag_out, report)
    print(f'\n=== {args.cohort} EMERGENT DIAGNOSTIC COMPLETE ===')
    print(json.dumps({
        'tau_emerge': report['clean60']['tau_emerge'],
        'C_emerge': report['clean60']['C_emerge'],
        'half0': {k: v for k, v in h0_rep.items() if k != 'members'},
        'unseen_half1': {k: v for k, v in h1_rep.items() if k != 'members'},
        'word_share': word_share,
        'donor_stats': donor_stats,
        'top5_merges': top10[:5],
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
