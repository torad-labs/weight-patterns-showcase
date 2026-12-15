#!/usr/bin/env python3
"""Read-only replay of the trace stop-signal evaluator on SAVED Clean-60-v2 Half-0 traces.

What it does (nothing is trained, edited, uploaded or sent anywhere):
  1. Binds identities: source files of the evaluator (sha256 + git state), cohort/token files, the Stock
     Half-0 baseline (all 140 .f32 verified against the frozen manifest by the project's own verifier) and
     the edited Half-0 trace directory (sha256 of every file).
  2. Reproduces the canonical FIT-ONLY localizer exactly as `build_iterative_localized_passes` does it:
     `core.localize_cohort_steps(stock_half0_turns, fit_counts, correct_fit)` on Stock Half 0 only
     (15 right + 15 wrong fitting answers; zero Half-1 rows, zero edited rows, zero labels beyond the
     cohort's own right/wrong flag, zero tokens or answer text).
  3. Calls the CURRENT `_evaluate_localized_half0_dirs` (Stock vs Stock for step 0, Stock vs edited for
     the step) and `evaluate_wrong_to_correct_trace_stop_signal`, the same way `iterative` Pass 1 does it
     (initial = best = Stock distance, zero prior non-improving steps).
  4. Writes the full returned dictionaries and decision to the result JSON.

Usage (read-only on studies/):
  python3 -I replay_saved_half0.py --label run-a|v7-pass2 --out <result.json>
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.weight_edit import io_influence_experiment as exp  # noqa: E402
from pipeline.weight_edit import io_influence_path as core  # noqa: E402
from pipeline.weight_edit.io_influence_ops import matrices  # noqa: E402

RUNS = ROOT / 'studies/04-round-2-overlap/runs'
STOCK_H0 = RUNS / 'io-influence-path-clean60-multipass/baseline'
STOCK_BG = RUNS / 'io-influence-path-clean60-multipass/baseline-bg'
MANIFEST = ROOT / 'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-half0-baseline-sha256.json'

# Each replay target: declaration (cohort + flags), edited Half-0 dir, optional edited background dir, edit.json.
TARGETS = {
    'run-a': dict(
        declaration=RUNS / 'io-influence-path-clean60-v6/declaration.json',
        edited_h0=RUNS / 'io-influence-path-clean60-v6/identical-tokens/edited/half0',
        edited_bg=None,
        edit_json=RUNS / 'io-influence-path-clean60-v6/edit.json',
    ),
    'v7-pass2': dict(
        declaration=RUNS / 'io-influence-path-clean60-multipass/declaration.json',
        edited_h0=RUNS / 'io-influence-path-clean60-multipass/pass-2/eval-half0',
        edited_bg=RUNS / 'io-influence-path-clean60-multipass/pass-2/eval-bg',
        edit_json=RUNS / 'io-influence-path-clean60-multipass/pass-2/edit.json',
    ),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as fh:
        while True:
            b = fh.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dir_digest(d: Path) -> dict:
    files = sorted(p for p in d.iterdir() if p.is_file())
    with ThreadPoolExecutor(max_workers=8) as ex:
        shas = list(ex.map(sha256_file, files))
    agg = hashlib.sha256(''.join(f'{p.name}:{s}\n' for p, s in zip(files, shas)).encode()).hexdigest()
    return dict(dir=str(d.relative_to(ROOT)), files=len(files), files_digest_sha256=agg)


def git(*a: str) -> str:
    return subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def source_identity() -> dict:
    out = dict(git_head=git('rev-parse', 'HEAD'), files={})
    for rel in (
        'code/signal-trace/pipeline/weight_edit/io_influence_experiment.py',
        'code/signal-trace/pipeline/weight_edit/io_influence_path.py',
    ):
        p = ROOT / rel
        out['files'][rel] = dict(
            sha256=sha256_file(p),
            git_blob_at_head=git('rev-parse', f'HEAD:{rel}'),
            working_tree_differs_from_head=bool(git('diff', '--stat', '--', rel)),
        )
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def summarize_profile(path: Path) -> dict:
    """Per-group preservation and per-answer resolution, read back from the saved path profile."""
    doc = json.loads(path.read_text())
    mats = [m for m in doc['matrices'] if m['position'] > 0]
    fail = {}
    for m in mats:
        for g, v in m['protected_group_preservation'].items():
            fail.setdefault(g, 0)
            fail[g] += 0 if v['preserved'] else 1
    clean_fail = sum(1 for m in mats if not all(a['preserved'] for a in m['correct_answer_preservation']))
    diverging = [m for m in mats if m['block_has_significant_wrong_correct_divergence']]
    n_wrong = len(mats[0]['wrong_answer_resolution'])
    per_answer = []
    for i in range(n_wrong):
        a0 = mats[0]['wrong_answer_resolution'][i]
        res_blocks = sum(1 for m in diverging if m['wrong_answer_resolution'][i]['resolved'])
        per_answer.append(dict(answer_index=a0['answer_index'], active_steps=a0['active_steps'],
                               resolved_diverging_blocks=res_blocks))
    return dict(
        format=doc['format'], blocks=len(mats), diverging_blocks=len(diverging),
        blocks_with_protected_traces_preserved=sum(1 for m in mats if m['protected_traces_preserved']),
        blocks_failing_per_protected_group=fail,
        blocks_with_any_correct_answer_outside_budget=clean_fail,
        blocks_inside_correct_resolution_all_supported_answers=sum(1 for m in mats if m['inside_correct_trace_resolution']),
        wrong_answers_total=n_wrong,
        wrong_answers_with_support=sum(1 for a in per_answer if a['active_steps'] > 0),
        wrong_answers_resolved_in_every_diverging_block=sum(1 for a in per_answer if diverging and a['resolved_diverging_blocks'] == len(diverging)),
        wrong_answers_resolved_in_any_diverging_block=sum(1 for a in per_answer if a['resolved_diverging_blocks'] > 0),
        per_wrong_answer=per_answer,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True, choices=sorted(TARGETS))
    ap.add_argument('--out', required=True)
    ap.add_argument('--profile', default=None, help='path for the edited-trace path profile (save_profile_path)')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    t0 = time.monotonic()
    tg = TARGETS[args.label]
    decl = json.loads(tg['declaration'].read_text())
    rule = decl['rule']
    edit = json.loads(tg['edit_json'].read_text())

    members, index = exp.load_cohort(decl)
    fit_members, _unseen = exp.split_halves(members)  # Half 1 is never read below.
    bg_members = exp.load_background_anchor(decl) if args.label == 'v7-pass2' else []
    order = list(matrices(index['layers']))
    correct_fit = np.array([m['correct'] for m in fit_members], dtype=bool)
    fit_counts = [int(m['steps']) for m in fit_members]
    steps_total = sum(fit_counts)
    q_total = sum(int(m['question']) for m in fit_members)

    identity = dict(
        label=args.label,
        source=source_identity(),
        declaration=dict(path=str(tg['declaration'].relative_to(ROOT)), sha256=sha256_file(tg['declaration'])),
        cohort_source=dict(path=rule['cohort_source'], sha256=sha256_file(ROOT / rule['cohort_source'])),
        cohort_tokens_source=dict(path=rule['cohort_tokens_source'], sha256=sha256_file(ROOT / rule['cohort_tokens_source'])),
        edit_json=dict(path=str(tg['edit_json'].relative_to(ROOT)), sha256=sha256_file(tg['edit_json']),
                       edited_model_sha256=edit['model_sha256'], matrices_written=edit['matrices_written'],
                       total_changed_values=edit['total_changed_values']),
    )
    stock_integrity = exp._verify_baseline_dir_integrity(
        STOCK_H0, fit_members, order,
        expected_model_sha256=decl['model_sha256'], manifest_path=MANIFEST, require_manifest=True,
    )
    identity['stock_half0_baseline'] = stock_integrity
    identity['edited_half0'] = dir_digest(tg['edited_h0'])
    stock_bg_dir = edited_bg_dir = None
    if bg_members:
        stock_bg_dir, edited_bg_dir = STOCK_BG, tg['edited_bg']
        identity['stock_background'] = dir_digest(STOCK_BG)
        identity['edited_background'] = dir_digest(tg['edited_bg'])
    t_ident = time.monotonic() - t0

    # Fit-only canonical localizer: Stock Half-0 turns only, exactly as build_iterative_localized_passes does.
    t1 = time.monotonic()
    t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = exp._read_turn_prefix(
            STOCK_H0 / f'turn-{kind_i}-{layer_i}.f32', steps_total, expected_total_rows=steps_total + q_total)
    dev = torch.device(args.device)
    loc_full = core.localize_cohort_steps(t_h0, fit_counts, correct_fit, device=dev)
    del t_h0
    off = loc_full['offsets']
    gamma = np.asarray(loc_full['gamma'])
    donors = np.asarray(loc_full['donor_global_rows'])
    loc_ident = dict(
        fit_only=True,
        fitted_on='Stock Half 0 turns (%d answers: %dC + %dW; %d answer steps)' % (
            len(fit_members), int(correct_fit.sum()), int((~correct_fit).sum()), steps_total),
        tau_emerge=float(loc_full['tau_emerge']),
        C_emerge=float(loc_full['C_emerge']),
        active_steps=int((gamma > 0).sum()),
        gamma_sha256=hashlib.sha256(np.ascontiguousarray(gamma).tobytes()).hexdigest(),
        donor_rows_sha256=hashlib.sha256(np.ascontiguousarray(donors).tobytes()).hexdigest(),
        donor_rows_shape=list(donors.shape),
        wrong_answers=[
            dict(id=fit_members[i]['id'], steps=fit_counts[i], active_steps=int((gamma[off[i][0]:off[i][1]] > 0).sum()))
            for i in loc_full['w_m']
        ],
        seconds=round(time.monotonic() - t1, 2),
    )

    flags = dict(
        localized_stay_terms=bool(rule.get('localized_stay_terms', True)),
        localized_unshrunk_donor=bool(rule.get('localized_unshrunk_donor', False)),
        localized_live_differential=bool(rule.get('localized_live_differential', False)),
    )
    t2 = time.monotonic()
    stock_summary = exp._evaluate_localized_half0_dirs(
        STOCK_H0, STOCK_H0, order, steps_total, loc_full,
        stock_bg_dir=stock_bg_dir, cur_bg_dir=stock_bg_dir, **flags)
    edited_summary = exp._evaluate_localized_half0_dirs(
        STOCK_H0, tg['edited_h0'], order, steps_total, loc_full,
        stock_bg_dir=stock_bg_dir, cur_bg_dir=edited_bg_dir,
        save_profile_path=Path(args.profile) if args.profile else None, **flags)
    t_eval = time.monotonic() - t2

    stock_dist = float(stock_summary['mean_distance_to_correct_answer_trace'])
    avail = dict(
        step_trace_summary=edited_summary,
        initial_distance_to_correct_answer_trace=stock_dist,
        best_distance_to_correct_answer_trace=stock_dist,
        consecutive_steps_without_getting_closer=0,
        matrices_written=int(edit['matrices_written']),
        total_changed_values=int(edit['total_changed_values']),
        weights_changed=True,
    )
    # Extra inputs an updated evaluator may take (supplied only if its signature asks for them).
    avail.update(dict(
        loc_full=loc_full, stock_h0_dir=STOCK_H0, cur_h0_dir=tg['edited_h0'], order=order, steps_total=steps_total,
        stock_step_trace_summary=stock_summary,
    ))
    fn = exp.evaluate_wrong_to_correct_trace_stop_signal
    sig = inspect.signature(fn)
    missing = [n for n, p in sig.parameters.items() if p.default is inspect._empty and n not in avail]
    if missing:
        raise SystemExit(f'evaluator needs inputs the replay does not supply: {missing}')
    decision = fn(**{n: avail[n] for n in sig.parameters if n in avail})

    profile_summary = summarize_profile(Path(args.profile)) if args.profile else None
    res = dict(
        format='per-answer-trace-stop-replay/2',
        read_only=True,
        scope='Stock vs edited, Half 0 only (the 30 fitting answers); localizer fit on Stock Half 0 only; 70-merge replay '
              '(0a is the control, excluded from means).',
        identity=identity,
        localizer=loc_ident,
        evaluator_flags=flags,
        evaluator_signature=str(sig),
        stock_summary=jsonable(stock_summary),
        edited_summary=jsonable(edited_summary),
        decision=jsonable(decision),
        profile=dict(path=args.profile, sha256=sha256_file(Path(args.profile)), summary=profile_summary) if args.profile else None,
        resources=dict(
            device=str(dev),
            wall_seconds=round(time.monotonic() - t0, 1),
            identity_seconds=round(t_ident, 1),
            eval_seconds=round(t_eval, 1),
            peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2),
            peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == 'cuda' else 0.0,
        ),
    )
    Path(args.out).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(dict(label=args.label, decision=res['decision'], resources=res['resources']), indent=1))


if __name__ == '__main__':
    main()
