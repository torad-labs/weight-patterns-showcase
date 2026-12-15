"""Historical standalone recovery utility for `io-influence-path-iter3` (Nov 26, 2026).

Preserved standalone for historical provenance/reproducibility of the completed Nov 26
`io-influence-path-iter3` evaluation recovery (originally matching runner commit
`9c6b0df71ac5d613e197162e1f8e1f173b19f4b7`, SHA-256
`a90f486417070ee693d8eb4e139dc864bafe49c1c5002d0383a64e386c26ff79`).

Not an active training module. All historical helpers are self-contained here so active
`io_influence_experiment.py` holds zero vocab-decoding, answer-parsing, or free-gen code.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
from zoneinfo import ZoneInfo

import numpy as np
import torch

from pipeline.acquisition.export_stream_traces import export_case
from pipeline.acquisition.run_a_observation import run as observe
from pipeline.native_records.run_declaration import check_native_run, digest
from pipeline.observability.recorder import Recorder
from pipeline.overlap.fed_replay import MARGIN_GIB
from pipeline.paths import ORIGINAL_MODEL, ROOT, ROUND_TWO_RUNS
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit.a2_pattern import WIDE
from pipeline.weight_edit.io_influence_ops import CORRESPONDENCE, DEVICE, INPUTS, first_direction

OPERATION = 'io-influence-path-pass'
CT = ZoneInfo('America/Chicago')
DECLARED_RUNNER_PATH = ROOT / 'code/signal-trace/pipeline/weight_edit/io_influence_experiment.py'
GIB = 2 ** 30
EXPORT_FILES = ('index.json', 'result.json', 'turns.npy', 'norms.npy', 'start.npy')


def now_ct() -> str:
    return datetime.now(CT).isoformat()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def load_cohort() -> tuple[list[dict], dict]:
    """Historical Old Cohort 60 loader preserved verbatim for `io-influence-path-iter3`."""
    members = json.loads((CORRESPONDENCE / 'members.json').read_text())['members']
    index = json.loads((INPUTS / 'index.json').read_text())
    if [m['id'] for m in members] != [a['id'] for a in index['answers']]:
        raise ValueError('Correspondence and input-overlap member order differ')
    wide = {m['id']: m for m in json.loads((WIDE / 'members.json').read_text())}
    for m, a in zip(members, index['answers']):
        w = wide[m['id']]
        m.update(
            steps=int(a['steps']),
            question=int(a['question_positions']),
            tokens=w['tokens'],
            recorded=w['recorded_tokens'],
            expected=w['expected'],
        )
        if len(m['tokens']) != m['question'] + 1 or len(m['recorded']) != m['steps']:
            raise ValueError(f"{m['id']}: token counts disagree with recorded rows")
    return members, index


def split_halves(members: list[dict]) -> tuple[list[dict], list[dict]]:
    correct = np.array([m['correct'] for m in members])
    half0_mask = np.zeros(len(members), dtype=bool)
    for grp in (~correct, correct):
        half0_mask[np.flatnonzero(grp)[::2]] = True
    fit_members = [m for i, m in enumerate(members) if half0_mask[i]]
    unseen_members = [m for i, m in enumerate(members) if not half0_mask[i]]
    return fit_members, unseen_members


def collect_io_for_members(root_dir: Path, subset_members: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m70_list = [3 * L + o for L in range(35) for o in (0, 1)]
    m70_t = torch.tensor(m70_list, device=DEVICE)
    mean_T = np.zeros((len(subset_members), 70, 1536), dtype=np.float64)
    mean_L = np.zeros((len(subset_members), 70), dtype=np.float64)
    steps_arr = np.zeros(len(subset_members), dtype=np.int64)
    for idx, m in enumerate(subset_members):
        d = root_dir / m['id']
        T_all = torch.from_numpy(np.load(d / 'turns.npy')).to(DEVICE)
        T = T_all[:, m70_t, :]
        steps_arr[idx] = int(T.shape[0])
        mean_T[idx] = T.double().mean(dim=0).cpu().numpy()
        nm = np.load(d / 'norms.npy')[:, m70_list, :]
        mean_L[idx] = np.log(np.maximum(nm[:, :, 1], 1e-12) / np.maximum(nm[:, :, 0], 1e-12)).mean(axis=0)
        del T_all, T
    return mean_T, mean_L, steps_arr


def _read_gguf_vocab(gguf_path: Path) -> list[str]:
    with gguf_path.open('rb') as f:
        assert f.read(4) == b'GGUF'
        struct.unpack('<I', f.read(4))
        struct.unpack('<Q', f.read(8))
        n_kv = struct.unpack('<Q', f.read(8))[0]

        def rstr():
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n).decode('utf-8', errors='replace')

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 8:
                n = struct.unpack('<Q', f.read(8))[0]
                f.seek(n, 1)
            elif t == 9:
                et, cnt = struct.unpack('<IQ', f.read(12))
                for _ in range(cnt):
                    skip(et)
            else:
                f.seek(sizes[t], 1)

        for _ in range(n_kv):
            key = rstr()
            t = struct.unpack('<I', f.read(4))[0]
            if key == 'tokenizer.ggml.tokens' and t == 9:
                et, cnt = struct.unpack('<IQ', f.read(12))
                assert et == 8
                return [rstr() for _ in range(cnt)]
            skip(t)
    raise ValueError('tokenizer.ggml.tokens not found in GGUF')


def _parse_physics_answer(text: str) -> dict:
    def last_num(pat: str) -> float | None:
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if not ms:
            return None
        clause = ms[-1].split('(', 1)[0]
        nums = re.findall(r'[-+]?\d+(?:\.\d+)?', clause)
        return float(nums[-1]) if nums else None

    av = last_num(r'Available energy[^\n;]*')
    rq = last_num(r'Required energy[^\n;]*')
    vd = re.findall(r'Verdict\s*[:=]?\s*\*{0,2}\s*(YES|NO)', text, flags=re.IGNORECASE)
    return dict(avail=av, req=rq, verdict=vd[-1].upper() if vd else None)


def summarize_fresh_io_traces(
    members: list[dict],
    fit_ids: set[str],
    orig_T: np.ndarray,
    orig_L: np.ndarray,
    orig_steps: np.ndarray,
    edit_T: np.ndarray,
    edit_L: np.ndarray,
    edit_steps: np.ndarray,
) -> dict:
    correct = np.array([m['correct'] for m in members], dtype=bool)
    is_fit = np.array([m['id'] in fit_ids for m in members], dtype=bool)
    mat_names = [f'{L}{"a" if o == 0 else "f"}' for L in range(35) for o in (0, 1)]
    c0_T = orig_T[is_fit & correct].mean(0)
    w0_T = orig_T[is_fit & ~correct].mean(0)
    gap_T = c0_T - w0_T
    gap_T_sq = (gap_T ** 2).sum(-1)
    c0_L = orig_L[is_fit & correct].mean(0)
    w0_L = orig_L[is_fit & ~correct].mean(0)
    gap_L = c0_L - w0_L

    def split_metrics(sel_mask: np.ndarray) -> dict:
        w_m = sel_mask & (~correct)
        c_m = sel_mask & correct
        w_orig_T, w_edit_T = orig_T[w_m].mean(0), edit_T[w_m].mean(0)
        c_orig_T, c_edit_T = orig_T[c_m].mean(0), edit_T[c_m].mean(0)
        along_T = ((w_edit_T - w_orig_T) * gap_T).sum(-1) / np.maximum(gap_T_sq, 1e-18)
        before_rms = np.sqrt(((w_orig_T - c0_T) ** 2).sum(-1))
        after_rms = np.sqrt(((w_edit_T - c0_T) ** 2).sum(-1))
        c_diff_T = edit_T[c_m] - orig_T[c_m]
        corr_drift_rms = np.sqrt(((c_diff_T ** 2).sum(-1)).mean(0))
        corr_mean_drift_rms = np.sqrt(((c_edit_T - c_orig_T) ** 2).sum(-1))
        flips = sum(
            1 for L in range(35)
            if (before_rms[2 * L + 1] - before_rms[2 * L]) * (after_rms[2 * L + 1] - after_rms[2 * L]) < 0
        )
        w_orig_L, w_edit_L = orig_L[w_m].mean(0), edit_L[w_m].mean(0)
        c_orig_L, c_edit_L = orig_L[c_m].mean(0), edit_L[c_m].mean(0)
        along_L = (w_edit_L - w_orig_L) / np.where(np.abs(gap_L) > 1e-6, gap_L, np.nan)
        corr_gain_drift_rms = np.sqrt(((edit_L[c_m] - orig_L[c_m]) ** 2).mean(0))
        corr_mean_gain_drift = np.abs(c_edit_L - c_orig_L)
        return dict(
            n_wrong=int(w_m.sum()),
            n_correct=int(c_m.sum()),
            median_wrong_towards_correct_turn=round(float(np.median(along_T[1:])), 4),
            median_after_over_before_rms=round(float(np.median(after_rms[1:] / np.maximum(before_rms[1:], 1e-9))), 4),
            median_corr_drift_rms=round(float(np.median(corr_drift_rms[1:])), 5),
            median_corr_mean_drift_rms=round(float(np.median(corr_mean_drift_rms[1:])), 5),
            attn_ffn_triangle_flips=int(flips),
            median_wrong_towards_correct_gain=round(float(np.nanmedian(along_L)), 4),
            median_corr_gain_drift_rms=round(float(np.median(corr_gain_drift_rms)), 6),
            median_corr_mean_gain_drift=round(float(np.median(corr_mean_gain_drift)), 6),
            before_rms_70=[round(float(v), 5) for v in before_rms],
            after_rms_70=[round(float(v), 5) for v in after_rms],
            corr_drift_70=[round(float(v), 5) for v in corr_drift_rms],
            corr_mean_drift_70=[round(float(v), 5) for v in corr_mean_drift_rms],
            along_turn_70=[round(float(v), 4) for v in along_T],
        )

    answer_traces = []
    for idx, m in enumerate(members):
        diff_T = edit_T[idx] - orig_T[idx]
        before_c = np.sqrt(((orig_T[idx] - c0_T) ** 2).sum(-1))
        after_c = np.sqrt(((edit_T[idx] - c0_T) ** 2).sum(-1))
        self_drift = np.sqrt((diff_T ** 2).sum(-1))
        along_i = (diff_T * gap_T).sum(-1) / np.maximum(gap_T_sq, 1e-18)
        sideways_i = np.sqrt(((diff_T - along_i[:, None] * gap_T) ** 2).sum(-1))
        diff_L = edit_L[idx] - orig_L[idx]
        along_L_i = diff_L / np.where(np.abs(gap_L) > 1e-6, gap_L, np.nan)
        top_idx = (np.argsort(before_c[1:])[::-1][:5] + 1).tolist()
        answer_traces.append(dict(
            id=m['id'],
            split='fitted_half0' if m['id'] in fit_ids else 'unseen_half1',
            originally_correct=bool(m['correct']),
            orig_steps=int(orig_steps[idx]),
            edited_steps=int(edit_steps[idx]),
            before_to_correct_turn_rms_median=round(float(np.median(before_c[1:])), 5),
            after_to_correct_turn_rms_median=round(float(np.median(after_c[1:])), 5),
            after_over_before_turn_rms_median=round(float(np.median(after_c[1:] / np.maximum(before_c[1:], 1e-9))), 4),
            along_turn_median=round(float(np.median(along_i[1:])), 4),
            sideways_turn_rms_median=round(float(np.median(sideways_i[1:])), 5),
            self_turn_drift_rms_median=round(float(np.median(self_drift[1:])), 5),
            along_gain_median=round(float(np.nanmedian(along_L_i)), 4),
            self_gain_drift_rms=round(float(np.sqrt(np.mean(diff_L ** 2))), 6),
            top_discrepancy_matrices=[
                dict(
                    matrix=mat_names[k],
                    before_rms=round(float(before_c[k]), 5),
                    after_rms=round(float(after_c[k]), 5),
                    along_turn=round(float(along_i[k]), 4),
                    self_drift_rms=round(float(self_drift[k]), 5),
                ) for k in top_idx
            ],
        ))
    return dict(fitted_half0=split_metrics(is_fit), unseen_half1=split_metrics(~is_fit), answers=answer_traces)


def free_bytes(path: Path) -> int:
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize


def tree_bytes(path: Path) -> int:
    return sum(p.stat().st_blocks * 512 for p in path.rglob('*') if p.is_file())


def recorded_tokens(result: dict) -> list[int]:
    return [int(s['selected']) for s in result['steps']]


def inventory(run: Path, members: list[dict], model_path: Path) -> dict:
    model = model_path.stat()
    own, exports = run / 'own', run / 'own-traces'
    received = {}
    for receipt in sorted([*own.glob('batch-*/execution.json'), *own.glob('recovery-*/execution.json')]):
        d = json.loads(receipt.read_text())
        if d['status'] != 'complete' or d['kind'] != 'natural' or Path(d['checkpoint']) != model_path \
                or (d['checkpoint_bytes'], d['checkpoint_mtime_ns']) != (model.st_size, model.st_mtime_ns):
            raise ValueError(f'{receipt}: not a complete natural capture of the sealed model')
        for case in d['cases']:
            if case in received:
                raise ValueError(f'{case}: in two receipts')
            received[case] = receipt.parent
    exported = {p.name for p in exports.iterdir() if p.is_dir()} if exports.exists() else set()
    if exported - set(received):
        raise ValueError(f'exports without a complete receipt: {sorted(exported - set(received))}')
    if set(received) - exported:
        raise ValueError(f'receipts whose answers were not exported: {sorted(set(received) - exported)}')
    for case in exported:
        p = exports / case
        if not all((p / f).is_file() and (p / f).stat().st_size for f in EXPORT_FILES):
            raise ValueError(f'{p}: incomplete export')
        index = json.loads((p / 'index.json').read_text())
        if index['case'] != case or index['source_result_sha256'] != digest(p / 'result.json'):
            raise ValueError(f'{p}: export does not match its recorded result')
    stopped = {}
    for raw in sorted(own.glob('batch-*')):
        if raw.is_dir() and not (raw / 'execution.json').exists():
            for case in raw.iterdir():
                if (case / 'result.json').is_file() and (case / 'stream.f32').is_file():
                    stopped[case.name] = case
    ids = [m['id'] for m in members]
    return dict(exported=[i for i in ids if i in exported], missing=[i for i in ids if i not in exported], stopped=stopped)


def capture_bound(members: list[dict], stopped: dict, exports: Path, max_tokens: int) -> tuple[int, int]:
    by_id = {m['id']: m for m in members}
    def per_row(c, p):
        steps = len(json.loads((p / 'result.json').read_text())['steps'])
        return (math.ceil((p / 'stream.f32').stat().st_size / (len(by_id[c]['tokens']) + steps - 1))
                + math.ceil((p / 'stream.jsonl').stat().st_size / steps))
    per_row = max(per_row(c, p) for c, p in stopped.items())
    raw = per_row * (max(len(m['tokens']) for m in members) + max_tokens)
    export = max(tree_bytes(p) for p in exports.iterdir() if p.is_dir())
    return raw, export


def _measure(run: Path, model_path: Path, recorder: Recorder, members: list[dict], fit_ids: set, eval_step: int) -> dict:
    own_traces = run / 'own-traces'
    orig_T, orig_L, orig_steps = collect_io_for_members(WIDE / 'exported', members)
    edit_T, edit_L, edit_steps = collect_io_for_members(own_traces, members)
    comp_trace = summarize_fresh_io_traces(
        members, fit_ids, orig_T, orig_L, orig_steps, edit_T, edit_L, edit_steps,
    )
    vocab = None
    physics_rows = []
    for idx, m in enumerate(members):
        qid = m['id']
        exp = m['expected']
        res_j = json.loads((own_traces / qid / 'result.json').read_text())
        if isinstance(res_j.get('content'), str) and res_j['content']:
            gen_txt = res_j['content']
        else:
            if vocab is None:
                vocab = _read_gguf_vocab(ORIGINAL_MODEL)
            gen_toks = [int(s['selected']) for s in res_j['steps']]
            gen_txt = ''.join(vocab[t].replace('\u2581', ' ') for t in gen_toks).replace('<turn|>', '')
        if vocab is None:
            vocab = _read_gguf_vocab(ORIGINAL_MODEL)
        orig_txt = ''.join(vocab[t].replace('\u2581', ' ') for t in m['recorded']).replace('<turn|>', '')
        parsed_new = _parse_physics_answer(gen_txt)
        parsed_orig = _parse_physics_answer(orig_txt)
        exp_av = float(exp['availableJ'])
        exp_rq = float(exp['requiredJ'])
        exp_vd = str(exp['answer']).upper()
        avail_ok = parsed_new['avail'] is not None and abs(parsed_new['avail'] - exp_av) < 0.05
        req_ok = parsed_new['req'] is not None and abs(parsed_new['req'] - exp_rq) < 0.05
        verdict_ok = parsed_new['verdict'] is not None and parsed_new['verdict'] == exp_vd
        complete_ok = bool(avail_ok and req_ok and verdict_ok)
        physics_rows.append(dict(
            id=qid, split='fitted_half0' if m['id'] in fit_ids else 'unseen_half1',
            originally_correct=bool(m['correct']),
            orig_steps=int(orig_steps[idx]), edited_steps=int(edit_steps[idx]),
            stopped_limit=bool(res_j.get('stopped_limit', False)),
            expected=dict(avail=exp_av, req=exp_rq, verdict=exp_vd),
            original_parsed=parsed_orig, edited_parsed=parsed_new,
            avail_ok=bool(avail_ok), req_ok=bool(req_ok), verdict_ok=bool(verdict_ok), complete_ok=complete_ok,
        ))

    def physics_summary(split_name: str) -> dict:
        sub = [r for r in physics_rows if r['split'] == split_name]
        w_sub = [r for r in sub if not r['originally_correct']]
        c_sub = [r for r in sub if r['originally_correct']]
        return dict(
            wrong_repaired_complete=sum(1 for r in w_sub if r['complete_ok']),
            wrong_repaired_avail=sum(1 for r in w_sub if r['avail_ok']),
            wrong_total=len(w_sub),
            correct_preserved_complete=sum(1 for r in c_sub if r['complete_ok']),
            correct_preserved_avail=sum(1 for r in c_sub if r['avail_ok']),
            correct_total=len(c_sub),
            stopped_at_limit=sum(1 for r in sub if r['stopped_limit']),
        )

    eval_doc = dict(
        format='io-influence-fresh-eval/1',
        completed_at=now_ct(),
        model_sha256=digest(model_path),
        computational_trace=comp_trace,
        descriptive_physics_audit=dict(
            note='Descriptive post-hoc outcome audit only; never used in loss, ridge selection, or stopping.',
            fitted_half0=physics_summary('fitted_half0'),
            unseen_half1=physics_summary('unseen_half1'),
            answers=physics_rows,
        ),
    )
    save(run / 'fresh-evaluation.json', eval_doc)
    for tag in ('fitted_half0', 'unseen_half1'):
        d_m = eval_doc['computational_trace'][tag]
        recorder.metric(f'native.{tag}_after_over_before_rms', float(d_m['median_after_over_before_rms']), step=eval_step)
        recorder.metric(f'native.{tag}_wrong_towards_correct_turn', float(d_m['median_wrong_towards_correct_turn']), step=eval_step)
        recorder.metric(f'native.{tag}_corr_drift_rms', float(d_m['median_corr_drift_rms']), step=eval_step)
        recorder.metric(f'native.{tag}_corr_mean_drift_rms', float(d_m['median_corr_mean_drift_rms']), step=eval_step)
        recorder.metric(f'native.{tag}_triangle_flips', int(d_m['attn_ffn_triangle_flips']), step=eval_step)
    return eval_doc


def _write_result(run: Path, declaration: dict, edit_doc: dict, eval_doc: dict, live_mirror: Path | None) -> dict:
    max_passes = int(declaration['parameters'].get('max_passes', {}).get('value', 1))
    is_iterative = max_passes > 1 or bool(declaration['rule'].get('per_correct_stock_anchor', False))
    baseline_sha = edit_doc['baseline_index_sha256']
    if is_iterative and (run / 'live-progress.json').exists():
        lp = json.loads((run / 'live-progress.json').read_text())
        lp['done'] = True
        lp['phase'] = 'complete'
        _atomic_json(run / 'live-progress.json', lp)
        if live_mirror is not None:
            _atomic_json(live_mirror, lp)
    failures_only = []
    if is_iterative and not edit_doc.get('improved_over_stock_j_nat', False):
        failures_only.append(
            f"Purely computational Half-0 J_nat did not improve below Stock "
            f"({edit_doc.get('best_j_nat')} vs Stock {edit_doc.get('stock_j_nat')})"
        )
    rejected_mats = [r['matrix'] for r in edit_doc['matrices'] if not r['written']]
    if rejected_mats:
        failures_only.append(f"Rejected by BF16 gate ({len(rejected_mats)} matrices): {', '.join(rejected_mats)}")
    high_drift = [f"{r['matrix']}({r['pre_corr_drift_rms']:.4f})" for r in edit_doc['matrices'] if r['pre_corr_drift_rms'] > 0.02]
    if high_drift:
        failures_only.append(f"Pre-edit Half-0 correct turn drift > 0.02 ({len(high_drift)} matrices): {', '.join(high_drift)}")
    if is_iterative:
        high_st_drift = [
            f"{r['matrix']}({r['pre_corr_indiv_stock_drift_rms']:.4f})"
            for r in edit_doc['matrices']
            if r.get('pre_corr_indiv_stock_drift_rms', 0.0) > 0.02
        ]
        if high_st_drift:
            failures_only.append(
                f"Pre-edit Half-0 cumulative individual correct Stock drift > 0.02 ({len(high_st_drift)} matrices): {', '.join(high_st_drift)}"
            )
    if eval_doc:
        unseen_rows = [r for r in eval_doc['descriptive_physics_audit']['answers'] if r['split'] == 'unseen_half1']
        unseen_still_wrong = [r['id'] for r in unseen_rows if (not r['originally_correct']) and (not r['complete_ok'])]
        unseen_broken_corr = [r['id'] for r in unseen_rows if r['originally_correct'] and (not r['complete_ok'])]
        if unseen_still_wrong:
            failures_only.append(f"Unseen Half 1 wrong answers not repaired ({len(unseen_still_wrong)}/15): {', '.join(unseen_still_wrong)}")
        if unseen_broken_corr:
            failures_only.append(f"Unseen Half 1 correct answers broken ({len(unseen_broken_corr)}/15): {', '.join(unseen_broken_corr)}")

    result = dict(
        format='io-influence-path-result/2' if is_iterative else 'io-influence-path-result/1',
        completed_at=now_ct(),
        run=run.name,
        model_sha256=edit_doc['model_sha256'],
        baseline_index_sha256=baseline_sha,
        matrices_written=edit_doc['matrices_written'],
        matrices_declared=edit_doc['matrices_declared'],
        total_changed_values=edit_doc['total_changed_values'],
        iterative_summary=(
            dict(
                multipass_mode=edit_doc.get('multipass_mode', 'stock_anchored'),
                j_nat_single_answer_variance=bool(edit_doc.get('j_nat_single_answer_variance', False)),
                stopping_mode=edit_doc.get('stopping_mode', 'monotone_j_nat'),
                stay_ceiling=edit_doc.get('stay_ceiling'),
                resumed_from_run=edit_doc.get('resumed_from_run'),
                resumed_from_pass=edit_doc.get('resumed_from_pass'),
                start_pass=edit_doc.get('start_pass', 1),
                step_scale=edit_doc['step_scale'],
                max_passes=edit_doc['max_passes'],
                passes_executed=edit_doc['passes_executed'],
                new_passes_executed=edit_doc.get('new_passes_executed', edit_doc['passes_executed']),
                best_pass=edit_doc['best_pass'],
                stop_reason=edit_doc['stop_reason'],
                improved_over_stock_j_nat=edit_doc['improved_over_stock_j_nat'],
                stock_j_nat=edit_doc['stock_j_nat'],
                best_j_nat=edit_doc['best_j_nat'],
                pass_history=edit_doc['pass_history'],
            ) if is_iterative else None
        ),
        fresh_evaluation=(
            dict(
                fitted_half0=eval_doc['computational_trace']['fitted_half0'],
                unseen_half1=eval_doc['computational_trace']['unseen_half1'],
            ) if eval_doc else None
        ),
        descriptive_physics=(
            dict(
                fitted_half0=eval_doc['descriptive_physics_audit']['fitted_half0'],
                unseen_half1=eval_doc['descriptive_physics_audit']['unseen_half1'],
            ) if eval_doc else None
        ),
        prediction_vs_result=(
            (
                f"Executed {edit_doc['passes_executed']}/{edit_doc['max_passes']} passes "
                f"(selected pass {edit_doc['best_pass']}, stop={edit_doc['stop_reason']}, "
                f"Half-0 J_nat {edit_doc['stock_j_nat']:.3f}->{edit_doc['best_j_nat']:.3f}). "
                if is_iterative else ''
            )
            + f"Wrote {edit_doc['matrices_written']}/{edit_doc['matrices_declared']} matrices "
            f"({edit_doc['total_changed_values']:,} BF16 values changed)."
            + (
                f" Fresh UNSEEN Half 1 median After/Before RMS={eval_doc['computational_trace']['unseen_half1']['median_after_over_before_rms']:.3f}x, "
                f"unseen wrong towards correct={eval_doc['computational_trace']['unseen_half1']['median_wrong_towards_correct_turn']:+.3f}, "
                f"unseen per-answer correct drift={eval_doc['computational_trace']['unseen_half1']['median_corr_drift_rms']:.5f}; "
                f"descriptive physics UNSEEN: {eval_doc['descriptive_physics_audit']['unseen_half1']['wrong_repaired_complete']}/15 wrong repaired, "
                f"{eval_doc['descriptive_physics_audit']['unseen_half1']['correct_preserved_complete']}/15 correct preserved."
                if eval_doc else ''
            )
        ),
        failures_only=failures_only,
        what_this_changes=(
            'Declared native BF16 70-matrix path-order execution of zero-token, zero-DTW '
            f'per-matrix Input->Output influence (objective_mode={declaration["rule"].get("objective_mode", "independent")}'
            + (f', iterative learning_rate={edit_doc["step_scale"]}, max_passes={edit_doc["max_passes"]}' if is_iterative else '')
            + ') on Half 0 with fresh native free generation on strictly unseen Half 1.'
        ),
    )
    save(run / 'result.json', result)
    return result


def recover(run_dir: Path, *, check: bool, live_mirror: Path | None) -> dict:
    run = run_dir.resolve()
    if not run.is_relative_to(ROUND_TWO_RUNS):
        raise ValueError('Declared run must live inside studies/04-round-2-overlap/runs/')
    declaration = check_native_run(run, run / 'declaration.json')
    if declaration.get('operation') != OPERATION or declaration.get('whole_build_review', {}).get('accepted') is not True:
        raise ValueError('Not an accepted io-influence-path declaration')
    if digest(DECLARED_RUNNER_PATH) != declaration['program']['sha256']:
        raise ValueError('io_influence_experiment.py is not the declared runner; the copied measurement would not be its own')
    if (run / 'fresh-evaluation.json').exists() or (run / 'result.json').exists():
        raise ValueError('The evaluation already finished')
    edit_doc = json.loads((run / 'edit.json').read_text())
    model_path = run / edit_doc['model']
    members, _ = load_cohort()
    fit_members, _ = split_halves(members)
    fit_ids = {m['id'] for m in fit_members}
    max_tokens = int(json.loads((WIDE / 'members.json').read_text())[0]['max_tokens'])
    left = inventory(run, members, model_path)
    raw_bound, export_bound = capture_bound(members, left['stopped'], run / 'own-traces', max_tokens)
    need = raw_bound + export_bound
    plan = dict(exported=len(left['exported']), to_capture=left['missing'], compared_with_stopped_batch=sorted(left['stopped']),
                free_gib=round(free_bytes(run) / GIB, 2), per_capture_bound_gib=round(need / GIB, 3),
                worst_case_free_after_gib=round((free_bytes(run) - raw_bound - export_bound * len(left['missing'])) / GIB, 2),
                margin_gib=MARGIN_GIB)
    print(json.dumps(plan), flush=True)
    model_sha = digest(model_path)
    if model_sha != edit_doc['model_sha256']:
        raise ValueError(f'sealed model hashes {model_sha}, edit.json records {edit_doc["model_sha256"]}')
    if check:
        return plan

    max_passes = int(declaration['parameters'].get('max_passes', {}).get('value', 1))
    is_iterative = max_passes > 1 or bool(declaration['rule'].get('per_correct_stock_anchor', False))
    eval_step = int(edit_doc.get('passes_executed', 1)) * 70 + 1 if is_iterative else 70
    by_id = {m['id']: m for m in members}
    record_path = run / 'own' / 'recovery-evaluation.json'
    earlier = json.loads(record_path.read_text()) if record_path.exists() else None
    record = dict(format='io-influence-eval-recovery/1', run=run.name, started_at=now_ct(),
                  why='The run process was stopped with the Claude session scope that held it (systemd, 13:07:12 CT, '
                      'November 26, 2026) during its sixth fresh-capture batch; the declared runner refuses existing outputs.',
                  recovery_program=dict(record=str(Path(__file__).resolve().relative_to(ROOT)), sha256=digest(Path(__file__))),
                  declared_runner=declaration['program'], model_sha256=model_sha, margin_gib=MARGIN_GIB,
                  per_capture_bound_bytes=need, exported_before=left['exported'], captures=[], comparisons=[])
    if earlier is not None:
        record.update(started_at=earlier['started_at'], exported_before=earlier['exported_before'],
                      captures=earlier['captures'], comparisons=earlier['comparisons'], events=earlier.get('events', []),
                      resumed_at=[*earlier.get('resumed_at', []), now_ct()])
    events = run / 'observability' / 'recovery-events.jsonl'
    count = 1
    while events.exists():
        count += 1
        events = run / 'observability' / f'recovery-events-{count}.jsonl'
    record.setdefault('events', []).append(str(events.relative_to(run)))
    recorder = Recorder(events, attributes=dict(
        project='weight-patterns', folder=run.name, operation=OPERATION, recovery=True,
        declaration_sha256=digest(run / 'declaration.json'), original_model_sha256=declaration['model_sha256'],
        reference_sha256=digest(ROOT / declaration['target_source'])))
    def _handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt('SIGTERM received')

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    status = 'FINISHED'
    try:
        with recorder.span('research.invocation', attributes={'input.run': run.name, 'input.recovery': True}), \
                recorder.context(model_sha256=model_sha, reference_sha256=edit_doc['baseline_index_sha256']):
            with recorder.span('eval.fresh_generation', attributes={'input.total_members': len(members),
                                                                    'input.recaptured': len(left['missing'])}, detached=True):
                for case in left['missing']:
                    free = free_bytes(run)
                    if free - need < MARGIN_GIB * GIB:
                        raise RuntimeError(f'{case}: {free / GIB:.2f} GiB free; a capture needs up to {need / GIB:.2f} '
                                           f'beside the {MARGIN_GIB} GiB margin. Stopped with nothing removed.')
                    m = by_id[case]
                    raw = run / 'own' / f'recovery-{case}'
                    cases = run / 'own' / f'recovery-{case}-cases.json'
                    cases.write_text(json.dumps([dict(id=m['id'], tokens=m['tokens'], max_tokens=max_tokens)]))
                    observe(model_path, cases, raw, 0, 'natural', 'capture', 'residual', run / 'declaration.json')
                    case_raw, case_exp = raw / case, run / 'own-traces' / case
                    if case in left['stopped']:
                        old, new = left['stopped'][case], case_raw
                        old_r, new_r = (json.loads((p / 'result.json').read_text()) for p in (old, new))
                        record['comparisons'].append(dict(
                            id=case, stopped_batch=str(old.relative_to(run)), recapture=str(new.relative_to(run)),
                            same_tokens=recorded_tokens(old_r) == recorded_tokens(new_r),
                            steps=[len(old_r['steps']), len(new_r['steps'])],
                            same_stream_bytes=digest(old / 'stream.f32') == digest(new / 'stream.f32')))
                        if not (record['comparisons'][-1]['same_tokens'] and record['comparisons'][-1]['same_stream_bytes']):
                            save(record_path, record)
                            raise RuntimeError(f'{case}: the recapture differs from the stopped batch\'s recording '
                                               f'({record["comparisons"][-1]}); both recordings are kept and nothing is measured.')
                    export_case(case_raw, case_exp)
                    first_direction(case_raw, case_exp)
                    shutil.copyfile(case_raw / 'result.json', case_exp / 'result.json')
                    for fn in ('stream.f32', 'stream.jsonl'):
                        p = case_raw / fn
                        if p.exists():
                            p.unlink()
                    if cases.exists():
                        cases.unlink()
                    record['captures'].append(dict(id=case, raw=str(raw.relative_to(run)), free_gib_before=round(free / GIB, 2),
                                                   free_gib_after=round(free_bytes(run) / GIB, 2), steps=len(json.loads(
                                                       (case_exp / 'result.json').read_text())['steps'])))
                    save(record_path, record)
            after = inventory(run, members, model_path)
            if after['missing'] or len(after['exported']) != len(members):
                raise ValueError(f'answers still without an export: {after["missing"]}')
            eval_doc = _measure(run, model_path, recorder, members, fit_ids, eval_step)
            result = _write_result(run, declaration, edit_doc, eval_doc, live_mirror)
            record['completed_at'] = now_ct()
            record['mlflow'] = ('The tracking service exports observability/events.jsonl only; this recovery\'s events are in '
                                + ', '.join(record['events']) + ' and its metrics in fresh-evaluation.json and result.json.')
            save(record_path, record)
            return result
    except KeyboardInterrupt:
        status = 'KILLED'
        raise
    except BaseException:
        status = 'FAILED'
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        recorder.close(status=status)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('run', type=Path)
    parser.add_argument('--check', action='store_true', help='validate and print the plan; write nothing')
    args = parser.parse_args()
    mirror = Path(os.environ['WP_IO_LIVE_MIRROR']) if os.environ.get('WP_IO_LIVE_MIRROR') else None
    out = recover(args.run, check=args.check, live_mirror=mirror)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
