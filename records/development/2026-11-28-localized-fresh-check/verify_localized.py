"""End-to-end verification of `io-influence-path-localized` (`io-influence-path/6`).

Verifies four independent layers without modifying any file in `studies/04-round-2-overlap/`
and without touching `reserved-40b` or any sealed no-fit panel:
  1. Whole-file 9.31 GB GGUF byte-by-byte & tensor-by-tensor audit against `ORIGINAL_MODEL`
     (header, 468 non-target tensors, `0a`, padding, 69 edited matrices' `changed_values`, 0 NaN/Inf).
  2. Independent raw `.f32` recomputation of Controls C1 (`0a == 0.0`), C2 (`140/140` byte-exact
     Stock Half-0 parity), and localized unseen Half-1 / fitted Half-0 closure, plus MLflow check.
  3. Native `observe-stream ... plain` harness parity check on `ORIGINAL_MODEL` (`discovery-05-channel-h1`
     token-for-token match against Cohort-60's recorded Stock tokens).
  4. Live native greedy free generation (`observe-stream ... plain` on GPU 0) of the sealed edited
     model `io-influence-path-localized.gguf` across all 60 Cohort-60 questions (`Half 0` 15W+15C
     fitted, `Half 1` 15W+15C strictly unseen) — checking natural termination, text coherence,
     and descriptive physics outcomes beside Stock and `io-influence-path-iter3` (descriptive check
     only; never a loss, selector, or stopping rule).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import mlflow
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit.a2_pattern import WIDE
from pipeline.weight_edit.io_influence_experiment import (
    TENSORS,
    _parse_physics_answer,
    _read_gguf_vocab,
    compare_identical_token_dirs,
    load_cohort,
    now_ct,
    split_halves,
)

OUT = Path(__file__).resolve().parent
RUN = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-localized'
ITER1_BASE = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-iter1/baseline'
ITER3_RUN = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-iter3'
ORIG_H1 = ROOT / 'studies/04-round-2-overlap/runs/io-influence-iter3-identical-tokens/original/half1'
EDIT_MODEL = RUN / 'model/io-influence-path-localized.gguf'


def verify_gguf_bytes() -> dict:
    t0 = time.monotonic()
    edit_doc = json.loads((RUN / 'edit.json').read_text())
    res_doc = json.loads((RUN / 'result.json').read_text())
    tensors = json.loads(TENSORS.read_text())
    declared_70 = {r['tensor']: r for r in edit_doc['matrices']}

    orig_size = ORIGINAL_MODEL.stat().st_size
    edit_size = EDIT_MODEL.stat().st_size
    if orig_size != edit_size:
        raise ValueError(f'GGUF size mismatch: {orig_size} vs {edit_size}')

    # Sort all 538 tensors by offset_bytes so we inspect 100% of the 9.31 GB file sequentially
    ordered = sorted(tensors.values(), key=lambda d: int(d['offset_bytes']))
    h_edit = hashlib.sha256()
    non_target_exact = 0
    padding_bytes_checked = 0
    target_changed_total = 0
    bf16_nan_inf_total = 0
    zero_a_exact = False

    with ORIGINAL_MODEL.open('rb') as fo, EDIT_MODEL.open('rb') as fe:
        pos = 0
        for info in ordered:
            off = int(info['offset_bytes'])
            nbytes = int(info['bytes'])
            name = info['name']
            if off > pos:
                gap = off - pos
                bo_gap = fo.read(gap)
                be_gap = fe.read(gap)
                h_edit.update(be_gap)
                if bo_gap != be_gap:
                    raise ValueError(f'Header/padding bytes [{pos}:{off}) modified before {name}!')
                padding_bytes_checked += gap
                pos = off
            bo = fo.read(nbytes)
            be = fe.read(nbytes)
            h_edit.update(be)
            pos += nbytes
            if name not in declared_70:
                if bo != be:
                    raise ValueError(f'Non-target tensor {name} modified!')
                non_target_exact += 1
            else:
                rec = declared_70[name]
                u_o = np.frombuffer(bo, dtype='<u2')
                u_e = np.frombuffer(be, dtype='<u2')
                diff = int(np.count_nonzero(u_o != u_e))
                if diff != int(rec['changed_values']):
                    raise ValueError(f"{name}: measured diff {diff} != edit.json {rec['changed_values']}")
                bad = int(np.count_nonzero((u_e & 0x7F80) == 0x7F80))
                bf16_nan_inf_total += bad
                target_changed_total += diff
                if rec['matrix'] == '0a':
                    if bo != be or diff != 0:
                        raise ValueError('0a tensor modified!')
                    zero_a_exact = True
        if pos < edit_size:
            tail = edit_size - pos
            bo_tail = fo.read(tail)
            be_tail = fe.read(tail)
            h_edit.update(be_tail)
            if bo_tail != be_tail:
                raise ValueError(f'Trailing bytes [{pos}:{edit_size}) modified!')
            padding_bytes_checked += tail

    sha = h_edit.hexdigest()
    if sha != edit_doc['model_sha256'] or sha != res_doc['model_sha256']:
        raise ValueError(f"GGUF SHA-256 mismatch: {sha} vs {edit_doc['model_sha256']}")
    if target_changed_total != int(edit_doc['total_changed_values']):
        raise ValueError(f"Changed values mismatch: {target_changed_total} vs {edit_doc['total_changed_values']}")
    if bf16_nan_inf_total != 0:
        raise ValueError(f'Found {bf16_nan_inf_total} BF16 NaN/Inf entries in edited tensors!')

    return dict(
        ok=True,
        seconds=round(time.monotonic() - t0, 2),
        file_bytes=edit_size,
        model_sha256=sha,
        total_tensors=len(ordered),
        non_target_tensors_byte_exact=non_target_exact,
        header_and_padding_bytes_exact=padding_bytes_checked,
        matrix_0a_byte_exact=zero_a_exact,
        edited_matrices_count=sum(1 for r in edit_doc['matrices'] if r['written']),
        total_changed_bf16_values=target_changed_total,
        bf16_nan_or_inf_values=bf16_nan_inf_total,
    )


def verify_identical_tokens_and_mlflow() -> dict:
    t0 = time.monotonic()
    saved_ident = json.loads((RUN / 'identical-tokens-evaluation.json').read_text())
    recomp = compare_identical_token_dirs(
        RUN / 'baseline',
        ORIG_H1,
        RUN / 'identical-tokens/edited/half0',
        RUN / 'identical-tokens/edited/half1',
        edit_model_rel=str(EDIT_MODEL.relative_to(ROOT)),
        edit_model_sha256=saved_ident['models']['edited_sha256'],
        stock_half0_ref_dir=ITER1_BASE,
        permutations=999,
    )
    assert recomp['control_0a'] == {'max_abs_turn_diff': 0.0, 'max_abs_gain_diff': 0.0}
    assert recomp['control_half0_reproduces_iter1_baseline']['identical'] == 140
    for h in ('half0', 'half1'):
        for k in (
            'active_wrong_sq_err_closed_pct',
            'active_wrong_along_matched_gap',
            'active_over_intact_wrong_move_ratio',
        ):
            v_re = recomp['localized_step_summary_matrices_1_69'][h][k]['median']
            v_sv = saved_ident['localized_step_summary_matrices_1_69'][h][k]['median']
            if abs(v_re - v_sv) > 1e-12:
                raise ValueError(f'Mismatch on {h}.{k}: {v_re} vs {v_sv}')

    mlflow_info = {'reachable': False}
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri='http://127.0.0.1:5000')
        exp = client.get_experiment_by_name('computational-training')
        if exp is not None:
            runs = client.search_runs(
                experiment_ids=[exp.experiment_id],
                max_results=10,
                order_by=['attributes.start_time DESC'],
            )
            matched = []
            for mr in runs:
                folder_tag = mr.data.tags.get('wp.folder') or mr.data.tags.get('folder') or mr.info.run_name
                if 'localized' in str(folder_tag):
                    matched.append({
                        'run_id': mr.info.run_id,
                        'status': mr.info.status,
                        'folder': str(folder_tag),
                        'metrics_count': len(mr.data.metrics),
                    })
            mlflow_info = {
                'reachable': True,
                'experiment_id': exp.experiment_id,
                'matched_runs': matched,
                'events_jsonl_lines': sum(1 for _ in (RUN / 'observability/events.jsonl').open()),
            }
    except Exception as exc:
        mlflow_info = {'reachable': False, 'error': str(exc)}

    return dict(
        ok=True,
        seconds=round(time.monotonic() - t0, 2),
        control_0a=recomp['control_0a'],
        control_c2_identical_files=recomp['control_half0_reproduces_iter1_baseline']['identical'],
        recomputed_unseen_h1_active_closed_pct=recomp['localized_step_summary_matrices_1_69']['half1']['active_wrong_sq_err_closed_pct']['median'],
        recomputed_fitted_h0_active_closed_pct=recomp['localized_step_summary_matrices_1_69']['half0']['active_wrong_sq_err_closed_pct']['median'],
        recomputed_unseen_h1_active_over_intact=recomp['localized_step_summary_matrices_1_69']['half1']['active_over_intact_wrong_move_ratio']['median'],
        mlflow=mlflow_info,
    )


def run_plain_native(model_path: Path, cases: list[dict], tag: str) -> tuple[Path, float]:
    out_dir = OUT / f'raw-{tag}'
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cases_path = OUT / f'cases-{tag}.json'
    cases_path.write_text(json.dumps(cases) + '\n')
    observer = RECORDERS / 'observe-stream'
    cmd = [str(observer), str(model_path), str(out_dir), str(cases_path), str(BACKENDS), 'plain']
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', GGML_CUDA_DISABLE_FUSION='1')

    read_through(model_path)
    lock_path = Path(f'/run/user/{os.getuid()}/gpu0.lock')
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t0 = time.monotonic()
        with (OUT / f'{tag}.stdout.jsonl').open('w') as stdout, (OUT / f'{tag}.stderr.log').open('w') as stderr:
            subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True)
        elapsed = round(time.monotonic() - t0, 2)
    return out_dir, elapsed


def text_quality_marks(txt: str) -> dict:
    # Check for adjacent doubled prose words (stripping LaTeX \command macros first) or control chars
    clean = re.sub(r'\\[A-Za-z]+', ' ', txt)
    words = re.findall(r'[A-Za-z]+', clean)
    doubled = sum(1 for a, b in zip(words, words[1:]) if len(a) >= 3 and a.lower() == b.lower())
    non_print = sum(1 for ch in txt if ord(ch) < 32 and ch not in '\n\r\t')
    return dict(doubled_words=doubled, non_printable_chars=non_print)


def main() -> None:
    print('[1/4] Auditing 9.31 GB GGUF bytes & tensors against ORIGINAL_MODEL...', flush=True)
    gguf_res = verify_gguf_bytes()
    print('  GGUF OK:', json.dumps(gguf_res), flush=True)

    print('[2/4] Independently recomputing raw .f32 identical-token metrics & checking MLflow...', flush=True)
    ident_res = verify_identical_tokens_and_mlflow()
    print('  IDENT & MLFLOW OK:', json.dumps(ident_res), flush=True)

    members, _ = load_cohort()
    fit_members, unseen_members = split_halves(members)
    fit_ids = {m['id'] for m in fit_members}
    max_tokens = int(json.loads((WIDE / 'members.json').read_text())[0]['max_tokens'])
    vocab = _read_gguf_vocab(ORIGINAL_MODEL)

    # 3. Stock harness parity check on discovery-05-channel-h1
    print('[3/4] Checking observe-stream plain parity on ORIGINAL_MODEL (discovery-05-channel-h1)...', flush=True)
    ctrl_member = next(m for m in members if m['id'] == 'discovery-05-channel-h1')
    ctrl_dir, ctrl_sec = run_plain_native(
        ORIGINAL_MODEL,
        [dict(id=ctrl_member['id'], tokens=ctrl_member['tokens'], max_tokens=max_tokens)],
        'stock-control',
    )
    ctrl_res = json.loads((ctrl_dir / ctrl_member['id'] / 'result.json').read_text())
    ctrl_toks = [int(s['selected']) for s in ctrl_res['steps']]
    stock_parity_exact = (ctrl_toks == list(ctrl_member['recorded']))
    if not stock_parity_exact:
        raise ValueError(
            f"Stock control token mismatch on {ctrl_member['id']}: got {len(ctrl_toks)} vs {len(ctrl_member['recorded'])}"
        )
    print(f'  STOCK PARITY EXACT: {len(ctrl_toks)}/{len(ctrl_member["recorded"])} tokens identical ({ctrl_sec}s)', flush=True)

    # 4. Live 60-answer native free generation on io-influence-path-localized.gguf
    print('[4/4] Running live native greedy generation on all 60 Cohort-60 questions (GPU 0)...', flush=True)
    cases_60 = [dict(id=m['id'], tokens=m['tokens'], max_tokens=max_tokens) for m in members]
    edit_dir, gen_sec = run_plain_native(EDIT_MODEL, cases_60, 'localized-60')
    print(f'  60 native answers generated in {gen_sec}s!', flush=True)

    iter3_eval = json.loads((ITER3_RUN / 'fresh-evaluation.json').read_text())['descriptive_physics_audit']
    iter3_by_id = {r['id']: r for r in iter3_eval['answers']}

    rows = []
    responses_dump = []
    for m in members:
        qid = m['id']
        if 'reserved-40b' in qid:
            raise ValueError('Forbidden case id')
        exp = m['expected']
        res_j = json.loads((edit_dir / qid / 'result.json').read_text())
        gen_toks = [int(s['selected']) for s in res_j['steps']]
        gen_txt = (
            res_j['content']
            if isinstance(res_j.get('content'), str) and res_j['content']
            else ''.join(vocab[t].replace('\u2581', ' ') for t in gen_toks).replace('<turn|>', '')
        )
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
        qmarks = text_quality_marks(gen_txt)
        same_tokens_as_stock = (gen_toks == list(m['recorded']))

        rows.append(dict(
            id=qid,
            split='fitted_half0' if qid in fit_ids else 'unseen_half1',
            originally_correct=bool(m['correct']),
            orig_steps=len(m['recorded']),
            edited_steps=len(gen_toks),
            same_tokens_as_stock=same_tokens_as_stock,
            stopped_limit=bool(res_j.get('stopped_limit', False)),
            expected=dict(avail=exp_av, req=exp_rq, verdict=exp_vd),
            original_parsed=parsed_orig,
            edited_parsed=parsed_new,
            iter3_complete_ok=bool(iter3_by_id[qid]['complete_ok']),
            avail_ok=bool(avail_ok),
            req_ok=bool(req_ok),
            verdict_ok=bool(verdict_ok),
            complete_ok=complete_ok,
            doubled_words=qmarks['doubled_words'],
            non_printable_chars=qmarks['non_printable_chars'],
        ))
        responses_dump.append(dict(
            id=qid,
            split='fitted_half0' if qid in fit_ids else 'unseen_half1',
            originally_correct=bool(m['correct']),
            expected=dict(avail=exp_av, req=exp_rq, verdict=exp_vd),
            edited_parsed=parsed_new,
            complete_ok=complete_ok,
            stopped_limit=bool(res_j.get('stopped_limit', False)),
            text=gen_txt,
        ))

    # Clean up per-case raw folders after extracting complete responses + audit
    shutil.rmtree(ctrl_dir, ignore_errors=True)
    shutil.rmtree(edit_dir, ignore_errors=True)
    for fn in ('cases-stock-control.json', 'cases-localized-60.json'):
        p = OUT / fn
        if p.exists():
            p.unlink()

    def summarize_split(split_name: str) -> dict:
        sub = [r for r in rows if r['split'] == split_name]
        w_sub = [r for r in sub if not r['originally_correct']]
        c_sub = [r for r in sub if r['originally_correct']]
        return dict(
            wrong_repaired_complete=sum(1 for r in w_sub if r['complete_ok']),
            wrong_repaired_avail=sum(1 for r in w_sub if r['avail_ok']),
            wrong_verdict_ok=sum(1 for r in w_sub if r['verdict_ok']),
            wrong_total=len(w_sub),
            correct_preserved_complete=sum(1 for r in c_sub if r['complete_ok']),
            correct_preserved_avail=sum(1 for r in c_sub if r['avail_ok']),
            correct_same_tokens_as_stock=sum(1 for r in c_sub if r['same_tokens_as_stock']),
            correct_total=len(c_sub),
            stopped_at_limit=sum(1 for r in sub if r['stopped_limit']),
            total_doubled_words=sum(r['doubled_words'] for r in sub),
            total_non_printable=sum(r['non_printable_chars'] for r in sub),
            repaired_wrong_ids=[r['id'] for r in w_sub if r['complete_ok']],
            avail_only_wrong_ids=[r['id'] for r in w_sub if r['avail_ok'] and not r['complete_ok']],
            broken_correct_ids=[r['id'] for r in c_sub if not r['complete_ok']],
        )

    summary = dict(
        completed_at=now_ct(),
        note='Descriptive post-hoc verification only; never used in loss, localization, ridge selection, or stopping.',
        gguf_verification=gguf_res,
        identical_tokens_and_mlflow=ident_res,
        stock_plain_harness_parity=dict(
            case_id=ctrl_member['id'],
            tokens=len(ctrl_toks),
            exact_token_match=stock_parity_exact,
            seconds=ctrl_sec,
        ),
        fresh_generation_60=dict(
            seconds=gen_sec,
            fitted_half0=summarize_split('fitted_half0'),
            unseen_half1=summarize_split('unseen_half1'),
            iter3_reference=dict(
                fitted_half0=iter3_eval['fitted_half0'],
                unseen_half1=iter3_eval['unseen_half1'],
            ),
            answers=rows,
        ),
    )
    save(OUT / 'verification.json', summary)
    save(OUT / 'responses.json', responses_dump)

    print('\n=== LIVE NATIVE GENERATION SUMMARY (io-influence-path-localized vs Stock vs iter3) ===')
    print('Fitted Half 0:', json.dumps(summary['fresh_generation_60']['fitted_half0'], indent=2))
    print('Unseen Half 1:', json.dumps(summary['fresh_generation_60']['unseen_half1'], indent=2))


if __name__ == '__main__':
    main()
