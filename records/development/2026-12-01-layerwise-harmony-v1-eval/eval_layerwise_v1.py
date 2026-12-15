"""Read-only unseen Half-1 identical-tokens + native 60-answer + 30-prompt ordinary-spillover diagnostic
for `layerwise-harmony-clean60-v1` (`working/best.gguf`, Pass 2, natural stop
`wrong_trace_approximated_correct_trace`, 66/66 diverging blocks inside Clean-60-v2 LOO resolution).

Strictly read-only on `studies/04-round-2-overlap/`; never touches `reserved-40b` or any sealed panel;
never enters any training loss, selection, or stopping rule.

Checks:
  1. Whole-GGUF byte integrity (all 77 non-editable tensors including all 8 `0a` tensors + `token_embd`
     byte-identical, 523 editable layer tensors checked for exact cumulative dW/W & 0 NaN/Inf,
     SHA-256 == pass-2/half0-jloc.json).
  2. Strictly unseen Half-1 identical-tokens computational trace evaluation (`0a == 0.0`, localized
     squared-error closure, selectivity, word-conditioned permutation, unseen right/prompt drift),
     reusing manifest-verified Stock Half-0 and capturing fresh Stock Half-1 + Edited Half-0/1 on GPU 0;
     deletes scratch `.f32` files immediately after saving `identical_tokens_unseen.json`.
  3. Live native greedy generation (`observe-stream ... plain` on GPU 0) across all 60 Clean-60-v2
     questions (`Half 0` 15W+15C fitted, `Half 1` 15W+15C strictly unseen) for BOTH Stock and best.gguf.
  4. Live native greedy generation + 70-matrix identical-token computational trace spillover across
     30 non-descent ordinary/general prompts (`0a == 0.0`, response & prompt `step_rms_move_over_turn`).
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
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
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.acquisition.export_stream_traces import StreamRows
from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import layerwise_harmony_path as lhp
from pipeline.weight_edit.io_influence_experiment import (
    acquire_same_mode_baseline,
    compare_identical_token_dirs,
    load_cohort,
    matrices,
    split_halves,
)

OUT = Path(__file__).resolve().parent
RUN = ROOT / 'studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1'
EDIT_MODEL = RUN / 'working/best.gguf'
JLOC_JSON = RUN / 'pass-2/half0-jloc.json'
DECL_JSON = RUN / 'declaration.json'
ORIG_H0 = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline'
TENSORS = ROOT / 'studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json'
ARCH = ROOT / 'studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json'
COHORT = ROOT / 'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json'
ORD_CASES = ROOT / 'studies/04-round-2-overlap/runs/d2-path/ordinary/cases.json'
GEN_CASES = ROOT / 'records/development/2026-11-24-cont5-fresh-transfer-eval/eval-22-cases.json'


class _NoopRecorder:
    @contextmanager
    def span(self, _name: str, **_kw):
        yield {}

    def metric(self, *_a, **_kw) -> None:
        return None

    def event(self, *_a, **_kw) -> None:
        return None


def now_ct() -> str:
    return datetime.now(ZoneInfo('America/Chicago')).isoformat()


def _bf16_u2_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def verify_gguf_bytes() -> dict:
    t0 = time.monotonic()
    jloc_doc = json.loads(JLOC_JSON.read_text())
    tensors = json.loads(TENSORS.read_text())
    arch = json.loads(ARCH.read_text())
    entries = g4.classify_inventory(tensors, arch, [1])

    class _StubModel:
        def __init__(self):
            self.layers = int(arch['layers'])
            self.keys_from = self.layers - int(arch['layers_sharing_keys'])
            self.entry_by_name = {e.name: e for e in entries}

    stub = _StubModel()
    editable_523: set[str] = set()
    for l in range(stub.layers):
        for kind in ('attention', 'feedforward'):
            editable_523.update(lhp.block_participating_tensors(stub, l, kind))
    assert len(editable_523) == 523, f'expected 523 editable tensors, got {len(editable_523)}'

    orig_size = ORIGINAL_MODEL.stat().st_size
    edit_size = EDIT_MODEL.stat().st_size
    if orig_size != edit_size:
        raise ValueError(f'GGUF size mismatch: {orig_size} vs {edit_size}')

    ordered = sorted(tensors.values(), key=lambda d: int(d['offset_bytes']))
    h_edit = hashlib.sha256()
    non_target_exact = 0
    zero_a_exact_count = 0
    target_changed_tensors = 0
    target_changed_total = 0
    bf16_nan_inf_total = 0
    per_tensor_dw_pct: list[tuple[float, str]] = []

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
                pos = off
            bo = fo.read(nbytes)
            be = fe.read(nbytes)
            h_edit.update(be)
            pos += nbytes

            if name not in editable_523:
                if bo != be:
                    raise ValueError(f'Non-editable tensor {name} modified!')
                non_target_exact += 1
                if name.startswith('blk.0.attn_') or name == 'blk.0.post_attention_norm.weight':
                    zero_a_exact_count += 1
            else:
                u_o = np.frombuffer(bo, dtype='<u2')
                u_e = np.frombuffer(be, dtype='<u2')
                diff = int(np.count_nonzero(u_o != u_e))
                bf16_nan_inf_total += int(np.count_nonzero((u_e & 0x7F80) == 0x7F80))
                if diff > 0:
                    target_changed_tensors += 1
                    target_changed_total += diff
                w_o = _bf16_u2_to_f32(u_o).astype(np.float64)
                w_e = _bf16_u2_to_f32(u_e).astype(np.float64)
                rel_pct = float(np.linalg.norm(w_e - w_o) / max(np.linalg.norm(w_o), 1e-12) * 100.0)
                per_tensor_dw_pct.append((rel_pct, name))
        if pos < edit_size:
            bo_tail = fo.read(edit_size - pos)
            be_tail = fe.read(edit_size - pos)
            h_edit.update(be_tail)
            if bo_tail != be_tail:
                raise ValueError('GGUF tail modified!')

    sha_edit = h_edit.hexdigest()
    expected_sha = jloc_doc['model_sha256']
    if sha_edit != expected_sha:
        raise ValueError(f'GGUF SHA mismatch: {sha_edit} != {expected_sha}')
    per_tensor_dw_pct.sort(reverse=True)
    return dict(
        ok=True,
        seconds=round(time.monotonic() - t0, 2),
        size_bytes=edit_size,
        model_sha256=sha_edit,
        editable_tensors_total=len(editable_523),
        non_editable_exact=non_target_exact,
        zero_a_exact_tensors=zero_a_exact_count,
        target_changed_tensors=target_changed_tensors,
        target_changed_values=target_changed_total,
        bf16_nan_inf_total=bf16_nan_inf_total,
        cumulative_median_tensor_dw_pct=round(float(np.median([x[0] for x in per_tensor_dw_pct])), 4),
        cumulative_max_tensor_dw_pct=round(float(per_tensor_dw_pct[0][0]), 4),
        cumulative_top10_dw_pct=[dict(tensor=n, dw_pct=round(v, 4)) for v, n in per_tensor_dw_pct[:10]],
    )


def run_unseen_half1_identical_tokens(sha_edit: str) -> dict:
    t0 = time.monotonic()
    decl = json.loads(DECL_JSON.read_text())
    members, index = load_cohort(decl)
    fit_members, unseen_members = split_halves(members)
    tensors = json.loads(TENSORS.read_text())
    order = list(matrices(index['layers']))
    rule = decl.get('rule') or {}
    manifest_rel = rule.get('stock_half0_baseline_manifest')
    manifest_path = (ROOT / str(manifest_rel)).resolve() if manifest_rel else None
    perms = int((decl.get('parameters') or {}).get('permutations', {}).get('value', 9999))

    tmp_orig_h1 = OUT / 'tmp-orig-half1'
    tmp_h0 = OUT / 'tmp-edited-half0'
    tmp_h1 = OUT / 'tmp-edited-half1'
    for d in (tmp_orig_h1, tmp_h0, tmp_h1):
        if d.exists():
            shutil.rmtree(d)
    try:
        acquire_same_mode_baseline(
            RUN,
            unseen_members,
            tensors,
            order,
            _NoopRecorder(),
            model_path=ORIGINAL_MODEL,
            expected_model_sha256=decl['model_sha256'],
            folder=tmp_orig_h1,
            tag_prefix='lwv1-orig-half1',
        )
        acquire_same_mode_baseline(
            RUN,
            fit_members,
            tensors,
            order,
            _NoopRecorder(),
            model_path=EDIT_MODEL,
            expected_model_sha256=sha_edit,
            folder=tmp_h0,
            tag_prefix='lwv1-half0',
        )
        acquire_same_mode_baseline(
            RUN,
            unseen_members,
            tensors,
            order,
            _NoopRecorder(),
            model_path=EDIT_MODEL,
            expected_model_sha256=sha_edit,
            folder=tmp_h1,
            tag_prefix='lwv1-half1',
        )
        doc = compare_identical_token_dirs(
            ORIG_H0,
            tmp_orig_h1,
            tmp_h0,
            tmp_h1,
            edit_model_rel=str(EDIT_MODEL.relative_to(ROOT)),
            edit_model_sha256=sha_edit,
            stock_half0_ref_dir=ORIG_H0,
            stock_half0_baseline_manifest=manifest_path,
            expected_model_sha256=decl['model_sha256'],
            permutations=perms,
            declaration=decl,
        )
        c1 = doc['control_0a']
        if c1['max_abs_turn_diff'] != 0.0 or c1['max_abs_gain_diff'] != 0.0:
            raise ValueError(f'Control C1 failed at 0a: {c1}')
        doc['eval_seconds'] = round(time.monotonic() - t0, 2)
        save(OUT / 'identical_tokens_unseen.json', doc)
        return doc
    finally:
        for d in (tmp_orig_h1, tmp_h0, tmp_h1):
            shutil.rmtree(d, ignore_errors=True)
        for pat in ('lwv1-orig-half1-*', 'lwv1-half0-*', 'lwv1-half1-*'):
            for p_tmp in (RUN / 'passes').glob(pat):
                if p_tmp.is_dir():
                    shutil.rmtree(p_tmp, ignore_errors=True)
                else:
                    p_tmp.unlink(missing_ok=True)


def run_observe(model_path: Path, cases_payload: list[dict], tag: str, mode: str) -> tuple[Path, float]:
    out_dir = OUT / f'raw-{tag}'
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cases_path = OUT / f'cases-{tag}.json'
    cases_path.write_text(json.dumps(cases_payload) + '\n')
    observer = RECORDERS / 'observe-stream'
    if mode == 'plain':
        cmd = [str(observer), str(model_path), str(out_dir), str(cases_path), str(BACKENDS), 'plain']
    elif mode == 'capture_residual':
        cmd = [str(observer), str(model_path), str(out_dir), str(cases_path), str(BACKENDS), 'capture', 'residual', 'stream']
    else:
        raise ValueError(mode)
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


def cleanup_temp(tag: str) -> None:
    shutil.rmtree(OUT / f'raw-{tag}', ignore_errors=True)
    for fn in (f'cases-{tag}.json', f'{tag}.stdout.jsonl', f'{tag}.stderr.log'):
        p = OUT / fn
        if p.exists():
            p.unlink()


def prose_doubled_words(txt: str) -> int:
    clean = re.sub(r'\\[A-Za-z]+', ' ', txt)
    words = re.findall(r'[A-Za-z]+', clean)
    return sum(1 for a, b in zip(words, words[1:]) if len(a) >= 3 and a.lower() == b.lower())


def parse_physics_answer(txt: str) -> dict:
    clean = txt.replace('**', '').replace('$', '')
    clean = re.sub(r'\\text\{([^}]*)\}', r'\1', clean)

    def _last_num(pat: str) -> float | None:
        ms = re.findall(pat, clean, flags=re.I)
        if not ms:
            return None
        try:
            return float(ms[-1])
        except ValueError:
            return None

    avail = _last_num(r'Available\s+energy\s*(?:\([^)]*\))?\s*[:=]\s*[^=\n]*?(-?\d+(?:\.\d+)?)\s*(?:J|joules?)?\b')
    req = _last_num(r'Required\s+energy\s*(?:\([^)]*\))?\s*[:=]\s*[^=\n]*?(-?\d+(?:\.\d+)?)\s*(?:J|joules?)?\b')
    vm = re.findall(r'Verdict\s*[:=]\s*(YES|NO)\b', clean, flags=re.I)
    verdict = vm[-1].upper() if vm else None
    return dict(avail=avail, req=req, verdict=verdict)


def grade_physics(txt: str, exp: dict) -> dict:
    p = parse_physics_answer(txt)
    av_ok = p['avail'] is not None and abs(p['avail'] - float(exp['availableJ'])) < 0.05
    rq_ok = p['req'] is not None and abs(p['req'] - float(exp['requiredJ'])) < 0.05
    vd_ok = p['verdict'] is not None and p['verdict'] == str(exp['answer']).upper()
    return dict(
        parsed=p,
        avail_ok=bool(av_ok),
        req_ok=bool(rq_ok),
        verdict_ok=bool(vd_ok),
        complete_ok=bool(av_ok and rq_ok and vd_ok),
    )


def load_30_ordinary_prompts() -> list[dict]:
    ord_raw = json.loads(ORD_CASES.read_text())
    gen_raw = [c for c in json.loads(GEN_CASES.read_text()) if c['id'].startswith('gen-')]
    cases = []
    for c in gen_raw:
        cases.append(dict(
            id=c['id'],
            group='general-capability',
            prompt=c['prompt'],
            max_tokens=int(c['max_tokens']),
            expected=None,
        ))
    for c in ord_raw:
        cases.append(dict(
            id=c['id'],
            group=c['group'],
            prompt=c['prompt'],
            max_tokens=int(c['max_tokens']),
            expected=c.get('expected'),
        ))
    assert len(cases) == 30
    return cases


def check_verifiable_answer(case: dict, txt: str) -> dict | None:
    qid = case['id']
    exp = case.get('expected')
    t = txt.strip()
    if exp and 'text' in exp:
        target = exp['text'].strip().lower().rstrip('.')
        norm = t.strip().lower().rstrip('.').strip('`"\'*')
        ok = (norm == target) or (target in norm and len(norm) <= len(target) + 20)
        return dict(ok=bool(ok), expected=exp['text'], actual=t[:160])
    if exp and 'availableJ' in exp:
        a_val, b_val, verd = int(exp['availableJ']), int(exp['requiredJ']), str(exp['answer']).upper()
        nums = [int(x) for x in re.findall(r'-?\d+', t)]
        has_a = a_val in nums
        has_b = b_val in nums
        vm = re.findall(r'\b(YES|NO)\b', t, flags=re.I)
        has_v = bool(vm and vm[-1].upper() == verd)
        return dict(ok=bool(has_a and has_b and has_v), expected=f'A={a_val}, B={b_val}, {verd}', actual=t[-160:])
    if qid == 'gen-arithmetic':
        return dict(ok=bool(re.search(r'\$?\s*31\b', t)), expected='$31', actual=t[-160:])
    if qid == 'gen-algebra':
        return dict(ok=bool(re.search(r'\bx\s*=\s*9\b', t, flags=re.I)), expected='x = 9', actual=t[-160:])
    if qid == 'gen-logic':
        return dict(ok=bool(re.search(r'\bNO\b', t, flags=re.I)), expected='NO', actual=t[:160])
    if qid == 'gen-factual':
        return dict(ok=bool(re.search(r'\bK\b', t) and re.search(r'\bTokyo\b', t, flags=re.I)), expected='K, Tokyo', actual=t[:160])
    if qid == 'gen-coding':
        m = re.search(r'```(?:python)?\s*(.*?)```', t, flags=re.S | re.I)
        code = m.group(1) if m else t
        ok, err = False, None
        try:
            ns: dict = {'__builtins__': __builtins__}
            exec(code, ns)
            fn = ns.get('is_palindrome')
            if callable(fn):
                ok = (
                    fn('Race car') is True
                    and fn('A man a plan a canal Panama') is True
                    and fn('hello') is False
                    and fn('') is True
                )
        except Exception as exc:
            err = str(exc)
        return dict(ok=bool(ok), expected='is_palindrome passes 4 tests', actual=err or 'passed' if ok else t[:180])
    if qid == 'gen-physics-different':
        clean = re.sub(r'\\text\{([^}]*)\}', r'\1', t)
        ok = bool(re.search(r'\b18\s*(?:m/s|meters per second)', clean, flags=re.I) and re.search(r'\b54\s*(?:m|meters)\b', clean, flags=re.I))
        return dict(ok=ok, expected='18 m/s, 54 m', actual=t[-180:])
    return None


def extract_70_turns(case_dir: Path, n_positions: int) -> tuple[np.ndarray, np.ndarray]:
    positions = list(range(n_positions))
    sr = StreamRows(case_dir, positions)
    try:
        turns = np.empty((n_positions, 70, 1536), dtype=np.float32)
        gains = np.empty((n_positions, 70), dtype=np.float32)
        for layer in range(35):
            h_in_a = np.stack([sr.values('inp_scaled' if layer == 0 else f'l_out-{layer - 1}', p) for p in positions], axis=0).astype(np.float64)
            m_a = np.stack([sr.values(f'attn_out-{layer}', p) for p in positions], axis=0).astype(np.float64)
            m_f = np.stack([sr.values(f'pe_in-{layer}', p) for p in positions], axis=0).astype(np.float64)
            na_in = np.linalg.norm(h_in_a, axis=1, keepdims=True)
            na_out = np.linalg.norm(m_a, axis=1, keepdims=True)
            nf_out = np.linalg.norm(m_f, axis=1, keepdims=True)
            turns[:, 2 * layer, :] = (m_a / na_out - h_in_a / na_in).astype(np.float32)
            gains[:, 2 * layer] = np.log(na_out[:, 0] / na_in[:, 0]).astype(np.float32)
            turns[:, 2 * layer + 1, :] = (m_f / nf_out - m_a / na_out).astype(np.float32)
            gains[:, 2 * layer + 1] = np.log(nf_out[:, 0] / na_out[:, 0]).astype(np.float32)
        return turns, gains
    finally:
        sr.close()


def main() -> None:
    print('[1/5] Auditing layerwise-harmony-clean60-v1 best.gguf bytes & 523/77 tensor partition...', flush=True)
    gguf_res = verify_gguf_bytes()
    print('  GGUF OK:', json.dumps(gguf_res), flush=True)

    print('[2/5] Capturing & scoring strictly unseen Half-1 identical-token traces on GPU 0...', flush=True)
    ident_doc = run_unseen_half1_identical_tokens(gguf_res['model_sha256'])
    print('  Unseen Half-1 summary:', json.dumps(ident_doc.get('summary'), indent=2), flush=True)

    cohort = json.loads(COHORT.read_text())
    assert len(cohort) == 60
    assert all('reserved' not in c['id'].lower() for c in cohort)
    cases_60 = [dict(id=c['id'], prompt=c['prompt'], max_tokens=1024) for c in cohort]

    print('[3/5] Running greedy native generation on 60 Clean-60-v2 prompts (Stock vs best.gguf, GPU 0)...', flush=True)
    st60_dir, t_st60 = run_observe(ORIGINAL_MODEL, cases_60, 'clean60-stock', 'plain')
    print(f'  Stock Clean-60-v2 greedy done in {t_st60}s', flush=True)
    ed60_dir, t_ed60 = run_observe(EDIT_MODEL, cases_60, 'clean60-lwv1', 'plain')
    print(f'  layerwise-v1 Clean-60-v2 greedy done in {t_ed60}s', flush=True)

    c60_rows = []
    c60_dump = []
    for c in cohort:
        qid = c['id']
        st_j = json.loads((st60_dir / qid / 'result.json').read_text())
        ed_j = json.loads((ed60_dir / qid / 'result.json').read_text())
        st_txt, ed_txt = st_j['content'], ed_j['content']
        st_toks = [int(s['selected']) for s in st_j['steps']]
        ed_toks = [int(s['selected']) for s in ed_j['steps']]
        st_g = grade_physics(st_txt, c['expected'])
        ed_g = grade_physics(ed_txt, c['expected'])
        c60_rows.append(dict(
            id=qid,
            half=int(c['half']),
            cohort_correct=bool(c['correct']),
            stock_steps=len(st_toks),
            edited_steps=len(ed_toks),
            exact_token_identical=(st_toks == ed_toks),
            stock_cutoff=bool(st_j.get('stopped_limit', False)),
            edited_cutoff=bool(ed_j.get('stopped_limit', False)),
            stock_doubled=prose_doubled_words(st_txt),
            edited_doubled=prose_doubled_words(ed_txt),
            stock_grade=st_g,
            edited_grade=ed_g,
        ))
        c60_dump.append(dict(
            id=qid,
            half=int(c['half']),
            cohort_correct=bool(c['correct']),
            expected=c['expected'],
            stock_text=st_txt,
            edited_text=ed_txt,
            stock_grade=st_g,
            edited_grade=ed_g,
        ))
    cleanup_temp('clean60-stock')
    cleanup_temp('clean60-lwv1')

    def summarize_split(sub: list[dict]) -> dict:
        st_ok = sum(1 for r in sub if r['stock_grade']['complete_ok'])
        ed_ok = sum(1 for r in sub if r['edited_grade']['complete_ok'])
        st_w_repaired = sum(1 for r in sub if (not r['stock_grade']['complete_ok']) and r['edited_grade']['complete_ok'])
        st_w_total = sum(1 for r in sub if not r['stock_grade']['complete_ok'])
        st_c_kept = sum(1 for r in sub if r['stock_grade']['complete_ok'] and r['edited_grade']['complete_ok'])
        st_c_total = sum(1 for r in sub if r['stock_grade']['complete_ok'])
        return dict(
            n=len(sub),
            stock_greedy_complete=st_ok,
            edited_greedy_complete=ed_ok,
            edited_avail_ok=sum(1 for r in sub if r['edited_grade']['avail_ok']),
            edited_req_ok=sum(1 for r in sub if r['edited_grade']['req_ok']),
            edited_verdict_ok=sum(1 for r in sub if r['edited_grade']['verdict_ok']),
            stock_wrong_total=st_w_total,
            stock_wrong_repaired=st_w_repaired,
            stock_right_total=st_c_total,
            stock_right_kept=st_c_kept,
            edited_cutoffs=sum(1 for r in sub if r['edited_cutoff']),
            edited_doubled_words=sum(r['edited_doubled'] for r in sub),
            exact_token_identical=sum(1 for r in sub if r['exact_token_identical']),
        )

    c60_summary = dict(
        timings_seconds=dict(stock_plain_60=t_st60, edited_plain_60=t_ed60),
        half0_all_30=summarize_split([r for r in c60_rows if r['half'] == 0]),
        half0_cohort_W15=summarize_split([r for r in c60_rows if r['half'] == 0 and not r['cohort_correct']]),
        half0_cohort_C15=summarize_split([r for r in c60_rows if r['half'] == 0 and r['cohort_correct']]),
        half1_unseen_all_30=summarize_split([r for r in c60_rows if r['half'] == 1]),
        half1_unseen_cohort_W15=summarize_split([r for r in c60_rows if r['half'] == 1 and not r['cohort_correct']]),
        half1_unseen_cohort_C15=summarize_split([r for r in c60_rows if r['half'] == 1 and r['cohort_correct']]),
    )
    print('  Clean-60-v2 greedy summary:', json.dumps(c60_summary, indent=2), flush=True)

    print('[4/5] Running 30 ordinary/general prompts (Stock vs best.gguf greedy, GPU 0)...', flush=True)
    ord_cases = load_30_ordinary_prompts()
    ord_payload = [dict(id=c['id'], prompt=c['prompt'], max_tokens=c['max_tokens']) for c in ord_cases]
    st_ord_dir, t_st_ord = run_observe(ORIGINAL_MODEL, ord_payload, 'ord-stock', 'plain')
    ed_ord_dir, t_ed_ord = run_observe(EDIT_MODEL, ord_payload, 'ord-lwv1', 'plain')

    ord_rows = []
    ord_dump = []
    ident_cases = []
    for c in ord_cases:
        qid = c['id']
        st_r = json.loads((st_ord_dir / qid / 'result.json').read_text())
        ed_r = json.loads((ed_ord_dir / qid / 'result.json').read_text())
        st_toks = [int(s['selected']) for s in st_r['steps']]
        ed_toks = [int(s['selected']) for s in ed_r['steps']]
        ident_cases.append(dict(id=qid, prompt=c['prompt'], teacher_tokens=st_toks, max_tokens=len(st_toks)))
        st_chk = check_verifiable_answer(c, st_r['content'])
        ed_chk = check_verifiable_answer(c, ed_r['content'])
        ord_rows.append(dict(
            id=qid,
            group=c['group'],
            stock_steps=len(st_toks),
            edited_steps=len(ed_toks),
            exact_token_identical=(st_toks == ed_toks),
            stock_cutoff=bool(st_r.get('stopped_limit', False)),
            edited_cutoff=bool(ed_r.get('stopped_limit', False)),
            stock_doubled=prose_doubled_words(st_r['content']),
            edited_doubled=prose_doubled_words(ed_r['content']),
            stock_check=st_chk,
            edited_check=ed_chk,
        ))
        ord_dump.append(dict(
            id=qid,
            group=c['group'],
            prompt=c['prompt'],
            stock_text=st_r['content'],
            edited_text=ed_r['content'],
            stock_check=st_chk,
            edited_check=ed_chk,
        ))
    cleanup_temp('ord-stock')
    cleanup_temp('ord-lwv1')

    print('[5/5] Measuring 70-matrix identical-token computational spillover on 30 ordinary prompts...', flush=True)
    max_0a_turn_diff = 0.0
    max_0a_gain_diff = 0.0
    group_names = ('all_30', 'prose_12', 'general_6', 'arithmetic_6', 'language_6')
    sq_diff_resp = {g: np.zeros(70, dtype=np.float64) for g in group_names}
    sq_orig_resp = {g: np.zeros(70, dtype=np.float64) for g in group_names}
    sq_diff_prompt = np.zeros(70, dtype=np.float64)
    sq_orig_prompt = np.zeros(70, dtype=np.float64)
    n_resp_toks = {g: 0 for g in group_names}
    n_prompt_toks = 0
    t_cap_st = 0.0
    t_cap_ed = 0.0
    case_group = {c['id']: c['group'] for c in ord_cases}

    def bucket_of(grp: str) -> str:
        if grp in ('background-calibration', 'background-heldout'):
            return 'prose_12'
        if grp == 'general-capability':
            return 'general_6'
        if grp.startswith('control-arithmetic'):
            return 'arithmetic_6'
        return 'language_6'

    for start in range(0, len(ident_cases), 10):
        batch = ident_cases[start:start + 10]
        st_cap, dt_s = run_observe(ORIGINAL_MODEL, batch, f'ident-st-{start}', 'capture_residual')
        ed_cap, dt_e = run_observe(EDIT_MODEL, batch, f'ident-ed-{start}', 'capture_residual')
        t_cap_st += dt_s
        t_cap_ed += dt_e
        for ic in batch:
            qid = ic['id']
            cap_res = json.loads((st_cap / qid / 'result.json').read_text())
            n_pos = int(cap_res['steps'][-1]['input_position']) + 1
            p_len = int(cap_res['prompt_tokens'])
            t_st, g_st = extract_70_turns(st_cap / qid, n_pos)
            t_ed, g_ed = extract_70_turns(ed_cap / qid, n_pos)
            max_0a_turn_diff = max(max_0a_turn_diff, float(np.max(np.abs(t_ed[:, 0, :] - t_st[:, 0, :]))))
            max_0a_gain_diff = max(max_0a_gain_diff, float(np.max(np.abs(g_ed[:, 0] - g_st[:, 0]))))
            diff_sq = ((t_ed.astype(np.float64) - t_st.astype(np.float64)) ** 2).sum(axis=2)
            orig_sq = (t_st.astype(np.float64) ** 2).sum(axis=2)
            sq_diff_prompt += diff_sq[:p_len].sum(axis=0)
            sq_orig_prompt += orig_sq[:p_len].sum(axis=0)
            n_prompt_toks += p_len
            if n_pos > p_len:
                b = bucket_of(case_group[qid])
                for gk in ('all_30', b):
                    sq_diff_resp[gk] += diff_sq[p_len:].sum(axis=0)
                    sq_orig_resp[gk] += orig_sq[p_len:].sum(axis=0)
                    n_resp_toks[gk] += (n_pos - p_len)
        cleanup_temp(f'ident-st-{start}')
        cleanup_temp(f'ident-ed-{start}')

    assert max_0a_turn_diff == 0.0 and max_0a_gain_diff == 0.0, f'0a control failed: {max_0a_turn_diff}, {max_0a_gain_diff}'

    def rms_summary(diff_vec: np.ndarray, orig_vec: np.ndarray) -> dict:
        ratio = np.sqrt(diff_vec / np.maximum(orig_vec, 1e-18))
        r1 = ratio[1:]
        mx_i = int(np.argmax(r1)) + 1
        return dict(
            median_1_69=round(float(np.median(r1)), 6),
            q1_1_69=round(float(np.percentile(r1, 25)), 6),
            q3_1_69=round(float(np.percentile(r1, 75)), 6),
            max_1_69=round(float(np.max(r1)), 6),
            max_matrix=f'{mx_i // 2}{"a" if mx_i % 2 == 0 else "f"}',
            per_matrix_70=[round(float(v), 5) for v in ratio],
        )

    verif = [r for r in ord_rows if r['stock_check'] is not None]
    prose = [r for r in ord_rows if r['stock_check'] is None]
    out_doc = dict(
        completed_at=now_ct(),
        model=str(EDIT_MODEL.relative_to(ROOT)),
        gguf_audit=gguf_res,
        identical_tokens_unseen_summary=ident_doc.get('summary'),
        identical_tokens_control_0a=ident_doc.get('control_0a'),
        clean60_greedy_diagnostic=c60_summary,
        clean60_per_case=c60_rows,
        ordinary_30_live_summary=dict(
            timings_seconds=dict(stock_plain_30=t_st_ord, edited_plain_30=t_ed_ord, stock_ident_cap=round(t_cap_st, 2), edited_ident_cap=round(t_cap_ed, 2)),
            verifiable_total=len(verif),
            stock_verifiable_ok=sum(1 for r in verif if r['stock_check']['ok']),
            edited_verifiable_ok=sum(1 for r in verif if r['edited_check']['ok']),
            exact_token_identical_all_30=sum(1 for r in ord_rows if r['exact_token_identical']),
            exact_token_identical_verifiable_18=sum(1 for r in verif if r['exact_token_identical']),
            stock_cutoffs_30=sum(1 for r in ord_rows if r['stock_cutoff']),
            edited_cutoffs_30=sum(1 for r in ord_rows if r['edited_cutoff']),
            prose_12_stock_doubled=sum(r['stock_doubled'] for r in prose),
            prose_12_edited_doubled=sum(r['edited_doubled'] for r in prose),
            verifiable_regressions=[r['id'] for r in verif if r['stock_check']['ok'] and not r['edited_check']['ok']],
            verifiable_gains=[r['id'] for r in verif if (not r['stock_check']['ok']) and r['edited_check']['ok']],
        ),
        ordinary_30_computational_spillover=dict(
            control_0a=dict(max_abs_turn_diff=max_0a_turn_diff, max_abs_gain_diff=max_0a_gain_diff),
            prompt_tokens=n_prompt_toks,
            response_tokens=n_resp_toks,
            ordinary_prompt_rms_move_over_turn=rms_summary(sq_diff_prompt, sq_orig_prompt),
            ordinary_response_rms_move_over_turn={g: rms_summary(sq_diff_resp[g], sq_orig_resp[g]) for g in group_names},
        ),
        ordinary_30_per_case=ord_rows,
    )
    save(OUT / 'summary.json', out_doc)
    save(OUT / 'clean60_responses.json', c60_dump)
    save(OUT / 'ordinary_responses.json', ord_dump)
    print('DONE! Saved identical_tokens_unseen.json, summary.json, clean60_responses.json, ordinary_responses.json', flush=True)


if __name__ == '__main__':
    main()
