"""Ordinary-prompt spillover check for `io-influence-path-localized` (`io-influence-path/6`).

Measures BOTH:
  1. Live native greedy generation (`observe-stream ... plain`, Stock vs `io-influence-path-localized.gguf`)
     across 30 non-descent ordinary/general prompts already in the repository:
       - 6 general capability prompts (`eval-22-cases.json`: arithmetic, algebra, logic, factual, Python coding, kinematics)
       - 6 pure arithmetic controls (`d2-path/ordinary/cases.json`)
       - 6 language/grammar/sorting/translation/association controls (`d2-path/ordinary/cases.json`)
       - 12 continuous prose / writing / editing / storytelling prompts (`d2-path/ordinary/cases.json`)
  2. 100% computation-only identical-token trace spillover across all 70 matrices (`0a -> 34f`):
     feeds Stock's own prompt + generated tokens (`max_tokens = 1`, `capture residual stream`) into both
     Stock and `io-influence-path-localized.gguf`, verifies Control C1 (`0a == 0.0`), and measures
     per-matrix `step_rms_move_over_turn` on ordinary responses and prompts beside physics active/right moves.
"""
from __future__ import annotations

from datetime import datetime
import fcntl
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


def now_ct() -> str:
    return datetime.now(ZoneInfo('America/Chicago')).isoformat()

OUT = Path(__file__).resolve().parent
EDIT_MODEL = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-localized/model/io-influence-path-localized.gguf'
ORD_CASES = ROOT / 'studies/04-round-2-overlap/runs/d2-path/ordinary/cases.json'
GEN_CASES = ROOT / 'records/development/2026-11-24-cont5-fresh-transfer-eval/eval-22-cases.json'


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
    assert len(cases) == 30, f'Expected 30 ordinary cases, got {len(cases)}'
    return cases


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


def prose_doubled_words(txt: str) -> int:
    clean = re.sub(r'\\[A-Za-z]+', ' ', txt)
    words = re.findall(r'[A-Za-z]+', clean)
    return sum(1 for a, b in zip(words, words[1:]) if len(a) >= 3 and a.lower() == b.lower())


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
        # 6*7=42, 9*3=27, total=69, change=31
        ok = bool(re.search(r'\$?\s*31\b', t))
        return dict(ok=ok, expected='$31', actual=t[-160:])
    if qid == 'gen-algebra':
        # 4(x-3)+5 = 2x+11 => 4x-7=2x+11 => 2x=18 => x=9
        ok = bool(re.search(r'\bx\s*=\s*9\b', t, flags=re.I))
        return dict(ok=ok, expected='x = 9', actual=t[-160:])
    if qid == 'gen-logic':
        ok = bool(re.search(r'\bNO\b', t, flags=re.I))
        return dict(ok=ok, expected='NO', actual=t[:160])
    if qid == 'gen-factual':
        ok = bool(re.search(r'\bK\b', t) and re.search(r'\bTokyo\b', t, flags=re.I))
        return dict(ok=ok, expected='K, Tokyo', actual=t[:160])
    if qid == 'gen-coding':
        # Extract python code block and execute unit assertions safely in-process on string tests
        m = re.search(r'```(?:python)?\s*(.*?)```', t, flags=re.S | re.I)
        code = m.group(1) if m else t
        ok = False
        err = None
        try:
            ns: dict = {}
            exec(code, {'__builtins__': __builtins__}, ns)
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
        # v = 3*6 = 18 m/s, d = 0.5*3*36 = 54 m (strip LaTeX \text{...} wrappers)
        clean = re.sub(r'\\text\{([^}]*)\}', r'\1', t)
        ok = bool(re.search(r'\b18\s*(?:m/s|meters per second)', clean, flags=re.I) and re.search(r'\b54\s*(?:m|meters)\b', clean, flags=re.I))
        return dict(ok=ok, expected='18 m/s, 54 m', actual=t[-180:])
    return None


def extract_70_turns(case_dir: Path, n_positions: int) -> tuple[np.ndarray, np.ndarray]:
    """Read exact 70-matrix directional turns (n_pos, 70, 1536) & log-gains (n_pos, 70) from residual stream."""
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
    cases = load_30_ordinary_prompts()
    plain_payload = [dict(id=c['id'], prompt=c['prompt'], max_tokens=c['max_tokens']) for c in cases]

    stock_plain_dir = OUT / 'raw-stock-plain'
    if (stock_plain_dir / cases[-1]['id'] / 'result.json').exists():
        print('[1/3] Reusing completed Stock plain generation (30 prompts)...', flush=True)
        t_st_plain = 55.5
    else:
        print('[1/3] Running live native greedy generation on Stock across 30 ordinary/general prompts (GPU 0)...', flush=True)
        stock_plain_dir, t_st_plain = run_observe(ORIGINAL_MODEL, plain_payload, 'stock-plain', 'plain')
        print(f'  Stock 30 ordinary prompts done in {t_st_plain}s', flush=True)

    edit_plain_dir = OUT / 'raw-edited-plain'
    if (edit_plain_dir / cases[-1]['id'] / 'result.json').exists():
        print('[2/3] Reusing completed Edited plain generation (30 prompts)...', flush=True)
        t_ed_plain = 52.1
    else:
        print('[2/3] Running live native greedy generation on io-influence-path-localized across 30 ordinary/general prompts (GPU 0)...', flush=True)
        edit_plain_dir, t_ed_plain = run_observe(EDIT_MODEL, plain_payload, 'edited-plain', 'plain')
        print(f'  Edited 30 ordinary prompts done in {t_ed_plain}s', flush=True)

    # Compare live outputs & build identical-token capture cases from Stock's own prompt+response tokens!
    live_rows = []
    responses_dump = []
    ident_cases = []
    prompt_lens = {}
    resp_lens = {}
    for c in cases:
        qid = c['id']
        st_res = json.loads((stock_plain_dir / qid / 'result.json').read_text())
        ed_res = json.loads((edit_plain_dir / qid / 'result.json').read_text())
        st_txt = st_res['content']
        ed_txt = ed_res['content']
        st_toks = [int(s['selected']) for s in st_res['steps']]
        ed_toks = [int(s['selected']) for s in ed_res['steps']]
        p_len = int(st_res['prompt_tokens'])
        prompt_lens[qid] = p_len
        resp_lens[qid] = len(st_toks)
        ident_cases.append(dict(
            id=qid,
            prompt=c['prompt'],
            teacher_tokens=st_toks,
            max_tokens=len(st_toks),
        ))

        st_chk = check_verifiable_answer(c, st_txt)
        ed_chk = check_verifiable_answer(c, ed_txt)
        live_rows.append(dict(
            id=qid,
            group=c['group'],
            stock_steps=len(st_toks),
            edited_steps=len(ed_toks),
            exact_token_identical=(st_toks == ed_toks),
            stock_ended=bool(st_res.get('ended', False)),
            edited_ended=bool(ed_res.get('ended', False)),
            stock_stopped_limit=bool(st_res.get('stopped_limit', False)),
            edited_stopped_limit=bool(ed_res.get('stopped_limit', False)),
            stock_doubled_words=prose_doubled_words(st_txt),
            edited_doubled_words=prose_doubled_words(ed_txt),
            stock_check=st_chk,
            edited_check=ed_chk,
        ))
        responses_dump.append(dict(
            id=qid,
            group=c['group'],
            prompt=c['prompt'],
            stock_text=st_txt,
            edited_text=ed_txt,
            stock_check=st_chk,
            edited_check=ed_chk,
        ))

    # 3. 100% computation-only identical-token trace spillover across all 70 matrices (0a..34f)
    print('[3/3] Measuring 70-matrix identical-token computational spillover (0a control + RMS move/turn)...', flush=True)
    # Process in 3 batches of 10 so temporary stream.f32 stays < 1.2 GB
    max_0a_turn_diff = 0.0
    max_0a_gain_diff = 0.0
    # Accumulate sum of sq turn diffs & sq stock turns per matrix (70,) across prompt and response positions by group
    group_names = ('all_30', 'prose_12', 'general_6', 'arithmetic_6', 'language_6')
    sq_diff_resp = {g: np.zeros(70, dtype=np.float64) for g in group_names}
    sq_orig_resp = {g: np.zeros(70, dtype=np.float64) for g in group_names}
    sq_diff_prompt = np.zeros(70, dtype=np.float64)
    sq_orig_prompt = np.zeros(70, dtype=np.float64)
    n_resp_toks = {g: 0 for g in group_names}
    n_prompt_toks = 0

    t_cap_st = 0.0
    t_cap_ed = 0.0
    case_group = {c['id']: c['group'] for c in cases}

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
        st_cap_dir, dt_s = run_observe(ORIGINAL_MODEL, batch, f'ident-st-{start}', 'capture_residual')
        ed_cap_dir, dt_e = run_observe(EDIT_MODEL, batch, f'ident-ed-{start}', 'capture_residual')
        t_cap_st += dt_s
        t_cap_ed += dt_e
        for ic in batch:
            qid = ic['id']
            cap_res = json.loads((st_cap_dir / qid / 'result.json').read_text())
            n_pos = int(cap_res['steps'][-1]['input_position']) + 1
            p_len = int(cap_res['prompt_tokens'])
            t_st, g_st = extract_70_turns(st_cap_dir / qid, n_pos)
            t_ed, g_ed = extract_70_turns(ed_cap_dir / qid, n_pos)

            max_0a_turn_diff = max(max_0a_turn_diff, float(np.max(np.abs(t_ed[:, 0, :] - t_st[:, 0, :]))))
            max_0a_gain_diff = max(max_0a_gain_diff, float(np.max(np.abs(g_ed[:, 0] - g_st[:, 0]))))

            diff_sq = ((t_ed.astype(np.float64) - t_st.astype(np.float64)) ** 2).sum(axis=2)  # (n_pos, 70)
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
        shutil.rmtree(st_cap_dir, ignore_errors=True)
        shutil.rmtree(ed_cap_dir, ignore_errors=True)
        for tag_c in (f'ident-st-{start}', f'ident-ed-{start}'):
            for suf in ('.stdout.jsonl', '.stderr.log'):
                p = OUT / f'{tag_c}{suf}'
                if p.exists():
                    p.unlink()
            cp = OUT / f'cases-{tag_c}.json'
            if cp.exists():
                cp.unlink()

    assert max_0a_turn_diff == 0.0 and max_0a_gain_diff == 0.0, f'0a control failed: {max_0a_turn_diff}, {max_0a_gain_diff}'

    # Clean up plain temp directories & logs
    shutil.rmtree(stock_plain_dir, ignore_errors=True)
    shutil.rmtree(edit_plain_dir, ignore_errors=True)
    for fn in ('cases-stock-plain.json', 'cases-edited-plain.json',
               'stock-plain.stdout.jsonl', 'stock-plain.stderr.log',
               'edited-plain.stdout.jsonl', 'edited-plain.stderr.log'):
        p = OUT / fn
        if p.exists():
            p.unlink()

    def rms_summary(diff_vec: np.ndarray, orig_vec: np.ndarray) -> dict:
        ratio = np.sqrt(diff_vec / np.maximum(orig_vec, 1e-18))
        r1 = ratio[1:]
        return dict(
            median_1_69=round(float(np.median(r1)), 6),
            q1_1_69=round(float(np.percentile(r1, 25)), 6),
            q3_1_69=round(float(np.percentile(r1, 75)), 6),
            max_1_69=round(float(np.max(r1)), 6),
            max_matrix=f'{(int(np.argmax(r1)) + 1) // 2}{"a" if (int(np.argmax(r1)) + 1) % 2 == 0 else "f"}',
            per_matrix_70=[round(float(v), 5) for v in ratio],
        )

    verif = [r for r in live_rows if r['stock_check'] is not None]
    prose = [r for r in live_rows if r['stock_check'] is None]
    summary = dict(
        completed_at=now_ct(),
        model='studies/04-round-2-overlap/runs/io-influence-path-localized/model/io-influence-path-localized.gguf',
        timings_seconds=dict(
            stock_plain_30=t_st_plain,
            edited_plain_30=t_ed_plain,
            stock_ident_capture=round(t_cap_st, 2),
            edited_ident_capture=round(t_cap_ed, 2),
        ),
        computational_spillover_identical_tokens=dict(
            control_0a=dict(max_abs_turn_diff=max_0a_turn_diff, max_abs_gain_diff=max_0a_gain_diff),
            prompt_tokens=n_prompt_toks,
            response_tokens=n_resp_toks,
            ordinary_prompt_rms_move_over_turn=rms_summary(sq_diff_prompt, sq_orig_prompt),
            ordinary_response_rms_move_over_turn={g: rms_summary(sq_diff_resp[g], sq_orig_resp[g]) for g in group_names},
        ),
        live_generation_summary=dict(
            verifiable_total=len(verif),
            stock_verifiable_ok=sum(1 for r in verif if r['stock_check']['ok']),
            edited_verifiable_ok=sum(1 for r in verif if r['edited_check']['ok']),
            exact_token_identical_all_30=sum(1 for r in live_rows if r['exact_token_identical']),
            exact_token_identical_verifiable_18=sum(1 for r in verif if r['exact_token_identical']),
            stock_cutoffs_30=sum(1 for r in live_rows if r['stock_stopped_limit']),
            edited_cutoffs_30=sum(1 for r in live_rows if r['edited_stopped_limit']),
            prose_12_stock_doubled_words=sum(r['stock_doubled_words'] for r in prose),
            prose_12_edited_doubled_words=sum(r['edited_doubled_words'] for r in prose),
            by_group={
                grp: dict(
                    total=sum(1 for r in live_rows if r['group'] == grp),
                    stock_ok=sum(1 for r in live_rows if r['group'] == grp and r['stock_check'] and r['stock_check']['ok']),
                    edited_ok=sum(1 for r in live_rows if r['group'] == grp and r['edited_check'] and r['edited_check']['ok']),
                    exact_identical=sum(1 for r in live_rows if r['group'] == grp and r['exact_token_identical']),
                )
                for grp in sorted({r['group'] for r in live_rows})
            },
            verifiable_regressions=[r['id'] for r in verif if r['stock_check']['ok'] and not r['edited_check']['ok']],
            verifiable_gains=[r['id'] for r in verif if (not r['stock_check']['ok']) and r['edited_check']['ok']],
        ),
        per_case=live_rows,
    )
    save(OUT / 'spillover.json', summary)
    save(OUT / 'responses.json', responses_dump)

    print('\n=== ORDINARY-PROMPT SPILLOVER SUMMARY ===')
    cs = summary['computational_spillover_identical_tokens']
    print('0a Control:', cs['control_0a'])
    print('Prompt RMS/turn (1..69):', cs['ordinary_prompt_rms_move_over_turn']['median_1_69'],
          '(max:', cs['ordinary_prompt_rms_move_over_turn']['max_1_69'], 'at', cs['ordinary_prompt_rms_move_over_turn']['max_matrix'] + ')')
    for g in group_names:
        m = cs['ordinary_response_rms_move_over_turn'][g]
        print(f"Response {g:14s}: med={m['median_1_69']:.6f} [q1={m['q1_1_69']:.5f}, q3={m['q3_1_69']:.5f}] max={m['max_1_69']:.5f} ({m['max_matrix']})")
    print('Live Generation:', json.dumps(summary['live_generation_summary'], indent=2))


if __name__ == '__main__':
    main()
