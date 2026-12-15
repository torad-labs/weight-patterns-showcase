"""Side-by-side pilot on GPU 0: Way A (un-nudged Stock sampling, temp=0.7, top_p=0.95)
vs Way B (light physics nudge in prompt during generation only, greedy temp=0.0) across
20 diverse questions (`5` each at `drop = 1, 2, 3, 4`, balanced YES/NO).

Goal: measure exact every-piece-clean native yield across all drop heights so we can
harvest a balanced >= 40-answer 100%-clean native Stock C cohort (100% Gemma 4 E2B's own
computation, zero external teacher text).
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from harvest_clean_cohort import FLAW_PATTERNS, TEMPLATE, build_balanced_200_grid, now_ct, parse_summary

NUDGE_PREFIX = (
    'Physics reminder: during a downward descent, gravitational potential energy decreases '
    'and converts into kinetic energy (so kinetic energy increases by m*g*h_drop); '
    'the start is the top of the descent and the rough horizontal section is at the bottom of the descent.\n\n'
)


def real_doubled_words(txt: str) -> int:
    # Only flag genuine adjacent repeated words separated solely by whitespace (not parentheticals like "energy (Energy ...)")
    return len(re.findall(r'\b([A-Za-z]{3,})\s+\1\b', txt, flags=re.I))


def strict_audit(case: dict, res: dict) -> dict:
    txt = res.get('content', '')
    tr = case['truth']
    parsed = parse_summary(txt)
    ended = bool(res.get('ended', False)) and not bool(res.get('stopped_limit', False))
    steps = len(res.get('steps', []))
    dbl = real_doubled_words(txt)

    ok_final = (
        ended
        and parsed['avail'] is not None and abs(parsed['avail'] - tr['avail']) < 1e-6
        and parsed['req'] is not None and abs(parsed['req'] - tr['req']) < 1e-6
        and parsed['verdict'] == tr['verdict']
    )
    flaws = [k for k, pat in FLAW_PATTERNS.items() if re.search(pat, txt, re.I)]
    has_ke = bool(re.search(rf'\b{tr["ke"]}\b', txt))
    has_ped = bool(re.search(rf'\b{tr["ped"]}\b', txt))
    has_ke1 = bool(re.search(rf'\b{tr["ke1"]}\b', txt))
    # Ensure no explicit subtraction of descent PE (e.g. "KE_i - mgh") in clean_c
    if re.search(r'KE_?i\s*-\s*mgh|KE_?i\s*-\s*PE', txt, re.I):
        flaws.append('descent_minus_formula')

    is_clean = bool(ok_final and not flaws and has_ke and has_ped and has_ke1 and dbl == 0 and steps <= 560)
    if ok_final and not is_clean:
        if not has_ke:
            flaws.append('missing_ke')
        if not has_ped:
            flaws.append('missing_ped')
        if not has_ke1:
            flaws.append('missing_ke1')
        if dbl > 0:
            flaws.append(f'doubled_{dbl}')
        if steps > 560:
            flaws.append(f'verbose_{steps}')
    return dict(
        id=case['id'],
        parameters=case['parameters'],
        expected=case['expected'],
        ok_final=ok_final,
        is_clean=is_clean,
        flaws=flaws,
        steps=steps,
        ended=ended,
        parsed=parsed,
    )


def run_plain(payload: list[dict], tag: str) -> tuple[Path, float]:
    out_dir = OUT / f'raw-{tag}'
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cases_path = OUT / f'cases-{tag}.json'
    cases_path.write_text(json.dumps(payload) + '\n')
    observer = RECORDERS / 'observe-stream'
    cmd = [str(observer), str(ORIGINAL_MODEL), str(out_dir), str(cases_path), str(BACKENDS), 'plain']
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', GGML_CUDA_DISABLE_FUSION='1')
    read_through(ORIGINAL_MODEL)
    lock_path = Path(f'/run/user/{os.getuid()}/gpu0.lock')
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t0 = time.monotonic()
        with (OUT / f'{tag}.stdout.jsonl').open('w') as stdout, (OUT / f'{tag}.stderr.log').open('w') as stderr:
            subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True)
        elapsed = round(time.monotonic() - t0, 2)
    return out_dir, elapsed


def main() -> None:
    all_200 = build_balanced_200_grid()
    # Select 20 diverse questions: 5 per drop (1, 2, 3, 4), alternating YES/NO
    pilot = []
    for d in (1, 2, 3, 4):
        sub = [c for c in all_200 if c['parameters']['drop'] == d]
        ys = [c for c in sub if c['expected']['answer'] == 'YES']
        ns = [c for c in sub if c['expected']['answer'] == 'NO']
        ch = ys[:3] + ns[:2]
        if len(ch) < 5:
            ch += (ys[3:] + ns[2:])[:5 - len(ch)]
        pilot.extend(ch)
    assert len(pilot) == 20

    # Way B: Light physics nudge, greedy temp=0.0 (20 calls, ~75s)
    payload_b = [
        dict(id=f'nudged-{c["id"]}', prompt=NUDGE_PREFIX + c['prompt'], max_tokens=768)
        for c in pilot
    ]
    print('[Way B] Running 20 lightly-nudged greedy Stock questions on GPU 0...', flush=True)
    dir_b, sec_b = run_plain(payload_b, 'pilot-way-b')
    res_b = []
    clean_b = []
    for c in pilot:
        cid = f'nudged-{c["id"]}'
        r = json.loads((dir_b / cid / 'result.json').read_text())
        aud = strict_audit(c, r)
        res_b.append(aud)
        if aud['is_clean']:
            clean_b.append(dict(**aud, prompt=c['prompt'], content=r['content'], recorded_tokens=[int(s['selected']) for s in r['steps']]))
    shutil.rmtree(dir_b, ignore_errors=True)
    print(f'  Way B ({sec_b:.1f}s): ok_final={sum(a["ok_final"] for a in res_b)}/20, CLEAN={len(clean_b)}/20', flush=True)
    for d in (1, 2, 3, 4):
        sub = [a for a in res_b if a['parameters']['drop'] == d]
        print(f'    drop={d}: ok_final={sum(a["ok_final"] for a in sub)}/5, clean={sum(a["is_clean"] for a in sub)}/5', flush=True)

    # Way A: ZERO prompt nudge, temperature=0.7, top_p=0.95, 4 seeds per question (80 calls, ~4.5 min)
    payload_a = []
    meta_a = []
    for c in pilot:
        for s_idx, seed in enumerate((101, 202, 303, 404)):
            cid = f'samp-s{s_idx}-{c["id"]}'
            payload_a.append(dict(id=cid, prompt=c['prompt'], max_tokens=768, temperature=0.7, top_p=0.95, seed=seed))
            meta_a.append((cid, seed, c))
    print('[Way A] Running 80 un-nudged sampled Stock completions (20 questions x 4 seeds, temp=0.7) on GPU 0...', flush=True)
    dir_a, sec_a = run_plain(payload_a, 'pilot-way-a')
    res_a = []
    clean_a = []
    clean_a_qids = set()
    for cid, seed, c in meta_a:
        r = json.loads((dir_a / cid / 'result.json').read_text())
        aud = strict_audit(c, r)
        aud['seed'] = seed
        res_a.append(aud)
        if aud['is_clean']:
            clean_a_qids.add(c['id'])
            clean_a.append(dict(**aud, prompt=c['prompt'], content=r['content'], recorded_tokens=[int(s['selected']) for s in r['steps']]))
    shutil.rmtree(dir_a, ignore_errors=True)
    print(f'  Way A ({sec_a:.1f}s): ok_final={sum(a["ok_final"] for a in res_a)}/80, CLEAN={len(clean_a)}/80 across {len(clean_a_qids)}/20 unique questions!', flush=True)
    for d in (1, 2, 3, 4):
        sub = [a for a in res_a if a['parameters']['drop'] == d]
        uq = {a['id'] for a in sub if a['is_clean']}
        print(f'    drop={d}: ok_final={sum(a["ok_final"] for a in sub)}/20, clean={sum(a["is_clean"] for a in sub)}/20 ({len(uq)}/5 questions)', flush=True)

    for tag in ('pilot-way-a', 'pilot-way-b'):
        for suf in (f'cases-{tag}.json', f'{tag}.stdout.jsonl', f'{tag}.stderr.log'):
            p = OUT / suf
            if p.exists():
                p.unlink()

    save(OUT / 'pilot-way-a-vs-b.json', dict(
        completed_at=now_ct(),
        way_b=dict(seconds=sec_b, ok_final=sum(a['ok_final'] for a in res_b), clean=len(clean_b), audits=res_b),
        way_a=dict(seconds=sec_a, ok_final=sum(a['ok_final'] for a in res_a), clean=len(clean_a), unique_clean_questions=len(clean_a_qids), audits=res_a),
    ))
    save(OUT / 'pilot-clean-way-b.json', clean_b)
    save(OUT / 'pilot-clean-way-a.json', clean_a)


if __name__ == '__main__':
    main()
