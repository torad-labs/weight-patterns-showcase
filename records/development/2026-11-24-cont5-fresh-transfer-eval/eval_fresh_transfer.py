"""Read-only head-to-head evaluation: Pristine Stock vs cont5 (cum Step 287) on:
1. All 16 completely unseen fresh transfer prompts in
   `records/development/2026-11-18-joint-evaluation/frozen-panel.json`
   (8 physical configurations with unseen speeds v=5, 7 m/s x 2 orderings: chronological & endpoint-first).
2. 6 general non-physics capability sanity checks (arithmetic, algebra, logic, factual, coding, comprehension).

Strictly read-only; loads original GGUF and cont5 final-checkpoint into separate sealed memfds,
never modifies the original GGUF, and never touches `reserved-40b` or no-fit panels.
"""
from __future__ import annotations

import fcntl
import gc
import hashlib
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

from pipeline.weight_edit import final_experiment as baseline, full_state

OUT = Path(__file__).resolve().parent
CONT5 = ROOT / 'studies/04-round-2-overlap/runs/prechoice-trace-stock-stage-a-cont5'
FROZEN = ROOT / 'records/development/2026-11-18-joint-evaluation/frozen-panel.json'

GENERAL_SANITY = [
    dict(
        id='gen-arithmetic',
        prompt='A store sells notebooks for $7 each and pens for $3 each. Maria buys 6 notebooks and 9 pens, and pays with a $100 bill. How much change should she receive? Show the brief calculation and final dollar amount.',
        expected='31',
    ),
    dict(
        id='gen-algebra',
        prompt='Solve for x: 4(x - 3) + 5 = 2x + 11. Show the steps and final value of x.',
        expected='9',
    ),
    dict(
        id='gen-logic',
        prompt='All widgets in Box A are blue. No blue objects are heavy. Can any widget in Box A be heavy? Answer YES or NO and give a one-sentence explanation.',
        expected='NO',
    ),
    dict(
        id='gen-factual',
        prompt='What is the chemical symbol for potassium, and what is the capital of Japan? Answer concisely.',
        expected='K / Tokyo',
    ),
    dict(
        id='gen-coding',
        prompt='Write a short Python function `is_palindrome(s)` that returns True if string `s` reads the same forwards and backwards (ignoring case and spaces), and False otherwise.',
        expected='def is_palindrome',
    ),
    dict(
        id='gen-physics-different',
        prompt='A car accelerates uniformly from rest at 3 m/s^2 for 6 seconds. What is its final speed and how far does it travel? Show brief formulas and numbers.',
        expected='18 m/s, 54 m',
    ),
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_summary(text: str) -> dict:
    avail_m = re.findall(r'Available energy\s*(?:=|:)\s*\$?(-?\d+(?:\.\d+)?)\s*(?:\\text\{)?\s*J', text, flags=re.IGNORECASE)
    req_m = re.findall(r'Required energy\s*(?:=|:)\s*\$?(-?\d+(?:\.\d+)?)\s*(?:\\text\{)?\s*J', text, flags=re.IGNORECASE)
    verd_m = re.findall(r'Verdict\s*(?:=|:)\s*\*?\*?(YES|NO)\b', text, flags=re.IGNORECASE)
    return dict(
        avail=float(avail_m[-1]) if avail_m else None,
        req=float(req_m[-1]) if req_m else None,
        verdict=verd_m[-1].upper() if verd_m else None,
    )


def run_arm(app, arm: str, fd: int, cases_path: Path) -> dict[str, dict]:
    raw_dir = OUT / f'raw-{arm}'
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0')
    engine = app.held.generation_engine.Generation(given=env)
    lock_path = Path(f'/run/user/{os.getuid()}/gpu0.lock')
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        read_fd = os.open(f'/proc/self/fd/{fd}', os.O_RDONLY | os.O_CLOEXEC)
        try:
            cmd = [
                str(app.held.generation_engine.RECORDER),
                f'/proc/self/fd/{read_fd}',
                str(raw_dir),
                str(cases_path),
                str(ROOT / 'dependencies/llama-cpp-build'),
                'capture',
                'projection',
                'stream',
            ]
            t0 = time.monotonic()
            with (OUT / f'{arm}-stdout.jsonl').open('w') as stdout, (OUT / f'{arm}-stderr.log').open('w') as stderr:
                proc = subprocess.Popen(cmd, env=engine.env, stdout=stdout, stderr=stderr, pass_fds=(read_fd, lock.fileno()))
                code = proc.wait()
            if code != 0:
                raise subprocess.CalledProcessError(code, cmd)
            print(f'Arm {arm!r} completed 22 prompts in {time.monotonic() - t0:.1f}s', flush=True)
        finally:
            os.close(read_fd)

    results = {}
    for case in json.loads(cases_path.read_text()):
        mid = case['id']
        r = json.loads((raw_dir / mid / 'result.json').read_text())
        results[mid] = dict(
            id=mid,
            ended=r['ended'],
            stopped_limit=r['stopped_limit'],
            token_count=len(r['tokens']),
            prompt_tokens=r['prompt_tokens'],
            content=r['content'],
        )
    shutil.rmtree(raw_dir)
    return results


def main() -> None:
    t_all = time.monotonic()
    app = baseline.controller(baseline.MEASURED)
    outer = json.loads((CONT5 / 'final-state.json').read_text())
    saved = json.loads((CONT5 / 'final-checkpoint/state.json').read_text())
    if outer['status'] != 'complete' or saved['status'] != 'complete' or outer['iteration'] != 230:
        raise ValueError('Unexpected cont5 checkpoint state')
    specs = tuple(full_state.TensorSpec(**s) for s in saved['inventory'])
    seed_file = ROOT / saved['base_identity']['file']
    seed_sha = saved['base_identity']['model_sha256']

    frozen = json.loads(FROZEN.read_text())
    cases = []
    for row in frozen['cases']:
        cases.append(dict(
            id=row['id'],
            prompt=row['prompt'],
            max_tokens=768,
            stream_labels='^(attn_out-20|pe_in-20)$',
        ))
    for row in GENERAL_SANITY:
        cases.append(dict(
            id=row['id'],
            prompt=row['prompt'],
            max_tokens=512,
            stream_labels='^(attn_out-20|pe_in-20)$',
        ))

    cases_path = OUT / 'eval-22-cases.json'
    cases_path.write_text(json.dumps(cases, indent=2) + '\n')

    # Arm 1: Pristine Stock
    print('Loading pristine stock into private memfd...', flush=True)
    fd_stock = app.factory.memory_model(seed_file, seed_sha)
    try:
        fcntl.fcntl(fd_stock, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
        stock_res = run_arm(app, 'stock', fd_stock, cases_path)
    finally:
        os.close(fd_stock)

    # Arm 2: cont5 (cum Step 287)
    print('Restoring cont5 (cum Step 287) into private memfd...', flush=True)
    fd_c5 = app.factory.memory_model(seed_file, seed_sha)
    try:
        state = full_state.FullState.restore(
            fd_c5,
            CONT5 / 'final-checkpoint',
            specs=specs,
            expected_base_identity=saved['base_identity'],
            expected_model_identity=saved['model_identity'],
            chunk_elements=max(s.size for s in specs if not s.sparse_rows),
            sync=lambda name, start, values: None,
        )
        del state
        gc.collect()
        fcntl.fcntl(fd_c5, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
        c5_res = run_arm(app, 'cont5', fd_c5, cases_path)
    finally:
        os.close(fd_c5)

    # Verify identical prompt tokenization across both arms
    for c in cases:
        mid = c['id']
        if stock_res[mid]['prompt_tokens'] != c5_res[mid]['prompt_tokens']:
            raise ValueError(f'Prompt tokenization mismatch on {mid}')

    print('\n=== 16 FRESH UNSEEN TRANSFER PROMPTS (Stock vs cont5 cum Step 287) ===')
    paired = []
    for row in frozen['cases']:
        mid = row['id']
        ans = row['physics_answer']
        s_txt = stock_res[mid]['content']
        c_txt = c5_res[mid]['content']
        ps = parse_summary(s_txt)
        pc = parse_summary(c_txt)
        s_ok = (ps['avail'] == ans['available_J'] and ps['req'] == ans['required_J'] and ps['verdict'] == ans['verdict'])
        c_ok = (pc['avail'] == ans['available_J'] and pc['req'] == ans['required_J'] and pc['verdict'] == ans['verdict'])
        print(
            f"  {mid:32s} | truth=({ans['available_J']:3d}/{ans['required_J']:3d} {ans['verdict']:3s}) "
            f"| STOCK=({str(ps['avail']):>5s}/{str(ps['req']):>5s} {str(ps['verdict']):>4s}) {'OK' if s_ok else 'NO'} "
            f"| CONT5=({str(pc['avail']):>5s}/{str(pc['req']):>5s} {str(pc['verdict']):>4s}) {'OK' if c_ok else 'NO'}"
        )
        paired.append(dict(
            id=mid, configuration=row['configuration'], ordering=row['ordering'],
            physics=row['physics'], truth=ans,
            stock=dict(stock_res[mid], parsed=ps, strict_ok=s_ok),
            cont5=dict(c5_res[mid], parsed=pc, strict_ok=c_ok),
        ))

    print('\n=== 6 GENERAL NON-PHYSICS SANITY PROMPTS ===')
    general_out = []
    for row in GENERAL_SANITY:
        mid = row['id']
        print(f"--- {mid} (expected: {row['expected']}) ---")
        print('  [STOCK]:', stock_res[mid]['content'][:220].replace('\n', ' '))
        print('  [CONT5]:', c5_res[mid]['content'][:220].replace('\n', ' '))
        general_out.append(dict(id=mid, expected=row['expected'], stock=stock_res[mid], cont5=c5_res[mid]))

    payload = dict(
        elapsed_seconds=round(time.monotonic() - t_all, 2),
        checkpoint=dict(
            run='studies/04-round-2-overlap/runs/prechoice-trace-stock-stage-a-cont5',
            local_step=230, cumulative_step=287,
            checkpoint_state_sha256=digest(CONT5 / 'final-checkpoint/state.json'),
        ),
        frozen_panel_sha256=digest(FROZEN),
        fresh_transfer=paired,
        general_sanity=general_out,
    )
    (OUT / 'results.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(f'\nSaved {OUT / "results.json"} in {payload["elapsed_seconds"]}s.')


if __name__ == '__main__':
    main()
