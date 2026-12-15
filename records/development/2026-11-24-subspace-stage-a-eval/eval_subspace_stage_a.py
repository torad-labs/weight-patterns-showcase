"""Read-only evaluation of `subspace-trace-stock-stage-a-v2` Step-11 BF16 checkpoint
head-to-head against Pristine Stock and 287-update `cont5` on:
  1. All 30 development prompts (`witnesses.json`: 1 fit + 14 unseen wrong + 15 originally correct)
  2. All 12 brand-new unseen numbers (`eval_novel_numbers.py`: m=2..7, v=4..12, drop=2..4, rise=1..5)
  3. All 6 general non-physics sanity prompts (arithmetic, algebra, logic, factual, Python, kinematics)

Strictly read-only; restores Step-11 checkpoint into a private sealed memfd (never modifying the
original GGUF) and never touches `reserved-40b` or no-fit panels.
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
SUBRUN = ROOT / 'studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2'
DEV_CASES = ROOT / 'records/development/2026-11-24-cont5-dev-cohort-eval/dev-30-cases.json'
NOVEL_CASES = ROOT / 'records/development/2026-11-24-cont5-fresh-transfer-eval/novel-12-cases.json'
GEN_CASES = ROOT / 'records/development/2026-11-24-cont5-fresh-transfer-eval/eval-22-cases.json'
WITNESSES = ROOT / 'records/development/2026-11-18-original-operation-witnesses/witnesses.json'
INPUTS = ROOT / 'studies/04-round-2-overlap/inputs/acquisition'
NOVEL_REF = ROOT / 'records/development/2026-11-24-cont5-fresh-transfer-eval/novel_results.json'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_summary(text: str) -> dict:
    avail_m = re.findall(r'Available energy\s*=\s*(-?\d+(?:\.\d+)?)\s*J', text, flags=re.IGNORECASE)
    req_m = re.findall(r'Required energy\s*=\s*(-?\d+(?:\.\d+)?)\s*J', text, flags=re.IGNORECASE)
    verd_m = re.findall(r'Verdict\s*=\s*(YES|NO)\b', text, flags=re.IGNORECASE)
    return dict(
        avail=float(avail_m[-1]) if avail_m else None,
        req=float(req_m[-1]) if req_m else None,
        verdict=verd_m[-1].upper() if verd_m else None,
    )


def main() -> None:
    t0 = time.monotonic()
    app = baseline.controller(baseline.MEASURED)
    outer = json.loads((SUBRUN / 'final-state.json').read_text())
    saved = json.loads((SUBRUN / 'final-checkpoint/state.json').read_text())
    if outer['status'] != 'complete' or saved['status'] != 'complete' or outer['iteration'] != 11:
        raise ValueError(f"Unexpected subspace checkpoint state: {outer['status']} iter={outer['iteration']}")
    specs = tuple(full_state.TensorSpec(**s) for s in saved['inventory'])
    seed_file = ROOT / saved['base_identity']['file']
    seed_sha = saved['base_identity']['model_sha256']

    dev_cases = json.loads(DEV_CASES.read_text())
    novel_cases = json.loads(NOVEL_CASES.read_text())
    gen_cases = [c for c in json.loads(GEN_CASES.read_text()) if c['id'].startswith('gen-')]
    all_cases = dev_cases + novel_cases + gen_cases
    cases_path = OUT / 'eval-48-cases.json'
    cases_path.write_text(json.dumps(all_cases, indent=2) + '\n')

    raw_dir = OUT / 'raw'
    if raw_dir.exists():
        shutil.rmtree(raw_dir)

    print(f'Restoring subspace-signal/2 Step 11 into private memfd ({len(specs)} tensors)...', flush=True)
    fd = app.factory.memory_model(seed_file, seed_sha)
    try:
        state = full_state.FullState.restore(
            fd, SUBRUN / 'final-checkpoint', specs=specs,
            expected_base_identity=saved['base_identity'], expected_model_identity=saved['model_identity'],
            chunk_elements=max(s.size for s in specs if not s.sparse_rows),
            sync=lambda name, start, values: None,
        )
        del state
        gc.collect()
        fcntl.fcntl(fd, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
        print(f'Restored in {time.monotonic() - t0:.1f}s. Running 48 native prompts on GPU 0...', flush=True)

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
                t_gen = time.monotonic()
                with (OUT / 'stdout.jsonl').open('w') as stdout, (OUT / 'stderr.log').open('w') as stderr:
                    proc = subprocess.Popen(cmd, env=engine.env, stdout=stdout, stderr=stderr, pass_fds=(read_fd, lock.fileno()))
                    code = proc.wait()
                if code != 0:
                    raise subprocess.CalledProcessError(code, cmd)
                print(f'48 prompts finished in {time.monotonic() - t_gen:.1f}s!', flush=True)
            finally:
                os.close(read_fd)
    finally:
        os.close(fd)

    # Bit-exact parity check on discovery-05-channel-h1 vs loop/11
    ref11 = json.loads((SUBRUN / 'loop/11/capture/raw/discovery-05-channel-h1/result.json').read_text())
    got11 = json.loads((raw_dir / 'discovery-05-channel-h1/result.json').read_text())
    parity = (got11['tokens'] == ref11['tokens'] and got11['content'] == ref11['content'])
    print(f'Bit-exact parity on discovery-05-channel-h1 vs loop/11: {parity}', flush=True)

    # Score 30 dev prompts
    manifests = {row['id']: row for stem in ('historical', 'discovery', 'expanded')
                 for row in json.loads((INPUTS / f'{stem}-cases.json').read_text())}
    witnesses = json.loads(WITNESSES.read_text())
    dev_out = []
    print('\n=== 30 DEVELOPMENT PROMPTS (subspace-signal/2 Step 11) ===')
    for m in witnesses['members']:
        mid = m['id']; grp = m['original_group']; p = manifests[mid]['parameters']
        ke = int(round(0.5 * p['m'] * p['v']**2))
        pe_d = p['m'] * 10 * p['drop']; bot = ke + pe_d; avail = bot - p['loss']
        avail_sub = (ke - pe_d) - p['loss']; req = p['m'] * 10 * p['rise']
        verd = 'YES' if avail >= req else 'NO'
        res = json.loads((raw_dir / mid / 'result.json').read_text())
        ps = parse_summary(res['content'])
        exact = (ps['avail'] == avail and ps['req'] == req and ps['verdict'] == verd and res['ended'])
        sub = (ps['avail'] == avail_sub)
        role = 'FIT' if mid == 'discovery-05-channel-h1' else ('PRESERVE' if grp == 'correct' else 'TRANSFER')
        tag = 'EXACT' if exact else ('STILL_SUB' if sub else 'OTHER')
        print(f"  [{role:8s}] {mid:24s} | truth=({avail:3d}/{req:3d} {verd:3s}, sub={avail_sub:3d}) | got=({str(ps['avail']):>5s}/{str(ps['req']):>5s} {str(ps['verdict']):>4s}) | toks={len(res['tokens']):3d} -> {tag}")
        dev_out.append(dict(id=mid, role=role, original_group=grp, truth=dict(ke=ke, pe_d=pe_d, bot=bot, avail=avail, avail_sub=avail_sub, req=req, verdict=verd), parsed=ps, tag=tag, ended=res['ended'], token_count=len(res['tokens']), content=res['content']))

    # Score 12 novel prompts
    novel_ref = json.loads(NOVEL_REF.read_text())['rows']
    novel_out = []
    print('\n=== 12 BRAND-NEW UNSEEN NUMBERS (subspace-signal/2 Step 11) ===')
    for row in novel_ref:
        mid = row['config']['id']; tr = row['truth']
        res = json.loads((raw_dir / mid / 'result.json').read_text())
        ps = parse_summary(res['content'])
        exact = (ps['avail'] == tr['avail'] and ps['req'] == tr['req'] and ps['verdict'] == tr['verdict'] and res['ended'])
        sub = (ps['avail'] == tr['avail_sub'])
        tag = 'EXACT' if exact else ('SUB' if sub else 'OTHER')
        print(f"  {mid:28s} | truth=({tr['avail']:3d}/{tr['req']:3d} {tr['verdict']:3s}, sub={tr['avail_sub']:3d}) | got=({str(ps['avail']):>5s}/{str(ps['req']):>5s} {str(ps['verdict']):>4s}) -> {tag}")
        novel_out.append(dict(id=mid, truth=tr, parsed=ps, tag=tag, ended=res['ended'], token_count=len(res['tokens']), content=res['content']))

    # Score 6 general prompts
    gen_out = []
    print('\n=== 6 GENERAL NON-PHYSICS SANITY PROMPTS (subspace-signal/2 Step 11) ===')
    for c in gen_cases:
        mid = c['id']
        res = json.loads((raw_dir / mid / 'result.json').read_text())
        print(f"  {mid:22s}: {res['content'][-180:].replace(chr(10), ' ')}")
        gen_out.append(dict(id=mid, ended=res['ended'], token_count=len(res['tokens']), content=res['content']))

    payload = dict(
        elapsed_seconds=round(time.monotonic() - t0, 2),
        checkpoint=dict(run=str(SUBRUN.relative_to(ROOT)), step=11, checkpoint_state_sha256=digest(SUBRUN / 'final-checkpoint/state.json')),
        parity_with_step11_exact=parity,
        dev_30=dev_out,
        novel_12=novel_out,
        general_6=gen_out,
    )
    (OUT / 'results.json').write_text(json.dumps(payload, indent=2) + '\n')
    shutil.rmtree(raw_dir)
    print(f'\nSaved {OUT / "results.json"} in {payload["elapsed_seconds"]}s.')


if __name__ == '__main__':
    main()
