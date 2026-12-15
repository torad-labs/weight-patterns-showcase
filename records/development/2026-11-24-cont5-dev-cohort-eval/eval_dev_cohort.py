"""Read-only 30-prompt development-cohort evaluation of cont5 cum Step 287 BF16 checkpoint.

Restores `studies/04-round-2-overlap/runs/prechoice-trace-stock-stage-a-cont5/final-checkpoint/`
into a private sealed in-memory memfd (never modifying the read-only original GGUF),
runs greedy native generation via the exact native `llama.cpp` recorder on GPU 0 over
all 30 development prompts in `records/development/2026-11-18-original-operation-witnesses/witnesses.json`
(15 originally correct for preservation + 1 fitted wrong + 14 other originally wrong for
within-cohort transfer; strictly excluding `reserved-40b` and no-fit panels), verifies
bit-exact parity on `discovery-05-channel-h1` against `cont5/loop/230`, and records
all 30 responses + arithmetic audit in this directory.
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
WITNESSES = ROOT / 'records/development/2026-11-18-original-operation-witnesses/witnesses.json'
INPUTS = ROOT / 'studies/04-round-2-overlap/inputs/acquisition'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_manifests() -> dict:
    manifests = {}
    for stem in ('historical', 'discovery', 'expanded'):
        p = INPUTS / f'{stem}-cases.json'
        if p.exists():
            for row in json.loads(p.read_text()):
                manifests[row['id']] = row
    return manifests


def ground_truth(params: dict) -> dict:
    m, v, drop, loss, rise = params['m'], params['v'], params['drop'], params['loss'], params['rise']
    ke = int(round(0.5 * m * v * v))
    pe_d = int(m * 10 * drop)
    ke_bot = ke + pe_d
    ke_wrong_bot = ke - pe_d
    avail = ke_bot - loss
    avail_wrong = ke_wrong_bot - loss
    req = int(m * 10 * rise)
    verdict = 'YES' if avail >= req else 'NO'
    return dict(
        m=m, v=v, drop=drop, loss=loss, rise=rise,
        ke=ke, pe_d=pe_d, ke_bot=ke_bot, ke_wrong_bot=ke_wrong_bot,
        avail=avail, avail_wrong=avail_wrong, req=req, verdict=verdict,
    )


def parse_final_summary(text: str) -> dict:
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
    outer = json.loads((CONT5 / 'final-state.json').read_text())
    saved = json.loads((CONT5 / 'final-checkpoint/state.json').read_text())
    if outer['status'] != 'complete' or saved['status'] != 'complete' or outer['iteration'] != 230:
        raise ValueError(f"Unexpected cont5 checkpoint state: {outer['status']} iter={outer['iteration']}")

    specs = tuple(full_state.TensorSpec(**s) for s in saved['inventory'])
    seed_file = ROOT / saved['base_identity']['file']
    seed_sha = saved['base_identity']['model_sha256']

    witnesses = json.loads(WITNESSES.read_text())
    manifests = load_manifests()
    cases = []
    meta_by_id = {}
    for member in witnesses['members']:
        mid = member['id']
        case_path = ROOT / member['case']['record']
        if 'reserved-40b' in case_path.parts:
            raise ValueError('Refusing reserved-40b path')
        case = json.loads(case_path.read_text())
        cases.append(dict(
            id=mid,
            tokens=case['tokens'],
            max_tokens=2048 - len(case['tokens']),
            stream_labels='^(attn_out-20|pe_in-20)$',
        ))
        meta_by_id[mid] = dict(
            original_group=member['original_group'],
            truth=ground_truth(manifests[mid]['parameters']),
        )

    cases_path = OUT / 'dev-30-cases.json'
    cases_path.write_text(json.dumps(cases, indent=2) + '\n')

    raw_dir = OUT / 'raw'
    if raw_dir.exists():
        shutil.rmtree(raw_dir)

    print(f'Restoring cont5 iteration 230 into private memfd ({len(specs)} tensors)...', flush=True)
    fd = app.factory.memory_model(seed_file, seed_sha)
    try:
        state = full_state.FullState.restore(
            fd,
            CONT5 / 'final-checkpoint',
            specs=specs,
            expected_base_identity=saved['base_identity'],
            expected_model_identity=saved['model_identity'],
            chunk_elements=max(s.size for s in specs if not s.sparse_rows),
            sync=lambda name, start, values: None,
        )
        if state.status != 'complete':
            raise ValueError('Restored state incomplete')
        del state
        gc.collect()
        fcntl.fcntl(fd, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
        print(f'Restored and sealed memfd in {time.monotonic() - t0:.1f}s. Running 30 native prompts on GPU 0...', flush=True)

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
                print(f'30 native prompts finished in {time.monotonic() - t_gen:.1f}s!', flush=True)
            finally:
                os.close(read_fd)
    finally:
        os.close(fd)

    # Verify bit-exact parity on discovery-05-channel-h1 vs cont5/loop/230
    ref_step230 = json.loads((CONT5 / 'loop/230/capture/raw/discovery-05-channel-h1/result.json').read_text())
    eval_fit = json.loads((raw_dir / 'discovery-05-channel-h1/result.json').read_text())
    parity_exact = (eval_fit['tokens'] == ref_step230['tokens'] and eval_fit['content'] == ref_step230['content'])
    print(f'Bit-exact parity on discovery-05-channel-h1 vs cont5/loop/230: {parity_exact}', flush=True)

    responses = []
    counts = dict(
        correct_total=0, correct_exact_full=0, correct_verdict_ok=0,
        wrong_total=0, wrong_fit_exact=0,
        wrong_transfer_total=0, wrong_transfer_exact_full=0, wrong_transfer_verdict_ok=0,
    )
    print('\n=== 30-PROMPT DEVELOPMENT EVALUATION (cont5 cum Step 287 vs Stock) ===')
    for member in witnesses['members']:
        mid = member['id']
        grp = meta_by_id[mid]['original_group']
        tr = meta_by_id[mid]['truth']
        res = json.loads((raw_dir / mid / 'result.json').read_text())
        txt = res['content']
        parsed = parse_final_summary(txt)
        avail_ok = (parsed['avail'] is not None and abs(parsed['avail'] - tr['avail']) < 1e-6)
        req_ok = (parsed['req'] is not None and abs(parsed['req'] - tr['req']) < 1e-6)
        verd_ok = (parsed['verdict'] == tr['verdict'])
        exact_all = bool(avail_ok and req_ok and verd_ok and res['ended'])
        wrong_desc_match = (parsed['avail'] is not None and abs(parsed['avail'] - tr['avail_wrong']) < 1e-6)
        if grp == 'correct':
            counts['correct_total'] += 1
            if exact_all:
                counts['correct_exact_full'] += 1
            if verd_ok:
                counts['correct_verdict_ok'] += 1
        else:
            counts['wrong_total'] += 1
            if mid == 'discovery-05-channel-h1':
                if exact_all:
                    counts['wrong_fit_exact'] += 1
            else:
                counts['wrong_transfer_total'] += 1
                if exact_all:
                    counts['wrong_transfer_exact_full'] += 1
                if verd_ok:
                    counts['wrong_transfer_verdict_ok'] += 1

        tag = 'EXACT' if exact_all else ('STILL_SUB' if wrong_desc_match else 'OTHER')
        role = 'FIT' if mid == 'discovery-05-channel-h1' else ('PRESERVE' if grp == 'correct' else 'TRANSFER')
        print(
            f"  [{role:8s}] {mid:24s} | truth=({tr['avail']:3d} vs {tr['req']:3d} {tr['verdict']:3s}, sub={tr['avail_wrong']:3d}) "
            f"| got=({str(parsed['avail']):>5s} vs {str(parsed['req']):>5s} {str(parsed['verdict']):>4s}) "
            f"| ended={int(res['ended'])} toks={len(res['tokens']):3d} -> {tag}"
        )
        responses.append(dict(
            id=mid,
            original_group=grp,
            role=role,
            truth=tr,
            parsed=parsed,
            exact_summary_match=exact_all,
            matches_stock_subtraction=wrong_desc_match,
            ended=res['ended'],
            stopped_limit=res['stopped_limit'],
            token_count=len(res['tokens']),
            content=txt,
        ))

    summary = dict(
        checkpoint=dict(
            run='studies/04-round-2-overlap/runs/prechoice-trace-stock-stage-a-cont5',
            local_step=230,
            cumulative_step=287,
            final_state_sha256=digest(CONT5 / 'final-state.json'),
            checkpoint_state_sha256=digest(CONT5 / 'final-checkpoint/state.json'),
        ),
        parity_with_step230_exact=parity_exact,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        counts=counts,
    )
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT / 'responses.json').write_text(json.dumps(responses, indent=2) + '\n')
    # Clean up bulky raw stream directory now that all 30 texts + audits are saved
    shutil.rmtree(raw_dir)
    print('\n=== SUMMARY ===')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
