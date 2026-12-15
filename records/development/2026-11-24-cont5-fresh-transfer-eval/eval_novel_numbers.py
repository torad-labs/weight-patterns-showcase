"""Read-only Stock vs cont5 (cum Step 287) test on 12 brand-new unseen physical configurations
in the compact channel prompt template (masses 2..7 kg, speeds 5, 7, 10, 12 m/s, drops 1..4 m,
rises 1..5 m, friction losses 7..31 J — zero overlap with any training or development case).
"""
from __future__ import annotations

import fcntl
import gc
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

TEMPLATE = (
    'A block sliding along a channel has mass {m} kg and initially moves at {v} m/s. '
    'It descends {drop} m along a smooth track, crosses a rough horizontal section that dissipates {loss} J, '
    'and then starts a smooth climb to a destination {rise} m above the bottom of that climb.\n'
    'Use g = 10 m/s^2. Treat the object as a point mass and ignore rotation. '
    'There are no other energy losses and no motor or external push after the start.\n'
    'Will it reach the destination? Show a compact numerical calculation, not just a verbal outline. '
    'Write three lines: Available energy = your calculation in joules; Required energy = your calculation in joules; '
    'Verdict = YES or NO. Use the stated initial speed, descent, dissipation, and final climb.'
)

NOVEL_CONFIGS = [
    dict(id='novel-01-m2-v10-d2-q15-h4', m=2, v=10, drop=2, loss=15, rise=4),
    dict(id='novel-02-m3-v10-d2-q25-h5', m=3, v=10, drop=2, loss=25, rise=5),
    dict(id='novel-03-m4-v5-d2-q13-h1',  m=4, v=5,  drop=2, loss=13, rise=1),
    dict(id='novel-04-m4-v5-d2-q13-h3',  m=4, v=5,  drop=2, loss=13, rise=3),
    dict(id='novel-05-m4-v7-d2-q13-h1',  m=4, v=7,  drop=2, loss=13, rise=1),
    dict(id='novel-06-m4-v7-d2-q17-h3',  m=4, v=7,  drop=2, loss=17, rise=3),
    dict(id='novel-07-m4-v10-d3-q19-h4', m=4, v=10, drop=3, loss=19, rise=4),
    dict(id='novel-08-m5-v10-d3-q21-h5', m=5, v=10, drop=3, loss=21, rise=5),
    dict(id='novel-09-m6-v6-d2-q14-h2',  m=6, v=6,  drop=2, loss=14, rise=2),
    dict(id='novel-10-m6-v8-d3-q25-h4',  m=6, v=8,  drop=3, loss=25, rise=4),
    dict(id='novel-11-m2-v12-d4-q31-h5', m=2, v=12, drop=4, loss=31, rise=5),
    dict(id='novel-12-m7-v4-d2-q7-h3',   m=7, v=4,  drop=2, loss=7,  rise=3),
]


def truth(c: dict) -> dict:
    ke = int(round(0.5 * c['m'] * c['v'] * c['v']))
    pe_d = c['m'] * 10 * c['drop']
    bot = ke + pe_d
    bot_sub = ke - pe_d
    avail = bot - c['loss']
    avail_sub = bot_sub - c['loss']
    req = c['m'] * 10 * c['rise']
    verdict = 'YES' if avail >= req else 'NO'
    return dict(ke=ke, pe_d=pe_d, bot=bot, bot_sub=bot_sub, avail=avail, avail_sub=avail_sub, req=req, verdict=verdict)


def parse_summary(text: str) -> dict:
    avail_m = re.findall(r'Available energy\s*=\s*(-?\d+(?:\.\d+)?)\s*J', text, flags=re.IGNORECASE)
    req_m = re.findall(r'Required energy\s*=\s*(-?\d+(?:\.\d+)?)\s*J', text, flags=re.IGNORECASE)
    verd_m = re.findall(r'Verdict\s*=\s*(YES|NO)\b', text, flags=re.IGNORECASE)
    return dict(
        avail=float(avail_m[-1]) if avail_m else None,
        req=float(req_m[-1]) if req_m else None,
        verdict=verd_m[-1].upper() if verd_m else None,
    )


def run_arm(app, arm: str, fd: int, cases_path: Path) -> dict[str, dict]:
    raw_dir = OUT / f'raw-novel-{arm}'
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
            with (OUT / f'novel-{arm}-stdout.jsonl').open('w') as stdout, (OUT / f'novel-{arm}-stderr.log').open('w') as stderr:
                proc = subprocess.Popen(cmd, env=engine.env, stdout=stdout, stderr=stderr, pass_fds=(read_fd, lock.fileno()))
                code = proc.wait()
            if code != 0:
                raise subprocess.CalledProcessError(code, cmd)
            print(f'Arm {arm!r} completed 12 novel prompts in {time.monotonic() - t0:.1f}s', flush=True)
        finally:
            os.close(read_fd)

    results = {}
    for case in json.loads(cases_path.read_text()):
        mid = case['id']
        r = json.loads((raw_dir / mid / 'result.json').read_text())
        results[mid] = dict(id=mid, ended=r['ended'], token_count=len(r['tokens']), content=r['content'])
    shutil.rmtree(raw_dir)
    return results


def main() -> None:
    app = baseline.controller(baseline.MEASURED)
    saved = json.loads((CONT5 / 'final-checkpoint/state.json').read_text())
    specs = tuple(full_state.TensorSpec(**s) for s in saved['inventory'])
    seed_file = ROOT / saved['base_identity']['file']
    seed_sha = saved['base_identity']['model_sha256']

    cases = [
        dict(id=c['id'], prompt=TEMPLATE.format(**c), max_tokens=1024, stream_labels='^(attn_out-20|pe_in-20)$')
        for c in NOVEL_CONFIGS
    ]
    cases_path = OUT / 'novel-12-cases.json'
    cases_path.write_text(json.dumps(cases, indent=2) + '\n')

    fd_s = app.factory.memory_model(seed_file, seed_sha)
    try:
        fcntl.fcntl(fd_s, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
        s_res = run_arm(app, 'stock', fd_s, cases_path)
    finally:
        os.close(fd_s)

    fd_c = app.factory.memory_model(seed_file, seed_sha)
    try:
        state = full_state.FullState.restore(
            fd_c, CONT5 / 'final-checkpoint', specs=specs,
            expected_base_identity=saved['base_identity'], expected_model_identity=saved['model_identity'],
            chunk_elements=max(s.size for s in specs if not s.sparse_rows),
            sync=lambda name, start, values: None,
        )
        del state
        gc.collect()
        fcntl.fcntl(fd_c, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
        c_res = run_arm(app, 'cont5', fd_c, cases_path)
    finally:
        os.close(fd_c)

    print('\n=== 12 BRAND-NEW UNSEEN NUMBERS (Stock vs cont5 cum Step 287) ===')
    rows = []
    s_exact = c_exact = s_sub = c_sub = 0
    for cfg in NOVEL_CONFIGS:
        mid = cfg['id']
        tr = truth(cfg)
        ps = parse_summary(s_res[mid]['content'])
        pc = parse_summary(c_res[mid]['content'])
        so = (ps['avail'] == tr['avail'] and ps['req'] == tr['req'] and ps['verdict'] == tr['verdict'])
        co = (pc['avail'] == tr['avail'] and pc['req'] == tr['req'] and pc['verdict'] == tr['verdict'])
        ss = (ps['avail'] == tr['avail_sub'])
        cs = (pc['avail'] == tr['avail_sub'])
        s_exact += int(so); c_exact += int(co); s_sub += int(ss); c_sub += int(cs)
        st = 'EXACT' if so else ('SUB  ' if ss else 'OTHER')
        ct = 'EXACT' if co else ('SUB  ' if cs else 'OTHER')
        print(
            f"  {mid:28s} | truth=({tr['avail']:3d}/{tr['req']:3d} {tr['verdict']:3s}, sub={tr['avail_sub']:3d}) "
            f"| STOCK=({str(ps['avail']):>5s}/{str(ps['req']):>5s} {str(ps['verdict']):>4s}) {st} "
            f"| CONT5=({str(pc['avail']):>5s}/{str(pc['req']):>5s} {str(pc['verdict']):>4s}) {ct}"
        )
        rows.append(dict(config=cfg, truth=tr, stock=dict(s_res[mid], parsed=ps, tag=st.strip()), cont5=dict(c_res[mid], parsed=pc, tag=ct.strip())))

    print(f'\nTotals: STOCK exact={s_exact}/12 (sub={s_sub}/12) | CONT5 exact={c_exact}/12 (sub={c_sub}/12)')
    (OUT / 'novel_results.json').write_text(json.dumps(dict(stock_exact=s_exact, stock_sub=s_sub, cont5_exact=c_exact, cont5_sub=c_sub, rows=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
