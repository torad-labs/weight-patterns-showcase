"""Fast un-nudged native Stock Gemma 4 E2B `C_clean` harvester (`llama-server -np 12`, `top_k=64`).

Fixes the `top_k=0` CPU 262k-vocab sort bottleneck (`1.51s/q -> ~0.45s/q`, 3.4x faster!),
adds comparison-direction & physics-detail checks caught in eye audits, runs a fast 3-way
temperature calibration (`0.45`, `0.65`, `0.85`, 120 calls each = ~2.5 min), and then
harvests at the highest clean-yield-per-second temperature until `target_total` (default 44)
unique, balanced, 100% every-piece-clean native Stock `C_clean` answers are collected
across `drop = 1, 2, 3, 4` (strictly disjoint from `historical`/`discovery`/`expanded`,
`fast-greedy-clean-w.json`, `clean-w-candidates.json`, and `reserved-40*`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from harvest_clean_cohort import (
    FLAW_PATTERNS,
    TEMPLATE,
    existing_param_tuples,
    now_ct,
    parse_summary,
    truth,
)
from harvest_fast_llama_server import (
    PORT,
    TIGHT_EXTRA_FLAWS,
    format_gemma_prompt,
    http_json,
    verify_server_parity,
)
from pilot_way_a_vs_b import real_doubled_words

EXTRA_STRICT_FLAWS = {
    **TIGHT_EXTRA_FLAWS,
    'starts_from_rest_at_climb': r'starts?\s+from\s+rest\s+at\s+the\s+bottom\s+of\s+the\s+climb',
    'energy_available_at_dest': r'energy\s+available\s+\*?at\*?\s+the\s+destination',
}


def audit_gold(case: dict, content: str, tokens_predicted: int, stopped_ok: bool) -> dict:
    txt = content or ''
    tr = case['truth']
    parsed = parse_summary(txt)
    ended = bool(stopped_ok)
    steps = int(tokens_predicted)
    dbl = real_doubled_words(txt)

    ok_final = (
        ended
        and parsed['avail'] is not None and abs(parsed['avail'] - tr['avail']) < 1e-6
        and parsed['req'] is not None and abs(parsed['req'] - tr['req']) < 1e-6
        and parsed['verdict'] == tr['verdict']
    )

    flaws = [k for k, pat in FLAW_PATTERNS.items() if re.search(pat, txt, re.I)]
    flaws += [k for k, pat in EXTRA_STRICT_FLAWS.items() if re.search(pat, txt, re.I)]

    m_desc = re.search(r'(?:after\s+descent|\*\*2\.)', txt, re.I)
    pre_descent = txt[: m_desc.start()] if m_desc else txt[:400]
    if re.search(r'bottom\s+as\s+\$?h\s*=\s*0|starts?\s+at\s+\$?h\s*=\s*0|\bbottom\b', pre_descent, re.I):
        flaws.append('pre_descent_bottom_ref')

    # Comparison-direction consistency (catches "194 J is greater than 200 J ... will not reach")
    comp_tail = txt[len(txt) // 2:]
    if tr['verdict'] == 'NO':
        if re.search(r'available[^.\n]{0,80}\bis\s+greater\s+than\b[^.\n]{0,80}required', comp_tail, re.I):
            flaws.append('wrong_comparison_wording')
        if re.search(rf'\b{tr["avail"]}\s*(?:\\text\{{\s*J\s*\}}|J)?\s*>\s*{tr["req"]}\b', comp_tail):
            flaws.append('wrong_comparison_ineq')
    else:
        if re.search(r'available[^.\n]{0,80}\bis\s+less\s+than\b[^.\n]{0,80}required', comp_tail, re.I):
            flaws.append('wrong_comparison_wording')
        if re.search(rf'\b{tr["avail"]}\s*(?:\\text\{{\s*J\s*\}}|J)?\s*<\s*{tr["req"]}\b', comp_tail):
            flaws.append('wrong_comparison_ineq')

    has_ke = bool(re.search(rf'\b{tr["ke"]}\b', txt))
    has_ped = bool(re.search(rf'\b{tr["ped"]}\b', txt))
    has_ke1 = bool(re.search(rf'\b{tr["ke1"]}\b', txt))
    has_three_lines = bool(
        re.search(r'^Available energy\s*=\s*\d+\s*J\s*$', txt, re.I | re.M)
        and re.search(r'^Required energy\s*=\s*\d+\s*J\s*$', txt, re.I | re.M)
        and re.search(r'^Verdict\s*=\s*(?:YES|NO)\s*$', txt, re.I | re.M)
    )

    is_clean_c = bool(ok_final and not flaws and has_ke and has_ped and has_ke1 and dbl == 0 and steps <= 560)
    if ok_final and not is_clean_c:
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
        is_clean_c=is_clean_c,
        has_three_lines=has_three_lines,
        flaws=flaws,
        steps=steps,
        ended=ended,
        parsed=parsed,
    )


def excluded_tuples() -> set[tuple[int, int, int, int, int]]:
    used = existing_param_tuples()
    for fn in ('clean-w-candidates.json', 'fast-greedy-clean-w.json'):
        p = OUT / fn
        if p.exists():
            for row in json.loads(p.read_text()):
                pr = row['parameters']
                used.add((int(pr['m']), int(pr['v']), int(pr['drop']), int(pr['loss']), int(pr['rise'])))
    return used


def build_large_pool(per_drop: int = 300, rng_seed: int = 2026112804) -> list[dict]:
    rng = random.Random(rng_seed)
    used = excluded_tuples()
    losses = (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 34, 36)
    cases: list[dict] = []
    for drop in (1, 2, 3, 4):
        yes_pool, no_pool = [], []
        for m in (2, 3, 4, 5, 6, 7, 8):
            for v in (4, 6, 8, 10, 12):
                for loss in losses:
                    for rise in (1, 2, 3, 4, 5):
                        tup = (m, v, drop, loss, rise)
                        if tup in used:
                            continue
                        tr = truth(*tup)
                        if tr['avail'] <= 0 or tr['wrong_avail'] <= 0:
                            continue
                        if tr['avail'] > 4 * tr['req'] or tr['avail'] * 4 < tr['req']:
                            continue
                        if tr['verdict'] == 'YES':
                            yes_pool.append(tup)
                        else:
                            no_pool.append(tup)
        rng.shuffle(yes_pool)
        rng.shuffle(no_pool)
        half = per_drop // 2
        chosen = yes_pool[:half] + no_pool[:half]
        if len(chosen) < per_drop:
            rem = yes_pool[half:] + no_pool[half:]
            chosen += rem[: per_drop - len(chosen)]
        rng.shuffle(chosen)
        for idx, (m, v, d, q, r) in enumerate(chosen):
            qid = f'cleanv2-d{d}-{idx:03d}-m{m}-v{v}-q{q}-r{r}'
            tr = truth(m, v, d, q, r)
            cases.append(dict(
                id=qid,
                q_idx=len(cases),
                parameters=dict(m=m, v=v, drop=d, loss=q, rise=r),
                expected=dict(availableJ=tr['avail'], requiredJ=tr['req'], answer=tr['verdict']),
                truth=tr,
                prompt=TEMPLATE.format(m=m, v=v, drop=d, loss=q, rise=r),
            ))
    by_d = {d: [c for c in cases if c['parameters']['drop'] == d] for d in (1, 2, 3, 4)}
    out = []
    for i in range(per_drop):
        for d in (1, 2, 3, 4):
            if i < len(by_d[d]):
                c = by_d[d][i]
                c['q_idx'] = len(out)
                out.append(c)
    return out


def run_chunk(
    cases: list[dict],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    workers: int,
    seed_base: int,
) -> list[tuple[dict, dict, str]]:
    def _one(c: dict) -> tuple[dict, dict, str]:
        p_str = format_gemma_prompt(c['prompt'])
        seed = int(seed_base + c['q_idx'] * 41 + 19)
        req = dict(
            prompt=p_str,
            n_predict=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=0.0,
            repeat_penalty=1.0,
            seed=seed,
            stop=['<turn|>'],
            cache_prompt=True,
        )
        resp = http_json('/completion', req, timeout=180.0)
        content = resp.get('content', '')
        n_pred = int(resp.get('tokens_predicted', 0))
        stop_type = str(resp.get('stop_type', '')).lower()
        stopped = bool(stop_type in ('eos', 'word'))
        aud = audit_gold(c, content, n_pred, stopped)
        aud['seed'] = seed
        aud['temperature'] = temperature
        aud['top_k'] = top_k
        aud['top_p'] = top_p
        return c, aud, content

    results: list[tuple[dict, dict, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, c) for c in cases]
        for fut in as_completed(futs):
            results.append(fut.result())
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-drop', type=int, default=300)
    ap.add_argument('--slots', type=int, default=12)
    ap.add_argument('--max-tokens', type=int, default=600)
    ap.add_argument('--target-total', type=int, default=44)
    ap.add_argument('--target-per-drop', type=int, default=12)
    ap.add_argument('--max-calls', type=int, default=2200)
    args = ap.parse_args()

    read_through(ORIGINAL_MODEL)
    server_bin = BACKENDS / 'llama-server'
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=f"{BACKENDS}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        CUDA_DEVICE_ORDER='PCI_BUS_ID',
        CUDA_VISIBLE_DEVICES='0',
        GGML_CUDA_DISABLE_FUSION='1',
    )
    ctx_size = args.slots * 1024
    cmd = [
        str(server_bin),
        '-m', str(ORIGINAL_MODEL),
        '-ngl', '99',
        '-np', str(args.slots),
        '-c', str(ctx_size),
        '--host', '127.0.0.1',
        '--port', str(PORT),
        '--no-webui',
    ]

    lock_path = Path(f'/run/user/{os.getuid()}/gpu0.lock')
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        srv_log = (OUT / 'llama-server-v2.log').open('w')
        proc = subprocess.Popen(cmd, env=env, stdout=srv_log, stderr=subprocess.STDOUT)
        try:
            t_boot = time.monotonic()
            ready = False
            while time.monotonic() - t_boot < 90.0:
                if proc.poll() is not None:
                    raise RuntimeError(f'llama-server exited early with code {proc.returncode}')
                try:
                    if http_json('/health', timeout=2.0).get('status') == 'ok':
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            if not ready:
                raise RuntimeError('llama-server failed to start')
            print(f'[SERVER] ready in {time.monotonic() - t_boot:.1f}s (-np {args.slots}, top_k=64)', flush=True)
            parity = verify_server_parity()
            print(f'[PARITY] PASS: prompt_tokens={parity["server_prompt_tokens"]}', flush=True)

            cases = build_large_pool(per_drop=args.per_drop)
            print(f'[POOL] {len(cases)} fresh questions ({args.per_drop}/drop, d=1..4, disjoint from all existing & W)', flush=True)

            clean_by_id: dict[str, dict] = {}
            total_calls = 0
            total_ok = 0
            total_cut = 0
            t_all = time.monotonic()

            def _by_d() -> dict[int, int]:
                return {d: sum(1 for r in clean_by_id.values() if r['parameters']['drop'] == d) for d in (1, 2, 3, 4)}

            # Stage 1: 3-way temperature calibration (120 calls each at 0.45, 0.65, 0.85)
            calib_results = []
            for idx_t, temp in enumerate((0.45, 0.65, 0.85)):
                chunk = cases[idx_t * 120:(idx_t + 1) * 120]
                t0 = time.monotonic()
                rows = run_chunk(
                    chunk, temperature=temp, top_p=0.95, top_k=64,
                    max_tokens=args.max_tokens, workers=args.slots,
                    seed_base=20265000 + idx_t * 100000,
                )
                sec = round(time.monotonic() - t0, 1)
                c_ok = c_cc = c_cut = 0
                for c, aud, content in rows:
                    total_calls += 1
                    if aud['ok_final']:
                        c_ok += 1
                        total_ok += 1
                    if not aud['ended']:
                        c_cut += 1
                        total_cut += 1
                    if aud['is_clean_c'] and c['id'] not in clean_by_id:
                        c_cc += 1
                        clean_by_id[c['id']] = dict(**aud, stage='calib', prompt=c['prompt'], content=content)
                rate = c_cc / max(sec, 1.0)
                calib_results.append(dict(temp=temp, seconds=sec, ok=c_ok, clean=c_cc, cut=c_cut, clean_per_min=round(rate * 60, 2)))
                print(
                    f'  [CALIB temp={temp:.2f} n=120] {sec:5.1f}s ({sec/120:.2f}s/q): '
                    f'ok={c_ok}, clean=+{c_cc} ({rate*60:.2f}/min), cut={c_cut} | CUM={len(clean_by_id)} {_by_d()}',
                    flush=True,
                )
                save(OUT / 'gold-clean-c-pool.json', list(clean_by_id.values()))

            # Pick best temperature by clean_per_min (tie-break: lower temp for cleaner phrasing)
            best = max(calib_results, key=lambda r: (r['clean_per_min'], r['ok'], -r['temp']))
            win_temp = float(best['temp']) if best['clean'] > 0 else 0.65
            print(f'[CALIB WINNER] temp={win_temp:.2f} (calib={calib_results})', flush=True)

            # Stage 2: Fast waves at winning temperature until balanced target reached or max_calls hit
            wave = 1
            while total_calls < args.max_calls:
                bd = _by_d()
                need_drops = [d for d in (1, 2, 3, 4) if bd[d] < args.target_per_drop]
                if not need_drops or (len(clean_by_id) >= args.target_total and len([d for d in (1, 2, 3, 4) if bd[d] >= 8]) >= 3):
                    print(f'[TARGET REACHED] total={len(clean_by_id)} by_drop={bd}', flush=True)
                    break
                # Prioritize under-filled drops; rotate through cases not yet clean
                elig = [c for c in cases if c['id'] not in clean_by_id and c['parameters']['drop'] in need_drops]
                if not elig:
                    break
                # Shuffle deterministically per wave so we don't keep hitting the same slice
                rng_w = random.Random(20268800 + wave)
                rng_w.shuffle(elig)
                batch_sz = min(120, args.max_calls - total_calls, len(elig))
                chunk = elig[:batch_sz]
                t0 = time.monotonic()
                rows = run_chunk(
                    chunk, temperature=win_temp, top_p=0.95, top_k=64,
                    max_tokens=args.max_tokens, workers=args.slots,
                    seed_base=20270000 + wave * 100000,
                )
                sec = round(time.monotonic() - t0, 1)
                c_ok = c_cc = c_cut = 0
                for c, aud, content in rows:
                    total_calls += 1
                    if aud['ok_final']:
                        c_ok += 1
                        total_ok += 1
                    if not aud['ended']:
                        c_cut += 1
                        total_cut += 1
                    if aud['is_clean_c'] and c['id'] not in clean_by_id:
                        c_cc += 1
                        clean_by_id[c['id']] = dict(**aud, stage=f'wave{wave}', prompt=c['prompt'], content=content)
                bd = _by_d()
                print(
                    f'  [WAVE {wave:02d} temp={win_temp:.2f} drops={need_drops} n={len(chunk)}] '
                    f'{sec:5.1f}s ({sec/len(chunk):.2f}s/q): ok={c_ok}, clean=+{c_cc}, cut={c_cut} | '
                    f'CUM={len(clean_by_id)}/{args.target_total} {bd} (calls={total_calls})',
                    flush=True,
                )
                save(OUT / 'gold-clean-c-pool.json', list(clean_by_id.values()))
                wave += 1

            summary = dict(
                completed_at=now_ct(),
                elapsed_seconds=round(time.monotonic() - t_all, 1),
                calib=calib_results,
                winner_temp=win_temp,
                total_calls=total_calls,
                total_ok=total_ok,
                total_cut=total_cut,
                total_clean=len(clean_by_id),
                clean_by_drop={
                    str(d): dict(
                        total=sum(1 for r in clean_by_id.values() if r['parameters']['drop'] == d),
                        yes=sum(1 for r in clean_by_id.values() if r['parameters']['drop'] == d and r['expected']['answer'] == 'YES'),
                        no=sum(1 for r in clean_by_id.values() if r['parameters']['drop'] == d and r['expected']['answer'] == 'NO'),
                    )
                    for d in (1, 2, 3, 4)
                },
            )
            save(OUT / 'gold-harvest-summary.json', summary)
            print('\n=== GOLD HARVEST COMPLETE ===')
            print(json.dumps(summary, indent=2), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            srv_log.close()
            p_log = OUT / 'llama-server-v2.log'
            if p_log.exists():
                p_log.unlink()


if __name__ == '__main__':
    main()
