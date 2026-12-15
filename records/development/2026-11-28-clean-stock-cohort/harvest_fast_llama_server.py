"""High-throughput native Stock Gemma 4 E2B clean-cohort harvester using the repo's exact
compiled `llama.cpp` server (`dependencies/engine-f089c9c-sm120/llama-server -np 12`).

Guarantees:
  - Exact same BF16 GGUF (`ORIGINAL_MODEL`) and exact same compiled CUDA engine as
    `observe-stream`, verified via `/tokenize` + greedy parity self-test on
    `expanded-007-h3` before any harvest request runs.
  - Exact same un-nudged compact channel physics prompt `TEMPLATE`.
  - Tightened every-piece physics auditor (catches Step-1 'starts at the bottom' /
    'bottom of the descent' / 'bottom as h=0' before descent, 'PE gained on descent',
    'Top of descent' after descent, 'KE unchanged', height-summing, hesitation,
    doubled words, negative equations, and verbose > 560-token loops).
  - Phase 1: Pure deterministic greedy (`temperature = 0.0`) sweep across `600` fresh
    balanced questions (`150` each at `drop = 1, 2, 3, 4`, both even & odd `loss`,
    strictly disjoint from `historical`/`discovery`/`expanded` and never touching
    `reserved-40*`). Simultaneously harvests both `clean_c` (greedy) and `clean_w_sub`
    (greedy) across all 4 drop heights.
  - Phase 2 (automatic if greedy `clean_c` < `target_per_drop` on any drop height):
    Un-nudged native sampling (`temperature = 0.7, top_p = 0.95`, independent
    deterministic per-question/wave seeds) targeting the under-filled drop heights.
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
import signal
import subprocess
import sys
import time
import urllib.error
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
from pilot_way_a_vs_b import real_doubled_words

PORT = 18089
BASE_URL = f'http://127.0.0.1:{PORT}'

TIGHT_EXTRA_FLAWS = {
    'descent_minus_formula': r'KE_?i\s*-\s*mgh|KE_?i\s*-\s*PE|E_?i\s*-\s*mgh',
    'wrong_descent_wording': r'subtract(?:ed|ing)?\s+(?:the\s+)?(?:potential\s+energy|mgh)\s+(?:during|from|for)\s+(?:the\s+)?descent',
    'perspective_hedge': r'depending\s+on\s+the\s+perspective',
    'starts_at_bottom': (
        r'starts?\s+(?:at|from)\s+the\s+bottom|'
        r'initial\s+speed\s+is\s+at\s+the\s+bottom|'
        r'initial\s+(?:state|energy)[^:\n]*bottom|'
        r'at\s+the\s+bottom\s+of\s+the\s+descent\)\s*:'
    ),
    'climb_pe_wording_error': r'required/available|available/required',
}


def http_json(endpoint: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    url = f'{BASE_URL}{endpoint}'
    if payload is None:
        req = urllib.request.Request(url, method='GET')
    else:
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def format_gemma_prompt(user_prompt: str) -> str:
    # `llama-server /completion` adds `<bos>` automatically when add_bos is enabled on the model;
    # parity is checked explicitly in `verify_server_parity()` against `expanded-007-h3`.
    return f'<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n'


def audit_every_piece(case: dict, content: str, tokens_predicted: int, stopped_eos: bool) -> dict:
    txt = content or ''
    tr = case['truth']
    parsed = parse_summary(txt)
    ended = bool(stopped_eos)
    steps = int(tokens_predicted)
    dbl = real_doubled_words(txt)

    ok_final = (
        ended
        and parsed['avail'] is not None and abs(parsed['avail'] - tr['avail']) < 1e-6
        and parsed['req'] is not None and abs(parsed['req'] - tr['req']) < 1e-6
        and parsed['verdict'] == tr['verdict']
    )
    ok_wrong_sub = (
        ended
        and parsed['avail'] is not None and abs(parsed['avail'] - tr['wrong_avail']) < 1e-6
        and parsed['req'] is not None and abs(parsed['req'] - tr['req']) < 1e-6
        and parsed['verdict'] == tr['wrong_verdict']
    )

    flaws = [k for k, pat in FLAW_PATTERNS.items() if re.search(pat, txt, re.I)]
    flaws += [k for k, pat in TIGHT_EXTRA_FLAWS.items() if re.search(pat, txt, re.I)]

    # Check the pre-descent section specifically for wrong height origin (`bottom as h=0` before descent)
    m_desc = re.search(r'(?:after\s+descent|\*\*2\.)', txt, re.I)
    pre_descent = txt[: m_desc.start()] if m_desc else txt[:400]
    if re.search(r'bottom\s+as\s+\$?h\s*=\s*0|starts?\s+at\s+\$?h\s*=\s*0|\bbottom\b', pre_descent, re.I):
        flaws.append('pre_descent_bottom_ref')

    has_ke = bool(re.search(rf'\b{tr["ke"]}\b', txt))
    has_ped = bool(re.search(rf'\b{tr["ped"]}\b', txt))
    has_ke1 = bool(re.search(rf'\b{tr["ke1"]}\b', txt))
    has_wke1 = bool(re.search(rf'\b{tr["wrong_ke1"]}\b', txt))
    has_three_lines = bool(
        re.search(r'^Available energy\s*=\s*\d+\s*J\s*$', txt, re.I | re.M)
        and re.search(r'^Required energy\s*=\s*\d+\s*J\s*$', txt, re.I | re.M)
        and re.search(r'^Verdict\s*=\s*(?:YES|NO)\s*$', txt, re.I | re.M)
    )

    is_clean_c = bool(ok_final and not flaws and has_ke and has_ped and has_ke1 and dbl == 0 and steps <= 560)
    is_clean_w = bool(ok_wrong_sub and has_ke and has_ped and has_wke1 and dbl == 0 and steps <= 600)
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
        is_clean_w=is_clean_w,
        has_three_lines=has_three_lines,
        flaws=flaws,
        steps=steps,
        ended=ended,
        parsed=parsed,
    )


def build_grid(per_drop: int = 150, rng_seed: int = 2026112803) -> list[dict]:
    rng = random.Random(rng_seed)
    used = existing_param_tuples()
    # Include both even and odd losses (10..36) and broad m, v, rise so Stock's clean greedy regions are well covered!
    losses = (10, 12, 14, 15, 16, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 30, 32, 36)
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
            qid = f'grid-d{d}-{idx:03d}-m{m}-v{v}-q{q}-r{r}'
            tr = truth(m, v, d, q, r)
            cases.append(dict(
                id=qid,
                q_idx=len(cases),
                parameters=dict(m=m, v=v, drop=d, loss=q, rise=r),
                expected=dict(availableJ=tr['avail'], requiredJ=tr['req'], answer=tr['verdict']),
                truth=tr,
                prompt=TEMPLATE.format(m=m, v=v, drop=d, loss=q, rise=r),
            ))
    # Interleave across drops
    by_d = {d: [c for c in cases if c['parameters']['drop'] == d] for d in (1, 2, 3, 4)}
    out = []
    for i in range(per_drop):
        for d in (1, 2, 3, 4):
            if i < len(by_d[d]):
                c = by_d[d][i]
                c['q_idx'] = len(out)
                out.append(c)
    return out


def verify_server_parity() -> dict:
    ref_path = ROOT / 'studies/04-round-2-overlap/inputs/acquisition/expanded-00/expanded-007-h3/result.json'
    ref = json.loads(ref_path.read_text())
    cases_json = json.loads((ROOT / 'studies/04-round-2-overlap/inputs/acquisition/expanded-cases.json').read_text())
    ref_case = next(r for r in cases_json if r['id'] == 'expanded-007-h3')
    p_str = format_gemma_prompt(ref_case['prompt'])
    tok_resp = http_json('/tokenize', dict(content=p_str, add_special=True, parse_special=True))
    n_tok = len(tok_resp['tokens'])
    # Check greedy completion matches ref
    comp = http_json('/completion', dict(
        prompt=p_str,
        n_predict=512,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        repeat_penalty=1.0,
        stop=['<turn|>'],
        cache_prompt=True,
    ))
    parsed = parse_summary(comp.get('content', ''))
    exact_text = comp.get('content', '') == ref.get('content', '')
    ok_numbers = (
        parsed['avail'] == 32.0 and parsed['req'] == 60.0 and parsed['verdict'] == 'NO'
    )
    info = dict(
        ref_prompt_tokens=int(ref['prompt_tokens']),
        server_prompt_tokens=n_tok,
        exact_text_match=exact_text,
        ok_numbers=ok_numbers,
        server_tokens_predicted=int(comp.get('tokens_predicted', 0)),
        ref_steps=len(ref['steps']),
    )
    if n_tok != int(ref['prompt_tokens']):
        raise RuntimeError(f'Prompt token count mismatch: server={n_tok} vs observe-stream={ref["prompt_tokens"]}')
    if not ok_numbers:
        raise RuntimeError(f'Greedy parity check failed on expanded-007-h3: {parsed}')
    return info


def run_parallel_requests(
    cases: list[dict],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    workers: int,
    seed_base: int,
) -> list[tuple[dict, dict, str]]:
    def _one(c: dict) -> tuple[dict, dict, str]:
        p_str = format_gemma_prompt(c['prompt'])
        req = dict(
            prompt=p_str,
            n_predict=max_tokens,
            temperature=temperature,
            top_p=top_p if temperature > 0 else 1.0,
            top_k=0 if temperature > 0 else 1,
            min_p=0.0,
            repeat_penalty=1.0,
            stop=['<turn|>'],
            cache_prompt=True,
        )
        if temperature > 0:
            req['seed'] = int(seed_base + c['q_idx'] * 37 + 11)
        resp = http_json('/completion', req, timeout=240.0)
        content = resp.get('content', '')
        n_pred = int(resp.get('tokens_predicted', 0))
        stop_type = str(resp.get('stop_type', '')).lower()
        stopped = bool(
            stop_type in ('eos', 'word')
            or resp.get('stopped_eos', False)
            or resp.get('stopped_word', False)
        )
        aud = audit_every_piece(c, content, n_pred, stopped)
        if temperature > 0:
            aud['seed'] = req['seed']
        return c, aud, content

    results: list[tuple[dict, dict, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, c) for c in cases]
        for fut in as_completed(futs):
            results.append(fut.result())
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-drop', type=int, default=150)
    ap.add_argument('--slots', type=int, default=12)
    ap.add_argument('--max-tokens', type=int, default=640)
    ap.add_argument('--target-per-drop', type=int, default=12)
    ap.add_argument('--sample-waves', type=int, default=3)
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
        srv_log = (OUT / 'llama-server.log').open('w')
        proc = subprocess.Popen(cmd, env=env, stdout=srv_log, stderr=subprocess.STDOUT)
        try:
            # Wait for /health
            t_boot = time.monotonic()
            ready = False
            while time.monotonic() - t_boot < 90.0:
                if proc.poll() is not None:
                    raise RuntimeError(f'llama-server exited early with code {proc.returncode}')
                try:
                    h = http_json('/health', timeout=2.0)
                    if h.get('status') == 'ok':
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            if not ready:
                raise RuntimeError('llama-server failed to become healthy within 90s')
            print(f'[SERVER] llama-server ready in {time.monotonic() - t_boot:.1f}s (-np {args.slots}, -c {ctx_size})', flush=True)

            parity = verify_server_parity()
            print(f'[PARITY] PASS: {json.dumps(parity)}', flush=True)

            cases = build_grid(per_drop=args.per_drop)
            print(f'[GRID] Prepared {len(cases)} fresh balanced questions ({args.per_drop}/drop, d=1..4)', flush=True)

            greedy_clean_c: dict[str, dict] = {}
            greedy_clean_w: dict[str, dict] = {}
            greedy_stats = dict(calls=0, ok_final=0, clean_c=0, clean_w=0, cutoffs=0)
            t0 = time.monotonic()

            # Phase 1: Pure deterministic greedy (temperature = 0.0) in 120-question chunks
            chunk_sz = 120
            for off in range(0, len(cases), chunk_sz):
                chunk = cases[off:off + chunk_sz]
                tc = time.monotonic()
                rows = run_parallel_requests(
                    chunk,
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=args.max_tokens,
                    workers=args.slots,
                    seed_base=0,
                )
                sec = round(time.monotonic() - tc, 1)
                c_ok = c_cc = c_cw = c_cut = 0
                for c, aud, content in rows:
                    greedy_stats['calls'] += 1
                    if aud['ok_final']:
                        c_ok += 1
                        greedy_stats['ok_final'] += 1
                    if not aud['ended']:
                        c_cut += 1
                        greedy_stats['cutoffs'] += 1
                    if aud['is_clean_c']:
                        c_cc += 1
                        greedy_stats['clean_c'] += 1
                        greedy_clean_c[c['id']] = dict(**aud, mode='greedy', prompt=c['prompt'], content=content)
                    elif aud['is_clean_w']:
                        c_cw += 1
                        greedy_stats['clean_w'] += 1
                        greedy_clean_w[c['id']] = dict(**aud, mode='greedy', prompt=c['prompt'], content=content)

                by_d_c = {d: sum(1 for r in greedy_clean_c.values() if r['parameters']['drop'] == d) for d in (1, 2, 3, 4)}
                by_d_w = {d: sum(1 for r in greedy_clean_w.values() if r['parameters']['drop'] == d) for d in (1, 2, 3, 4)}
                print(
                    f'  [GREEDY {off + len(chunk):3d}/{len(cases)}] {sec:5.1f}s ({sec/len(chunk):.2f}s/q): '
                    f'ok={c_ok}, clean_c=+{c_cc}, clean_w=+{c_cw}, cut={c_cut} | '
                    f'CUM C={len(greedy_clean_c)} {by_d_c} | CUM W={len(greedy_clean_w)} {by_d_w}',
                    flush=True,
                )
                save(OUT / 'fast-greedy-clean-c.json', list(greedy_clean_c.values()))
                save(OUT / 'fast-greedy-clean-w.json', list(greedy_clean_w.values()))

            greedy_secs = round(time.monotonic() - t0, 1)
            print(f'[PHASE 1 GREEDY DONE] {greedy_secs}s | clean_c={len(greedy_clean_c)} | clean_w={len(greedy_clean_w)}', flush=True)

            # Phase 2: Native un-nudged temp=0.7, top_p=0.95 sampling ONLY on under-filled drops
            # (skipping questions already in greedy_clean_c or greedy_clean_w!)
            sampled_clean_c: dict[str, dict] = {}
            sampled_stats = dict(calls=0, ok_final=0, clean_c=0, cutoffs=0)
            t1 = time.monotonic()

            def _drop_total(d: int) -> int:
                return (
                    sum(1 for r in greedy_clean_c.values() if r['parameters']['drop'] == d)
                    + sum(1 for r in sampled_clean_c.values() if r['parameters']['drop'] == d)
                )

            for wave in range(1, args.sample_waves + 1):
                need_drops = [d for d in (1, 2, 3, 4) if _drop_total(d) < args.target_per_drop]
                if not need_drops:
                    print(f'[PHASE 2] All drop heights reached >= {args.target_per_drop} clean_c; stopping early!', flush=True)
                    break
                # Keep sampled C strictly disjoint from greedy W so W_clean & C_clean have zero question overlap!
                pool = [
                    c for c in cases
                    if c['parameters']['drop'] in need_drops
                    and c['id'] not in greedy_clean_c
                    and c['id'] not in sampled_clean_c
                    and c['id'] not in greedy_clean_w
                ]
                # Cap per wave to 240 calls max so Phase 2 stays fast (~2-3 min/wave)
                pool = pool[:240]
                if not pool:
                    break
                # Run Phase 2 in 120-question chunks so progress prints every ~55s and stops early!
                for p_off in range(0, len(pool), 120):
                    need_now = [d for d in (1, 2, 3, 4) if _drop_total(d) < args.target_per_drop]
                    if not need_now:
                        break
                    sub_pool = [c for c in pool[p_off:p_off + 120] if c['parameters']['drop'] in need_now]
                    if not sub_pool:
                        continue
                    tw = time.monotonic()
                    rows = run_parallel_requests(
                        sub_pool,
                        temperature=0.7,
                        top_p=0.95,
                        max_tokens=args.max_tokens,
                        workers=args.slots,
                        seed_base=20261000 + wave * 100000,
                    )
                    sec = round(time.monotonic() - tw, 1)
                    w_ok = w_cc = w_cut = 0
                    for c, aud, content in rows:
                        sampled_stats['calls'] += 1
                        if aud['ok_final']:
                            w_ok += 1
                            sampled_stats['ok_final'] += 1
                        if not aud['ended']:
                            w_cut += 1
                            sampled_stats['cutoffs'] += 1
                        if aud['is_clean_c'] and c['id'] not in sampled_clean_c:
                            w_cc += 1
                            sampled_stats['clean_c'] += 1
                            sampled_clean_c[c['id']] = dict(
                                **aud, mode='sample_t0.7', wave=wave, prompt=c['prompt'], content=content,
                            )
                    tot_by_d = {d: _drop_total(d) for d in (1, 2, 3, 4)}
                    print(
                        f'  [SAMPLE W{wave} chunk={p_off//120 + 1} drops={need_now} n={len(sub_pool)}] {sec:5.1f}s ({sec/len(sub_pool):.2f}s/q): '
                        f'ok={w_ok}, clean_c=+{w_cc}, cut={w_cut} | TOTAL C={sum(tot_by_d.values())} {tot_by_d}',
                        flush=True,
                    )
                    save(OUT / 'fast-sampled-clean-c.json', list(sampled_clean_c.values()))

            summary = dict(
                completed_at=now_ct(),
                parity=parity,
                greedy_seconds=greedy_secs,
                sampled_seconds=round(time.monotonic() - t1, 1),
                greedy_stats=greedy_stats,
                sampled_stats=sampled_stats,
                greedy_clean_c_by_drop={str(d): sum(1 for r in greedy_clean_c.values() if r['parameters']['drop'] == d) for d in (1, 2, 3, 4)},
                sampled_clean_c_by_drop={str(d): sum(1 for r in sampled_clean_c.values() if r['parameters']['drop'] == d) for d in (1, 2, 3, 4)},
                greedy_clean_w_by_drop={str(d): sum(1 for r in greedy_clean_w.values() if r['parameters']['drop'] == d) for d in (1, 2, 3, 4)},
            )
            save(OUT / 'fast-harvest-summary.json', summary)
            print('\n=== FAST HARVEST COMPLETE ===')
            print(json.dumps(summary, indent=2), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            srv_log.close()
            p_log = OUT / 'llama-server.log'
            if p_log.exists():
                p_log.unlink()


if __name__ == '__main__':
    main()
