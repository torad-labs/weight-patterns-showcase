"""Harvest 22 numbered-layout (`**1. ...`) native Stock `clean_w_sub` descent-subtraction
failures at `temp = 0.65, top_p = 0.95, top_k = 64` via `llama-server -np 12` to match
`C_clean`'s exact `22 numbered / 8 unnumbered` layout ratio and exact `(drop, verdict)`
cells (`Clean-60-v2`, zero layout confound).

Also preserves the original 30 single-stream greedy `W_clean` in `clean-60-greedy-w-eval.json`
for live greedy evaluation. Strictly excludes all `C_clean` questions, `historical`/
`discovery`/`expanded`, and `reserved-40*`.
"""
from __future__ import annotations

from collections import Counter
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from harvest_clean_cohort import TEMPLATE, existing_param_tuples, now_ct, parse_summary, truth
from harvest_fast_llama_server import PORT, format_gemma_prompt, http_json, verify_server_parity
from pilot_way_a_vs_b import real_doubled_words

NUMBERED_HEADER_RE = re.compile(r'\*\*1\.\s*(?:Calculate\s+)?Initial\s+Energy', re.I)


def audit_numbered_w(case: dict, content: str, n_pred: int, stopped_ok: bool) -> dict:
    txt = content or ''
    tr = case['truth']
    parsed = parse_summary(txt)
    ended = bool(stopped_ok)
    steps = int(n_pred)
    dbl = real_doubled_words(txt)

    ok_wrong_sub = (
        ended
        and parsed['avail'] is not None and abs(parsed['avail'] - tr['wrong_avail']) < 1e-6
        and parsed['req'] is not None and abs(parsed['req'] - tr['req']) < 1e-6
        and parsed['verdict'] == tr['wrong_verdict']
    )
    has_ke = bool(re.search(rf'\b{tr["ke"]}\b', txt))
    has_ped = bool(re.search(rf'\b{tr["ped"]}\b', txt))
    has_wke1 = bool(re.search(rf'\b{tr["wrong_ke1"]}\b', txt))
    is_numbered = bool(NUMBERED_HEADER_RE.search(txt[:350]))
    no_hesitation = not bool(re.search(r'\b(wait|actually|correction|re-read|mistake|hold on)\b', txt, re.I))

    is_numbered_clean_w = bool(
        ok_wrong_sub and is_numbered and has_ke and has_ped and has_wke1 and no_hesitation and dbl == 0 and steps <= 580
    )
    return dict(
        id=case['id'],
        parameters=case['parameters'],
        expected=case['expected'],
        is_numbered_clean_w=is_numbered_clean_w,
        ok_wrong_sub=ok_wrong_sub,
        is_numbered=is_numbered,
        steps=steps,
        ended=ended,
        parsed=parsed,
    )


def build_candidate_pool(excluded_tups: set[tuple[int, int, int, int, int]]) -> dict[tuple[int, str], list[dict]]:
    rng = random.Random(2026112899)
    losses = (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 34, 36)
    cells: dict[tuple[int, str], list[dict]] = {}
    for drop in (1, 2, 3, 4):
        for v_ans in ('YES', 'NO'):
            cells[(drop, v_ans)] = []
    for drop in (1, 2, 3, 4):
        for m in (2, 3, 4, 5, 6, 7, 8):
            for v in (4, 6, 8, 10, 12):
                for loss in losses:
                    for rise in (1, 2, 3, 4, 5):
                        tup = (m, v, drop, loss, rise)
                        if tup in excluded_tups:
                            continue
                        tr = truth(*tup)
                        if tr['avail'] <= 0 or tr['wrong_avail'] <= 0:
                            continue
                        if tr['avail'] > 4 * tr['req'] or tr['avail'] * 4 < tr['req']:
                            continue
                        cells[(drop, tr['verdict'])].append(dict(
                            tup=tup,
                            parameters=dict(m=m, v=v, drop=drop, loss=loss, rise=rise),
                            expected=dict(availableJ=tr['avail'], requiredJ=tr['req'], answer=tr['verdict']),
                            truth=tr,
                        ))
    for k in cells:
        rng.shuffle(cells[k])
    return cells


def main() -> None:
    old_cohort = json.loads((OUT / 'clean-60-cohort.json').read_text())
    c_clean = [r for r in old_cohort if r['correct']]
    w_greedy_old = [r for r in old_cohort if not r['correct']]
    assert len(c_clean) == 30 and len(w_greedy_old) == 30

    # Preserve original 30 single-stream greedy W_clean for live evaluation
    save(OUT / 'clean-60-greedy-w-eval.json', w_greedy_old)

    # Identify exact (drop, verdict) cells of numbered vs unnumbered C_clean
    c_numbered = [r for r in c_clean if r['source'] != 'existing_observe_greedy']
    c_unnumbered = [r for r in c_clean if r['source'] == 'existing_observe_greedy']
    assert len(c_numbered) == 22 and len(c_unnumbered) == 8

    # Keep 8 unnumbered greedy W_clean matched to the 8 unnumbered C_clean (all (drop=2, YES), 4 H0 + 4 H1)
    w_d2_yes = [r for r in w_greedy_old if r['parameters']['drop'] == 2 and r['expected']['answer'] == 'YES']
    # Match each of the 8 unnumbered C_clean to its closest greedy W_clean (same half)
    w_unnumbered = []
    used_w_ids = set()
    for cr in c_unnumbered:
        cp = cr['parameters']
        avail = [r for r in w_d2_yes if r['id'] not in used_w_ids and r['half'] == cr['half']]
        if not avail:
            avail = [r for r in w_d2_yes if r['id'] not in used_w_ids]
        bw = min(
            avail,
            key=lambda wr: abs(wr['parameters']['v'] - cp['v']) * 2 + abs(wr['parameters']['m'] - cp['m']) * 1.5,
        )
        used_w_ids.add(bw['id'])
        w_unnumbered.append(dict(bw, half=cr['half'], layout='unnumbered', matched_to_c=cr['id']))
    assert len(w_unnumbered) == 8

    # Required cells for 22 numbered W_clean (ask for 2x surplus per cell so nearest-(m,v) match is super tight!)
    need_cells = Counter((r['parameters']['drop'], r['expected']['answer']) for r in c_numbered)
    print(f'[TARGET] Need 22 numbered clean_w_sub across cells: {dict(sorted(need_cells.items()))}', flush=True)

    excluded = existing_param_tuples()
    for r in c_clean + w_unnumbered:
        p = r['parameters']
        excluded.add((int(p['m']), int(p['v']), int(p['drop']), int(p['loss']), int(p['rise'])))
    pool_by_cell = build_candidate_pool(excluded)

    read_through(ORIGINAL_MODEL)
    server_bin = BACKENDS / 'llama-server'
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=f"{BACKENDS}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        CUDA_DEVICE_ORDER='PCI_BUS_ID',
        CUDA_VISIBLE_DEVICES='0',
        GGML_CUDA_DISABLE_FUSION='1',
    )
    slots = 12
    cmd = [
        str(server_bin), '-m', str(ORIGINAL_MODEL), '-ngl', '99',
        '-np', str(slots), '-c', str(slots * 1024),
        '--host', '127.0.0.1', '--port', str(PORT), '--no-webui',
    ]

    found_by_cell: dict[tuple[int, str], list[dict]] = {k: [] for k in need_cells}
    seen_ids: set[str] = set()
    cursors: dict[tuple[int, str], int] = {k: 0 for k in need_cells}

    lock_path = Path(f'/run/user/{os.getuid()}/gpu0.lock')
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        srv_log = (OUT / 'llama-server-stylew.log').open('w')
        proc = subprocess.Popen(cmd, env=env, stdout=srv_log, stderr=subprocess.STDOUT)
        try:
            t_boot = time.monotonic()
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f'llama-server exited early ({proc.returncode})')
                try:
                    if http_json('/health', timeout=2.0).get('status') == 'ok':
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            parity = verify_server_parity()
            print(f'[SERVER] ready in {time.monotonic() - t_boot:.1f}s, parity prompt_tokens={parity["server_prompt_tokens"]}', flush=True)

            total_calls = 0
            wave = 0
            t_all = time.monotonic()

            def _cell_target(k: tuple[int, str]) -> int:
                # Ask for at least 1.5x need (min need+2) so we have margin for nearest-(m, v) matching!
                return need_cells[k] + max(2, need_cells[k] // 2)

            while wave < 12:
                wave += 1
                short_cells = [k for k in sorted(need_cells) if len(found_by_cell[k]) < _cell_target(k)]
                if not short_cells:
                    break
                # Stop early once every cell has >= exact need and wave >= 4
                if wave >= 4 and all(len(found_by_cell[k]) >= need_cells[k] for k in need_cells):
                    break
                batch = []
                per_cell = max(12, 120 // len(short_cells))
                for k in short_cells:
                    avail = pool_by_cell[k]
                    c_start = cursors[k]
                    for j in range(per_cell):
                        item = avail[(c_start + j) % len(avail)]
                        p = item['parameters']
                        qid = f'stylew-d{p["drop"]}-{p["m"]}m-{p["v"]}v-{p["loss"]}q-{p["rise"]}r'
                        if qid in seen_ids:
                            continue
                        batch.append(dict(
                            id=qid, cell=k,
                            parameters=p, expected=item['expected'], truth=item['truth'],
                            prompt=TEMPLATE.format(**p),
                            seed=20269000 + wave * 10000 + len(batch) * 53 + 7,
                        ))
                    cursors[k] += per_cell

                if not batch:
                    break

                def _one(c: dict) -> tuple[dict, dict, str]:
                    req = dict(
                        prompt=format_gemma_prompt(c['prompt']),
                        n_predict=600,
                        temperature=0.65,
                        top_p=0.95,
                        top_k=64,
                        min_p=0.0,
                        repeat_penalty=1.0,
                        seed=c['seed'],
                        stop=['<turn|>'],
                        cache_prompt=True,
                    )
                    resp = http_json('/completion', req, timeout=180.0)
                    content = resp.get('content', '')
                    n_pred = int(resp.get('tokens_predicted', 0))
                    stopped = str(resp.get('stop_type', '')).lower() in ('eos', 'word')
                    aud = audit_numbered_w(c, content, n_pred, stopped)
                    return c, aud, content

                tw = time.monotonic()
                hits = 0
                wsub_any = 0
                with ThreadPoolExecutor(max_workers=slots) as ex:
                    for fut in as_completed([ex.submit(_one, c) for c in batch]):
                        c, aud, content = fut.result()
                        total_calls += 1
                        if aud['ok_wrong_sub']:
                            wsub_any += 1
                        if aud['is_numbered_clean_w'] and c['id'] not in seen_ids:
                            seen_ids.add(c['id'])
                            hits += 1
                            found_by_cell[c['cell']].append(dict(
                                id=c['id'], source='way_a_temp0.65_numbered_w',
                                layout='numbered',
                                parameters=c['parameters'], expected=c['expected'],
                                prompt=c['prompt'], content=content,
                                recorded_tokens=None,
                                steps=aud['steps'], seed=c['seed'], temperature=0.65,
                            ))
                sec = round(time.monotonic() - tw, 1)
                counts_str = {f'd{k[0]}{k[1][0]}': f'{len(found_by_cell[k])}/{need_cells[k]}' for k in sorted(need_cells)}
                print(
                    f'  [STYLE-W wave {wave:02d} n={len(batch)}] {sec:5.1f}s ({sec/len(batch):.2f}s/q): '
                    f'wsub_any={wsub_any}, numbered_hits=+{hits} | {counts_str}',
                    flush=True,
                )

            # Check every cell has enough
            for k, need in sorted(need_cells.items()):
                if len(found_by_cell[k]) < need:
                    raise RuntimeError(f'Cell {k}: need {need}, only found {len(found_by_cell[k])}')

            # Match each of the 22 numbered C_clean to its closest numbered W_clean in the same cell
            w_numbered = []
            used_num_ids = set()
            for cr in c_numbered:
                k = (cr['parameters']['drop'], cr['expected']['answer'])
                cp = cr['parameters']
                avail = [r for r in found_by_cell[k] if r['id'] not in used_num_ids]
                bw = min(
                    avail,
                    key=lambda wr: (
                        abs(wr['parameters']['v'] - cp['v']) * 2.0
                        + abs(wr['parameters']['m'] - cp['m']) * 1.5
                        + abs(wr['parameters']['rise'] - cp['rise']) * 1.0
                        + abs(wr['parameters']['loss'] - cp['loss']) * 0.1
                    ),
                )
                used_num_ids.add(bw['id'])
                w_numbered.append(dict(
                    id=bw['id'], correct=False, half=cr['half'], source=bw['source'],
                    layout='numbered', parameters=bw['parameters'], expected=bw['expected'],
                    prompt=bw['prompt'], content=bw['content'], recorded_tokens=None,
                    seed=bw['seed'], temperature=bw['temperature'], matched_to_c=cr['id'],
                ))
            assert len(w_numbered) == 22

            c_tagged = [
                dict(r, layout='unnumbered' if r['source'] == 'existing_observe_greedy' else 'numbered')
                for r in c_clean
            ]
            cohort_v2 = c_tagged + w_numbered + w_unnumbered
            assert len(cohort_v2) == 60
            save(OUT / 'clean-60-v2-cohort.json', cohort_v2)
            save(OUT / 'style-matched-w-pool.json', [r for v in found_by_cell.values() for r in v])

            print(f'\n=== CLEAN-60-V2 (STYLE-MATCHED) ASSEMBLED IN {time.monotonic() - t_all:.1f}s ({total_calls} calls) ===')
            for gname, grp in (('C_clean (30)', c_tagged), ('W_clean_v2 (30)', w_numbered + w_unnumbered)):
                lay = Counter((r['half'], r['layout']) for r in grp)
                dv = Counter((r['parameters']['drop'], r['expected']['answer']) for r in grp)
                mm = sum(r['parameters']['m'] for r in grp) / 30
                mv = sum(r['parameters']['v'] for r in grp) / 30
                mq = sum(r['parameters']['loss'] for r in grp) / 30
                mr = sum(r['parameters']['rise'] for r in grp) / 30
                print(f'  {gname}: mean(m={mm:.2f}, v={mv:.2f}, loss={mq:.2f}, rise={mr:.2f}) | layout_by_half={dict(sorted(lay.items()))}')
                print(f'    (drop, verdict): {dict(sorted(dv.items()))}')
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            srv_log.close()
            p_log = OUT / 'llama-server-stylew.log'
            if p_log.exists():
                p_log.unlink()


if __name__ == '__main__':
    main()
