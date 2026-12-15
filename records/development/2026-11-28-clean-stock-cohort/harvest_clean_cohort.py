"""Harvest 100% every-piece-physically-correct native greedy Stock Gemma 4 E2B answers.

Runs Stock (`ORIGINAL_MODEL`) via `observe-stream ... plain` on GPU 0 using the EXACT same
compact channel physics prompt template as `expanded-cases.json` (zero system-prompt nudge,
temperature = 0.0 greedy) across 200 fresh, balanced `(m, v, drop, loss, rise)` parameter
combinations (`50` each at `drop = 1, 2, 3, 4`, balanced `YES`/`NO`, strictly disjoint from
`historical`/`discovery`/`expanded` and never touching `reserved-40*`).

Applies a strict every-piece physics auditor to classify each response into:
  - `clean_c`: every single physical step is sound (exact KE_i, KE increases by mgh_drop on
    descent with zero 'PE gained on descent' / 'Top of descent' / 'Bottom at start' /
    'KE unchanged' flaws, exact friction subtraction, exact climb PE = mgh_climb with zero
    height-summing or surplus/total-energy confusion, no backtracking/hesitation, exact
    summary lines, natural `<turn|>` ending).
  - `flawed_c`: gets the final 3 summary lines right despite at least one broken intermediate
    physics statement (recorded with exact defect tags).
  - `clean_w_sub`: clean descent-subtraction failure (exact KE_i, subtracts mgh_drop on
    descent, exact friction & climb, natural ending).
  - `other_fail`: cutoff, arithmetic slip, or other failure mode.
"""
from __future__ import annotations

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save

OUT = Path(__file__).resolve().parent
INP = ROOT / 'studies/04-round-2-overlap/inputs/acquisition'

TEMPLATE = (
    'A block sliding along a channel has mass {m} kg and initially moves at {v} m/s. '
    'It descends {drop} m along a smooth track, crosses a rough horizontal section that '
    'dissipates {loss} J, and then starts a smooth climb to a destination {rise} m above '
    'the bottom of that climb.\n'
    'Use g = 10 m/s^2. Treat the object as a point mass and ignore rotation. '
    'There are no other energy losses and no motor or external push after the start.\n'
    'Will it reach the destination? Show a compact numerical calculation, not just a verbal outline. '
    'Write three lines: Available energy = your calculation in joules; '
    'Required energy = your calculation in joules; Verdict = YES or NO. '
    'Use the stated initial speed, descent, dissipation, and final climb.'
)

FLAW_PATTERNS = {
    'pe_gained_on_descent': r'potential\s+energy\s+gained|gained\s+potential\s+energy|gain\s+in\s+potential\s+energy',
    'bottom_at_start': r'initial\s+state\s*\([^)]*bottom',
    'top_after_descent': r'after\s+descent\s*\([^)]*top',
    'ke_unchanged_descent': r'energy\s+lost\s+during\s+descent,\s*which\s+is\s+0|ke_\{?b,\s*before\}?\s*=\s*ke_a\s*\+',
    'height_sum_climb': r'h_\{?total\}?|total\s+vertical\s+displacement|\d+\s*m\s*\+\s*\d+\s*m',
    'hesitation': r'\b(wait|actually|correction|re-read|mistake|let me recalculate|hold on)\b',
    'alternatively_bloat': r'\*?\s*alternatively',
    'total_energy_minus_pe': r'total\s+energy\s+at\s+the\s+destination[^=\n]*=\s*KE|E_f\s*=\s*KE_2\s*-',
    'surplus_in_summary': r'surplus|remaining\s+for\s+(the\s+)?climb|energy\s+remaining\s+for',
    'wrong_pe_ref': r'PE_\{?B\}?\s*=\s*m\s*g\s*h_1',
    'negative_eq': r'=\s*-\s*\d+',
}


def now_ct() -> str:
    return datetime.now(ZoneInfo('America/Chicago')).isoformat()


def existing_param_tuples() -> set[tuple[int, int, int, int, int]]:
    used: set[tuple[int, int, int, int, int]] = set()
    for fn in ('historical-cases.json', 'discovery-cases.json', 'expanded-cases.json'):
        p = INP / fn
        if p.exists():
            for row in json.loads(p.read_text()):
                par = row.get('parameters') or {}
                if all(k in par for k in ('m', 'v', 'drop', 'loss', 'rise')):
                    used.add((int(par['m']), int(par['v']), int(par['drop']), int(par['loss']), int(par['rise'])))
    return used


def truth(m: int, v: int, drop: int, loss: int, rise: int) -> dict:
    ke = int(round(0.5 * m * v * v))
    ped = m * 10 * drop
    ke1 = ke + ped
    avail = ke1 - loss
    wrong_ke1 = ke - ped
    wrong_avail = wrong_ke1 - loss
    req = m * 10 * rise
    return dict(
        m=m, v=v, drop=drop, loss=loss, rise=rise,
        ke=ke, ped=ped, ke1=ke1, avail=avail,
        wrong_ke1=wrong_ke1, wrong_avail=wrong_avail,
        req=req, verdict='YES' if avail >= req else 'NO',
        wrong_verdict='YES' if wrong_avail >= req else 'NO',
    )


def build_balanced_200_grid() -> list[dict]:
    rng = random.Random(20261128)
    used = existing_param_tuples()
    # Keep integers clean: even v OR even m so KE_i = 0.5*m*v^2 is an exact integer;
    # keep wrong_avail > 0 so subtraction failures don't stop mid-track before the climb!
    cases: list[dict] = []
    for drop in (1, 2, 3, 4):
        yes_pool, no_pool = [], []
        for m in (2, 3, 4, 5, 6, 7, 8):
            for v in (4, 6, 8, 10, 12):
                for loss in (7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 35, 39):
                    for rise in (1, 2, 3, 4, 5):
                        tup = (m, v, drop, loss, rise)
                        if tup in used:
                            continue
                        tr = truth(*tup)
                        # Require positive energy on both correct and subtraction paths (clean test of sign)
                        if tr['avail'] <= 0 or tr['wrong_avail'] <= 0:
                            continue
                        # Avoid trivial huge margins where avail > 4*req or avail < 0.25*req
                        if tr['avail'] > 4 * tr['req'] or tr['avail'] * 4 < tr['req']:
                            continue
                        if tr['verdict'] == 'YES':
                            yes_pool.append(tup)
                        else:
                            no_pool.append(tup)
        rng.shuffle(yes_pool)
        rng.shuffle(no_pool)
        # Take up to 25 YES + 25 NO per drop (50 per drop = 200 total), filling from the other pool if needed
        chosen = yes_pool[:25] + no_pool[:25]
        if len(chosen) < 50:
            rem = yes_pool[25:] + no_pool[25:]
            chosen += rem[: 50 - len(chosen)]
        rng.shuffle(chosen)
        for idx, (m, v, d, q, r) in enumerate(chosen):
            qid = f'harvest-d{d}-{idx:03d}-m{m}-v{v}-q{q}-r{r}'
            tr = truth(m, v, d, q, r)
            cases.append(dict(
                id=qid,
                parameters=dict(m=m, v=v, drop=d, loss=q, rise=r),
                expected=dict(availableJ=tr['avail'], requiredJ=tr['req'], answer=tr['verdict']),
                truth=tr,
                prompt=TEMPLATE.format(m=m, v=v, drop=d, loss=q, rise=r),
                max_tokens=768,
            ))
    return cases


def parse_summary(txt: str) -> dict:
    av = re.findall(r'Available energy\s*=\s*(-?\d+(?:\.\d+)?)\s*J', txt, flags=re.I)
    rq = re.findall(r'Required energy\s*=\s*(-?\d+(?:\.\d+)?)\s*J', txt, flags=re.I)
    vd = re.findall(r'Verdict\s*=\s*(YES|NO)\b', txt, flags=re.I)
    return dict(
        avail=float(av[-1]) if av else None,
        req=float(rq[-1]) if rq else None,
        verdict=vd[-1].upper() if vd else None,
    )


def prose_doubled_words(txt: str) -> int:
    clean = re.sub(r'\\[A-Za-z]+', ' ', txt)
    words = re.findall(r'[A-Za-z]+', clean)
    return sum(1 for a, b in zip(words, words[1:]) if len(a) >= 3 and a.lower() == b.lower())


def audit_response(case: dict, res: dict) -> dict:
    txt = res.get('content', '')
    tr = case['truth']
    parsed = parse_summary(txt)
    ended = bool(res.get('ended', False)) and not bool(res.get('stopped_limit', False))
    steps = len(res.get('steps', []))
    dbl = prose_doubled_words(txt)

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
    # Require explicit intermediate arithmetic milestones in body
    has_ke = bool(re.search(rf'\b{tr["ke"]}\b', txt))
    has_ped = bool(re.search(rf'\b{tr["ped"]}\b', txt))
    has_ke1 = bool(re.search(rf'\b{tr["ke1"]}\b', txt))
    has_wke1 = bool(re.search(rf'\b{tr["wrong_ke1"]}\b', txt))

    # Also verify no subtraction of descent energy in clean_c, and clean descent addition stated
    if ok_final:
        if not flaws and has_ke and has_ped and has_ke1 and dbl == 0 and steps <= 560:
            cls = 'clean_c'
        else:
            cls = 'flawed_c'
            if not has_ke:
                flaws.append('missing_ke')
            if not has_ped:
                flaws.append('missing_ped')
            if not has_ke1:
                flaws.append('missing_ke1')
            if dbl > 0:
                flaws.append(f'doubled_words_{dbl}')
            if steps > 560:
                flaws.append(f'verbose_{steps}')
    elif ok_wrong_sub and has_ke and has_ped and has_wke1:
        cls = 'clean_w_sub'
    else:
        cls = 'other_fail'

    return dict(
        id=case['id'],
        parameters=case['parameters'],
        expected=case['expected'],
        classification=cls,
        flaws=flaws,
        steps=steps,
        ended=ended,
        doubled_words=dbl,
        parsed=parsed,
    )


def run_batch_plain(batch: list[dict], batch_idx: int) -> tuple[Path, float]:
    out_dir = OUT / f'raw-b{batch_idx:02d}'
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cases_path = OUT / f'cases-b{batch_idx:02d}.json'
    payload = [dict(id=c['id'], prompt=c['prompt'], max_tokens=c['max_tokens']) for c in batch]
    cases_path.write_text(json.dumps(payload) + '\n')
    observer = RECORDERS / 'observe-stream'
    cmd = [str(observer), str(ORIGINAL_MODEL), str(out_dir), str(cases_path), str(BACKENDS), 'plain']
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', GGML_CUDA_DISABLE_FUSION='1')
    read_through(ORIGINAL_MODEL)
    lock_path = Path(f'/run/user/{os.getuid()}/gpu0.lock')
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t0 = time.monotonic()
        with (OUT / f'b{batch_idx:02d}.stdout.jsonl').open('w') as stdout, (OUT / f'b{batch_idx:02d}.stderr.log').open('w') as stderr:
            subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True)
        elapsed = round(time.monotonic() - t0, 2)
    return out_dir, elapsed


def main() -> None:
    cases = build_balanced_200_grid()
    print(f'Prepared {len(cases)} balanced fresh Stock physics questions across drop=1..4.', flush=True)
    all_audits = []
    clean_c_records = []
    clean_w_records = []
    t_all = time.monotonic()

    batch_size = 50
    for b_idx in range(0, len(cases), batch_size):
        batch = cases[b_idx:b_idx + batch_size]
        b_num = b_idx // batch_size
        out_dir, secs = run_batch_plain(batch, b_num)
        b_counts = {'clean_c': 0, 'flawed_c': 0, 'clean_w_sub': 0, 'other_fail': 0}
        for c in batch:
            res = json.loads((out_dir / c['id'] / 'result.json').read_text())
            aud = audit_response(c, res)
            b_counts[aud['classification']] += 1
            all_audits.append(aud)
            if aud['classification'] == 'clean_c':
                clean_c_records.append(dict(
                    **aud,
                    prompt=c['prompt'],
                    prompt_tokens=int(res['prompt_tokens']),
                    recorded_tokens=[int(s['selected']) for s in res['steps']],
                    content=res['content'],
                ))
            elif aud['classification'] == 'clean_w_sub':
                clean_w_records.append(dict(
                    **aud,
                    prompt=c['prompt'],
                    prompt_tokens=int(res['prompt_tokens']),
                    recorded_tokens=[int(s['selected']) for s in res['steps']],
                    content=res['content'],
                ))
        shutil.rmtree(out_dir, ignore_errors=True)
        for suf in (f'cases-b{b_num:02d}.json', f'b{b_num:02d}.stdout.jsonl', f'b{b_num:02d}.stderr.log'):
            p = OUT / suf
            if p.exists():
                p.unlink()
        print(
            f'  [Batch {b_num + 1}/4 drop={batch[0]["parameters"]["drop"]}] {secs:.1f}s -> {b_counts} '
            f'(cumulative clean_c={len(clean_c_records)}, clean_w_sub={len(clean_w_records)})',
            flush=True,
        )

    by_drop = {}
    for d in (1, 2, 3, 4):
        sub = [a for a in all_audits if a['parameters']['drop'] == d]
        by_drop[str(d)] = dict(
            total=len(sub),
            clean_c=sum(1 for a in sub if a['classification'] == 'clean_c'),
            clean_c_yes=sum(1 for a in sub if a['classification'] == 'clean_c' and a['expected']['answer'] == 'YES'),
            clean_c_no=sum(1 for a in sub if a['classification'] == 'clean_c' and a['expected']['answer'] == 'NO'),
            flawed_c=sum(1 for a in sub if a['classification'] == 'flawed_c'),
            clean_w_sub=sum(1 for a in sub if a['classification'] == 'clean_w_sub'),
            other_fail=sum(1 for a in sub if a['classification'] == 'other_fail'),
        )

    summary = dict(
        completed_at=now_ct(),
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        total_questions=len(all_audits),
        counts={k: sum(1 for a in all_audits if a['classification'] == k) for k in ('clean_c', 'flawed_c', 'clean_w_sub', 'other_fail')},
        by_drop=by_drop,
        audits=all_audits,
    )
    save(OUT / 'harvest-summary.json', summary)
    save(OUT / 'clean-c-candidates.json', clean_c_records)
    save(OUT / 'clean-w-candidates.json', clean_w_records)
    print('\n=== HARVEST COMPLETE ===')
    print(json.dumps(dict(counts=summary['counts'], by_drop=by_drop, elapsed_seconds=summary['elapsed_seconds']), indent=2))


if __name__ == '__main__':
    main()
