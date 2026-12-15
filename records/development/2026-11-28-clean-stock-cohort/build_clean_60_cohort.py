"""Assemble the eye-audited, cell-balanced `Clean-60` cohort (`30 C_clean + 30 W_clean`,
Half 0 = 15C+15W, Half 1 = 15C+15W) with 100% `observe-stream` greedy verification for all
30 `W_clean` failing answers and exact `(drop, verdict)` + nearest `(m, v, rise)` matching.
"""
from __future__ import annotations

from collections import Counter
import fcntl
import json
import os
from pathlib import Path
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
from harvest_clean_cohort import TEMPLATE, audit_response, now_ct, truth

# Exact 30 word-for-word eye-verified 100% spotless native Stock C_clean IDs
# Organized in exact pairs per (drop, verdict) so alternating even/odd splits Half 0 & Half 1 identically!
EYE_VERIFIED_C_CLEAN = [
    # (drop=1, NO) x4 -> 2 H0, 2 H1
    ('gold', 'cleanv2-d1-032-m3-v8-q23-r5'),
    ('gold', 'cleanv2-d1-171-m3-v6-q23-r4'),
    ('gold', 'cleanv2-d1-033-m3-v8-q19-r4'),
    ('gold', 'cleanv2-d1-056-m4-v6-q15-r5'),
    # (drop=1, YES) x2 -> 1 H0, 1 H1
    ('gold', 'cleanv2-d1-016-m4-v10-q9-r3'),
    ('gold', 'cleanv2-d1-054-m4-v10-q24-r2'),
    # (drop=2, NO) x6 -> 3 H0, 3 H1
    ('gold', 'cleanv2-d2-054-m7-v8-q30-r5'),
    ('gold', 'cleanv2-d2-289-m3-v8-q25-r5'),
    ('gold', 'cleanv2-d2-250-m5-v8-q26-r5'),
    ('gold', 'cleanv2-d2-193-m6-v8-q19-r5'),
    ('gold', 'cleanv2-d2-012-m5-v8-q32-r5'),
    ('gold', 'cleanv2-d2-056-m4-v8-q17-r5'),
    # (drop=2, YES) x10 -> 5 H0 (1 sampled + 4 greedy), 5 H1 (1 sampled + 4 greedy)
    ('gold', 'cleanv2-d2-004-m2-v12-q20-r3'),
    ('pilot', 'harvest-d2-004-m6-v10-q27-r2'),
    ('existing', 'discovery-03/discovery-21-channel-h1'),
    ('existing', 'expanded-01/expanded-015-h1'),
    ('existing', 'expanded-03/expanded-039-h1'),
    ('existing', 'expanded-03/expanded-047-h1'),
    ('existing', 'expanded-05/expanded-063-h1'),
    ('existing', 'expanded-05/expanded-071-h1'),
    ('existing', 'expanded-06/expanded-079-h1'),
    ('existing', 'expanded-06/expanded-085-h1'),
    # (drop=3, YES) x4 -> 2 H0, 2 H1
    ('gold', 'cleanv2-d3-017-m4-v10-q29-r2'),
    ('gold', 'cleanv2-d3-213-m7-v10-q16-r5'),
    ('gold', 'cleanv2-d3-225-m8-v10-q34-r4'),
    ('gold', 'cleanv2-d3-257-m4-v10-q13-r4'),
    # (drop=4, YES) x4 -> 2 H0, 2 H1
    ('gold', 'cleanv2-d4-074-m4-v12-q27-r3'),
    ('gold', 'cleanv2-d4-246-m6-v10-q28-r4'),
    ('gold', 'cleanv2-d4-046-m6-v12-q25-r4'),
    ('gold', 'cleanv2-d4-283-m8-v12-q11-r4'),
]


def load_existing_meta() -> dict[str, dict]:
    inp = ROOT / 'studies/04-round-2-overlap/inputs/acquisition'
    meta = {}
    for fn in ('historical-cases.json', 'discovery-cases.json', 'expanded-cases.json'):
        p = inp / fn
        if p.exists():
            for row in json.loads(p.read_text()):
                meta[row['id']] = row
    return meta


def verify_extra_w_on_observe_stream(candidates: list[dict]) -> list[dict]:
    """Verify server-discovered `(drop=2, NO)` greedy `W_clean` on single-stream `observe-stream`."""
    if not candidates:
        return []
    tmp_dir = OUT / '_tmp_verify_w'
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    cases_path = OUT / '_tmp_verify_w_cases.json'
    payload = [dict(id=c['id'], prompt=c['prompt'], max_tokens=768) for c in candidates]
    cases_path.write_text(json.dumps(payload) + '\n')

    observer = RECORDERS / 'observe-stream'
    cmd = [str(observer), str(ORIGINAL_MODEL), str(tmp_dir), str(cases_path), str(BACKENDS), 'plain']
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', GGML_CUDA_DISABLE_FUSION='1')
    read_through(ORIGINAL_MODEL)
    lock_path = Path(f'/run/user/{os.getuid()}/gpu0.lock')
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t0 = time.monotonic()
        with (OUT / '_tmp_verify_w.out').open('w') as so, (OUT / '_tmp_verify_w.err').open('w') as se:
            subprocess.run(cmd, env=env, stdout=so, stderr=se, check=True)
        secs = round(time.monotonic() - t0, 1)

    verified = []
    for c in candidates:
        res = json.loads((tmp_dir / c['id'] / 'result.json').read_text())
        p = c['parameters']
        tr = truth(p['m'], p['v'], p['drop'], p['loss'], p['rise'])
        aud = audit_response(dict(id=c['id'], parameters=p, expected=c['expected'], truth=tr), res)
        if aud['classification'] == 'clean_w_sub':
            verified.append(dict(
                id=c['id'],
                source='fast_greedy_observe_verified',
                parameters=p,
                expected=c['expected'],
                prompt=c['prompt'],
                steps=len(res['steps']),
                recorded_tokens=[int(s['selected']) for s in res['steps']],
                content=res['content'],
            ))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    for fn in ('_tmp_verify_w_cases.json', '_tmp_verify_w.out', '_tmp_verify_w.err'):
        fp = OUT / fn
        if fp.exists():
            fp.unlink()
    print(f'[VERIFY W d2-NO] {len(verified)}/{len(candidates)} confirmed clean_w_sub on single-stream observe-stream ({secs}s)', flush=True)
    return verified


def main() -> None:
    gold_by_id = {r['id']: r for r in json.loads((OUT / 'gold-clean-c-pool.json').read_text())}
    pilot_by_id = {r['id']: r for r in json.loads((OUT / 'pilot-clean-way-a.json').read_text())}
    existing_meta = load_existing_meta()
    inp = ROOT / 'studies/04-round-2-overlap/inputs/acquisition'

    # 1. Build 30 eye-verified C_clean
    c_clean: list[dict] = []
    c_param_tuples: set[tuple[int, int, int, int, int]] = set()
    for idx, (src, key) in enumerate(EYE_VERIFIED_C_CLEAN):
        half = idx % 2
        if src == 'gold':
            r = gold_by_id[key]
            rec = dict(
                id=r['id'], correct=True, half=half, source='way_a_temp0.65_sampled',
                parameters=r['parameters'], expected=r['expected'],
                prompt=r['prompt'], content=r['content'], recorded_tokens=None,
                seed=r.get('seed'), temperature=r.get('temperature'),
            )
        elif src == 'pilot':
            r = pilot_by_id[key]
            rec = dict(
                id=r['id'], correct=True, half=half, source='way_a_pilot_temp0.7_sampled',
                parameters=r['parameters'], expected=r['expected'],
                prompt=r['prompt'], content=r['content'],
                recorded_tokens=r.get('recorded_tokens'),
                seed=r.get('seed'), temperature=0.7,
            )
        else:
            cid = key.split('/')[1]
            res = json.loads((inp / key / 'result.json').read_text())
            m = existing_meta[cid]
            rec = dict(
                id=cid, correct=True, half=half, source='existing_observe_greedy',
                parameters=m['parameters'], expected=m['expected'],
                prompt=m['prompt'], content=res['content'],
                recorded_tokens=[int(s['selected']) for s in res['steps']],
                seed=None, temperature=0.0,
            )
        p = rec['parameters']
        c_param_tuples.add((int(p['m']), int(p['v']), int(p['drop']), int(p['loss']), int(p['rise'])))
        c_clean.append(rec)
    assert len(c_clean) == 30

    # 2. Gather all observe-stream-verified greedy clean_w_sub candidates (strictly disjoint from C_clean)
    w_pool: list[dict] = []
    seen_w_ids: set[str] = set()
    seen_w_tups: set[tuple[int, int, int, int, int]] = set()

    def _add_w(rec: dict) -> None:
        p = rec['parameters']
        tup = (int(p['m']), int(p['v']), int(p['drop']), int(p['loss']), int(p['rise']))
        if rec['id'] in seen_w_ids or tup in c_param_tuples or tup in seen_w_tups:
            return
        seen_w_ids.add(rec['id'])
        seen_w_tups.add(tup)
        w_pool.append(rec)

    # 2a. Fresh harvest observe-stream clean_w_sub (73)
    for r in json.loads((OUT / 'clean-w-candidates.json').read_text()):
        _add_w(dict(
            id=r['id'], source='harvest_observe_greedy',
            parameters=r['parameters'], expected=r['expected'],
            prompt=r['prompt'], steps=r['steps'],
            recorded_tokens=r['recorded_tokens'], content=r['content'],
        ))

    # 2b. Existing discovery/expanded observe-stream clean_w_sub (30, strictly no reserved-40*)
    for sub in sorted(inp.iterdir()):
        if not sub.is_dir() or 'reserved' in sub.name:
            continue
        for cd in sorted(sub.iterdir()):
            rf = cd / 'result.json'
            if not rf.exists() or cd.name not in existing_meta:
                continue
            par = existing_meta[cd.name].get('parameters') or {}
            if not all(k in par for k in ('m', 'v', 'drop', 'loss', 'rise')):
                continue
            tr = truth(int(par['m']), int(par['v']), int(par['drop']), int(par['loss']), int(par['rise']))
            case = dict(id=cd.name, parameters=par, expected=existing_meta[cd.name].get('expected', {}), truth=tr)
            res = json.loads(rf.read_text())
            aud = audit_response(case, res)
            if aud['classification'] == 'clean_w_sub':
                _add_w(dict(
                    id=cd.name, source=f'existing_{sub.name}_observe_greedy',
                    parameters=par, expected=existing_meta[cd.name]['expected'],
                    prompt=existing_meta[cd.name]['prompt'], steps=len(res['steps']),
                    recorded_tokens=[int(s['selected']) for s in res['steps']],
                    content=res['content'],
                ))

    # 2c. Verify llama-server (drop=2, NO) and (drop=1, NO) greedy W candidates on single-stream observe-stream
    w_srv = json.loads((OUT / 'fast-greedy-clean-w.json').read_text())
    need_verify = [
        r for r in w_srv
        if (r['parameters']['drop'] == 2 and r['expected']['answer'] == 'NO')
        or (r['parameters']['drop'] == 1 and r['expected']['answer'] == 'NO')
    ]
    for rec in verify_extra_w_on_observe_stream(need_verify):
        _add_w(rec)

    # 3. Match 30 W_clean cell-by-cell to C_clean's exact (drop, verdict) and nearest (m, v, rise)
    c_cells = Counter((r['parameters']['drop'], r['expected']['answer']) for r in c_clean)
    w_clean: list[dict] = []
    used_w_ids: set[str] = set()
    for (d, v_ans), count in sorted(c_cells.items()):
        c_in_cell = [r for r in c_clean if r['parameters']['drop'] == d and r['expected']['answer'] == v_ans]
        avail_w = [r for r in w_pool if r['parameters']['drop'] == d and r['expected']['answer'] == v_ans and r['id'] not in used_w_ids]
        if len(avail_w) < count:
            raise RuntimeError(f'Cell (drop={d}, verdict={v_ans}): need {count} W_clean, only have {len(avail_w)}')
        # Greedy nearest-(m, v, rise) match to each C_clean item in the same cell (and assign same half!)
        for cr in c_in_cell:
            cp = cr['parameters']
            avail_w = [r for r in avail_w if r['id'] not in used_w_ids]
            best_w = min(
                avail_w,
                key=lambda wr: (
                    abs(wr['parameters']['v'] - cp['v']) * 2.0
                    + abs(wr['parameters']['m'] - cp['m']) * 1.5
                    + abs(wr['parameters']['rise'] - cp['rise']) * 1.0
                    + abs(wr['parameters']['loss'] - cp['loss']) * 0.1
                ),
            )
            used_w_ids.add(best_w['id'])
            w_clean.append(dict(
                id=best_w['id'], correct=False, half=cr['half'], source=best_w['source'],
                parameters=best_w['parameters'], expected=best_w['expected'],
                prompt=best_w['prompt'], content=best_w['content'],
                recorded_tokens=best_w['recorded_tokens'],
                seed=None, temperature=0.0, matched_to_c=cr['id'],
            ))
    assert len(w_clean) == 30

    cohort = c_clean + w_clean
    save(OUT / 'clean-60-cohort.json', cohort)

    # Print exact balance verification
    print('\n=== CLEAN-60 COHORT ASSEMBLED & VERIFIED ===')
    for grp_name, grp in (('C_clean (30)', c_clean), ('W_clean (30)', w_clean)):
        by_dv = Counter((r['parameters']['drop'], r['expected']['answer']) for r in grp)
        by_h = Counter((r['half'], r['parameters']['drop'], r['expected']['answer']) for r in grp)
        mean_m = sum(r['parameters']['m'] for r in grp) / len(grp)
        mean_v = sum(r['parameters']['v'] for r in grp) / len(grp)
        mean_q = sum(r['parameters']['loss'] for r in grp) / len(grp)
        mean_r = sum(r['parameters']['rise'] for r in grp) / len(grp)
        srcs = Counter(r['source'] for r in grp)
        print(f'{grp_name}: mean(m={mean_m:.2f}, v={mean_v:.2f}, loss={mean_q:.2f}, rise={mean_r:.2f})')
        print(f'  (drop, verdict): {dict(sorted(by_dv.items()))}')
        print(f'  sources: {dict(srcs)}')
        print(f'  half0 cells: {dict(sorted((k[1:], v) for k, v in by_h.items() if k[0] == 0))}')
        print(f'  half1 cells: {dict(sorted((k[1:], v) for k, v in by_h.items() if k[0] == 1))}')


if __name__ == '__main__':
    main()
