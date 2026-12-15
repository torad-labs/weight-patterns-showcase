"""Read recorded outcome fields, not a grader. No model code or access by the design simulator."""
from collections import Counter
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
X = H.parent/'2026-12-13-capability-signal-blockage-xray'
P = X/'part2_receiver_coupling'
C = ROOT/'studies/04-round-2-overlap/inputs/clean-60-v2'
bindings = {}


def read(path):
    raw = path.read_bytes()
    bindings[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    if path.suffix=='.json':
        return json.loads(raw)


def label(k):
    return k.split('_')[0].removeprefix('arm')


def changes(ref, new):
    return dict(kept=sorted(ref & new), gained=sorted(new - ref), lost=sorted(ref - new))


def get_fields(row):
    if row is None:
        return ['correct']*3
    vals = row['grade']['parsed']
    return [vals[k] for k in ('avail','req','verdict')]


def main():
    docs = [read(p/'xray_graded_summary.json') for p in (X,P)]
    runs = [read(p/'xray_blockage_results.json') for p in (X,P)]
    for p in (X,P):
        read(p/'xray_cross90_responses.json')
    for source in ('xray_capability_blockage.py','xray_full_circuit_and_receiver_coupling.py','README.md'):
        read(X/source)
    read(H.parent/'2026-12-13-four-mate-receiver-readout/result.json')
    read(H.parent/'2026-12-13-track1d-v6-stock-zero-dz-eval/README.md')
    read(ROOT/'code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py')
    templates = read(H.parent/'2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json')['physics_kar_stars']
    assert all(len(t['sequences'])==9 for t in templates['templates'])
    arms = {}
    for doc, raw in zip(docs,runs,strict=True):
        for name, stats in raw['counterfactual_clean60_unseen_h1'].items():
            grade = doc['graded_120_panel_arms'][name]
            assert grade['clean60_unseen_h1']==stats['clean60_unseen_h1']
            arms[label(name)] = grade
    misses = {k:{v['id']:v for v in arm['clean60_unseen_h1']['misses']} for k,arm in arms.items()}
    cohort = set.union(*(set(v) for v in misses.values()))
    assert len(cohort)==30 and len(arms)==10
    expected = {}
    panels = {}
    for k,outcomes in arms.items():
        miss = misses[k]
        full = cohort - set(miss)
        assert len(full)==outcomes['clean60_unseen_h1']['exact']
        for case,v in miss.items():
            assert not v['grade']['complete_ok']
            assert expected.setdefault(case,v['expected'])==v['expected']
        p2 = outcomes['physics_p2_dollar_safe_audit']
        sy = outcomes['symbolic_unseen_half1']
        assert len(sy['per_case_24'])==24
        panels[k] = dict(complete=full,
            available=full|{i for i,v in miss.items() if v['grade']['avail_ok']},
            required=full|{i for i,v in miss.items() if v['grade']['req_ok']},
            req_only={i for i,v in miss.items() if v['grade']['avail_ok'] and v['grade']['verdict_ok'] and not v['grade']['req_ok']},
            p2=set(p2['kept_ids']+p2['new_ids']),
            symbolic_op={v['id'] for v in sy['per_case_24'] if v['op_ok']},
            symbolic_task={v['id'] for v in sy['per_case_24'] if v['task_exact']})
        assert len(panels[k]['p2'])==p2['dollar_safe_exact_of_16']
        assert len(panels[k]['symbolic_op'])==sy['M_op_ok']
    b = panels['B']
    req = {}
    for i in sorted(b['req_only']):
        v = expected[i]
        assert misses['B'][i]['grade']['parsed']['req']==v['requiredJ']+v['descentGainJ']
        req[i] = dict(expected=v,fields={k:get_fields(rows.get(i)) for k,rows in misses.items()})
    solver = {}
    for k in ('F2','F3'):
        z, = [v for name,v in runs[1].items() if name.startswith('arm'+k+'_')]
        ls = z['line_search']
        chosen, = [r for r in ls['trials'] if r['scale']==ls['selected_scale']]
        assert chosen['joint_obj']==ls['selected_joint_obj']
        solver[k] = dict(selected=chosen,grid=z['cv']['cv_grid'])
    shares = []
    for q,j in zip(solver['F2']['grid'],solver['F3']['grid'],strict=True):
        assert q['lam']==j['lam']
        shares.append(dict(lam=q['lam'],trace_fraction_Q=q['tr_k_per_site']/j['tr_k_per_site']))
    pres = read(C/'background-anchor-8.json')
    # Manual transcription of the original final two numbers, not positions,
    # from the 15 fitting-side W responses. Detached curation evidence only.
    reported = [(62,200),(84,250),(71,80),(65,350),(41,250),(43,250),
                (39,60),(82,250),(304,240),(99,120),(179,300),(41,50),(16,30),(31,40),(36,50)]
    wrong = [i for i in read(C/'clean-60-v2-cohort.json') if i['half']==0 and not i['correct']]
    fit = []
    for x,(a,r) in zip(wrong,reported,strict=True):
        v = x['parameters']
        ke = v['m']*v['v']**2/2
        gain = v['m']*10*v['drop']
        assert r == x['expected']['requiredJ']==v['m']*10*v['rise']
        assert a == ke-gain-v['loss']==x['expected']['availableJ']-2*gain
        fit.append(dict(id=x['id'],reported=[a,r],physical=[x['expected']['availableJ'],r],
                        drop_equals_rise=v['drop']==v['rise']))
    result = dict(scope='Retrospective only. No evaluation row enters a fit, threshold, donor or arm selection.',
        sources=bindings, panels={k:{name:sorted(t) for name,t in fields.items()} for k,fields in panels.items()},
        paired_to_B={k:{name:changes(b[name],s) for name,s in fields.items()} for k,fields in panels.items()},
        all_three_outcome_patterns=dict(Counter('|'.join(t for t in ('B','F1','F5') if i in panels[t]['complete']) or 'none' for i in cohort)),
        B_requirements=req, solver=solver, query_share=shares,
        prose_recorded=sum(len(v['recorded']) for v in pres),
        prose_used=sum(len(range(len(v['tokens'])-1,len(v['tokens'])+len(v['recorded'])-1,2)) for v in pres),
        fitting_W=fit,fit_kar_cases=templates['sequence_count'],
        narrative_axis=runs[1]['faraday_p2_full_circuit_summary']['C'])
    with (H/'evidence.json').open('x') as f:
        json.dump(result,f,allow_nan=False,indent=1)
    print('Matched',len(cohort),'IDs;',len(req),'B requirement-only misses;',len(fit),'fitting histories')
    print(result['all_three_outcome_patterns'],shares)
    print('Prose used/total',result['prose_used'],result['prose_recorded'])


if __name__=='__main__':
    main()
