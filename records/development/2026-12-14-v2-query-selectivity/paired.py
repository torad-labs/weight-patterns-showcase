"""Retrospective outcome join; this code and its inputs never enter the numerical workers."""
from pathlib import Path
from hashlib import sha256
import json

H = Path(__file__).resolve().parent
D = H.parent/'2026-12-14-v-subspace-unblocking-and-coupling'
sources = {}

def load(path):
    raw = path.read_bytes()
    sources[str(path.relative_to(H.parent))] = sha256(raw).hexdigest()
    return json.loads(raw)

def delta(x,y):
    return dict(kept=sorted(x&y),gained=sorted(y-x),lost=sorted(x-y))

def main():
    tables=load(D/'v_subspace_graded_summary.json')['graded_150_panel_arms']
    original=load(D/'v_subspace_results.json')['clean60_unseen_h1']
    ordinary=load(D/'v_subspace_ord30_responses.json')
    pairs=load(H.parent/'2026-12-14-conditional-unblocking-design/pairs.json')['pairs']
    prior=load(H.parent/'2026-12-14-conditional-unblocking-design/evidence.json')
    roles=('samecard_stock','armV1a','armV1b','armV2','armV3')
    names={}
    labels={}
    for name,t in tables.items():
        c=t['clean60_unseen_h1']
        assert c==original[name]['clean60_unseen_h1']
        for rec in c['misses']:
            assert labels.setdefault(rec['id'],rec['cohort_correct'])==rec['cohort_correct']
        for role in roles:
            if name.startswith(role):
                assert role not in names
                names[role]=name
    assert len(labels)==30 and sum(labels.values())==15
    groups={'wrong':{k for k in labels if not labels[k]},'clean':{k for k in labels if labels[k]}}
    sets={}
    results={}
    for role in roles:
        name=names[role]
        t=tables[name]
        c=t['clean60_unseen_h1']
        miss={i['id']:i for i in c['misses']}
        s={'exact':set(labels)-miss.keys()}
        for k in ('avail_ok','req_ok','verdict_ok','sub_err','req_drop_plus_rise'):
            s[k]={key for key,x in miss.items() if x['grade'][k]}
            if k.endswith('_ok'):
                s[k]|=s['exact']
        for k,val in s.items():
            assert c[k]==len(val)
        for key in s['req_drop_plus_rise']:
            i=miss[key]
            assert i['grade']['parsed']['req']==i['expected']['requiredJ']+i['expected']['descentGainJ']
        tallies={g:{k:len(ids&v)for k,v in s.items()}for g,ids in groups.items()}
        pp=t['physics_p2_dollar_safe_audit']
        s['physics']=set(pp['kept_ids']+pp['new_ids'])
        assert len(s['physics'])==pp['dollar_safe_exact_of_16']
        both=[all(i in s['physics'] for i in pair['ids']) for pair in pairs]
        sym=t['symbolic_unseen_half1']['per_case_24']
        for f in ('task_exact','op_ok'):
            s[f]={row['id']for row in sym if row[f]}
        for prefix in ('dna-','har-'):
            s[prefix[:-1]]={z['id'] for z in t['dna_and_arith']['per_case'] if z['id'].startswith(prefix) and z['exact']}
        cutoffs=[k for k,val in ordinary[name]['cases'].items() if not val['ended']]
        assert len(cutoffs)==t['ordinary_30']['cutoffs_of_30']
        sets[role]=s
        results[role]=dict(cohorts=tallies,pairs=both,cutoffs=cutoffs,
            total={k:len(v) for k,v in s.items()},sum_signature=sorted(s['req_drop_plus_rise']))
    def cross(base,other):
        return {k:delta(ids,sets[other][k])for k,ids in sets[base].items()}
    out=dict(sources=sources,roles=names,observations=results,
        stock_v2=cross(roles[0],'armV2'),zero_retain=cross('armV1a','armV1b'),v2_v3=cross('armV2','armV3'),
        B_req_only_vs_V2_wrong_sum=delta(set(prior['B_requirements']),sets['armV2']['req_drop_plus_rise']&groups['wrong']),
        stock_wrong_vs_v2={k:delta(sets[roles[0]][k]&groups['wrong'],v&groups['wrong'])for k,v in sets['armV2'].items() if k in tallies['wrong']})
    with (H/'paired.json').open('x') as f:
        json.dump(out,f,indent=1,allow_nan=False)
    print('V2',results['armV2'])
    print('Stock',results[roles[0]]['cohorts'])
    print('same-card kept/gained/lost:',{k:list(map(len,v.values()))for k,v in out['stock_v2'].items()})
    print('wrong sum',out['stock_wrong_vs_v2']['req_drop_plus_rise'])

if __name__=='__main__':
    main()
