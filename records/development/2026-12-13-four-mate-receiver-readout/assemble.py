"""Assemble small receipts and per-site observatory columns; no model or array loading."""
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport import HERE, record, load, sha

NAMES = [str(i)+suffix for i in range(35) for suffix in 'af']
CELL = ['00','10','01','11']
ROLES = list('KARV')
FIFTH = ['moved','removal','import','held','interaction']
MOBIUS = ['X','P','S','XP','XS','PS','XPS']
COMP = ['turn_norm','gain','delta_turn_norm','delta_gain']
OTHERS = ['001','011','100','101','110','H111','I111','H010','I010']


def pattern(edges):
    a,r = edges[1:3]
    return [(abs(a[n])>abs(a[n+2]), abs(r[n+2])>abs(r[n])) for n in (0,1)]


def describe(rows, key):
    view = [v[key] for v in rows]
    d = {'merges':len(rows)}
    for k in ('edges_T','edges_L'):
        parts = [pattern(row[k]) for row in view]
        d[k] = dict(both=sum(x==[(True,True)]*2 for x in parts),
                    low=sum(all(x[0]) for x in parts),high=sum(all(x[1]) for x in parts),
                    A_drop_both=sum(x[0][0] and x[1][0] for x in parts),
                    R_rise_both=sum(x[0][1] and x[1][1] for x in parts),
                    same_drop=sum(all(abs(a[n])>abs(a[n+2]) for a in row[k][1:3] for n in (0,1)) for row in view),
                    same_rise=sum(all(abs(a[n])<abs(a[n+2]) for a in row[k][1:3] for n in (0,1)) for row in view))
    d['median_G'] = [median(v['G'][i] for v in view) for i in range(4)]
    d['median_abs_G_gain'] = median(abs(v['G'][1]) for v in view)
    d['median_K_turn_drift'] = [median(v['K'][i][0] for v in view) for i in range(4)]
    d['median_K_abs_gain_drift'] = [median(abs(v['K'][i][1]) for v in view) for i in range(4)]
    d['median_turn_edges'] = [[median(v['edges_T'][i][j] for v in view) for j in range(4)] for i in range(4)]
    return d


def analyze(sites):
    assert list(sites)==NAMES
    z = list(sites.values())
    assert all(set(x)=={'live'} for x in z[:40])
    for x in z[40:]:
        assert set(x['other_G'])==set(OTHERS)
        assert len(x['factorial'])==7 and len(x['write111'])==len(x['write010'])==5
    stats = dict(live=describe(z,'live'),live_post20=describe(z[40:],'live'),
                 prompt_only=describe(z[40:],'prompt_only'),live_post27=describe(z[54:],'live'),
                 prompt_post27=describe(z[54:],'prompt_only'))
    for k, labels, part in [('factorial',MOBIUS,z[40:]),('write111',FIFTH,z[54:]),('write010',FIFTH,z[54:])]:
        stats[k] = {lab: [median(v[k][j][i] for v in part) for i in range(4)] for j,lab in enumerate(labels)}
        if k != 'factorial':
            stats[k]['lower_with_hold'] = sum(v[k][3][0]<v[k][0][0] for v in part)
            stats[k]['lower_with_import'] = sum(v[k][2][0]<v[k][0][0] for v in part)
    stats['mixed_median_G'] = {c:[median(v['other_G'][c][i] for v in z[40:]) for i in range(4)] for c in OTHERS}
    return stats


def main():
    plan = load(HERE/'declaration.json')
    data = HERE/'data'
    sent = load(HERE/'return.json')
    assert len(sent)==30
    for name,rec in sent.items():
        assert rec['bytes']==(data/name).stat().st_size
        if name.endswith('.json'):
            assert sha(data/name)==rec['sha256']
    log = [json.loads(s) for s in (HERE/'events.jsonl').read_text().splitlines()]
    assert log[-1]['event']=='session_end' and log[-1]['status']=='FINISHED'
    assert sha(HERE/'source-bindings.json')==plan['observability']['source_bindings_sha256']
    checks = load(data/'audit.json')
    result = dict(format='four-mate-receiver-result/1',status='measured',
                  declaration_sha256=sha(HERE/'declaration.json'),
                  original_inputs_sha256=load(HERE/'kit.json')['files']['inputs.json'],
                  bindings_sha256=sha(HERE/'source-bindings.json'), events_sha256=sha(HERE/'events.jsonl'),
                  returned_sha256=sha(HERE/'return.json'),receipt=load(data/'verified.json'),
                  path_index=dict(natural='early[40,16] then late[:,:16], cells 00 10 01 11 each K A R V',
                       mixed='late[:,16:], 12 rows each route in order, cells 10 01 11 each K A R V; 00 inherited after self-control',
                       routes=['001','010','011','100','101','110','H111','I111','H010','I010'],
                       writes=['000','001','010','011','100','101','110','111','H111','I111','H010','I010'],
                       columns='turn[1536], log gain, input norm, merged norm',merges=NAMES),
                  models={},missing_paths=[],excluded_contrasts=[])
    dash = dict(format='receiver-star/1',scope='Conditional fitting-side receiver sensitivity, not execution or correctness',
                roles=ROLES,cells=CELL,edges=['drop_low','drop_high','rise_low','rise_high'],
                G=COMP, K=['delta_turn_norm','delta_gain'],write_terms=FIFTH, factorial_terms=MOBIUS,
                conventions='Live from 0a. Other routes from 20a. K by cell; edges_T norms, edges_L signed, [role,edge]. Delta is coordinate change from Stock before norm. XPS. H held to base, I imported into base.',
                models={})
    for name, info in plan['models'].items():
        a = load(data/(name+'.json'))
        assert a['device']==plan['device'] and a['sha256']==info['sha256']
        assert checks[name]['G_vectors']==370 and checks[name]['grams']==1480
        assert a['paths']==136 and a['pairs']==4720 and not any(x['unequal_bits'] or x['max_abs'] for x in a['controls'].values())
        sites = load(data/(name+'-curves.json'))
        result['models'][name]=dict(report=a,review=checks[name],statistics=analyze(sites))
        for label,tag in [('live','111'),('prompt_only','010')]:
            for channel,var in [('turn','edges_T'),('gain','edges_L')]:
                count = a['order'][tag][channel]
                observed = result['models'][name]['statistics'][label][var]
                assert all(count[j]==observed[j] for j in count.keys() & observed.keys())
        dash['models'][name] = dict(sha256=a['sha256'],pass_idx=info['pass_idx'],merges=sites)
    result['paths'] = sum(x['report']['paths'] for x in result['models'].values())
    result['pairs'] = sum(x['report']['pairs'] for x in result['models'].values())
    assert (result['paths'],result['pairs']) == (952,33040)
    with (HERE/'receiver_star_summary.json').open('x') as f:
        json.dump(dash,f,separators=(',',':'),allow_nan=False)
    result['summary_sha256']=sha(HERE/'receiver_star_summary.json')
    record('result.json',result)
    print('Reconciled',result['paths'],'paths;',result['pairs'],'merge pairs;',
          len(dash['models'])*len(NAMES),'dashboard rows')


if __name__=='__main__':
    main()
