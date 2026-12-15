"""Join frozen numeric readouts to independently archived development observations."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import H,J,P,N,A,B,T5,T6,FAMILIES,study,read,save

def numeric(v):return float(np.median(v)) if v else None
def compare(items,ok):
    # Order-only description; no cutpoint, statistical independence or classifier.
    yes=[v for i,v in items.items() if ok[i]]
    no=[v for i,v in items.items() if not ok[i]]
    score=sum((a<b)+.5*(a==b) for a in yes for b in no)
    return dict(successes=len(yes),misses=len(no),success_median=numeric(yes),miss_median=numeric(no),
         lower_on_success=score/(len(yes)*len(no)) if yes and no else None)

def parity(y,z):
    y=np.asarray(y);z=np.asarray(z);ny,nz=map(np.linalg.norm,(y,z))
    return dict(n=len(y),sign=int(np.sum(y*z>0)),cos=float(y@z/(ny*nz)) if ny*nz else None,
        error_over_native=float(np.linalg.norm(y-z)/ny) if ny else None)

def exchange(g):
    reports={}
    for dom in FAMILIES:
        cases=read(N/'analysis'/(dom+'-cases.json'))
        native=read(N/'evaluation'/(dom+'-exchange.json'))
        def online(i,k):
            row=native[i]
            return float(sum((row['original'] if k=='base' else row['branches'][k])['gap']))
        def gap(i,k):return g['action_gap'][k][dom+'/'+i]
        def arm(i,k):return cases[i] if k=='base' else cases[i][k]
        def truth(i):return 1 if cases[i]['expected']['row']==0 else -1
        pairs=[(i,i[:-1]+'1') for i in cases if i[-1]=='0']
        out={}
        for k in ('base','pro','anti','both','self'):
            tag=k if k=='base' else 'exchange_'+k
            hit=lambda i:arm(i,k)['status']=='correct'
            pd=[];nd=[];pm=[];nm=[];by_pair={}
            for a,b in pairs:
                assert truth(a)==-truth(b)
                r0=online(b,'base')-online(a,'base');r=online(b,k)-online(a,k)
                q0=gap(b,'base')-gap(a,'base');q=gap(b,tag)-gap(a,tag)
                pd.append(q-q0);nd.append(r-r0)
                for i in [a,b]:
                    pm.append(gap(i,tag)-gap(i,'base'))
                    nm.append(online(i,k)-online(i,'base'))
                by_pair[a]=dict(both=hit(a) and hit(b),required_motion=truth(b)*q,
                         native_motion=truth(b)*r,change_in_motion=truth(b)*(q-q0),
                         native_change_in_motion=truth(b)*(r-r0),
                         correct_margin_both=truth(b)*gap(b,tag)>0 and truth(a)*gap(a,tag)>0,
                         min_margin=min(truth(a)*gap(a,tag),truth(b)*gap(b,tag)))
            out[k]=dict(first_fields=sum(hit(i) for i in cases),
                pairs_correct=sum(v['both'] for v in by_pair.values()),
                margin_both=sum(v['correct_margin_both'] for v in by_pair.values()),
                right_motion=sum(v['required_motion']>0 for v in by_pair.values()),
                right_motion_but_pair_wrong=sum(v['required_motion']>0 and not v['both'] for v in by_pair.values()),
                both_margins_but_pair_wrong=sum(v['correct_margin_both'] and not v['both'] for v in by_pair.values()),
                motion_when_both=compare({i:-v['required_motion'] for i,v in by_pair.items()},{i:v['both'] for i,v in by_pair.items()}),
                native_vs_replay_change=parity(nm,pm),native_vs_replay_double=parity(nd,pd),
                repaired=[i for i in cases if not hit_base(cases[i]) and hit(i)],
                lost=[i for i in cases if hit_base(cases[i]) and not hit(i)],per_pair=by_pair)
        for k in ['c1_19_24','c2_19_24']:
            vals=[truth(b)*((gap(b,k)-gap(a,k))-(gap(b,'base')-gap(a,'base'))) for a,b in pairs]
            out[k]=dict(increased=int(sum(x>0 for x in vals)),median_change=numeric(vals),oriented=vals)
        reports[dom]=out
    return reports

def hit_base(item):return item['status']=='correct'

def outcome_groups():
    old=read(J/'carbon_test2_full70_rescue_and_composition.json')['arms']
    stock=read(B/'stage4b_zone_isolation_results.json')['stock']['physics_p2_1792']['problems']
    historical=read(T5)['live_generation_arms']['hv2_201_matrices_only']
    tables={'stock':stock,'c1':old['hv1_70mat_raw']['physics_p2_1792']['problems'],
            'c2':old['hv2_70mat_only']['physics_p2_1792']['problems'],
            'inner':historical['physics_p2_1792']['problems']}
    out={}
    for name,tbl in tables.items():
        z={}
        for row in tbl:
            i=row['id']; key=i[:6]
            a,b,v=row['avail'],row['req'],row['verdict']
            if a is None or b is None:
                # Independent inspection of the two Test-2 LaTeX tails.
                a,b,v={('c1','p2c-03'):(146,160,'NO'),('c2','p2c-01'):(89,60,'YES')}[name,key]
            ok=bool(row['ended'] and (a,b,v)==(row['truth_avail'],row['truth_req'],row['truth_verdict']))
            z[i]=dict(exact=ok,wrong_sign_signature=bool(row['sub_err']),reported=[a,b,v],
                 expected=[row['truth_avail'],row['truth_req'],row['truth_verdict']])
        assert len(z)==16
        out[name]=z
    return out

def physics(g):
    truth=outcome_groups()
    results={}
    twins={e['config']['id']:e['config']['parent'] for e in read(P/'p2_remote_bundle.json')['panel']
           if e['config']['tier']=='B'}
    for key,records in g['p2'].items():
        success={i:v['exact'] for i,v in truth[key].items()}
        fields=['cancellation','interaction','opposite','control_cos','active_control_ratio']
        table={metric:compare({i:v[metric] for i,v in records.items()},success) for metric in fields}
        if key!='stock':
            table['base_motion']=compare({i:v['level_displacement'] for i,v in records.items()},success)
            for metric in ['cancellation','interaction','d','control','offset','opposite']:
                table['mixed_'+metric]=compare({i:v['mixed'][metric] for i,v in records.items()},success)
        table['by_site']={str(l+13):compare({i:v['layer']['cancellation'][l] for i,v in records.items()},success) for l in range(12)}
        assert records.keys()==success.keys()
        table['outcomes']=truth[key]
        table['noun_pairs']={b:dict(parent=a,parent_ok=success[a],mate_ok=success[b],
            parent_cancellation=records[a]['cancellation'],mate_cancellation=records[b]['cancellation'])
            for b,a in twins.items()}
        table['gained']=[i for i in success if success[i] and not truth['stock'][i]['exact']]
        table['lost']=[i for i in success if not success[i] and truth['stock'][i]['exact']]
        table['nominally_wrong_sign']=[i for i in success if truth[key][i]['wrong_sign_signature']]
        table['matters_on_flip']={k:sum((records[i][k]<g['p2']['stock'][i][k])==success[i] for i in table['gained']+table['lost'])
                                  for k in ['cancellation','interaction','opposite']}
        results[key]=table
    return results

def d1():
    docs={m:{v['id']:v['behavioral'] for v in read(P/('results/result_'+m+'.json'))['problems']} for m in ('stock','d1')}
    xx={}
    for m in docs:
        with np.load(P/('results/tensors_'+m+'.npz'),allow_pickle=False) as f:
            xx[m]={k:f[k].astype(float) for k in f.files if k.startswith(('rd_','rq_'))}
    out={}
    for i in docs['stock']:
        row={}
        for m in docs:
            t=docs[m][i]
            base=t['base']
            inc=t['plus_d']['truth_avail']-base['truth_avail']
            assert inc==base['truth_avail']-t['plus_Q']['truth_avail']>0
            slopes={k:(q['avail']-base['avail'])/inc if q['ended'] and base['ended']
                    and None not in (q['avail'],base['avail']) else None
                    for k,q in t.items() if k!='base'}
            row[m]=dict(exact=[a for a,q in t.items() if q['exact']],slopes=slopes,increment=inc,
                        values={a:[q['avail'],q['req'],q['ended']] for a,q in t.items()})
        for site in ('pf','sc'):
            for field in ('rd','rq'):
                k=field+'_'+site+'__'+i
                a,b=xx['stock'][k],xx['d1'][k]
                row[site+'_'+field]=dict(pre16_max_per_J=float(abs(a[:16]-b[:16]).max()),
                    mixed_by_layer=(inc*np.linalg.norm(a-b,axis=1)).tolist(),
                    mixed_over_stock=float(np.linalg.norm((a-b)[16:25])/np.linalg.norm(a[16:25])))
        out[i]=row
    return out

def ledger_queue(g):
    arm=read(T5)['live_generation_arms']['hv2_201_matrices_only']
    panel={r['id']:r for r in read(A/'step3b_stock_48.json')['records'] if r['half']==1}
    old={k:r['scores'] for k,r in panel.items()}
    new={r['id']:r for r in arm['symbolic_unseen_half1']['per_case_24']}
    vals={r['scenario_id']:r for r in arm['conditional_30']['per_case_30'] if r['variant']=='active_operand_switch'}
    def classify(key,z):
        a,b=[z[key+s] for s in 'yn']
        if not a['ended'] or not b['ended']:return 'not_ended'
        names=sorted(n.lower() for n in panel[key+'y']['names'])
        orders=[[n.lower() for n in (q['got_ord'] or [])] for q in [a,b]]
        if not all(sorted(o)==names for o in orders):return 'invalid_order'
        if a['task_exact'] and b['task_exact']:return 'both_exact'
        if a['op_ok'] and b['op_ok']:return 'order_ok_use_failed'
        if orders[0]!=orders[1]:return 'different_order'
        return 'same_wrong_order'
    labels={k:{m:classify(k,z) for m,z in [('stock',old),('inner',new)]}
            for k in g['shifts']['stock']['query']['queue/position']}
    out={}
    for field,series in g['shifts']['inner'].items():
        aq=series['ledger/active_operand_switch'];rq=series['ledger/rival_operand_switch']
        shape={k:dict(ended=vals[k]['ended'],exact=vals[k]['exact_quantity_ok'] if vals[k]['ended'] else None,
                   signed_error=vals[k]['numeric_error'] if vals[k]['ended'] else None,base_motion=v['base_motion'],
                   active_C=v['mixed'],rival_C=rq[k]['mixed'],active_R=v['response'],rival_R=rq[k]['response'],
                   ratio_C=v['mixed']/rq[k]['mixed'],ratio_R=v['response']/rq[k]['response']) for k,v in aq.items()}
        out[field]=dict(ledger=shape,queue={k:dict(**labels[k],**v) for k,v in series['queue/position'].items()})
    return out

def fisher():
    doc=read(T6)
    result={}
    for name,a in doc['live_generation_arms'].items():
        t=doc['training_arms'][name]
        assert t['core70_bf16_sha256']==a['verified_memfd_core70_bf16_sha256']
        sym=a['symbolic_unseen_half1']['per_case_24']
        s={k['id']:k for k in sym}
        pp=[i[:-1] for i in s if i.endswith('y')]
        panel=a['physics_p2_dollar_safe_audit']
        ledger=a['conditional_30']['per_case_30']
        result[name]=dict(digest=t['core70_bf16_sha256'],modified=t.get('matrices_modified_of_69'),
            phys_kept=panel['kept_ids'],phys_new=panel['new_ids'],phys_lost=panel['lost_ids'],
            ledger_full=sum(v['full_exact'] for v in ledger),
            queue_exact=sum(v['task_exact'] for v in sym),
            queue_both=[i for i in pp if s[i+'y']['task_exact'] and s[i+'n']['task_exact']],
            arithmetic=a['dna_and_arith']['arith3d_transitions_vs_stock'])
    return result

def main():
    paths=[Path(__file__),H/'geometry.json',H/'effects.json',H/'readout-plan.md',H/'calibration.json',
           J/'carbon_test2_full70_rescue_and_composition.json',T5,T6,P/'p2_remote_bundle.json',
           B/'stage4b_zone_isolation_results.json',A/'step3b_stock_48.json',
           *[P/('results/'+prefix+m+suffix) for m in ('stock','d1') for prefix,suffix in [('result_','.json'),('tensors_','.npz')]],
           *[N/sub/(d+suffix) for d in FAMILIES for sub,suffix in [('analysis','-cases.json'),('evaluation','-exchange.json')]]]
    with study('compare',paths):
        g=read(H/'geometry.json')
        out=dict(exchange=exchange(g),physics=physics(g),d1=d1(),conditional=ledger_queue(g),test6=fisher())
        save(H/'result.json',out)

if __name__=='__main__':main()
