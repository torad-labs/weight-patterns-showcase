"""Pool by the experimental units, not by favorable arms or sites. No fitting."""
from pathlib import Path
import sys
from itertools import combinations
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import H,N,P,FAMILIES,read,study,save
from crossing import KEYS,AXES,MASKS

def concordance(actual,predictor):
    i,j=np.array(list(combinations(range(8),2))).T
    a,b=map(lambda v:np.abs(v).ravel(),(actual,predictor))
    xy=(a[i]-a[j])*(b[i]-b[j])
    def count(t):return float((t>0).sum()+0.5*(t==0).sum())
    return dict(of28=count(xy),ties=int(sum(xy==0)),
        by_flip_of4={name:count(xy[(i^j)==bit]) for name,bit in
                     [('fact_order',4),('rule_order',2),('action_map',1)]})

def specificity(dom,study_data):
    rec=read(N/'evaluation'/(dom+'-exchange.json'))
    grades=read(N/'analysis'/(dom+'-cases.json'))
    forecasts=study_data['forecasts']
    out={}
    with np.load(N/'predictions'/dom/'joined.npz',allow_pickle=False) as f:
        pressure=f['19_end_path'].astype(float)
    def rms(x):return np.sqrt(np.mean(np.square(np.reshape(x,AXES)),axis=(1,4)))
    for tag,heads in MASKS.items():
        b=np.asarray(study_data['changes'][tag]['binding'])
        ordered={part:np.asarray(x['effects'][tag]['profile']['binding'])
                 for part,x in forecasts.items()}
        ordered['point_pressure']=rms(pressure[:,heads,:].sum((1,2)))
        for field in ('mixture_change','write_change'):
            ordered[field]=rms([rec[k]['branches'][tag][field] for k in KEYS])
        correct=lambda q:int(q['status']=='correct')
        net=np.array([correct(grades[k][tag])-correct(grades[k]) for k in KEYS]).reshape(AXES).sum(axis=(1,4))
        out[tag]=dict(net_correct_per_table=net.tolist(),
            expected_sign_hits=int((b*(1 if tag=='anti' else -1)>0).sum()),
            concordance={k:concordance(b,p) for k,p in ordered.items()})
    return out

def edge_table(panel,effects):
    pairs=panel['pairs']
    group={x:[i for i,p in enumerate(pairs) if p[0]==x] for x in sorted(set(p[0] for p in pairs))}
    for x in ('request','fact_order','rule_order','binding','rule_map'):
        group['tables/'+x]=[i for i,p in enumerate(pairs) if p[0].endswith('/'+x)]
    result={}
    with np.load(H/'contrasts.npz',allow_pickle=False) as z:
        for tag in effects['summary']:
            if tag.startswith('exchange'):continue
            levels=effects['levels'][tag]
            data={p.split('__',1)[1]:z[p] for p in z.files if p.startswith(tag+'__')}
            result[tag]={}
            for k,ix in group.items():
                who=np.array([pairs[j][2:] for j in ix])
                def level(t):return np.linalg.norm(np.asarray(levels[t])[who])
                def mixed(t):return np.sqrt(np.sum(data[t][ix]))
                a,b=level('read'),level('direct')
                u,v=mixed('read'),mixed('direct')
                result[tag][k]=dict(pairs=len(ix),level=a/b,mixed=u/v,
                   read_retained=u/a,direct_retained=v/b,read_larger=int(np.sum(data['read'][ix]>data['direct'][ix])),
                   first=mixed('read_first')/mixed('direct_last'),last=mixed('read_last')/mixed('direct_first'),
                   interaction_over_direct=mixed('interaction')/v,carry_over_output=mixed('carry')/mixed('output'),
                   read_direct_cos=data['read_direct_dot'][ix].sum()/(u*v))
    return result

def calibration(panel):
    # Same archived prompt end, 12 sites, turn without gain. Keep native vs
    # smooth discrepancies distinct from within-replay model comparisons.
    names=[n for n in panel['names'] if n.startswith('p2/')]
    cases=read(P/'p2_remote_bundle.json')['panel']
    out={}
    with np.load(H/'readouts.npz',allow_pickle=False) as z, np.load(P/'results/tensors_stock.npz',allow_pickle=False) as f:
        for tag,src in [('plus_d','rd'),('plus_Q','rq')]:
            a=[];b=[];raw=[]
            for x in cases:
                key=x['config']['id']
                a.append(names.index('p2/'+key+'/base'));b.append(names.index('p2/'+key+'/'+tag))
                raw.append(f[src+'_pf__'+key][13:25]*10*x['config']['m'])
            raw=np.stack(raw)
            def turn(mode):
                x=z[mode+'_ffn_io'].astype(float)
                return x[b,:,:-1]-x[a,:,:-1]
            def rel(x):return np.linalg.norm(x)/np.linalg.norm(raw)
            ref=turn('stock')
            out[tag]=dict(stock_cpu_minus_native=rel(ref-raw),
                cpu_mixed_over_native_stock={m:rel(turn(m)-ref) for m in ['c1','c2','inner']},
                discrepancy_by_layer=np.sqrt(((ref-raw)**2).sum((0,2))/(raw**2).sum((0,2))).tolist())
    return out

def aggregate(x):
    out={}
    for arm,d in x.items():
        out[arm]={}
        for field in ('query','ffn'):
            rows=d[field]
            def pooled(name):
                key='response' if arm=='stock' else 'mixed'
                return np.linalg.norm([r[key] for k,q in rows.items() if k.endswith('/'+name) for r in q.values()])
            out[arm][field]={a+'_over_'+b:pooled(a)/pooled(b) for a,b in (
                 ('request','fact_order'),('plus_d','plus_H'),('plus_Q','plus_H'),
                 ('active_operand_switch','rival_operand_switch'))}
    return out

def main():
    paths=[Path(__file__),H/'crossing.py',H/'specificity.md',N/'exchange.py',P/'p2_remote_bundle.json',
           P/'results/tensors_stock.npz',P/'run_p2_remote.py',H/'contrasts.npz',H/'readouts.npz']
    for dom in FAMILIES:
        paths.extend([N/'evaluation'/(dom+'-exchange.json'),N/'analysis'/(dom+'-cases.json'),
                      N/'predictions'/dom/'joined.npz'])
    paths.extend(H/(k+'.json') for k in ['geometry','result','crossing','inputs','effects','calibration'])
    with study('tables',paths):
        p=read(H/'inputs.json')
        c=read(H/'crossing.json')
        e=read(H/'effects.json')
        d=e['levels']['D1_end']
        save(H/'tables.json',dict(order={k:specificity(k,v) for k,v in c.items()},
             routes=edge_table(p,e),whole_slices=aggregate(read(H/'geometry.json')['shifts']),
             physics=calibration(p),D1_read_over_direct=np.linalg.norm(d['read'])/np.linalg.norm(d['direct']),
             D1_read_larger=int(sum(a>b for a,b in zip(d['read'],d['direct'])))))
if __name__=='__main__':main()
