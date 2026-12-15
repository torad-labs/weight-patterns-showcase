"""Paired reports. Unit of comparison is a named event on one specific history."""
from pathlib import Path
import sys,collections
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,stage,read,save

def summarize(old,new,target,other):
    x,y,a,b=map(np.asarray,(old,new,target,other))
    loc=lambda z:np.where(z)[0].tolist()
    return dict(before=int((x==a).sum()),after=int((y==a).sum()),
        gain=loc((x!=a)&(y==a)),loss=loc((x==a)&(y!=a)),other=loc((y!=a)&(y!=b)),
        changes=loc(x!=y),before_other=loc((x!=a)&(x!=b)))

def paired(src):
    return {s+'-'+t:{k:src[s][k]-src[t][k] for k in src[s] if k in src[t]}
            for s,t in [('d','f'),('c','f'),('d','c')]}

def describe(v):
    x=np.asarray(v,dtype=float)
    return dict(n=len(x),mean=float(x.mean()),positive=int((x>0).sum()),negative=int((x<0).sum()),
                minimum=float(x.min()),maximum=float(x.max()))

def compare(meta,q,labels):
    margin=np.array([v['margin'] for v in q]);winner=np.array([v['first'] for v in q])
    a=np.array([u['a'] for u in meta]);b=np.array([u['b'] for u in meta])
    def col(label):return margin[:,labels.index(str(label))]
    diff=col(63)-col(0)
    fields={key:describe([r[key][63]-r[key][0] for r in q]) for key in ['mid','late']}
    groups={}
    for k in q[0]['toggles']:
        groups[k]={op:describe([r['toggles'][k][op] for r in q]) for op in ('insert','present','mean')}
    # Relative to the corresponding off-path for the residual and bank crossings.
    route={}
    for k in labels[66:]:
        off=62 if k.startswith('62.') else 0
        route[k]=describe(col(k)-col(off))
    return dict(names=[u['name'] for u in meta],before=describe(col(0)),after=describe(col(63)),
                delta=describe(diff),individual=diff.tolist(),first=summarize(winner[:,0],winner[:,63],a,b),
                toggles=groups,O24_in=describe(col('add24')-col(0)),O24_on=describe(col(63)-col('drop24')),
                paths=route,projection_change=fields,
                X20_shift=describe([r['rel20'][3] for r in q]),end_shift=describe([r['rel34'][63] for r in q]))

def run(key):
    meta=read(H/(key+'-events.json'))['events'];a=read(H/'archive.json')
    z=read(H/(key+'-audit.json'));labels=z['labels']
    out={}
    for t,rows in z['rows'].items():
        events=collections.defaultdict(list)
        for i,e in enumerate(meta):
            name=e['event'];events[name].append(i)
            groups=a['sets'][t]
            for group in ['physics_loss','physics_gain','climb_add','flagged_losses','index_gain','index_loss']:
                if e['name'] in groups[group]:events[name+'@'+group].append(i)
        figures={k:compare([meta[i] for i in indices],[rows[i] for i in indices],labels) for k,indices in events.items()}
        result=dict(groups=figures)
        if key=='fixed':
            roles={}
            for prefix in ('numeric','symbolic'):
                def contrasts(w):
                    byrole={}
                    for role in 'dfc':
                        byrole[role]={meta[i]['name']:float(w(rows[i])) for i in events[prefix+'.'+role]}
                    return paired(byrole)
                roles[prefix]=dict(change=contrasts(lambda y:y['change']),
                      earlyO_insert=contrasts(lambda y:y['toggles']['1']['insert']),
                      earlyO_present=contrasts(lambda y:y['toggles']['1']['present']))
            result['paired']=roles
        out[t]=result
        print(t,'groups',len(figures),'events',len(rows))
    save(H/(key+'-comparisons.json'),out)
if __name__=='__main__':
    key=sys.argv[1]
    with stage('tables-'+key,[Path(__file__),H/'test_report.py',H/'archive.json',
            H/(key+'-events.json'),H/(key+'-audit.json')]):run(key)
