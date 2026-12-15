"""External truth join, identity controls and all paired tests for the request panel."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import HERE, read, stage, save
from interpret import count

def mate(key,n):
    z=list(key)
    z[n]=str(1-int(z[n]))
    return ''.join(z)

def audit(book):
    cache={}
    def get(part,k):
        key=(part,k)
        if key not in cache:
            with np.load(HERE/'native'/('request-'+part)/(k+'.npz'),allow_pickle=False) as h:
                cache[key]=dict(h)
        return cache[key]
    check=Counter()
    for part,name in [('split','sources'),('joined','cases')]:
        for k in book[name]:
            z=get(part,k)
            for n in [-1,-2]:
                if k[n]=='1':continue
                other=get(part,mate(k,n))
                for q in ('addresses','values'):
                    assert np.array_equal(z[q],other[q]),(part,k,q)
                check[part+str(n)]+=1
            if part=='joined':
                m=get('split',book['cases'][k]['menu'])
                assert np.array_equal(z['keys'],m['keys'])
                check['rule_keys']+=1
    return dict(check),{k:get('joined',k) for k in book['cases']}

def summarize(book,d,native,preds,grades):
    records={k:c for k,c in book['cases'].items() if c['domain']==d}
    observed=read(HERE/'evaluation/request.json')
    keys=list(records)
    y=np.array([1-2*r['truth']['row'] for r in records.values()])
    def pair(x,idx):
        a=np.array([i for i,k in enumerate(keys) if k[idx]=='0'])
        b=np.array([keys.index(mate(keys[i],idx)) for i in a])
        assert np.array_equal(y[a],-y[b])
        return dict(toward=count((x[a]-x[b])*y[a]>0),both=count((x[a]*y[a]>0)&(x[b]*y[b]>0)),
                    wrong_way=count((x[a]-x[b])*y[a]<0),n=len(a))
    def tab(x):
        return dict(correct=count(x*y>0),ties=count(x==0),garment=pair(x,-1),person=pair(x,-2),
                    by_rule_context={m:count((x*y>0)&np.array([c['menu']==m for c in records.values()]))
                                     for m in sorted(set(c['menu'] for c in records.values()))})
    outcome=[]
    for k,c in records.items():
        t=c['truth']
        g=grades[d][observed[k]['text']]
        outcome.append('correct' if g==t['answer'] else 'alternative' if g==t['alternative'] else
                       'unresolved' if g is None else 'other')
    execution=y*np.array([1 if s=='correct' else -1 if s=='alternative' else 0 for s in outcome])
    actual=np.array([native[k]['later'].sum() for k in keys])
    prior=np.array([native[k]['sender'].sum() for k in keys])
    mass=np.array([native[k]['mass'].sum() for k in keys])
    res=dict(n=len(y),execution=tab(execution),fields=dict(Counter(outcome)),sender=tab(prior),later=tab(actual),mass=tab(mass))
    details={k:dict(truth=c['truth'],response=observed[k]['text'],status=outcome[i],sender=float(y[i]*prior[i]),
                    later=float(y[i]*actual[i]),mass=float(y[i]*mass[i])) for i,(k,c) in enumerate(records.items())}
    for part,p in preds.items():
        x=np.array([p[k]['pressure'] for k in keys])
        fs=np.array([[a['gap'] for a in p[k]['fields']] for k in keys])
        chosen=np.array([c['truth']['fact'] for c in records.values()])
        required=chosen%2
        ix=np.arange(len(x))
        relevant=fs[ix,required]
        competitor=fs[ix,1-required]
        alloc=np.array([p[k]['allocation'] for k in keys])
        r=tab(x)
        r.update(reversed=tab(np.array([p[k]['reverse'] for k in keys])),
                 first=tab(fs[:,0]),second=tab(fs[:,1]),requested=tab(relevant),rival=tab(competitor),
                 stronger=count(abs(relevant)>abs(competitor)),strongest_slot=count(alloc.argmax(1)==chosen),
                 later_agree=count(x*actual>0),execution_agree=count(x*execution>0),
                 on_behavior={u:count((np.array(outcome)==u)&(x*y>0)) for u in set(outcome)})
        res[part]=r
        for i,k in enumerate(keys):
            details[k][part]=dict(total=float(x[i]*y[i]),requested=float(relevant[i]*y[i]),
                                  rival=float(competitor[i]*y[i]))
    save(HERE/'analysis'/(d+'-cases.json'),details)
    return res

if __name__=='__main__':
    with stage(sys.argv[1]) as ev:
        book=read(HERE/'panel/request.json')
        checks,native=audit(book)
        preds={t:read(HERE/'predictions'/('request-'+t+'.json')) for t in ('split','joined')}
        g=read(HERE/'evaluation/request-grades.json')
        res={t:summarize(book,t,native,preds,g) for t in ['scale','translate']}
        save(HERE/'analysis/request.json',dict(checks=checks,tasks=res))
        for t,z in res.items():
            print(t,z['fields'],z['split']['correct'],z['joined']['correct'],z['later']['correct'])
            ev.metric(t+'_n',z['n'])
