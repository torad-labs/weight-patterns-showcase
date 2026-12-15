"""Join the task labels only after forecasts. All counts are exact, no pooling as trials."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import HERE, USES, read, stage, save

def paired(x):
    return x[::2]-x[1::2]

def counts(x,y):
    return dict(single=int(sum(y*x>0)),pair=int(sum(y[::2]*paired(x)>0)),
                ties=[int(sum(x==0)),int(sum(paired(x)==0))])

def evaluate(f):
    rows=read(HERE/'panel'/(f+'.json'))
    base=HERE/'native'/f
    def vec(k):
        return 1-2*np.array([v['truth'][k] for v in rows.values()])
    target=vec('row')
    assert np.array_equal(target[::2],-target[1::2])
    # Reference coefficients for every head at both native instants.
    def load(q):
        with np.load(q,allow_pickle=False) as z:return dict(z)
    data=[load(base/'joined'/(k+'.npz')) for k in rows]
    whole={k:np.stack([z[k] for z in data]) for k in data[0]}
    keys={}
    for s in USES:
        key=f'k{s}_rules'
        isolated=np.stack([load(base/'split'/('rule'+k[2:4]+'.npz'))[key] for k in rows])
        keys[s]=dict(relative=float(np.linalg.norm(isolated-whole[key])/np.linalg.norm(whole[key])),
                     maximum=float(abs(isolated-whole[key]).max()))
    result={'rule_key_difference':keys}
    details={}
    for part in ['split','joined']:
        pred=load(HERE/'predictions'/f/(part+'.npz'))
        out={}
        for group in USES.values():
            for a,b in zip(group,group[1:]):
                for e in ['cue','end']:
                    label=f'{a}_{e}_'
                    def measure(l,role):
                        m=whole[f'a{l}_{e}_{role}']
                        return whole[f'l{l}_{e}_{role}'],m[:,:,0]-m[:,:,1],m.sum(-1)
                    x=pred[label+'path']
                    sel=pred[label+'selection']
                    l,m,tot=measure(b,'rules')
                    g=x.sum((1,2))
                    actual=l.sum(1)
                    natural=m.sum(1)
                    sg=sel.sum(1)
                    r={k[len(label):]:counts(t.sum((1,2)),target) for k,t in pred.items()
                       if k.startswith(label) and t.ndim==3}
                    r.update(receiver=b,selection=counts(sg,vec('fact')),read=counts(actual,target),
                             mass=counts(natural,target),mean_mass=float(tot.mean()),
                             pair_agree=int(sum(paired(actual)*paired(g)>0)),
                             single_agree=int(sum(actual*g>0)),
                             mass_pair_agree=int(sum(paired(natural)*paired(g)>0)),
                             split_by_assignment=[int(sum((paired(g)*target[::2]>0)[[int(t[1])==i for t in list(rows)[::2]]])) for i in [0,1]])
                    out[label[:-1]]=r
                    details[part+'_'+label+'actual']=actual
                    details[part+'_'+label+'mass']=natural
                    details[part+'_'+label+'gap']=g
                    details[part+'_'+label+'prior']=measure(a,'rules')[0].sum(1)
        result[part]=out
    dest=HERE/'analysis'
    dest.mkdir(exist_ok=True)
    save(dest/(f+'.json'),result)
    with (dest/(f+'.npz')).open('xb') as h:np.savez(h,**details)
    print(f,result['rule_key_difference'],result['split']['19_cue'])

if __name__=='__main__':
    with stage(sys.argv[1]):
        for f in sys.argv[2:]:evaluate(f)
