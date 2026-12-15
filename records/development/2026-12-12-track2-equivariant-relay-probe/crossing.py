"""Read the existing full factorial as four-corner tables, without grades."""
from pathlib import Path
import sys
from itertools import product
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import H,N,FAMILIES,study,read,save

AXES = (2,)*5  # fact order i, binding u, rule order o, rule map v, request j
KEYS = [''.join(x) for x in product('01',repeat=5)]
MASKS = {'pro':[0,1,4], 'anti':[5,6,7], 'both':[0,1,4,5,6,7]}

def contrasts(g):
    # Coordinate change: feature 0 minus feature 1, regardless of printed order.
    h=g*np.array([1,-1])[None,None,:,None,None]
    cue=(h[...,0]-h[...,1])/2
    common=(h[...,0]+h[...,1])/2
    aligned=cue*np.array([1,-1])[None,:,None,None]
    binding=(cue[:,0]-cue[:,1])/2
    order=(cue[0]-cue[1])/2
    return dict(binding=binding,order=order,cue=aligned,common=common,
                four_margins=(aligned>np.abs(common)).all(axis=1))

def profile(g):
    z=contrasts(g)
    b,w=z['binding'],z['order']
    return dict(binding_positive=int(np.sum(b>0)),cue_positive=int(np.sum(z['cue']>0)),
                both_positive=int(np.sum(z['cue']>np.abs(z['common']))),
                all_four=int(z['four_margins'].sum()),
                binding_rms=float(np.mean(b*b)**.5),order_rms=float(np.mean(w*w)**.5),
                binding_mean=float(b.mean()),**{k:v.tolist() for k,v in z.items()})

def agreement(a,b):
    u,v=contrasts(a),contrasts(b)
    def match(x,y):
        return dict(n=x.size,same=int((x*y>0).sum()),ties=int(((x==0)|(y==0)).sum()))
    return dict(row=match(a,b),cue=match(u['cue'],v['cue']),binding=match(u['binding'],v['binding']))

def family(dom,gaps):
    native=read(N/'evaluation'/(dom+'-exchange.json'))
    assert list(read(N/'panel'/(dom+'.json')))==KEYS
    def arm(name):
        def row(r):return r['original'] if name=='base' else r['branches'][name]
        return np.asarray([sum(row(native[k])['gap']) for k in KEYS]).reshape(AXES)
    ref=arm('base')
    profiles={'base':profile(ref)}
    changes={};check={};forecasts={}
    def gap(tag):return np.asarray([gaps[tag][dom+'/'+k] for k in KEYS]).reshape(AXES)
    for tag in ('c1_19_24','c2_19_24'):
        changes[tag]=profile(gap(tag)-gap('base'))
    for name in (*MASKS,'self'):
        y=arm(name)
        delta=y-ref
        sim=gap('exchange_'+name)-gap('base')
        profiles[name]=profile(y)
        changes[name]=profile(delta)
        check[name]=agreement(delta,sim)
        if name=='self':
            assert not np.any(delta) and not np.any(sim)
    for part in ('joined','split'):
        with np.load(N/'predictions'/dom/(part+'.npz'),allow_pickle=False) as src:
            path=src['19_end_path'].astype(float)
        raw=path.sum((1,2)).reshape(AXES)
        forecasts[part]=dict(profile=profile(raw),base=agreement(ref,raw),effects={})
        for name,mask in MASKS.items():
            # Exchange removes the indicated signed pressure. No scale fit.
            pred=-path[:,mask,:].sum((1,2)).reshape(AXES)
            forecasts[part]['effects'][name]=dict(profile=profile(pred),compare=agreement(arm(name)-ref,pred))
    return dict(profiles=profiles,changes=changes,replay=check,forecasts=forecasts)

if __name__=='__main__':
    paths=[Path(__file__),H/'test_cross.py',H/'Cross.lean',H/'cross-checked.txt',
           H/'crossing-plan.md',H/'geometry.json',N/'puzzles.py',N/'forecast.py',N/'pressure.py']
    for dom in FAMILIES:
        paths.extend([N/'evaluation'/(dom+'-exchange.json'),N/'panel'/(dom+'.json'),
                      *[N/'predictions'/dom/(part+'.npz') for part in ('joined','split')]])
    with study('crossing',paths):
        gaps=read(H/'geometry.json')['action_gap']
        save(H/'crossing.json',{dom:family(dom,gaps) for dom in FAMILIES})
