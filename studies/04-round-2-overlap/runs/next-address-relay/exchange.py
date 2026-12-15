"""Counterfactuals on just the last input of the CPU prefill. No changes to weights or bank."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import bridge, prefill, field, HERE, MODEL, LIB, ARCH, read, save, stage

GROUPS={'pro':[0,1,4],'anti':[5,6,7],'both':[0,1,4,5,6,7],'self':[]}
M='kqv_out-19'
Z='attn_post_norm-0'
U='Qcur_pos-19'
T='Qcur_pos-24'
K='Kcur_pos-14'
V='Vcur_normed-14'
W='attn_post_norm-19'
bridge.DIMS.update({M:bridge.DIMS[U],Z:ARCH['width']})
H=ARCH['layers'][19]['heads']

def weights(keys,q):
    logits=q.astype(float).reshape(H,-1)@keys.T
    e=np.exp(logits-logits.max(axis=1,keepdims=True))
    return logits,e/e.sum(1,keepdims=True)

def readout(keys,q,slots):
    l,p=weights(keys,q[-1])
    return dict(gap=(l[:,slots[0]]-l[:,slots[1]]).tolist(),mass=p[:,slots].tolist())

def err(a,b):
    return float(np.linalg.norm(a.astype(float)-b)/np.linalg.norm(b))

def one(ctx,m,c,orig,forecast,arms):
    pos=c['positions']
    raw,n=prefill(ctx,c['ids'],[Z,K,V,U,M,W,T],choose=True)
    k,v=[raw[name].astype(np.float16).astype(float) for name in (K,V)]
    facts=pos['facts']
    logits,prob=weights(k,raw[U][-1])
    full=prob@v
    delta=(prob[:,facts[0]]-prob[:,facts[1]])[:,None]*(v[facts[0]]-v[facts[1]])
    base=raw[M][-1].reshape(H,-1)
    first=readout(k,raw[T],pos['rules'])
    actual=field(ctx,m,n)
    row=dict(original=first,field=actual,match=actual==orig,
             original_gap_error=float(abs(forecast['l24_end_rules']-first['gap']).max()),
             original_mass_error=float(abs(forecast['a24_end_rules']-first['mass']).max()),
             mixture_error=err(full,base),branches={})
    assert np.array_equal(k[pos['rules']],forecast['k14_rules'])
    assert np.array_equal(v[facts],forecast['v14_facts'])
    assert np.array_equal(prob[:,facts],forecast['a19_end_facts'])
    for arm in arms:
        mask=GROUPS[arm]
        mix=raw[M].copy()
        if mask:
            mix[-1].reshape(H,-1)[mask]=(base[mask]-delta[mask]).astype('f')
        cur,n=prefill(ctx,c['ids'],[Z,K,V,U,M,W,T],choose=True,patch={M:mix})
        for t in (Z,K,V,U):
            assert np.array_equal(cur[t],raw[t]),t
        assert np.array_equal(cur[M],mix)
        assert np.array_equal(cur[T][:-1],raw[T][:-1])
        report=readout(k,cur[T],pos['rules'])
        report.update(field=field(ctx,m,n),mixture_change=err(mix[-1],raw[M][-1]),
                      write_change=err(cur[W][-1],raw[W][-1]),query_change=err(cur[T][-1],raw[T][-1]))
        row['branches'][arm]=report
        if arm=='self':
            assert np.array_equal(cur[T],raw[T]) and report['field']==actual
    return row

def family(ctx,m,f):
    rows=read(HERE/'panel'/(f+'.json'))
    orig=read(HERE/'evaluation'/(f+'.json'))
    out={}
    for index,(key,z) in enumerate(rows.items()):
        with np.load(HERE/'native'/f/'joined'/(key+'.npz'),allow_pickle=False) as fc:
            out[key]=one(ctx,m,z['inputs']['body'],orig[key],fc,GROUPS)
    save(HERE/'evaluation'/(f+'-exchange.json'),out)
    print(f,len(out),sum(v['match'] for v in out.values()),flush=True)

if __name__=='__main__':
    with stage(sys.argv[1]) as ev:
        api=bridge.API()
        m=api.checked(api.z.ru_load(bytes(MODEL),bytes(LIB)))
        try:
            ctx=bridge.Ctx(api,m)
            try:
                for f in sys.argv[2:]:
                    with ev.span('research.invocation',attributes={'phase_name':'exchange','family':f}):
                        family(ctx,m,f)
            finally:ctx.close()
        finally:api.z.ru_unload(m)
