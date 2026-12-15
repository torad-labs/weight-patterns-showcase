"""Post-hoc dissection at fixed rule keys, original dimensionality."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import HERE, read, save, stage, Pack
from pressure import unrotate

@lru_cache(None)
def get(part,key):
    with np.load(HERE/'native'/('request-'+part)/(key+'.npz'),allow_pickle=False) as h:
        return {k:h[k] for k in ('values','attention','keys') if k in h}

def analyze(p,domain):
    book=read(HERE/'panel/request.json')
    rows={k:v for k,v in book['cases'].items() if v['domain']==domain}
    keys=list(rows)
    def cases(part):
        return [get(part,c['source'] if part=='split' else k) for k,c in rows.items()]
    data={q:cases(q) for q in ('split','joined')}
    y=1-2*np.array([v['truth']['row'] for v in rows.values()])
    asked=np.array([v['truth']['fact']%2 for v in rows.values()])
    idx=np.arange(len(rows))
    # Both menu bits flip: binding switches; physical action text stays put.
    partner=np.array([keys.index(domain+''.join(str(1-int(x)) for x in c['menu'][-2:])+'-'+c['source'])
                      for c in rows.values()])
    def action(c):
        pos=book['menus'][c['menu']]['rules']
        return pos,[c['ids'][i] for i in pos],len(c['ids'])
    exact=np.array([action(c)==action(rows[keys[j]]) for c,j in zip(rows.values(),partner)])
    assert np.array_equal(y,-y[partner])
    n=p.heads
    factors=p.fetch('rope_freqs')
    d=2*len(factors)
    base=float(p.gg.fields['gemma4.rope.freq_base'].contents())
    omega=base**(-np.arange(d//2)*2/d)/factors
    pos=np.array([len(c['ids'])-1 for c in rows.values()])
    K=np.stack([v['keys'] for v in data['joined']])
    k=unrotate(K,pos[:,None,None]*omega)
    O=p.w(19,'attn_output')*p.w(19,'post_attention_norm')[:,None]
    Q=p.w(24,'attn_q')*p.w(24,'attn_norm')*np.tile(p.w(24,'attn_q_norm'),n)[:,None]
    # Sum over receivers before applying to the sender. Each entry below
    # is the transport per unit difference of allocation on two facts.
    demand=(k[:,0]-k[:,1])@Q.reshape(n,d,-1).sum(0)
    coeff=(demand@O).reshape(len(rows),n,d)
    out={};paths={}
    for vname,inputs in data.items():
        V=np.stack([x['values'] for x in inputs])
        B=np.einsum('nhd,nfd->nhf',coeff,V[:,:2]-V[:,2:])
        for aname,reads in data.items():
            A=np.stack([x['attention'] for x in reads])
            s=A[:,:,:2]-A[:,:,2:]
            g=(s*B).sum(1)
            name=aname+'_'+vname
            paths[name]=g
            if aname==vname:
                old=read(HERE/'predictions'/('request-'+aname+'.json'))
                orig=np.array([[f['gap'] for f in old[k]['fields']] for k in rows])
                assert np.array_equal(np.sign(orig.sum(1)),np.sign(g.sum(1)))
                out['max_roundoff_'+name]=float(abs(g-orig).max())
            def score(x):
                good=x.sum(1)*y>0
                r=x[idx,asked]*y
                u=x[idx,1-asked]*y
                return dict(correct=int(sum(good)),both_rebound=int(sum(exact&good&good[partner])//2),
                            requested_right=int(sum(r>0)),rival_overrides=int(sum((r>0)&~good)),
                            requested_dominates=int(sum(abs(r)>abs(u))))
            out[name]=dict(original=score(g),pooled=score((s.mean(1,keepdims=True)*B).sum(1)),
                           sender_rotations=[score((np.roll(s,i,axis=1)*B).sum(1))['correct'] for i in range(n)])
    out['matched_action_pairs']=int(exact.sum()//2)
    out['all_pair_records']={key:{k:v[i].tolist() for k,v in paths.items()} for i,key in enumerate(keys)}
    return out

if __name__=='__main__':
    with stage('factors'):
        p=Pack('stock')
        data={d:analyze(p,d) for d in ('scale','translate')}
        save(HERE/'analysis/factors.json',data)
        for d,z in data.items():
            for k,v in z.items():
                if k!='all_pair_records':print(d,k,v)
