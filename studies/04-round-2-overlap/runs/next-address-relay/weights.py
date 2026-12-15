"""All adjacent same-bank head pairs, no input or behavior used."""
import sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import HERE, USES, Pack, save, stage
import numpy as np

def audit(x):
    y = x.reshape(len(x),-1)
    rn,cn=(np.linalg.norm(y,axis=k) for k in (1,0))
    return dict(shape=x.shape,frobenius=float(np.linalg.norm(x)),rows=rn.tolist(),
                cols=cn.tolist(),zero=[int((a==0).sum()) for a in (rn,cn)],
                distinct_row_norms=len(np.unique(rn)))

def spectrum(x,H):
    s=np.linalg.svd(x,compute_uv=False)
    p=s**2/(s@s)
    return dict(s=s.tolist(),energy_rank=float(np.exp(-p[p>0]@np.log(p[p>0]))),
                top1=float(p[0]),top_2H=float(sum(p[:2*H])))

def unit_rows(w):
    return w/np.linalg.norm(w,axis=-1,keepdims=True)

def cosine(a,b):
    return np.einsum('ij,ij->i',unit_rows(a),unit_rows(b))

def scan(p):
    started=time.monotonic()
    H=p.heads
    ff=p.fetch('rope_freqs')
    info=dict(uses=USES,rope_factors=ff.tolist(),heads=H,norms={},banks={},routes=[])
    def matrix(l,n):
        x=p.w(l,n)
        info['norms'][f'{l}.{n}']=audit(x)
        return x
    for s,group in USES.items():
        k,v=[matrix(s,'attn_'+j) for j in ('k','v')]
        kg=matrix(s,'attn_k_norm')
        d=k.shape[0]
        cross=k*kg[:,None]@v.T
        # No assumption of tied K and V. Compare all same-input rows.
        ix=np.arange(d)
        gram=unit_rows(k)@unit_rows(v).T
        factors=ff if d==2*len(ff) else np.ones(d//2)
        slow=np.tile(factors>1,2)
        bank=dict(spectra={n:spectrum(x,H) for n,x in [('K',k),('V',v),('KV',cross)]},
                  paired=np.diag(gram).tolist(),nearest_index=np.abs(gram).argmax(1).tolist(),
                  nearest=gram[ix,np.abs(gram).argmax(1)].tolist(),slow_rows=int(sum(slow)))
        info['banks'][s]=bank
        for a,b in zip(group,group[1:]):
            o=matrix(a,'attn_output')
            q=matrix(b,'attn_q')
            g=matrix(a,'post_attention_norm')*matrix(b,'attn_norm')
            qg=matrix(b,'attn_q_norm')
            assert o.shape==q.T.shape==(p.width,H*d)
            z=((q*g)@o).reshape(H,d,H,d).transpose(2,0,1,3)*qg[:,None]
            row=dict(source=a,receiver=b,bank=s,q_gain=np.unique(qg).tolist(),
                     strength=np.linalg.norm(z,axis=(-2,-1)).tolist(),
                     gain_abs=np.abs(g).tolist(),
                     q_against_output=cosine(q,o.T).reshape(H,d).tolist())
            masks={'all':np.ones(d,bool)}
            if slow.any() and not slow.all(): masks.update(slow=slow,normal=~slow)
            for name,mask in masks.items():
                a1=z[:,:,mask,:]; b1=cross[mask]
                den=np.linalg.norm(a1,axis=(-2,-1))*np.linalg.norm(b1)
                row[name]=(np.einsum('ijab,ab->ij',a1,b1)/den).tolist()
                row[name+'_reverse']=(np.einsum('ijab,ab->ij',a1,b1[:,::-1])/den).tolist()
            info['routes'].append(row)
            del z,a1
    info['elapsed']=time.monotonic()-started
    return info

if __name__=='__main__':
    with stage('weight') as ev:
        info=scan(Pack('stock'))
        save(HERE/'route-weights-read.json',info)
        ev.metric('ordered_layer_pairs',len(info['routes']))
        print(info['uses'],np.unique(info['rope_factors'],return_counts=True))
        for t in info['routes']:
            x=np.array(t['all'])
            print(t['source'],t['receiver'],*(round(a,5) for a in (x.min(),x.mean(),x.max())),
                  list(map(int,np.unravel_index(x.argmax(),x.shape))),flush=True)
