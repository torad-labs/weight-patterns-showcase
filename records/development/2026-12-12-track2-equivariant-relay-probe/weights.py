"""Weight battery for the exact O blocks used as isolated senders. No new update."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import H,Pack,study,save,read,ARCH
import numpy as np

def norms(X):
    r,c=(np.linalg.norm(X,axis=i) for i in (1,0))
    return dict(row=r.tolist(),column=c.tolist(),dead=[int((x==0).sum()) for x in (r,c)],
        distinct_row_norms=len(np.unique(r)),frobenius=float(np.linalg.norm(X)))

def angles(a,b):
    s=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    return [float(v/w) if w else None for v,w in zip(np.sum(a*b,axis=1),s)]

def spectrum(x):
    u=np.linalg.svd(x,compute_uv=False)
    if u[0]==0:return dict(values=u.tolist(),participation=0,first=0,first16=0)
    e=u**2/(u@u)
    return dict(values=u.tolist(),participation=float(1/(e@e)),first=float(e[0]),first16=float(e[:16].sum()))

def main():
    with study('weights',[Path(__file__),H/'graph.py',H/'declaration.json']) as ev:
        models=[Pack(x) for x in ['stock','harmony_v1','harmony_v2']]
        out={}
        for l in [13,14,15,16,19]:
            with ev.span('research.invocation',attributes={'phase_name':'sender_battery','layer':l}):
                head=read(ARCH)['layers'][l]
                a,b,c=[m.w(l,'attn_output') for m in models]
                assert a.shape==b.shape==c.shape==(models[0].width,head['q_width'])
                x,y=b-a,c-a
                t={tag:dict(norms=norms(m),by_head=[spectrum(w) for w in np.split(m,head['heads'],axis=1)])
                    for tag,m in [('stock',a),('c1',b),('c2',c),('change1',x),('change2',y)]}
                t['matched_rows']={'c1':angles(a,b),'c2':angles(a,c),'edits':angles(x,y)}
                t['change_head_cosines']=angles(x.T.reshape(head['heads'],-1),y.T.reshape(head['heads'],-1))
                out[str(l)]=t
        save(H/'weights-read.json',out)
if __name__=='__main__':main()
