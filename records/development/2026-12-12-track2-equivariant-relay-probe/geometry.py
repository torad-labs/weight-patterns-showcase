"""Label-free computations. Inputs contain only pair annotations, norm/Gram fields and endpoints."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import H,study,read,save,FAMILIES
import numpy as np

MODES=('stock','c1','c2','inner')
def length(u):return np.linalg.norm(u,axis=-1)
def cosine(a,b):return (a*b).sum(-1)/length(a)/length(b)
def ratios(a,b):
    return a/b

def fields(u):
    base=u['base'];d=u['plus_d']-base;q=u['plus_Q']-base;h=u['plus_H']-base
    m=u['minus_d']-base;c=u['both_zero']-base
    scale=np.sqrt(length(d)**2+length(q)**2)
    return dict(d=length(d),offset=length(q),control=length(h),joint=length(c),
        cancellation=ratios(length(c),scale),interaction=ratios(length(c-d-q),scale),
        oddness=ratios(length(d+m),np.sqrt(length(d)**2+length(m)**2)),
        opposite=cosine(d,q),control_cos=cosine(d,h),active_control_ratio=ratios(length(d),length(h)))

def main():
    with study('geometry',[Path(__file__),H/'inputs.json',H/'readouts.npz',H/'contrasts.npz',
               H/'effects.json',H/'readout-plan.md']) as ev:
        panel=read(H/'inputs.json')
        groups={}
        for j,(key,case,a,b) in enumerate(panel['pairs']):
            groups.setdefault(key,[]).append((case,j,a,b))
        P2=[k for k in panel['names'] if k.startswith('p2/')]
        cases=[k.split('/')[1] for k in P2 if k.endswith('/base')]
        pulse={};p2={};shifts={};single={}
        with np.load(H/'readouts.npz',allow_pickle=False) as z:
            raw=z['stock_ffn_io'].astype(float)
            def views(u):
                return {tag:u[[P2.index('p2/'+i+'/'+tag) for i in cases]] for tag in
                    ('base','plus_d','plus_Q','plus_H','minus_d','both_zero')}
            for m in MODES:
                X=z[m+'_ffn_io'].astype(float)
                v=views(X)
                vv=views(X-raw)
                f=fields({k:x.reshape(len(x),-1) for k,x in v.items()})
                layer=fields(v)
                single[m]=np.linalg.norm(vv['base'].reshape(len(cases),-1),axis=1).tolist()
                p2[m]={i:dict(**{k:float(a[j]) for k,a in f.items()},
                   level_displacement=single[m][j],layer={k:a[j].tolist() for k,a in layer.items()}) for j,i in enumerate(cases)}
                if m!='stock':
                    change=fields({k:x.reshape(len(x),-1) for k,x in vv.items()})
                    for j,i in enumerate(cases):p2[m][i]['mixed']={k:float(a[j]) for k,a in change.items()}
                shifts[m]={}
                for feature in ('attention','ffn','query','write','ffn_write'):
                    t={k:z[m+'_'+feature+'_'+k] for k in ('r','level','change','dd','along','step_dot')}
                    a,b=np.array([p[2:] for p in panel['pairs']]).T
                    np.testing.assert_allclose(t['dd'],t['change'][a]+t['change'][b]-2*t['step_dot'],rtol=1e-9,atol=1e-11)
                    base_r=z['stock_'+feature+'_r']
                    amp=lambda v:np.sqrt(v.sum(1))
                    A=amp(t['r']);B=amp(base_r)
                    stats=dict(response=A,reference=B,mixed=amp(t['dd']),base_motion=amp(t['change'])[a],
                       mate_motion=amp(t['change'])[b],cosine=ratios(t['along'].sum(1),A*B),
                       relative_mixed=ratios(amp(t['dd']),B))
                    shifts[m][feature]={g:{c:{k:float(arr[i]) for k,arr in stats.items()} for c,i,_,_ in rows}
                                    for g,rows in groups.items()}
        with np.load(H/'contrasts.npz',allow_pickle=False) as z:
            idx=z['gap_indices']
            for tag in z.files:
                if not tag.startswith('gap__'):continue
                values=z[tag].sum(1)
                pulse[tag[5:]]={panel['names'][i]:float(q) for i,q in zip(idx,values)}
        save(H/'geometry.json',dict(p2=p2,shifts=shifts,action_gap=pulse))
if __name__=='__main__':main()
