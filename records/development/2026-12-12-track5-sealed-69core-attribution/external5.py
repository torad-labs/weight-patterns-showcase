"""Independent endpoint readout. The replay never imports this module."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study5 import H,II,III,IV,G,study,save,read,reopen
from graph import torch,np,rms_norm,tensor
sys.path.insert(0,str(IV))
from terminal import PLUS,MINUS,vector,denom,scores

def head(p,raw,ids):
    n,m,d=raw.shape
    y=rms_norm(torch.from_numpy(raw.reshape(-1,d)),tensor(p,'output_norm'),p.eps)
    if ids==(PLUS,MINUS):
        return {k:x.reshape(n,m) for k,x in scores(p,y).items()}
    # All rows participate in the first choice, not just the two directions.
    width=p.ts['token_embd.weight'].data.shape[0]
    best=torch.full((len(y),),-torch.inf);arg=torch.zeros(len(y),dtype=torch.long)
    for j in range(0,width,d):
        x=y@tensor(p,'token_embd',slice(j,j+d)).T
        high,pos=x.max(1)
        arg=torch.where(high>best,j+pos,arg)
        best=torch.maximum(high,best)
    r=(y.double()@tensor(p,'token_embd',list(ids)).double().T).numpy().reshape(n,m,2)
    return dict(winner=arg.numpy().reshape(n,m),margin=r[...,0]-r[...,1],east=r[...,0],west=r[...,1])

def project(p,z,base,ref):
    # Every group already includes the product of actual layer scales.
    n,m,d=z['x'].shape;w=vector(p)
    scale=denom(p,z['x'].reshape(-1,d)).reshape(n,m)
    denom0=denom(p,base['x'][ref].reshape(-1,d)).reshape(n,m)
    out=dict(denominator_ratio=scale/denom0)
    for k in ['x','mid','late','reads','carry']:
        if k not in z:continue
        a=base[k][ref].astype(float)
        b=z[k].astype(float)
        if base is not z and k!='x':b+=a  # exchanges store differences from their own model
        out[k+'_fixed']=(b-a)@w/denom0
        out[k+'_actual']=b@w/scale-a@w/denom0
        out[k+'_l2']=np.linalg.norm(b-a,axis=-1)
    return out

def main():
    start=time.monotonic()
    p=reopen('stock');panel=read(H/'panel.json')
    labs=read(H/'factorial.json')['labels'];arms=read(H/'routes.json')['labels']
    codes=read(III/'external.json')['codes'];compass=(codes['east'],codes['west'])
    with np.load(H/'physics.npz',allow_pickle=False) as z:base=dict(z)
    with np.load(H/'route-states.npz',allow_pickle=False) as z:alt=dict(z)
    with np.load(H/'symbolic.npz',allow_pickle=False) as z:comp=z['x'][:,panel['compass_indices']]
    raw=np.concatenate([base['x'],alt['x']])
    ix={'stock':'0','best':'63','current':'current'}
    ref=[labs.index(ix[a.split('/')[0]]) for a in arms]
    total=head(p,raw,(PLUS,MINUS))
    out={};worst=0.
    for title,z,labels,indices,lo in [('slices',base,labs,[labs.index('0')]*len(labs),0),('exchanges',alt,arms,ref,len(labs))]:
        fields={k:v[lo:lo+len(labels)] for k,v in total.items()}
        fields.update(project(p,z,base,indices))
        fields['change']=fields['margin']-total['margin'][indices]
        worst=max(worst,float(np.max(np.abs(fields['change']-fields['x_actual']))))
        out[title]={tag:{k:v[i].tolist() for k,v in fields.items()} for i,tag in enumerate(labels)}
    q=head(p,comp,compass)
    out['compass']={t:{k:v[i].tolist() for k,v in q.items()} for i,t in enumerate(labs)}
    out.update(codes=codes,physics_ids=dict(plus=PLUS,minus=MINUS),maximum_accounting_error=worst,
               seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for tag,label in ix.items():
        a=out['slices'][label];control=out['exchanges'][tag+'/self']
        assert a['winner']==control['winner'] and a['margin']==control['margin']
        print(tag,'D plus/F minus',[(t,sum(w==v for name,w in zip(panel['physics']['names'],a['winner']) if name.endswith(t))) for t,v in [('descent',PLUS),('friction',MINUS)]],flush=True)
    print('max projection residual',worst,'seconds',out['seconds'])
    save(H/'external.json',out)

if __name__=='__main__':
    paths=[Path(__file__),II/'graph.py',G,III/'external.json',IV/'terminal.py',IV/'evidence.py',
           *(H/f for f in ('panel.json','physics.npz','symbolic.npz','route-states.npz','factorial.json','routes.json'))]
    with study('external',paths),torch.inference_mode():main()
