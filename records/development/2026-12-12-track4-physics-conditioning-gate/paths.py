"""Controlled last-row suffixes. No output table, sign fields or grades."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from physics import (H,II,G,study,read,save,Pack,torch,np,Layer,Prefix,tensor,rms_norm,
                     START,END,BLOCKS,HEADS,SOURCES,sidewrite,slot_change)

def window(kind,branch,n):
    if branch=='a':return kind=='reads' and 25<=n<=34
    return (kind=='mid' and 20<=n<=26) or (kind=='terminal' and 29<=n<=33) or kind=='f'+str(n)

def fixed(x,i,j,mode):
    if mode=='add':return x+(x[j]-x[i])
    assert mode=='donor'
    return x[j].expand_as(x)

def design(st,panel):
    short=torch.tensor(panel['speed_pairs']).flatten()
    full=torch.arange(len(panel['ids']))
    jobs=[]
    for n in START:
        for tag,u in st.items():
            if not tag.startswith('change'+str(n)+'__'):continue
            name=tag.split('__')[1]
            ii=full if len(u)==len(full) else short
            controls=['live','mid','reads','terminal']
            if name in ('values','role_friction','write'):
                controls.extend('f'+str(j) for j in range(max(n,20),27))
            for k in controls:jobs.append((n,'a',f'{n}/{name}/{k}',k,ii,u))
    for n in (24,25,26):
        for pair,(i,j) in enumerate(panel['speed_pairs']):
            for change in ('add','donor'):
                u=fixed(st['f'+str(n)],i,j,change)
                for k in ['live','reads','terminal']:
                    jobs.append((n,'f',f'{n}/{change}{pair}/{k}',k,full,u))
    return sorted(jobs,key=lambda x:x[0])

def reads(l,y,kv,ix):
    # Group the queries of all conditions for each fixed bank. No key or
    # value crosses examples. Each row has its own actual causal endpoint.
    m,b,d=y.shape
    q=l.query(y.flatten(0,1),l.h.end[ix].repeat(m)).reshape(m,b,HEADS,-1)
    q=q.transpose(0,1).reshape(b,m*HEADS,-1)
    k,v=kv
    s=q@k.transpose(1,2)
    mask=torch.arange(k.size(1))[None,None,:]>l.h.end[ix,None,None]
    prob=s.masked_fill(mask,-torch.inf).softmax(-1)
    x=(prob@v).reshape(b,m,-1).transpose(0,1)
    return l.write(x.flatten(0,1)).reshape(m,b,d)

def advance(l,jobs,states,st,kv,ix):
    # A group of independent conditions, all on the same input subset.
    n=l.l
    base=lambda k:st[k+str(n)][ix]
    a0,f0=base('a'),base('f')
    side=l.h.side(n,False)[ix]
    for lo in range(0,len(jobs),HEADS):
        group=jobs[lo:lo+HEADS]
        y=torch.stack([states[tag][0] for start,b,tag,k,ii,u in group])
        a=reads(l,y,kv,ix)
        for j,(start,b,tag,k,ii,u) in enumerate(group):
            if start==n:a[j]=u if b=='a' else a0
            elif window(k,'a',n):a[j]=a0
        z=y+a
        f=l.ffn(z.flatten(0,1)).reshape_as(z)
        for j,(start,b,tag,k,ii,u) in enumerate(group):
            if start==n and b=='f':f[j]=u
            elif window(k,'f',n):f[j]=f0
        z=z+f
        v=sidewrite(l,z.flatten(0,1),side.repeat(len(group),1)).reshape_as(z)
        x=(z+v)*l.scale
        for j,(_,_,tag,_,_,_) in enumerate(group):
            r=states[tag]
            r[0]=x[j].clone()
            for q,lo1,hi1 in ((1,20,26),(2,29,33)):
                if lo1<=n<=hi1:r[q].add_(f[j]-f0)
                r[q].mul_(l.scale)

def run():
    begin=time.monotonic();panel=read(H/'panel.json')
    p=Pack('stock');h=Prefix(p,panel['ids'])
    with np.load(H/'stock.npz',allow_pickle=False) as z:
        st={k:torch.from_numpy(z[k]) for k in z.files}
    jobs=design(st,panel)
    small=torch.tensor(panel['speed_pairs']).flatten()
    allix=torch.arange(len(panel['ids']));states={}
    subsets=[small,allix]
    banks={(s,len(ix)):tuple(st[a+str(s)][ix].float() for a in 'kv') for ix in subsets for s in SOURCES}
    for n in BLOCKS:
        l=Layer(h,n,p,None,'stock')
        for start,_,tag,k,ix,u in jobs:
            if start==n:
                x=st['x'+str(n)][ix]
                states[tag]=[x,torch.zeros_like(x),torch.zeros_like(x)]
        for ix in subsets:
            group=[j for j in jobs if j[0]<=n and len(j[-2])==len(ix)]
            advance(l,group,states,st,banks[l.src,len(ix)],ix)
        print('block',n,'arms',len(states),'seconds',round(time.monotonic()-begin,2),flush=True)
    tags=[j[2] for j in jobs]
    items={k:torch.cat([states[tag][j] for tag in tags]).numpy() for j,k in enumerate(('end','mid','late'))}
    items['row']=torch.cat([j[-2] for j in jobs]).numpy()
    controls={t:float((states[t][0]-st['end'][small]).abs().max()) for t in tags if '/self/' in t}
    with (H/'effects.npz').open('xb') as f:np.savez(f,**items)
    save(H/'arms.json',dict(names=tags,sizes=[len(j[-2]) for j in jobs],self_residual=controls,
        seconds=time.monotonic()-begin,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    with study('paths',[Path(__file__),H/'test_paths.py',H/'physics.py',H/'panel.json',H/'stock.npz',
          H/'sites.json',II/'graph.py',G]),torch.inference_mode():run()
