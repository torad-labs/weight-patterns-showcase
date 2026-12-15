"""Cross the complete mutable input to the first conditioning block on each history."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay5 import (H,II,G,study,read,save,torch,np,Prefix,Layer,reopen,
                     early,rules_gap,END,archive,SOURCES)

BACK=(0,2,60,62)
def sources(b,m):return tuple(b+((m>>i)&1) for i in range(3))
def cases(phys):return [(b,m) for b in BACK for m in range(10 if phys else 8)]

def frames(h,packs,phys):
    state={}
    for k in range(4):
        if phys and k in (0,3):
            model='stock' if not k else 'best'
            with np.load(H/(model+'-frame.npz'),allow_pickle=False) as z:
                x=torch.from_numpy(z['x20'])
                banks={i:tuple(torch.from_numpy(z[a+str(i)]).float() for a in 'kv') for i in SOURCES}
        else:
            x,banks,_,_=early(h,packs,str(k))
        state[k]=(x,banks)
    return state

def replay(part,panel,packs):
    phys=part=='physics'
    h=Prefix(packs['stock'],panel['ids'])
    frame=frames(h,packs,phys)
    if not phys:slots=torch.tensor(panel['rules'])
    jobs=cases(phys);states={};memory={};gaps={}
    for b,m in jobs:
        # m8 = off prefix with on FFN writes; m9 = on prefix with off writes.
        a,u,v=sources(b,{8:0,9:7}.get(m,m))
        states[b,m]=frame[a%4][0]
        memory[b,m]={13:frame[u%4][1][13],14:frame[v%4][1][14]}
    for i in range(20,END):
        layers=[Layer(h,i,packs[t],None,'stock') for t in ('stock','best')]
        side=h.side(i,False);writes={}
        for b,m in jobs:
            l=layers[int(b>=60)]
            x=states[b,m]
            a,_,s,_=l.read(x,memory[b,m][l.src])
            if i==24 and not phys:gaps[b,m]=rules_gap(s,slots)
            if m>=8 and i<=26:f=writes[b,7 if m==8 else 0]
            else:f=l.ffn(x+a)
            if m in (0,7):writes[b,m]=f
            states[b,m]=l.exit(x+a+f,side)
        del layers
    with np.load(H/(part+'.npz'),allow_pickle=False) as z:
        y=z['x']
        if not phys:g=z['gap']
        for b in BACK:
            for m in (0,7):
                ix=b+int(m==7)
                assert np.array_equal(states[b,m].numpy(),y[ix]),(part,b,m)
                if not phys:assert np.array_equal(gaps[b,m].numpy(),g[ix])
    arrays={'x':torch.stack([states[a] for a in jobs])}
    if not phys:arrays['gap']=torch.stack([gaps[a] for a in jobs])
    archive(H/('boundary-'+part+'.npz'),arrays)
    return jobs

def main():
    start=time.monotonic();panel=read(H/'panel.json')
    packs={k:reopen(k) for k in ('stock','best')}
    out={}
    for part in ('physics','symbolic'):
        out[part]=replay(part,panel[part],packs)
        print(part,len(out[part]),'eight coherent corners exact',time.monotonic()-start,flush=True)
    save(H/'boundary.json',dict(jobs=out,seconds=time.monotonic()-start,
           peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    paths=[Path(__file__),H/'test_boundary.py',H/'boundary-plan.md',H/'contrasts.json',H/'replay5.py',
           H/'panel.json',H/'physics.npz',H/'symbolic.npz',H/'stock-frame.npz',H/'best-frame.npz',II/'graph.py',G]
    with study('boundary',paths),torch.inference_mode():main()
