"""Decompose within-history energy-boundary swaps without changing attention probabilities."""
from pathlib import Path
import sys,resource,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from closure import (H,II,G,read,save,study,torch,np,Pack,Prefix,BLOCKS,HEADS,SOURCES,
                     positions,Layer,advance,window)

def moves(l,kv,x,j,k):
    y,m,s,_=l.read(x,kv);p=s.softmax(-1);v=kv[1]
    i=torch.arange(len(m))
    # k earlier, j later. One physical value bank shared by all eight heads.
    diff=(v[i,j]-v[i,k])[:,None,:]
    early=p[i,:,k,None]*diff; late=-p[i,:,j,None]*diff
    return m,dict(early=early,late=late,swap=(p[i,:,j]-p[i,:,k])[:,:,None]*(-diff))

def run():
    start=time.monotonic(); panel=read(H/'panel.json')
    p=Pack('stock');h=Prefix(p,panel['ids']);ix=torch.arange(len(h.end))
    _,j,k,_,_,_=positions(panel)
    with np.load(H/'stock.npz',allow_pickle=False) as z:
        st={a:torch.from_numpy(z[a]) for a in z.files}
    banks={s:tuple(st[a+str(s)].float() for a in 'kv') for s in SOURCES}
    jobs=[];states={};sizes={};controls=('live','mid','reads','terminal')
    joint={t:[st['x21'],torch.zeros_like(st['x21']),torch.zeros_like(st['x21'])] for t in controls}
    for n in range(21,max(BLOCKS)+1):
        l=Layer(h,n,p,None,'stock');kv=banks[l.src]
        if n in [21,24]:
            m,d=moves(l,kv,st['x'+str(n)],j,k)
            for mode,q in d.items():
                changes={'all':q}
                for u in range(HEADS):
                    b=torch.zeros_like(q);b[:,u]=q[:,u];changes['h'+str(u)]=b
                    if mode=='swap':changes['omit'+str(u)]=q-b
                for key,delta in changes.items():
                    a=l.write(m+delta.flatten(1))
                    label=f'{n}/{mode}/{key}'
                    sizes[label]=torch.linalg.vector_norm(a-st['a'+str(n)],dim=1).tolist()
                    tests=list(controls) if key=='all' or mode=='swap' else ['live']
                    if key=='all' and mode=='swap':tests.extend('f'+str(u) for u in range(n,27))
                    for t in tests:
                        tag=label+'/'+t
                        jobs.append((n,'a',tag,t,ix,a))
                        x=st['x'+str(n)]
                        states[tag]=[x,torch.zeros_like(x),torch.zeros_like(x)]
        advance(l,jobs,states,st,kv,ix)
        for t,(x,mid,late) in joint.items():
            if n in [21,24]:
                m,d=moves(l,kv,x,j,k);a=l.write(m+d['swap'].flatten(1))
            elif window(t,'a',n):a=st['a'+str(n)]
            else:a=l.read(x,kv)[0]
            f0=st['f'+str(n)]
            f=f0 if window(t,'f',n) else l.ffn(x+a)
            x=l.exit(x+a+f,h.side(n,False))
            if window('mid','f',n):mid+=f-f0
            if window('terminal','f',n):late+=f-f0
            joint[t]=[x,mid*l.scale,late*l.scale]
    for t,v in joint.items():states['joint/swap/all/'+t]=v
    rows={field:torch.cat([v[i] for v in states.values()]).numpy() for i,field in enumerate(('end','mid','late'))}
    rows['row']=np.tile(ix.numpy(),len(states))
    with (H/'exchange.npz').open('xb') as f:np.savez(f,**rows)
    save(H/'exchange.json',dict(names=list(states),sizes=[len(ix)]*len(states),write_norm=sizes,
         seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    deps=[Path(__file__),H/'closure.py',H/'physics.py',H/'paths.py',H/'exchange-plan.md',
        H/'panel.json',H/'stock.npz',H/'closure-results.json',II/'graph.py',G]
    with study('exchange',deps),torch.inference_mode():run()
