"""Control the request carried by a donor FFN write, keeping the rest live."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from interventions import (HERE,II,G,Pack,read,save,study,np,torch,Prefix,BLOCKS,BITS,
    Layer,tensor,rms_norm,compare,cross,SOURCES)

def maps(info):
    pairs=torch.tensor(info['left_right'])
    allrows=torch.arange(pairs.numel())
    src={'other_opposite':allrows^len(BITS)^1}
    for j,side in enumerate(('left','right')):
        idx=torch.empty_like(allrows)
        idx[pairs]=pairs[:,j,None]
        assert torch.equal(idx[pairs[:,0]],idx[pairs[:,1]])
        assert torch.equal(idx//2,allrows//2)
        src['fixed_other_'+side]=idx^len(BITS)
        src['fixed_self_'+side]=idx
    return src

def run():
    start=time.monotonic()
    info=read(HERE/'panel.json')
    p=Pack('stock');h=Prefix(p,info['ids'])
    ix=maps(info)
    with np.load(HERE/'trajectory.npz',allow_pickle=False) as z:
        st={k:torch.from_numpy(z[k]) for k in z.files}
    banks={s:{'own':tuple(st[k+str(s)].float() for k in 'kv')} for s in SOURCES}
    states={}
    for n in BLOCKS:
        l=Layer(h,n,p,None,'stock');side=h.side(n,False)
        for name,y in states.items():
            states[name]=cross(l,side,st,banks[l.src],y,{})
        for name,i in ix.items():
            z=st['after_a'+str(n)]+st['f'+str(n)][i]
            states[name+'_f'+str(n)]=l.exit(z,side)
    gain=tensor(p,'output_norm')
    states={tag:rms_norm(x,gain,h.eps).numpy() for tag,x in states.items()}
    base=st['final'].numpy()
    for tag,u in states.items():
        if tag.startswith('fixed_self'):
            i=np.flatnonzero(ix[tag.rsplit('_f',1)[0]].numpy()==np.arange(len(base)))
            assert np.array_equal(u[i],base[i])
    with (HERE/'donor-states.npz').open('xb') as f:np.savez(f,**states)
    save(HERE/'donors.json',dict(indices={k:i.tolist() for k,i in ix.items()},
        geometry={k:compare(v.astype(float),base.astype(float),info) for k,v in states.items()},
        seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    with study('donors',[Path(__file__),HERE/'assignment-plan.md',HERE/'Assignment.lean',HERE/'assignment-proof.txt',
         HERE/'interventions.py',HERE/'compass.py',II/'graph.py',G,HERE/'panel.json',HERE/'trajectory.npz']),torch.inference_mode():
        run()
