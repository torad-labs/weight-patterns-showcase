"""Test each single-head result against its complement, with fixed receiver controls."""
from pathlib import Path
import sys,time,resource
sys.path.insert(0,str(Path(__file__).resolve().parent))
from slots import (HERE,II,G,Pack,read,save,study,np,torch,Prefix,BLOCKS,BITS,HEADS,one_position,one_head,
    Layer,tensor,rms_norm,select,compare,cross,SOURCES)

def run():
    start=time.monotonic()
    p=Pack('stock')
    info=read(HERE/'panel.json')
    h=Prefix(p,info['ids'])
    with np.load(HERE/'trajectory.npz',allow_pickle=False) as z:
        st={k:torch.from_numpy(z[k]) for k in z.files}
    banks={s:{'own':tuple(st[k+str(s)].float() for k in 'kv')} for s in SOURCES}
    early={'keep24':{'f_fix':{24}},'keep25':{'f_fix':{25}},'keep_both':{'f_fix':{24,25}},
           'keep_attention':{'a_fix':set(BLOCKS[1:])}}
    for n in BLOCKS:
        l=Layer(h,n,p,None,'stock')
        side=h.side(n,False)
        if n==24:
            k,v=banks[l.src]['own']
            w=one_position(v,select(v,'other'),info['heading_slot'])
            a,m,g,_=l.read(st['x24'],(k,v))
            b,y,s,_=l.read(st['x24'],(k,w))
            assert torch.equal(s,g)
            states={};specs={};size={}
            def put(tag,write,spec):
                specs[tag]={'donor':'own',**spec}
                states[tag]=cross(l,side,{**st,'a24':write},banks[l.src],st['x24'],specs[tag])
            put('all_keep_both',b,early['keep_both'])
            for head in range(HEADS):
                single=one_head(m,y,head,HEADS)
                rest=one_head(y,m,head,HEADS)
                write=l.write(single)
                size[head]={name:torch.linalg.vector_norm(value,dim=1).tolist() for name,value in
                          [('mixture',single-m),('write',write-a),('others_write',l.write(rest)-a)]}
                put(f'omit_{head}',l.write(rest),{})
                for key,q in early.items():put(f'only_{head}_'+key,write,q)
        else:
            for tag,x in states.items():states[tag]=cross(l,side,st,banks[l.src],x,specs[tag])
    gain=tensor(p,'output_norm')
    states={tag:rms_norm(x,gain,h.eps).numpy() for tag,x in states.items()}
    base=st['final'].numpy().astype(float)
    with (HERE/'head-states.npz').open('xb') as f:np.savez(f,**states)
    save(HERE/'heads.json',dict(size=size,geometry={k:compare(v.astype(float),base,info) for k,v in states.items()},
        seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    with study('heads',[Path(__file__),HERE/'head-plan.md',HERE/'slots.py',HERE/'interventions.py',
           HERE/'compass.py',II/'graph.py',G,HERE/'panel.json',HERE/'trajectory.npz',HERE/'slots.json']),torch.inference_mode():
        run()
