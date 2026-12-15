"""Causal follow-up using fixed-bank views; no grades, logits or weight changes."""
from pathlib import Path
import sys,time,resource
sys.path.insert(0,str(Path(__file__).resolve().parent))
from interventions import (HERE,II,G,Pack,read,save,study,np,torch,Prefix,BLOCKS,BITS,
    bank_views,Layer,tensor,rms_norm,select,compare,cross,SOURCES)
from compass import swap_payload
from graph import H as HEADS

def one_position(a,b,j):
    u=a.clone();u[:,j]=b[:,j]
    return u

def one_head(a,b,h,count):
    u=a.clone();u.view(len(a),count,-1)[:,h]=b.view(len(b),count,-1)[:,h]
    return u

def build(l,st,kv,info):
    x=st['x24'];j=info['heading_slot']
    k,v=kv['own'];u,w=kv['other']
    views={'heading':kv['heading'],'rest':kv['rest'],'all_k':kv['keys'],'all_v':kv['values'],
           'heading_k':(one_position(k,u,j),v),'heading_v':(k,one_position(v,w,j))}
    a0,m0,s0,_=l.read(x,(k,v))
    assert torch.equal(a0,st['a24'])
    a,b=torch.tensor(info['rules']).T
    i=torch.arange(len(a));p0=s0.softmax(-1)
    results={};measure={}
    for tag,view in views.items():
        out,m,s,_=l.read(x,view)
        results[tag]=out
        p=s.softmax(-1)
        measure[tag]=dict(probability_max_abs=float((p-p0).abs().max()),
                 action_gap_max_abs=float(((s[i,:,a]-s[i,:,b])-(s0[i,:,a]-s0[i,:,b])).abs().max()),
                 per_head_heading_mass=p[:,:,j].tolist(),
                 mixture_change_per_head=torch.linalg.vector_norm((m-m0).reshape(len(x),HEADS,-1),dim=2).tolist())
        if tag in ('heading_v','all_v'):assert torch.equal(s,s0) and torch.equal(p,p0)
        if tag.startswith('heading'):
            assert measure[tag]['action_gap_max_abs']==0
            for h in range(HEADS):results[tag+'_h'+str(h)]=l.write(one_head(m0,m,h,HEADS))
            results[tag+'_rule_swap']=l.write(swap_payload(m,p,view[1],a,b))
    results['other_cue']=select(select(a0,'other'),'cue')
    return results,measure

def run():
    t=time.monotonic()
    p=Pack('stock'); info=read(HERE/'panel.json')
    h=Prefix(p,info['ids'])
    with np.load(HERE/'trajectory.npz',allow_pickle=False) as z:
        st={k:torch.from_numpy(z[k]) for k in z.files}
    banks={s:bank_views(tuple(st[a+str(s)].float() for a in 'kv'),info['heading_slot']) for s in SOURCES}
    late=set(BLOCKS[1:])
    for b in banks.values():
        k,v=b['own'];r,w=b['heading']
        b['heading_v']=(k,w)
        b['heading_k']=(r,v)
    for n in BLOCKS:
        l=Layer(h,n,p,None,'stock')
        side=h.side(n,False)
        if n==24:
            extras,measure=build(l,st,banks[l.src],info)
            st.update(extras)
            arms={k:{'a':k} for k in extras}
            for s in ('heading','heading_v','heading_k'):
                arms[s+'_late']={'bank':late,'piece':s}
                arms[s+'_every']={'a':s,'bank':late,'piece':s}
            for s in ('heading','heading_v'):
                fixes={'a_all':{'a_fix':late},'f_all':{'f_fix':set(BLOCKS)},
                       'p24':{'p_fix':{24}},'fp24':{'f_fix':{24},'p_fix':{24}}}
                fixes.update({'f'+str(j):{'f_fix':{j}} for j in BLOCKS})
                for key,spec in fixes.items():
                    arms[s+'_keep_'+key]={'a':s,'donor':'own',**spec}
            states={k:st['x24'] for k in arms}
        for k,d in arms.items():
            if n==24 and 'a' in d:
                # Feed the requested already normalized write without changing x.
                row={'a24':st[d['a']], 'f24':st['f24'], 'p24':st['p24']}
                states[k]=cross(l,side,row,banks[l.src],states[k],{**d,'a':'own'})
            else:states[k]=cross(l,side,st,banks[l.src],states[k],d)
    gain=tensor(p,'output_norm')
    z={k:rms_norm(x,gain,h.eps).numpy() for k,x in states.items()}
    with np.load(HERE/'endpoints.npz',allow_pickle=False) as c:
        assert np.array_equal(c['late_heading'],z['heading_late'])
    with (HERE/'slot-states.npz').open('xb') as f:np.savez(f,**z)
    base=st['final'].numpy().astype(float)
    result={k:compare(y.astype(float),base,info) for k,y in z.items()}
    save(HERE/'slots.json',dict(measure=measure,geometry=result,seconds=time.monotonic()-t,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        arms={k:{n:sorted(x) if isinstance(x,set) else x for n,x in d.items()} for k,d in arms.items()}))
    print(len(z),'controlled slot readings',time.monotonic()-t,flush=True)

if __name__=='__main__':
    paths=[Path(__file__),HERE/'test_slots.py',HERE/'slot-plan.md',HERE/'interventions.py',HERE/'compass.py',
           II/'graph.py',G,HERE/'panel.json',HERE/'trajectory.npz',HERE/'endpoints.npz',HERE/'crossings.json']
    with study('slots',paths),torch.inference_mode():run()
