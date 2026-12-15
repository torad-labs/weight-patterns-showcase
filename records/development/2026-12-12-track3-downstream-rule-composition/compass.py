"""Stock suffix arithmetic. Inputs are annotated roles, not observed answers."""
from pathlib import Path
import sys, time, resource
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import HERE,II,N,G,Pack,read,save,study,DOM
from graph import torch,np,Layer,Prefix,tensor,histories,rms_norm,gelu_exact,F,layout,SOURCES
from itertools import product
BITS=[''.join(z) for z in product('01',repeat=5)]
NAMES=[d+'/'+k for d in DOM for k in BITS]
BLOCKS=range(24,len(layout['layers']))
# Relay archive: a sender exists only if another reader reuses its bank.
SENDERS=[l for l in BLOCKS if any(layout['layers'][n]['source']==layout['layers'][l]['source']
                                 for n in BLOCKS if n>l)]

def action(x,index):return x[index[:,1]]-x[index[:,0]]
def crossed(d,mate):return (d+d[mate])/2

def swap_payload(mix,p,v,a,b):
    i=torch.arange(len(mix))
    difference=(p[i,:,a]-p[i,:,b])[:,:,None]*(v[i,a]-v[i,b])[:,None,:]
    return mix-difference.flatten(1)

def panel():
    src=read(II/'inputs.json')
    idx=[src['names'].index(n) for n in NAMES]
    ids=[src['ids'][i] for i in idx]
    slots=[src['slots'][i] for i in idx]
    labels=[n[:-1] for n in BITS[::2]]
    groups={'all':labels}
    lr=[];native=[];writes=[];scores=[]
    for dom in DOM:
        a=read(N/'panel'/(dom+'.json'))
        b=read(N/'evaluation'/(dom+'-exchange.json'))
        good=[]
        for k in BITS:
            i=len(native)
            assert ids[i]==a[k]['inputs']['body']['ids'] and slots[i]==a[k]['inputs']['body']['positions']
            g=sum(b[k]['original']['gap'])
            native.append((1-2*a[k]['truth']['row'])*g)
            with np.load(N/'native'/dom/'joined'/(k+'.npz'),allow_pickle=False) as z:
                writes.append([z['w'+str(l)+'_end'] for l in SENDERS])
                scores.append([z['l'+str(l)+'_end_rules'] for l in BLOCKS])
            if k.endswith('1'):
                pair=[i-1,i]
                if min(native[-2:])>0:good.append(k[:-1])
                j=sorted(pair,key=lambda h:a[BITS[h%len(BITS)]]['truth']['action'])
                assert [a[BITS[h%len(BITS)]]['truth']['action'] for h in j]==[0,1]
                lr.append(j)
        groups[dom+'_pref']=good
    groups['joint_pref']=sorted(set(groups['north_pref']) & set(groups['south_pref']))
    assert len(set(map(len,ids)))==1
    changes=[np.flatnonzero(np.array(a)!=b).tolist() for a,b in zip(ids,ids[len(BITS):])]
    assert len(set(map(tuple,changes)))==1 and len(changes[0])==1
    mate=[labels.index(k[0]+str(1-int(k[1]))+k[2:]) for k in labels]
    info=dict(names=NAMES,ids=ids,rules=[s['rules'] for s in slots],heading_slot=changes[0][0],
        left_right=lr,mate=mate,groups=groups,required_native_gaps=native)
    return info,idx,src,np.array(writes),np.array(scores)

def function(l,z,side):
    return rms_norm(F.linear(gelu_exact(F.linear(z,l.gate))*side,l.proj),l.gp,l.h.eps)

def stock_start(p,info,idx,src):
    h=Prefix(p,info['ids'])
    ix=histories(src['ids'])[0][idx,:len(info['ids'][0])]
    with np.load(II/'frame.npz',allow_pickle=False) as frame:
        banks={s:tuple(torch.from_numpy(frame[k+str(s)])[ix].float() for k in ['k','v']) for s in SOURCES}
        x=torch.from_numpy(frame['x13'][idx]);m=torch.from_numpy(frame['mix13'][idx])
    for n in range(13,24):
        l=Layer(h,n,p,None,'stock')
        a=l.write(m) if n==13 else l.read(x,banks[l.src])[0]
        x=l.exit(x+a+l.ffn(x+a),h.side(n,False))
    return h,x,banks

def nr(x):return float(np.linalg.norm(x))
def align(a,b):
    prod=nr(a)*nr(b)
    return float((a*b).sum()/prod) if prod else None

def geometry(st,info):
    ix=np.array(info['left_right'])
    r=len(ix)//2
    mate=np.array(info['mate'])
    labels=info['groups']['all']
    by_group={};individual={}
    for k,y in st.items():
        if y.ndim!=2 or len(y)!=len(NAMES) or y.shape[1]!=layout['width']:continue
        n,s=np.split(action(y.astype(float),ix),2)
        cn,cs=crossed(n,mate),crossed(s,mate)
        individual[k]={t:dict(north=nr(l),south=nr(v),cosine=align(l,v)) for t,l,v in zip(labels,n,s)}
        by_group[k]={}
        for g,keys in info['groups'].items():
            i=[labels.index(t) for t in keys]
            a,b=n[i],s[i]
            by_group[k][g]=dict(north=nr(a),south=nr(b),norm_ratio=nr(b)/nr(a),cosine=align(a,b),
                same=int(np.sum((a*b).sum(1)>0)),difference=nr(b-a))
        reps=[i for i in range(r) if i<mate[i]]
        by_group[k]['crossed']=dict(north=nr(cn[reps]),south=nr(cs[reps]),
                norm_ratio=nr(cs[reps])/nr(cn[reps]),cosine=align(cn[reps],cs[reps]),
                same=int(np.sum((cn[reps]*cs[reps]).sum(1)>0)))
    return dict(summary=by_group,individual=individual)

def run():
    start=time.monotonic()
    info,idx,src,w0,g0=panel()
    p=Pack('stock');h,x,banks=stock_start(p,info,idx,src)
    rows=torch.arange(len(x));a,b=torch.tensor(info['rules']).T
    st={};w=[];g=[]
    for n in BLOCKS:
        l=Layer(h,n,p,None,'stock')
        kv=banks[l.src]
        y,m,sc,q=l.read(x,kv)
        prob=sc.softmax(-1)
        if n==24:
            st['rule_swap']=l.write(swap_payload(m,prob,kv[1],a,b))
            st['swap_effect']=y-st['rule_swap']
            # Compare to other-heading and changed-request action-slot contributions only.
            part=(prob[rows,:,a,None]*kv[1][rows,a][:,None,:]+prob[rows,:,b,None]*kv[1][rows,b][:,None,:]).flatten(1)
            st['slot_raw']=F.linear(part,l.O)
            for k,v in [('other',rows^len(BITS)),('cue',rows^1)]:
                st['slot_'+k]=l.write(m+(part[v]-part))
        f=l.ffn(x+y);z=x+y+f;side=h.side(n,False)
        u=function(l,z,side)
        for k,v in [('x',x),('a',y),('after_a',x+y),('f',f),('after_f',z),('p',u)]:
            st[k+str(n)]=v
        st['mass'+str(n)]=torch.stack([prob[rows,:,a],prob[rows,:,b]],-1)
        x=(z+u)*l.scale
        st['end'+str(n)]=x
        if n in SENDERS:w.append(y.numpy())
        g.append((sc[rows,:,a]-sc[rows,:,b]).numpy())
    st['final']=rms_norm(x,tensor(p,'output_norm'),h.eps)
    st={k:v.numpy() for k,v in st.items()}
    w=np.stack(w,1);g=np.stack(g,1)
    rel=lambda x,y:nr(x.astype(float)-y)/nr(y)
    cal=dict(relative_write=rel(w,w0),relative_gap=rel(g,g0),by_layer={})
    for i,n in enumerate(BLOCKS):
        cal['by_layer'][n]=dict(write_error=rel(w[:,SENDERS.index(n)],w0[:,SENDERS.index(n)]) if n in SENDERS else None,
              gap_error=rel(g[:,i],g0[:,i]),signs=int((g[:,i].sum(-1)*g0[:,i].sum(-1)>0).sum()))
    result=geometry(st,info)
    result.update(calibration=cal,seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(HERE/'panel.json',info)
    with (HERE/'trajectory.npz').open('xb') as f:
        np.savez(f,**st,**{k+str(s):arr.half().numpy() for s in SOURCES for k,arr in zip(('k','v'),banks[s])})
    save(HERE/'geometry.json',result)
    print(info['groups'],cal['relative_write'],cal['relative_gap'],cal['by_layer'][24],flush=True)

if __name__=='__main__':
    paths=[Path(__file__),HERE/'test_study.py',II/'graph.py',G,II/'inputs.json',II/'frame.npz',II/'receivers-bindings.json']
    for d in DOM:
        paths.extend([N/'panel'/(d+'.json'),N/'evaluation'/(d+'-exchange.json'),
                      *[N/'native'/d/'joined'/(k+'.npz') for k in BITS]])
    with study('suffix',paths),torch.inference_mode():run()
