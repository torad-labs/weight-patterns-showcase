"""Follow-up to the dose census: same printed position, different stored value."""
from pathlib import Path
import sys,resource,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths import (H,II,G,study,Pack,read,save,torch,np,Prefix,Layer,START,END,BLOCKS,HEADS,
                   SOURCES,sidewrite,advance,window)

# Independently marked absolute positions closing, respectively, the initial,
# descent potential and (where available) computed bottom energy. A stated
# friction amount is not the computed bottom energy.
CLOSE=[(238,295,346),(238,295,349),(238,295,345),(238,297,346),
       (271,354,410),(271,354,410),(238,308,357),(238,296,None),
       (246,307,356),(239,297,348)]

def positions(panel):
    ix=[];pe=[];latest=[];previous=[]
    for u,v,w in CLOSE:
        pe.append(v);latest.append(v);previous.append(u)
        if w is not None:pe.append(v);latest.append(w);previous.append(v)
    x=torch.tensor(pe);y=torch.tensor(latest);b=torch.tensor(previous)
    for seq,j,k in zip(panel['ids'],latest,previous):assert seq[j]==seq[k]
    for d,f in panel['roles']:assert panel['ids'][d]==panel['ids'][f][:len(panel['ids'][d])]
    pair=torch.tensor(panel['speed_pairs'])
    ix=pair.flatten()
    roles=dict(panel['roles'])
    fi=torch.tensor([roles[int(i)] for i in ix])
    both=torch.cat((ix,fi))
    partner=both.reshape(-1,2).flip(1).flatten()
    return x,y,b,ix,both,partner

def variations(panel,st,l,banks,loc):
    pe,j,k,ix,both,don=loc
    n=l.l;key,v=banks[l.src]
    a,m,s,_=l.read(st['x'+str(n)],(key,v))
    assert torch.equal(a,st['a'+str(n)])
    p=s.softmax(-1);i=torch.arange(len(a));r=m.reshape(len(i),HEADS,-1)
    role=(p[i,:,j]-p[i,:,k])[:,:,None]*(v[i,k]-v[i,j])[:,None]
    z=pe[both];w=pe[don]
    value=(v[don,w]-v[both,z])[:,None]
    ds=p[both,:,z,None]*value
    def op(row,q):
        v0=m.clone();v0[row]+=q.flatten(1)
        return l.write(v0)[row]
    ans={'role_end':(i,op(i,role)),'pe':(both,op(both,ds))}
    for h in range(HEADS):
        hh=torch.zeros_like(ds);hh[:,h]=ds[:,h]
        for mode,bump in [('h',hh),('omit',ds-hh)]:ans[mode+str(h)]=(both,op(both,bump))
    prior=p[both,:,z-1,None]*(v[don,w-1]-v[both,z-1])[:,None]
    ans['unit']=(both,op(both,prior))
    same=p[both,:,z,None]*(v[don,z]-v[both,z])[:,None]
    ans['absolute']=(both,op(both,same))
    dv=v[don[:len(ix)]]-v[ix]
    delta=p[ix]@dv
    diff=torch.zeros((len(ix),v.shape[1]),dtype=torch.bool)
    for t,(a1,b1) in enumerate(zip(ix,don)):
        u1,v1=panel['ids'][a1],panel['ids'][b1]
        diff[t,:len(u1)]=torch.tensor(u1)!=torch.tensor(v1)
    changed=p[ix]@(dv*diff[:,:,None])
    for name,val in [('different_ids',changed),('same_ids',delta-changed),
                     ('except_absolute',delta-same[:len(ix)]),('all',delta)]:
        ans[name]=(ix,op(ix,val))
    return ans

def multi(panel,st,l,kv,loc,x,kind):
    pe,_,_,ix,both,don=loc
    k,v=kv
    w=v.clone()
    if kind=='pe':w[both,pe[both]]=v[don,pe[don]]
    else:
        dv=v[don[:len(ix)]]
        if kind=='except_absolute':dv[torch.arange(len(ix)),pe[ix]]=v[ix,pe[ix]]
        if kind=='different_ids':
            mask=torch.zeros((len(ix),v.shape[1]),dtype=torch.bool)
            for t,(i,j) in enumerate(zip(ix,don)):
                a,b=panel['ids'][i],panel['ids'][j]
                mask[t,:len(a)]=torch.tensor(a)!=torch.tensor(b)
            dv=torch.where(mask[:,:,None],dv,v[ix])
        w[ix]=dv
    return l.read(x,(k,w))[0]

def run():
    start=time.monotonic()
    p=Pack('stock');panel=read(H/'panel.json')
    h=Prefix(p,panel['ids'])
    with np.load(H/'stock.npz',allow_pickle=False) as z:st={k:torch.from_numpy(z[k]) for k in z.files}
    banks={s:tuple(st[a+str(s)].float() for a in 'kv') for s in SOURCES}
    loc=positions(panel)
    ix,both=loc[3:5]
    subsets=[ix,both,torch.arange(len(h.end))]
    jobs=[];states={};multi_rows={}
    clamps=['live','mid','reads','terminal']
    for mode in ('pe','all','different_ids','except_absolute'):
        for treatment in clamps:
            tag='joint/'+mode+'/'+treatment
            x=st['x16']
            states[tag]=[x,torch.zeros_like(x),torch.zeros_like(x)]
            multi_rows[tag]=both if mode=='pe' else ix
    for n in BLOCKS:
        l=Layer(h,n,p,None,'stock')
        if n in START:
            for label,(indices,u) in variations(panel,st,l,banks,loc).items():
                for t in clamps if label in ('role_end','pe','same_ids','different_ids','except_absolute') else ['live']:
                    name=f'{n}/{label}/{t}'
                    jobs.append((n,'a',name,t,indices,u))
                    x=st['x'+str(n)][indices]
                    states[name]=[x,torch.zeros_like(x),torch.zeros_like(x)]
        for indices in subsets:
            arm=[a for a in jobs if len(a[-2])==len(indices)]
            assert all(torch.equal(a[-2],indices) for a in arm)
            kv=tuple(v[indices] for v in banks[l.src])
            advance(l,arm,states,st,kv,indices)
        for tag in multi_rows:
            _,label,t=tag.split('/')
            x,mid,late=states[tag]
            if n in START:a=multi(panel,st,l,banks[l.src],loc,x,label)
            elif window(t,'a',n):a=st['a'+str(n)]
            else:a=l.read(x,banks[l.src])[0]
            f0=st['f'+str(n)]
            f=f0 if window(t,'f',n) else l.ffn(x+a)
            x=l.exit(x+a+f,h.side(n,False))
            if window('mid','f',n):mid+=f-f0
            if window('terminal','f',n):late+=f-f0
            states[tag]=[x,mid*l.scale,late*l.scale]
    rows={tag:j for n,b,tag,t,j,u in jobs}
    for tag,j in multi_rows.items():
        rows[tag]=j
        states[tag]=[v[j] for v in states[tag]]
    items={k:torch.cat([states[tag][j] for tag in rows]).numpy() for j,k in enumerate(('end','mid','late'))}
    items['row']=torch.cat(list(rows.values())).numpy()
    with (H/'closure.npz').open('xb') as f:np.savez(f,**items)
    save(H/'closure.json',dict(names=list(rows),sizes=[len(v) for v in rows.values()],positions=CLOSE,
        seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    paths=[Path(__file__),H/'closure-plan.md',H/'paths.py',H/'physics.py',H/'panel.json',
           H/'stock.npz',H/'sites.json',II/'graph.py',G]
    with study('closure',paths),torch.inference_mode():run()
