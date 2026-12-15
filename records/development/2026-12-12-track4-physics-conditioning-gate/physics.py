"""Stock at the 19 fixed histories; no output-head or behavior access."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import H,II,U,G,read,save,study,Pack
from graph import Layer,tensor,rms_norm,gelu_exact,F,layout,Prefix,forward,torch,np,SOURCES
START=(16,20,21,22,23,24)
END=len(layout['layers'])
BLOCKS=range(16,END)
HEADS=layout['layers'][0]['heads']

def slot_change(p,dv,j):return p[:,:,j,None]*dv[:,None,j,:]
def exchange(p,v,j,k):return (p[:,:,j]-p[:,:,k])[:,:,None]*(v[:,None,k,:]-v[:,None,j,:])
def sidewrite(l,z,u):return rms_norm(F.linear(gelu_exact(F.linear(z,l.gate))*u,l.proj),l.gp,l.h.eps)
def length(x):return torch.linalg.vector_norm(x.double(),dim=-1)
def rel(x,y):return float(length((x-y).flatten())/length(y.flatten()))

def inspect(l,panel,banks,x,y,m,p,savearr):
    # Exact single-slot pre-normalization doses for every head, position, and matched speed pair.
    n=l.l;k,v=banks[l.src]
    pair=torch.tensor(panel['speed_pairs']);src=pair.flatten();mate=pair.flip(1).flatten()
    d=v[mate]-v[src]
    doses=[]
    for h,u in enumerate(l.O.chunk(HEADS,dim=1)):
        vector=F.linear(d,u)
        doses.append(length(vector)*p[src,h])
    dose=torch.stack(doses,1)
    savearr['dose'+str(n)]=dose
    savearr['prob'+str(n)]=p
    top=dose.argmax(-1)
    slots=panel['slots']
    mods={}
    def projected(w):
        return l.write(m.clone().index_copy_(0,src,w))[src]
    for role in ('friction','climb','initial'):
        delta=exchange(p,v,slots['descent'],slots[role]).flatten(1)
        mods['role_'+role]=l.write(m+delta)
    for key,j in slots.items():
        mods['position_'+key]=projected(m[src]+slot_change(p[src],d,j).flatten(1))
    mi=p[src]@d
    mods['values']=projected(m[src]+mi.flatten(1))
    mods['keys']=l.read(x,(k.clone().index_copy_(0,src,k[mate]),v))[0][src]
    mods['bank']=l.read(x,(k.clone().index_copy_(0,src,k[mate]),v.clone().index_copy_(0,src,v[mate])))[0][src]
    mods['write']=y[mate]
    mods['self']=projected(m[src])
    assert torch.equal(mods['self'],y[src])
    for h in range(HEADS):
        a=m[src].reshape(len(src),HEADS,-1).clone()
        a[:,h]+=mi[:,h]
        mods['value_h'+str(h)]=projected(a.flatten(1))
        b=m[src].reshape(len(src),HEADS,-1).clone()
        j=top[:,h];i=torch.arange(len(src))
        b[:,h]+=p[src,h,j,None]*d[i,j]
        mods['peak_h'+str(h)]=projected(b.flatten(1))
        c=m.reshape(len(m),HEADS,-1).clone()
        c[:,h]+=exchange(p,v,slots['descent'],slots['friction'])[:,h]
        mods['role_h'+str(h)]=l.write(c.flatten(1))
    for tag,u in mods.items():savearr[f'change{n}__{tag}']=u
    return dict(peak=top.tolist(),peak_pre_norm=dose.max(-1).values.tolist(),
        post_norm_change={k:length(u-(y if len(u)==len(y) else y[src])).tolist() for k,u in mods.items()})

def run():
    start=time.monotonic()
    panel=read(H/'panel.json');p=Pack('stock');h=Prefix(p,panel['ids'])
    orig,banks,_=forward(h,p,'stock',None)
    st={a+str(s):x.half() for s in SOURCES for a,x in zip('kv',banks[s])}
    x=orig[16]['x'];sites={};scales={};cal={}
    for n in BLOCKS:
        l=Layer(h,n,p,None,'stock')
        y,m,s,q=l.read(x,banks[l.src])
        if n in orig:
            assert torch.equal(y,orig[n]['a']) and torch.equal(x,orig[n]['x'])
        if n in START:sites[n]=inspect(l,panel,banks,x,y,m,s.softmax(-1),st)
        f=l.ffn(x+y);z=x+y+f;u=sidewrite(l,z,h.side(n,False))
        st.update({k+str(n):a for k,a in zip(('x','a','f','p'),(x,y,f,u))})
        x=(z+u)*l.scale;scales[n]=float(l.scale)
    st['end']=x
    st['final']=rms_norm(x,tensor(p,'output_norm'),h.eps)
    for i,label in enumerate(panel['names']):
        name=label.split('/')[0]
        if not name.startswith('discovery-'):continue
        with np.load(U/'native'/('stock_'+name+'.npz'),allow_pickle=False) as z:
            j=len(panel['ids'][i])-1
            cal[label]={str(n):rel(st['a'+str(n)][i],torch.from_numpy(z['attn_post_norm-'+str(n)][j])) for n in (16,19)}
    with (H/'stock.npz').open('xb') as f:np.savez(f,**{k:v.numpy() for k,v in st.items()})
    save(H/'sites.json',dict(sites=sites,scales=scales,native_relative_attention_error=cal,
        distinct_prefix_rows=len(h.ids),seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(len(h.ids),cal,time.monotonic()-start,flush=True)

if __name__=='__main__':
    deps=[Path(__file__),II/'graph.py',H/'test_gate.py',G,H/'panel.json']
    for k in ('discovery-01-channel-h1','discovery-05-channel-h1','discovery-06-channel-h1'):
        deps.append(U/'native'/('stock_'+k+'.npz'))
    with study('stock',deps),torch.inference_mode():run()
