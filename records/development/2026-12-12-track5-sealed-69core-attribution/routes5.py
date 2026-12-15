"""Own-model energy exchanges vs crossing unperturbed writes. No external scores."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay5 import H,II,G,study,save,read,reopen,Prefix,Layer,torch,np,archive,NATURAL,END
from study5 import IV
sys.path.insert(0,str(IV))
from exchange import moves
from paths import window

ROUTES={21:6,24:3}
HOLDS=['mid','reads','terminal']
def changes(change,u):
    b=torch.zeros_like(change)
    b[:,u]=change[:,u]
    return {'all':change,'h'+str(u):b,'omit'+str(u):change-b}

def arms(tag):
    yield 'self',{},'live',tag
    for hold in ['live',*HOLDS]:
        for i,u in ROUTES.items():
            for mode in ('all','h'+str(u),'omit'+str(u)):
                yield f'{i}/swap/{mode}/{hold}',{i:mode},hold,tag
        yield 'joint/swap/all/'+hold,dict.fromkeys(ROUTES,'all'),hold,tag
        if hold!='live' and tag!='current':
            yield 'cross/'+hold,{},hold,'stock' if tag=='best' else 'best'

def load_frame(tag):
    with np.load(H/(tag+'-frame.npz'),allow_pickle=False) as z:
        return {k:torch.from_numpy(z[k]).float() for k in z.files}

def replay(tag,model,h,frames,j,k):
    f=frames[tag];jobs=list(arms(tag));sites={}
    states={t:[f['x20'],*(torch.zeros_like(f['x20']) for i in HOLDS)] for t,*_ in jobs}
    for i in range(20,END):
        l=Layer(h,i,model,None,'stock')
        kv=tuple(f[x+str(l.src)] for x in 'kv')
        side=h.side(i,False)
        ak='a'+str(i);fk='f'+str(i)
        for t,swap,hold,donor in jobs:
            x,*groups=states[t]
            if i in swap:
                mix,parts=moves(l,kv,x,j,k)
                v=changes(parts['swap'],ROUTES[i])[swap[i]]
                a=l.write(mix+v.flatten(1))
                if hold=='live':
                    sites.setdefault(t,{})[str(i)]=dict(
                        mixture=torch.linalg.vector_norm(v.flatten(1),dim=1).tolist(),
                        write=torch.linalg.vector_norm(a-l.write(mix),dim=1).tolist())
            elif window(hold,'a',i):a=frames[donor][ak]
            else:a=l.read(x,kv)[0]
            y=frames[donor][fk] if window(hold,'f',i) else l.ffn(x+a)
            if t=='self':
                assert torch.equal(x,f['x'+str(i)]) and torch.equal(a,f[ak]) and torch.equal(y,f[fk])
            x=l.exit(x+a+y,side)
            for z,w in enumerate(HOLDS):
                if window(w,'f',i):groups[z]+=y-f[fk]
                if window(w,'a',i):groups[z]+=a-f[ak]
                groups[z]*=l.scale
            states[t]=[x,*groups]
    return states,sites

def main():
    start=time.monotonic()
    panel=read(H/'panel.json')['physics']
    models={t:reopen(t) for t in NATURAL.values()}
    h=Prefix(models['stock'],panel['ids'])
    frames={t:load_frame(t) for t in models}
    j,k=(torch.tensor(panel[t]) for t in ('later','earlier'))
    labels=read(H/'factorial.json')['labels']
    with np.load(H/'physics.npz',allow_pickle=False) as z:base=z['x']
    raw={};sites={}
    for label,tag in NATURAL.items():
        arms0,sites[tag]=replay(tag,models[tag],h,frames,j,k)
        assert np.array_equal(arms0['self'][0].numpy(),base[labels.index(label)])
        for name,val in arms0.items():
            raw[tag+'/'+name]=val
            if name.endswith(('/mid','/reads','/terminal')) and not name.startswith('cross'):
                idx=HOLDS.index(name.split('/')[-1])+1
                assert not val[idx].count_nonzero()
        print(tag,len(arms0),time.monotonic()-start,flush=True)
    arrays={k:torch.stack([a[i] for a in raw.values()]) for i,k in enumerate(('x','mid','reads','late'))}
    archive(H/'route-states.npz',arrays)
    save(H/'routes.json',dict(labels=list(raw),dose=sites,seconds=time.monotonic()-start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    paths=[Path(__file__),H/'test_routes.py',H/'replay5.py',H/'panel.json',H/'factorial.json',H/'physics.npz',
           II/'graph.py',G,*(IV/f for f in ('exchange.py','closure.py','paths.py','physics.py','evidence.py')),
           *(H/(t+'-frame.npz') for t in NATURAL.values())]
    with study('routes',paths),torch.inference_mode():main()
