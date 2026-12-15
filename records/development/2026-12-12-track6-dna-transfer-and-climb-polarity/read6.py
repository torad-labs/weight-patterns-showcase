"""Independent external audit of already frozen numerical states. No replay imports this."""
from pathlib import Path
import sys,time,resource
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,stage,save,read,reopen,GRAPH,TOKEN
from graph import torch,np,tensor,rms_norm
from tokenizers import Tokenizer

def effects(y):
    # First 64 values are the ordered factorial; a grouped switch changes all its bits.
    out={}
    for m in (1,2,4,8,16,32,3,12,48,21,42):
        ii=np.array([i for i in range(64) if not i&m])
        delta=y[ii+m]-y[ii]
        out[str(m)]=dict(insert=float(delta[0]),present=float(delta[-1]),mean=float(delta.mean()),
              low=float(delta.min()),high=float(delta.max()),n=len(delta),
              positive=int((delta>0).sum()),negative=int((delta<0).sum()))
    return out

def scores(p,z,cases,labels):
    m,n,d=z['exit34'].shape
    x=torch.from_numpy(z['exit34'].reshape(-1,d));weight=tensor(p,'output_norm')
    y=rms_norm(x,weight,p.eps)
    assert 'output.weight' not in p.ts
    best=torch.full((len(y),),-torch.inf);winner=torch.zeros(len(y),dtype=torch.long)
    for k in range(0,len(p.ts['token_embd.weight'].data),d):
        a=y@tensor(p,'token_embd',slice(k,k+d)).T
        v,r=a.max(1);winner=torch.where(v>best,r+k,winner);best=torch.maximum(v,best)
        del a
    winner=winner.reshape(m,n).numpy()
    common=np.array([e['index'] for e in cases]);assert set(common)==set(range(n))
    ident=np.array([[r['a'],r['b']] for r in cases])
    emb=tensor(p,'token_embd',ident.flatten()).double().numpy().reshape(-1,2,d)
    raw=y.reshape(m,n,d).numpy()
    v=np.stack([np.einsum('ij,ikj->ik',a[common],emb,dtype=float) for a in raw])
    margin=v[:,:,0]-v[:,:,1]
    w=(emb[:,0]-emb[:,1])*weight.numpy()
    norms=np.sqrt((z['exit34'].astype(float)**2).mean(-1)+p.eps)
    proj={}
    for k in ('mid','late','exit34'):
        numer=np.stack([np.einsum('ij,ij->i',a[common],w,dtype=float) for a in z[k]])
        proj[k]=numer/norms[:,common]
    eps=float(np.max(np.abs(proj['exit34']-margin)))
    norm=lambda a:np.sqrt(np.einsum('...j,...j->...',a,a,dtype=np.float64))
    distances={}
    for key in ('exit26','exit34'):
        a=z[key];distances[key]=norm(a-a[0])/norm(a[0])
    q=[]
    for j,c in enumerate(cases):
        i=c['index'];u=margin[:,j];b=u[0]
        q.append(dict(first=winner[:,i].tolist(),margin=u.tolist(),score_a=v[:,j,0].tolist(),score_b=v[:,j,1].tolist(),
           mid=proj['mid'][:,j].tolist(),late=proj['late'][:,j].tolist(),denom=norms[:,i].tolist(),
           rel26=distances['exit26'][:,i].tolist(),rel34=distances['exit34'][:,i].tolist(),
           rel20=(norm(z['X20'][:,i]-z['X20'][0,i])/norm(z['X20'][0,i])).tolist(),
           toggles=effects(u),change=float(u[63]-b),insert24=float(u[labels.index('add24')]-b),
           present24=float(u[63]-u[labels.index('drop24')])))
    return q,eps

def main(family):
    begin=time.monotonic();p=reopen('stock');labels=read(H/(family+'-internal.json'))['arms']
    assert labels[:64]==list(map(str,range(64)))
    meta=read(H/(family+'-events.json'))['events'];out={};error={}
    for tag in ('best','current'):
        with np.load(H/(family+'-'+tag+'.npz'),allow_pickle=False) as f:z=dict(f)
        out[tag],error[tag]=scores(p,z,meta,labels)
        print(family,tag,len(meta),'observed',round(time.monotonic()-begin,2),flush=True)
        del z
    for a,b in zip(out['best'],out['current']):
        assert a['first'][0]==b['first'][0] and a['margin'][0]==b['margin'][0]
    all_ids={i for rows in out.values() for r in rows for i in r['first']}
    tok=Tokenizer.from_file(str(TOKEN))
    display={i:tok.decode([i],skip_special_tokens=False) for i in sorted(all_ids)}
    save(H/(family+'-audit.json'),dict(labels=labels,rows=out,render=display,maximum_projection_error=error,
             seconds=time.monotonic()-begin,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    key=sys.argv[1]
    deps=[Path(__file__),H/'test_external.py',TOKEN,*GRAPH,*(H/(key+'-'+s) for s in
           ('internal.json','events.json','best.npz','current.npz'))]
    with stage('audit-'+key,deps),torch.inference_mode():main(key)
