"""External operator read on already-frozen endpoints only."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from terminal import H,II,G,Pack,torch,np,study,read,save,tensor,rms_norm,scores,denom,vector

def audit(source,layout,target):
    start=time.monotonic()
    spec=read(H/layout)
    p=Pack('stock')
    with np.load(H/source,allow_pickle=False) as f:
        z={k:f[k] for k in f.files}
    idx=z['row']
    y=rms_norm(torch.from_numpy(z['end']),tensor(p,'output_norm'),p.eps)
    values=scores(p,y)
    natural=read(H/'natural.json')['cases']
    original=[natural[k] for k in read(H/'panel.json')['names']]
    with np.load(H/'stock.npz',allow_pickle=False) as f:
        denom0=denom(p,f['end'])[idx]
    denom1=denom(p,z['end'])
    ratio=denom0/denom1
    axis=vector(p)
    for key,sites in [('mid',range(20,27)),('late',range(29,34))]:
        orig=np.array([sum(r['components']['f'+str(n)] for n in sites) for r in original])[idx]
        raw=(z[key]@axis)/denom0
        values[key+'_fixed']=raw
        values[key]=raw*ratio+orig*(ratio-1)
        values[key+'_l2']=np.linalg.norm(z[key].astype(float),axis=1)
    base=np.array([r['margin'] for r in original])[idx]
    values['change']=values['margin']-base
    values['fixed_denom_change']=values['margin']/ratio-base
    values['denominator_ratio']=ratio
    lengths=np.cumsum([0]+spec['sizes'])
    assert lengths[-1]==len(y) and len(spec['names'])==len(set(spec['names']))==len(spec['sizes'])
    rows={}
    for a,b,name in zip(lengths,lengths[1:],spec['names']):
        rows[name]=dict(row=idx[a:b].tolist(),**{k:v[a:b].tolist() for k,v in values.items()})
    save(H/target,dict(conditions=rows,count=len(y),seconds=time.monotonic()-start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(len(rows),len(y),'condition/case decisions',time.monotonic()-start,flush=True)

if __name__=='__main__':
    with study('audit',[Path(__file__),H/'terminal.py',II/'graph.py',G,H/'effects.npz',H/'arms.json',
            H/'natural.json',H/'stock.npz',H/'panel.json']),torch.inference_mode():audit('effects.npz','arms.json','audit.json')
