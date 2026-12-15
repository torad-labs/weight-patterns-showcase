"""Separate endpoint audit on the frozen Stock head. No vocabulary decoding or guidance."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import H,II,G,Pack,study,read,save
from graph import torch,np,tensor,rms_norm
PLUS,MINUS=900,753

def scores(p,y):
    width=y.shape[1];rows=p.ts['token_embd.weight'].data.shape[0]
    assert 'output.weight' not in p.ts
    best=torch.full((len(y),),-torch.inf)
    arg=torch.zeros(len(y),dtype=torch.long)
    for j in range(0,rows,width):
        x=y@tensor(p,'token_embd',slice(j,j+width)).T
        vals,ix=x.max(1)
        arg=torch.where(vals>best,ix+j,arg)
        best=torch.maximum(vals,best)
    w=tensor(p,'token_embd',[PLUS,MINUS]).double()
    raw=(y.double()@w.T).numpy()
    cap=float(p.gg.fields['gemma4.final_logit_softcapping'].contents())
    z=cap*np.tanh(raw/cap)
    return dict(winner=arg.numpy(),margin=raw[:,0]-raw[:,1],
        capped=z[:,0]-z[:,1],plus=raw[:,0],minus=raw[:,1])

def vector(p):return (tensor(p,'token_embd',[PLUS,MINUS]).double().numpy()*np.array([[1],[-1]])).sum(0)*tensor(p,'output_norm').numpy()
def denom(p,y):return np.sqrt(np.mean(y.astype(float)**2,axis=1)+p.eps)
def absolute(p,z,scales):
    proj=vector(p);post=denom(p,z['end']);part={};factor=1
    for n in sorted(scales,key=int,reverse=True):
        factor*=scales[n]
        for g in 'afp':
            part[g+n]=factor*(z[g+n]@proj)/post
    part['x16']=factor*(z['x16']@proj)/post
    return part

def main():
    p=Pack('stock');panel=read(H/'panel.json');obs=read(H/'observed.json')
    with np.load(H/'stock.npz',allow_pickle=False) as z:
        q=scores(p,torch.from_numpy(z['final']))
        terms=absolute(p,z,read(H/'sites.json')['scales'])
    rows={}
    for i,name in enumerate(panel['names']):
        t=obs[name]
        m=t['top'][str(PLUS)]-t['top'][str(MINUS)]
        rows[name]=dict(original=t['selected'],native=m,first=int(q['winner'][i]),margin=q['margin'][i],
            capped=q['capped'][i],error=q['capped'][i]-m,components={k:v[i] for k,v in terms.items()})
    print('first matches',sum(r['first']==r['original'] for r in rows.values()),'of',len(rows))
    out=dict(cases=rows,maximum_partition_error=float(abs(sum(terms.values())-q['margin']).max()))
    save(H/'natural.json',out)
if __name__=='__main__':
    with study('natural',[Path(__file__),II/'graph.py',G,H/'panel.json',H/'observed.json',
               H/'stock.npz',H/'sites.json']),torch.inference_mode():main()
