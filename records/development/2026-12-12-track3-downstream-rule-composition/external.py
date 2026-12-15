"""Independent external endpoint audit only. Never imported by the replay.
Compare the unrestricted Stock head's first decision to original archived
CPU fields. No output metric determines a state, intervention or fit.
"""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import HERE,II,DOM,N,TOKEN,G,Pack,read,save,study
import torch,numpy as np
from tokenizers import Tokenizer
from graph import tensor

def observations(panel):
    encoder=Tokenizer.from_file(str(TOKEN))
    def one(text):
        i,=encoder.encode(text,add_special_tokens=False).ids
        return i
    codes={d:one(d) for d in ['east','west']}
    obs={d:read(N/'evaluation'/(d+'-exchange.json')) for d in DOM}
    truth={d:read(N/'panel'/(d+'.json')) for d in DOM}
    rows=[]
    for name in panel['names']:
        d,k=name.split('/')
        f=obs[d][k]['field']
        assert f['reason']=='end' and f['text'] in codes
        rows.append(dict(original=f['text'],expected=truth[d][k]['truth']['answer']))
    return codes,rows

def first_choices(p,x):
    # Output is the tied Stock BF16 input table. The native softcap is monotonic.
    assert 'output.weight' not in p.ts
    size=p.ts['token_embd.weight'].data.shape[0]
    width=x.shape[1]
    best=torch.full((len(x),),-torch.inf)
    ids=torch.zeros(len(x),dtype=torch.long)
    for start in range(0,size,width):
        scores=x@tensor(p,'token_embd',slice(start,start+width)).T
        values,row=scores.max(1)
        ids=torch.where(values>best,row+start,ids)
        best=torch.maximum(best,values)
    cap=float(p.gg.fields['gemma4.final_logit_softcapping'].contents())
    return ids.numpy(),best.numpy(),cap

def partition(p,spec,readout):
    # Direct accounting only. Every addition gets its true suffix of layer
    # scales and the same observed final row denominator, not its own RMS.
    scale=1.;out={}
    with np.load(HERE/'trajectory.npz',allow_pickle=False) as z:
        last=max(map(int,spec['scales']))
        end=z['end'+str(last)].astype(float)
        denom=(np.mean(end*end,axis=1)+p.eps)**.5
        weight=tensor(p,'output_norm').double().numpy()*readout
        def contribution(k):
            return (scale*(z[k].astype(float)@weight)/denom).tolist()
        for key in sorted(spec['scales'],key=int,reverse=True):
            scale*=spec['scales'][key]
            for branch in 'afp':out[branch+key]=contribution(branch+key)
        out['x24']=contribution('x24')
        err=np.max(abs(np.sum(list(out.values()),axis=0)-z['final'].astype(float)@readout))
    return out,float(err)

def main():
    begin=time.monotonic()
    info=read(HERE/'panel.json')
    data=read(HERE/'crossings.json')
    codes,rows=observations(info)
    p=Pack('stock')
    with np.load(HERE/'endpoints.npz',allow_pickle=False) as f:
        tags=list(f.files)
        x=torch.from_numpy(np.stack([f[t] for t in tags]))
    assert set(tags)==set(data['arms'])
    dim=x.shape[-1]
    idx,best,cap=first_choices(p,x.reshape(-1,dim))
    idx=idx.reshape(x.shape[:2]);best=best.reshape(x.shape[:2])
    readout=tensor(p,'token_embd',[codes['east'],codes['west']]).double().numpy()
    scores=x.numpy().astype(float)@readout.T
    part,err=partition(p,data,readout[0]-readout[1])
    native=np.array([codes[r['original']] for r in rows])
    mapping={v:k for k,v in codes.items()}
    arm={}
    for i,t in enumerate(tags):
        arm[t]=dict(first_id=idx[i].tolist(),first=[mapping.get(int(v),'other') for v in idx[i]],
                    maximum=best[i].tolist(),east=scores[i,:,0].tolist(),west=scores[i,:,1].tolist(),
                    margin=(scores[i,:,0]-scores[i,:,1]).tolist())
    matched=idx[tags.index('cube_0000')]==native
    report=dict(codes=codes,cap=cap,rows=rows,cases=len(native),matched=int(matched.sum()),
        mismatch=np.array(info['names'])[~matched].tolist(),arms=arm,
        partition=part,maximum_abs_accounting_error=err,seconds=time.monotonic()-begin,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(HERE/'external.json',report)
    print('original field agreement',int(matched.sum()),'of',len(native),'arms',len(arm),
        'accounting error',err,'elapsed',report['seconds'],flush=True)

if __name__=='__main__':
    deps=[Path(__file__),TOKEN,G,II/'graph.py',HERE/'panel.json',HERE/'trajectory.npz',HERE/'endpoints.npz',
          HERE/'crossings.json',HERE/'crossings.md',*[N/'evaluation'/(d+'-exchange.json') for d in DOM],
          *[N/'panel'/(d+'.json') for d in DOM]]
    with study('external',deps),torch.inference_mode():main()
