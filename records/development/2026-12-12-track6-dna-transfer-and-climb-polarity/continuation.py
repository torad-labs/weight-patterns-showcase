"""Detached end-to-end control on read-only views of existing output maps."""
import sys,time,resource
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,V,GRAPH,CONFIG,TOKEN,stage,reopen,read,save,SUITE
from fresh import torch,Prefix,Layer,layout,tensor,F,rms_norm,gather,advance
from fresh_fields import physics,number,SOURCE
from tokenizers import Tokenizer

def capture(mask):
    start=time.monotonic()
    a=reopen('stock');b=reopen('best')
    keys=set(read(V/'factorial.json')['sites'][mask])
    # No mutation of either pack. Only the exposed O or down tensor view changes.
    p=SimpleNamespace(ts={k:(b.ts[k] if k in keys else v) for k,v in a.ts.items()},
                      gg=a.gg,eps=a.eps)
    prompts=read(H/'prompts.json');names=list(prompts)
    stop=set(read(CONFIG)['eos_token_id'])
    nctx=max(len(z['ids'])+z['external_limit'] for z in prompts.values())
    h=Prefix(p,[z['ids'] for z in prompts.values()]);ends=h.end.clone()
    layers=[Layer(h,i,p,None,'stock') for i in range(len(layout['layers']))]
    w=tensor(p,'token_embd');g=tensor(p,'output_norm')
    banks,x=gather(h,layers,nctx)
    result={k:dict(ids=[],ended=False) for k in prompts}
    while names:
        y=F.linear(rms_norm(x,g,p.eps),w).argmax(1);live=[]
        for i,(k,token) in enumerate(zip(names,y.tolist())):
            r=result[k];r['ids'].append(token);r['ended']=token in stop
            if not r['ended'] and len(r['ids'])<prompts[k]['external_limit']:live.append(i)
        if not live:break
        if len(live)!=len(names):
            for k,(u,v) in banks.items():banks[k]=[u[live],v[live]]
            y=y[live];ends=ends[live];names=[names[i] for i in live]
        ends=ends+1
        x=advance(p,h,layers,banks,y,ends,w)
    tok=Tokenizer.from_file(str(TOKEN));archive=read(H/'archive.json')
    for k,row in result.items():
        ids=row['ids'];ended=row['ended']
        text=tok.decode(ids[:-1] if ended else ids,skip_special_tokens=False)
        if k in archive['physics']:s=physics(text,ended,archive['physics'][k]['truth'])
        else:s=number(text,ended,archive['index'][k])
        row.update(**s,content=text)
    obs=dict(mask=mask,rows=result,seconds=time.monotonic()-start,
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(H/('continuation-'+mask+'.json'),obs)
    print('mask',mask,'seconds',obs['seconds'],'ended',sum(r['ended'] for r in result.values()),flush=True)
if __name__=='__main__':
    m=sys.argv[1];assert m in ('1','62','8','32')
    with stage('continuation-'+m,[Path(__file__),H/'continuation-plan.md',H/'fresh.py',H/'fresh_fields.py',
        H/'prompts.json',H/'archive.json',H/'forks.json',V/'factorial.json',CONFIG,TOKEN,SUITE,SOURCE,*GRAPH]),torch.inference_mode():
        capture(m)
