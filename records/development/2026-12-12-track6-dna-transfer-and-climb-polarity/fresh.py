"""Detached CPU history collection, never a training or slice-scoring module.
One checkpoint at a time; no tokens, outcomes, or weights from another trajectory.
"""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,ROOT,GRAPH,CONFIG,stage,reopen,read,save
from graph import torch,np,Prefix,Layer,tensor,F,layout,rms_norm,D
WINDOW=layout['sliding_window']

def visibility(end,n,window):
    delta=end[:,None]-torch.arange(n)
    return delta>=0 if window is None else (delta>=0)&(delta<window)

def update(a,pos,x):
    a[torch.arange(len(pos)),pos]=x

def gather(h,models,nctx):
    x=h.embed[h.rev];banks={}
    for i,l in enumerate(models):
        if l.src==i:
            k,v=l.bank(x)
            buf=[]
            for a in [k,v]:
                n=a.shape[-1];m=torch.zeros(len(h.end),nctx,n)
                m[:,:h.index.shape[1]]=a[h.index];buf.append(m)
            banks[i]=buf
        if i<14:
            a=l.write(h.all_mix(l.query(x,h.pos),k,v));side=h.side(i,True)
        else:
            if i==14:x=x[h.last]
            a=l.read(x,[u[:,:h.index.shape[1]] for u in banks[l.src]])[0];side=h.side(i,False)
        x=l.exit(x+a+l.ffn(x+a),side)
    return banks,x

def advance(p,h,layers,banks,ids,pos,table):
    initial=table[ids]*np.sqrt(D)
    per=tensor(p,'per_layer_token_embd',ids.numpy()).view(len(ids),len(layers),h.n)
    y=F.linear(initial,h.shared).view_as(per)*D**-.5
    side=(rms_norm(y,h.gain,h.eps)+per*h.n**.5)*2**-.5
    x=initial
    n=int(pos.max())+1
    masks={w:~visibility(pos,n,w)[:,None,:] for w in (None,WINDOW)}
    for i,l in enumerate(layers):
        k,v=banks[l.src]
        if l.src==i:
            hn=rms_norm(x,l.A,h.eps)
            key=h.rotate(rms_norm(F.linear(hn,l.K),l.gk,h.eps),pos,i)
            update(k,pos,key.half().float())
            update(v,pos,rms_norm(F.linear(hn,l.V),None,h.eps).half().float())
        mask=masks[WINDOW if layout['layers'][i]['windowed'] else None]
        logits=(l.query(x,pos)@k[:,:n].transpose(1,2)).masked_fill(mask,-torch.inf)
        a=l.write((logits.softmax(-1)@v[:,:n]).flatten(1))
        x=l.exit(x+a+l.ffn(x+a),side[:,i])
    return x

def run(tag):
    start=time.monotonic()
    prompts=read(H/'prompts.json');p=reopen(tag)
    active=list(prompts);eog=set(read(CONFIG)['eos_token_id'])
    seq=[a['ids'] for a in prompts.values()]
    nctx=max(len(a['ids'])+a['external_limit'] for a in prompts.values())
    h=Prefix(p,seq);ends=h.end.clone()
    layers=[Layer(h,i,p,None,'stock') for i in range(len(layout['layers']))]
    table=tensor(p,'token_embd');gain=tensor(p,'output_norm')
    banks,x=gather(h,layers,nctx)
    output={k:dict(ids=[],ended=False) for k in prompts}
    print('prefill',tag,len(active),round(time.monotonic()-start,2),flush=True)
    while active:
        idx=F.linear(rms_norm(x,gain,p.eps),table).argmax(1)
        keep=[]
        for i,(name,t) in enumerate(zip(active,idx.tolist())):
            row=output[name];row['ids'].append(t)
            row['ended']=t in eog
            if not row['ended'] and len(row['ids'])<prompts[name]['external_limit']:keep.append(i)
        if not keep:break
        if len(keep)!=len(active):
            for k,(a,b) in banks.items():banks[k]=[a[keep],b[keep]]
            idx=idx[keep];ends=ends[keep]
            active=[active[i] for i in keep]
        ends=ends+1
        x=advance(p,h,layers,banks,idx,ends,table)
    elapsed=time.monotonic()-start
    save(H/('fresh-'+tag+'.json'),dict(rows=output,seconds=elapsed,
         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(tag,'ended',sum(a['ended'] for a in output.values()),'events',sum(len(a['ids']) for a in output.values()),'s',elapsed,flush=True)
if __name__=='__main__':
    tag=sys.argv[1]
    paths=[Path(__file__),H/'test_capture.py',H/'prompts.json',CONFIG,*GRAPH,
           ROOT/'dependencies/llama.cpp-f089c9c/src/llama-hparams.h']
    with stage('fresh-'+tag,paths),torch.inference_mode():run(tag)
