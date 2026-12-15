"""Local contrasts only, not an installed variant or an end-to-end model."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from challenger_test2_turn import (HERE,ROOT,RUN,SRC,WE,local,record,sources,
                                   read,save,operator_for,RIDGE)
from challenger_test2_audit import FILES,doses,external,simulation
from challenger_test1 import Pack,Reader,rms,identity,taps,positions,norm_deriv,P
N=RUN/'stock-natural-memory-regulation'
norm=np.linalg.norm

def counts(a,b):
    # Read raw tensor bytes in row chunks; neither pack is opened for writing.
    assert a.ts.keys()==b.ts.keys()
    by={};changed=Counter()
    for key,x in a.ts.items():
        y=b.ts[key]
        assert x.tensor_type==y.tensor_type and tuple(x.shape)==tuple(y.shape)
        block=key.startswith('blk.')
        role=key.split('.')[2] if block else key
        group=('other' if not block else 'side' if role in ('inp_gate','proj','post_norm')
               else 'gain_scale' if len(x.shape)==1 else 'transformation')
        raw=x.data.view(np.uint8).reshape(-1); revised=y.data.view(np.uint8).reshape(-1)
        different=not all(np.array_equal(raw[k:k+1048576],revised[k:k+1048576])
                          for k in range(0,len(raw),1048576))
        if different:changed[group]+=1
        row=dict(shape=list(map(int,x.shape)),storage=x.tensor_type.name,group=group,changed=different,
                 matched_by_reversion=any(s in key for s in ('inp_gate','proj','post_norm')))
        if len(x.shape)==1 and block:
            u=x.data.reshape(-1).astype(float)
            v=y.data.reshape(-1).astype(float)
            row.update(stock_unique=len(np.unique(u)),v2_unique=len(np.unique(v)),
                       stock_zero=int(sum(u==0)),v2_zero=int(sum(v==0)),delta_norm=float(norm(v-u)))
        by[key]=row
    return dict(changed=dict(changed),reverted_changed=sum(q['changed'] and q['matched_by_reversion'] for q in by.values()),
                total_changed=sum(changed.values()),by_name=by)

def summary(z):
    return dict(min=float(np.min(z)),median=float(np.median(z)),max=float(np.max(z)))

def matrix(X):
    row=norm(X,axis=1);col=norm(X,axis=0)
    s=np.linalg.svd(X,compute_uv=False)
    sq=s*s
    f=sq/sq.sum() if sq.sum() else sq
    return dict(frobenius=float(norm(X)),rows=row.tolist(),cols=col.tolist(),
        zero_rows=int(sum(row==0)),zero_cols=int(sum(col==0)),
        min_nonzero_row=float(min(row[row>0])) if row.any() else None,
        identical_row_norms=len(row)-len(np.unique(row)),spectrum=s.tolist(),
        top1=float(f[0]),top16=float(f[:16].sum()),
        energy_participation=float(1/(f@f)) if f.any() else None)

def compare_rows(a,b):
    prod=norm(a,axis=1)*norm(b,axis=1)
    return [float(x/y) if y else None for x,y in zip((a*b).sum(1),prod)]

def battery(arrays):
    out={}
    for k,(a,b) in arrays.items():
        D=b-a
        out[k]=dict(stock=matrix(a),v2=matrix(b),delta=matrix(D),
          relative_change=float(norm(D)/norm(a)),matched_row_cosines=compare_rows(a,b),
          direction_vs_stock=compare_rows(a,D))
    return out

def branch(reader,x,d,e):
    u=x@reader.G.T
    v=np.sqrt(2/np.pi)
    t=np.tanh(v*u*(1+.044715*u*u))
    y=(.5*u*(1+t)*e)@reader.O.T
    dy=(.5*(1+t+u*(1-t*t)*v*(1+3*.044715*u*u))*(d@reader.G.T)*e)@reader.O.T
    ans=norm_deriv(y,dy,reader.p.eps)*reader.g
    import torch
    E,G,O,g=map(torch.from_numpy,(e,reader.G,reader.O,reader.g))
    def third(a):
        h=(torch.nn.functional.gelu(a@G.T,approximate='tanh')*E)@O.T
        return h*torch.rsqrt((h*h).mean(-1,keepdim=True)+reader.p.eps)*g
    _,check=torch.autograd.functional.jvp(third,torch.from_numpy(x),torch.from_numpy(d))
    error=float(norm(ans-check.numpy())/norm(ans))
    np.testing.assert_allclose(ans,check.numpy(),rtol=1e-8,atol=1e-10)
    return ans,error

def side(a,b,arrays):
    bundle=read(P/'p2_remote_bundle.json')
    z=taps('stock',bundle)[:,:,13]
    x=z[0];d=z[1]-x
    last,={v['arms']['no_hint']['base']['chat_tokens'][-1] for v in bundle['panel']}
    u,v=Reader(a,13),Reader(b,13)
    arrays.update(gate13=(u.G,v.G),projection13=(u.O,v.O))
    out={};rows={}
    for tag,reader in [('stock',u),('v2',v)]:
        for suffix,tok in [('prompt',last),('scaffold',bundle['scaffold_tokens'][-1])]:
            name=tag+'_'+suffix
            rows[name],err=branch(reader,x,d,u.side(tok,identity))
            out[name]=dict(check_relative_error=err,norm=float(norm(rows[name])))
    for key,first,second in [('fixed_side_changed_maps','stock_prompt','v2_prompt'),
        ('stock_changed_side','stock_prompt','stock_scaffold'),('v2_changed_side','v2_prompt','v2_scaffold')]:
        diff=rows[second]-rows[first]
        out[key]=dict(relative_branch=float(norm(diff)/norm(rows[first])),
                      relative_residual=float(norm(diff)/norm(d+rows[first])),
                      branch_by_case=(norm(diff,axis=1)/norm(rows[first],axis=1)).tolist())
    out['cases']=[v['config']['id'] for v in bundle['panel']]
    return out

def scores(p,y,g,k,s):
    n=len(y)
    a=y.reshape(n,p.heads,-1)
    q=a/rms(a,p.eps)*g
    flat=q.reshape(-1,q.shape[-1])
    q=positions(p,flat,np.repeat(np.arange(n),p.heads),s).reshape(q.shape)
    return q.transpose(1,0,2)@k.T

def differences(a,b):
    n=a.shape[-1]
    ok=np.tri(n,dtype=bool)
    def prob(x):
        x=np.where(ok,x,-np.inf)
        exp=np.exp(x-x.max(-1,keepdims=True))
        return exp/exp.sum(-1,keepdims=True)
    d=b-a
    centered=d-(d*ok).sum(-1,keepdims=True)/np.arange(1,n+1)[:,None]
    t=.5*abs(prob(a)-prob(b)).sum(-1)
    return dict(centered_rms=float(np.sqrt(np.mean(centered[:,ok]**2))),
                mean_tv=float(t.mean()),max_tv=float(t.max()),head_tv=t.mean(axis=1).tolist())

def frame(a,b,arrays):
    layout=read(N/'weights-read.json')['layers']
    items=read(N/'native-checks.json')['cases']
    tab={}
    for l in (15,16,19):
        qs=a.w(l,'attn_q');qv=b.w(l,'attn_q')
        ga=a.w(l,'attn_norm');gb=b.w(l,'attn_norm')
        ha=a.w(l,'attn_q_norm');hb=b.w(l,'attn_q_norm')
        for i,(u,v) in enumerate(zip(np.split(qs,a.heads),np.split(qv,b.heads))):
            arrays[f'Q{l}h{i}']=(u,v)
        s=layout[l]['source']
        inputs={};tabs={};maps={}
        for key in items:
            with np.load(N/'baseline'/(key+'.npz'),allow_pickle=False) as data:
                x=data[f'l_out-{l-1}'].astype(float)
            inputs[key]=x/rms(x,a.eps)
        for key,X in inputs.items():
            config,word=key.rsplit('-',1)
            n=len(X)
            with np.load(N/'baseline'/(key+'.npz'),allow_pickle=False) as data:
                k=data[f'Kcur_pos-{s}'].astype(np.float16).astype(float)
                q=data[f'Qcur_pos-{l}'].astype(float).reshape(n,a.heads,-1)
            assert n<=int(a.gg.fields['gemma4.attention.sliding_window'].contents())
            H=X*ga
            h=H@qs.T
            ref=scores(a,h,ha,k,s)
            variants={'native_stock':q.transpose(1,0,2)@k.T,
                      'q':scores(a,H@qv.T,ha,k,s),
                      'gains':scores(a,(X*gb)@qs.T,hb,k,s),
                      'both':scores(a,(X*gb)@qv.T,hb,k,s)}
            for same in [True,False]:
                for omit in [False,True]:
                    group=tuple(i for i in inputs if (i.endswith(word)==same) and
                                (not omit or i.rsplit('-',1)[0]!=config))
                    if group not in maps:
                        bg=np.vstack([inputs[i] for i in group])*ga
                        maps[group]=operator_for(bg,RIDGE)
                    # Evaluate a response, not a changed parameter matrix.
                    z=(H@maps[group])@(qv-qs).T
                    tag=('same' if same else 'other')+('_left_out' if omit else '')
                    variants[tag]=scores(a,h+z,ha,k,s)
            tabs[key]={k:differences(ref,t) for k,t in variants.items()}
            tabs[key]['native_stock']['positions']=n
        tab[str(l)]=tabs
    return tab

def main(ev):
    import torch
    torch.set_num_threads(1)
    with ev.span('research.invocation',attributes={'phase_name':'summary_and_case_audit'}):
        report=dict(dose=doses(),external=external(),simulation=simulation())
        print('Dose',report['dose']['summary'],flush=True)
        print('Counts',report['external']['count_scale_interaction'],flush=True)
        print('Arithmetic',report['external']['arithmetic']['nonple']['transitions'],flush=True)
    with ev.span('research.invocation',attributes={'phase_name':'raw_tensor_inventory'}):
        a,b=Pack('stock'),Pack('harmony_v2')
        inventory=counts(a,b)
        print(inventory['changed'],flush=True)
    arrays={}
    with ev.span('research.invocation',attributes={'phase_name':'gated_side_response'}):
        report['side']=side(a,b,arrays)
    with ev.span('research.invocation',attributes={'phase_name':'fixed_keys_wording_cross'}):
        report['frame']=frame(a,b,arrays)
    with ev.span('research.invocation',attributes={'phase_name':'matrix_audit'}):
        save(local('_weights-read.json'),dict(inventory=inventory,matrices=battery(arrays)))
    save(local('_results.json'),report)

if __name__=='__main__':
    paths=sources()+FILES+[local('_weights.py'),local('_audit.py'),local('_conditional.json'),
           WE/'layerwise_harmony_path.py',WE/'gemma4_trace_graph.py',
           P/'p2_remote_bundle.json',P/'results/tensors_stock.npz',
           N/'weights-read.json',N/'native-checks.json',SRC/'source-bindings.json',
           *sorted((N/'baseline').glob('*.npz'))]
    record('_audit',paths,main)
