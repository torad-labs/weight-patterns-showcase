"""Frozen 19a write -> 19f response, all sender / receiver pairs, no model run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from readback import (np, HERE, RUN, Pack, admit, read, save, norm, cos, stats, ratio,
                      rms, gelu, roundbf, identity, mix, records)

def describe(x):
    return dict(l2=stats(norm(x)), common_squared_share=ratio(np.broadcast_to(x.mean(0),x.shape),x)**2)

def matched(packs):
    root = RUN/'repair-memory-use'
    names = read(root/'declaration.json')['discovery']
    cases = read(root/'cohort.json')
    old = { (r['case'], r['revision'], r['position']):r['measurements']['19']
            for r in read(root/'geometry.json')['rows'] }
    wo = {s:packs[s].w(19,'attn_output') for s in ('stock','iter1','iter3')}
    g = packs['stock'].w(19,'post_attention_norm')
    eps = packs['stock'].eps
    def emit(x,w):
        z=x@w.T
        return z/rms(z,eps)*g
    rows = []
    for name in names:
        pos=np.arange(cases[name]['prompt_length']-1, cases[name]['prefix_len'])
        for s in wo:
            with np.load(root/'native'/f'{s}_{name}.npz',allow_pickle=False) as d:
                x=mix(d,pos,packs[s].heads)
                a=d['attn_post_norm-19'][pos].astype(float)
            if s=='stock':
                base=a
                continue
            own=emit(x,wo[s])
            crossed=emit(x,wo['stock'])
            delta=own-crossed
            inherited=crossed-base
            for event,j in (('last_prompt',slice(0,1)),('last_shared',slice(-1,None)),('shared_predictions',slice(None))):
                prev=old[name,s,event]
                local=prev['local_output_weights']
                natural=prev['natural_write']
                rows.append(dict(case=name,revision=s,event=event,n=len(a[j]),
                    native_local=local['length'],native_total=natural['length'],
                    local_over_total=local['length']/natural['length'],
                    local_along_total=local['along'],local_total_cos=local['cosine'],
                    native_inherited=prev['query']['target_length'],
                    reconstructed_local=float(np.linalg.norm(delta[j])),
                    reconstruction_relative_to_native_write=ratio(own[j]-a[j],a[j]),
                    local_amplitude_ratio=float(np.linalg.norm(delta[j]))/local['length'],
                    local_inherited_cos=float(cos(delta[j].ravel(), inherited[j].ravel()))))
    return rows

def branch(p):
    gi,go = p.w(19,'ffn_norm'),p.w(19,'post_ffw_norm')
    gate,up,down = [p.w(19,k) for k in ('ffn_gate','ffn_up','ffn_down')]
    def f(x,cast):
        z=cast(x/rms(x,p.eps)*gi)
        h=cast(gelu(z@gate.T)*(z@up.T))
        u=h@down.T
        return u/rms(u,p.eps)*go
    return f

def self_rows(x):
    return x[np.arange(len(x)),np.arange(len(x))][:,None,:]

def measure(dx,s):
    ref=self_rows(dx)
    total=dx+s[:,None,:]
    return dict(response_over_signal=norm(dx)/norm(s)[:,None],
        response_cos_to_own=cos(dx,ref),
        response_cos_to_signal=cos(dx,s[:,None,:]),
        output_over_signal=norm(total)/norm(s)[:,None],
        output_cos_to_own=cos(total,self_rows(total)),
        change_over_own=norm(dx-ref)/norm(ref),
        nonparallel_over_response=np.sqrt(np.maximum(0,1-cos(dx,ref)**2)))

def masks(labels):
    a=np.array([r[0] for r in labels]); role=np.array([r[1] for r in labels])
    same_case=a[:,None]==a[None,:]
    same_role=role[:,None]==role[None,:]
    return dict(own=same_case & same_role, other_question_same_role=~same_case & same_role,
                same_question_other_role=same_case & ~same_role, other_both=~same_case & ~same_role,
                prompt_to_prompt=(role[:,None]=='prompt') & same_role & ~same_case)

def cross(packs,ev):
    labels,x,skip,a,f=records()
    y=skip+a
    S=packs['stock']
    g=S.w(19,'post_attention_norm')
    def att(p):
        z=x@p.w(19,'attn_output').T
        return z/rms(z,S.eps)*g
    a0=att(S)
    signals={k:att(p)-a0 for k,p in packs.items() if k!='stock'}
    role=np.array([r[1] for r in labels])
    groups=masks(labels)
    out=dict(rows=labels,group_sizes={k:int(m.sum()) for k,m in groups.items()},
             attention_replay_error=ratio(a0-a,a), FFN_replay_error={},signals={},receivers={})
    tables={}
    for name,s in signals.items():
        out['signals'][name]={k:describe(s[role==k]) for k in ('speed','depth','prompt')}
        tables[name+'_strength']=norm(s)
    references={}
    for receiver,p in packs.items():
        with ev.span('research.invocation', attributes={'phase_name':'fixed_write_by_receiver','receiver':receiver}):
            F=branch(p)
            for mode,cast in [('smooth',identity),('rounded_operands',roundbf)]:
                base=F(y,cast)
                key=receiver+'_'+mode
                if receiver=='stock':
                    out['FFN_replay_error'][mode]=ratio(base-f,f)
                out['receivers'][key]={}
                for sender,s in signals.items():
                    pulse=s[:,None,:]
                    changed=F((y[None,:,:]+pulse).reshape(-1,S.width),cast)
                    dx=changed.reshape(len(s),len(y),-1)-base
                    metrics=measure(dx,s)
                    if receiver=='stock':
                        references[sender,mode]=dx
                    else:
                        stock=references[sender,mode]
                        metrics.update(map_cos_to_stock=cos(dx,stock),
                            map_difference_over_stock=norm(dx-stock)/norm(stock),
                            map_gain_over_stock=norm(dx)/norm(stock))
                    if mode=='smooth':
                        references[sender,'last']=dx
                    else:
                        smooth=references[sender,'last']
                        metrics.update(precision_cos=cos(dx,smooth),
                            rounding_error_over_smooth=norm(dx-smooth)/norm(smooth))
                    out['receivers'][key][sender]={k:{n:stats(v[m]) for n,v in metrics.items()}
                                                   for k,m in groups.items()}
                    for n,v in metrics.items():
                        tables[f'{key}__{sender}__{n}']=v
            del F
    with (HERE/'state-crosses.npz').open('xb') as f:
        np.savez_compressed(f,**tables)
    save(HERE/'receiver-summary.json',out)

if __name__=='__main__':
    ev=admit(HERE,'state-function')
    ok=False
    try:
        packs={s:Pack(s) for s in read(HERE/'declaration.json')['models']}
        with ev.span('research.invocation',attributes={'phase_name':'six_common_histories'}):
            save(HERE/'matched-history.json',matched(packs))
        cross(packs,ev)
        ok=True
    finally:
        ev.close('FINISHED' if ok else 'FAILED')
