"""Fitting-only geometry. Compute both families of witnesses before reading saved query matrices."""
import math
import torch
import torch.nn.functional as F
import numpy as np

def mask(pos,n,window):
    age=pos[:,None]-torch.arange(n)
    return (age>=0)&(age<window)

def support(rows):
    m=rows.detach().double()
    _,s,v=torch.linalg.svd(m,full_matrices=False)
    return v[s>s.max()*max(m.shape)*torch.finfo(m.dtype).eps].T.contiguous()

def round_radius(w):
    # Upper envelope for the interval that first rounds to FP32 and then BF16.
    # Use the larger gap even at a binade boundary, and allow flushed subnormals.
    _,e=torch.frexp(w.double().abs())
    unit=torch.ldexp(torch.ones_like(w,dtype=torch.float64),e-1)
    return torch.where(w==0,torch.full_like(unit,torch.finfo(torch.float32).tiny),
                       unit*(2.**-8+2.**-24))

def inspect_space(delta,radius,u,v):
    # delta has shape (query output, normalized input).
    left=u.T@delta
    right=delta@v
    both=left@v
    err=delta-u@both@v.T
    box=err.abs()*radius
    witness=err*delta-box
    return dict(output_rank=u.shape[1],input_rank=v.shape[1],
        output_sq=float(left.square().sum()),input_sq=float(right.square().sum()),
        joint_sq=float(both.square().sum()),residual_sq=float(err.square().sum()),
        max_orthogonal_residue=float((u.T@err@v).abs().max()) if both.numel() else 0.,
        gap=float(witness.sum()),box=float(box.sum()))

def projected_inputs(rows,contrast,groups,ridge):
    x=rows.double()
    moment=sum(x[s].T@x[s]/len(s)for s in groups)/len(groups)
    metric=moment+torch.eye(x.shape[1],dtype=x.dtype)*(ridge*moment.trace()/x.shape[1])
    return {k:(support(x[t]),support(torch.linalg.solve(metric,x[t].T).T)) for k,t in contrast.items()}

def routing(h,l,layer,x):
    from graph import rms_norm
    z=rms_norm(x,layer.A,h.eps)
    k=h.rotate(rms_norm(F.linear(z,layer.K),layer.gk,h.eps),h.pos,l)
    return k,rms_norm(F.linear(z,layer.V),None,h.eps)

def capture(model,rows):
    # Long histories: the original four-mate trie never needs window truncation.
    # Here replay each recorded sequence with the model's actual causal mask.
    import graph
    D,H=graph.D,graph.H
    traces=rows['fit']+rows['background']
    ids=[]; segments=[]; select=[]; steps=[]; pos=[]
    for v in traces:
        seq=v['prefix']+v['continuation'][:-1]
        offset=len(ids)
        ids.extend(seq)
        segments.append(slice(offset,len(ids)))
        pos.extend(range(len(seq)))
        select.extend(range(offset+len(v['prefix'])-1,len(ids)))
        steps.append(len(v['continuation']))
    length=sum(steps[:len(rows['fit'])])
    pick=torch.tensor(select)
    assert length==14768 and len(pick)-length==2672
    class Dense:
        rotate=graph.Prefix.rotate
        side=graph.Prefix.side
    h=Dense()
    h.pos=torch.tensor(pos)
    h.u,h.rev=torch.unique(torch.tensor(ids),return_inverse=True)
    h.eps=model.eps
    h.embed=graph.tensor(model,'token_embd',h.u.numpy())*math.sqrt(D)
    h.shared=graph.tensor(model,'per_layer_model_proj')
    h.gain=graph.tensor(model,'per_layer_proj_norm')
    h.per=graph.tensor(model,'per_layer_token_embd',h.u.numpy())
    h.n=h.per.shape[1]//len(graph.layout['layers'])
    h.rope=graph.tensor(model,'rope_freqs')
    h.scale=[float(model.gg.fields['gemma4.rope.freq_base'+s].contents()) for s in ('','_swa')]
    x=h.embed[h.rev]
    memory={}; records={}; mixtures={}; turns=[]
    for l in range(27):
        layer=graph.Layer(h,l,model,None,'stock')
        if l==13:
            x13=x.clone()
        if l<=14:
            kv=routing(h,l,layer,x)
            if l in (13,14):
                memory[l]=kv
        k,v=memory[layer.src] if l>14 else kv
        z=graph.rms_norm(x,layer.A,h.eps)
        if l>=13:
            records[l]=z[pick]
        query=layer.query(x,h.pos)
        mix=torch.empty((len(x),query.shape[1]*query.shape[2]),dtype=x.dtype)
        for s in segments:
            q=query[s].transpose(0,1)
            n=s.stop-s.start
            win=graph.layout['sliding_window'] if graph.layout['layers'][l]['windowed'] else n
            m=mask(h.pos[s],n,win)
            y=F.scaled_dot_product_attention(q,k[s][None].expand_as(q),v[s][None].expand_as(q),attn_mask=m,scale=1.)
            mix[s]=y.transpose(0,1).flatten(1)
        if l>=13:
            mixtures[l]=mix[pick[:length]]
        if l==26:
            break
        a=x+layer.write(mix)
        f=a+layer.ffn(a)
        if l==0 or 21<=l<=24:
            r=pick[:length]
            aa=F.normalize(a[r],dim=-1)
            turns.append(aa-F.normalize(x[r],dim=-1))
            if l:
                turns.append(F.normalize(f[r],dim=-1)-aa)
        x=layer.exit(f,h.side(l,True))
    return h,segments,pick,steps[:len(rows['fit'])],torch.stack(turns,1),memory,x13,records,mixtures

def contrast(t):
    # Attention 21, FFN 21, attention 24, FFN 24.
    return t[:,[7,8]]-t[:,[1,2]]

def witnesses(model,h,segments,pick,loc,targets,turns,memory,x13,mixtures):
    import graph
    rows=torch.cat(list(targets.values()))
    donors=torch.tensor(loc['donor_global_rows'][rows.numpy()])
    target=contrast(turns)[donors].mean(1)-contrast(turns)[rows]
    ids=pick[rows]
    offsets=torch.tensor([segments[i].start for i in loc['w_m']]).repeat(len(targets))
    pos=h.pos[ids]
    assert torch.equal(offsets+pos,ids)
    cols=torch.arange(int(pos.max())+1)
    index=offsets[:,None]+torch.minimum(pos[:,None],cols)
    x=x13[ids].detach().requires_grad_()
    banks={k:tuple(y[index]for y in pair)for k,pair in memory.items()}
    taps={}; actions={}; attn=[]; control={}
    for l in range(13,27):
        layer=graph.Layer(h,l,model,None,'stock')
        z=graph.rms_norm(x,layer.A,h.eps)
        if l==14:
            key=h.rotate(graph.rms_norm(F.linear(z,layer.K),layer.gk,h.eps),pos,l)
            val=graph.rms_norm(F.linear(z,layer.V),None,h.eps)
            banks[14]=tuple(torch.where((cols==pos[:,None])[:,:,None],u[:,None],p)
                            for u,p in zip((key,val),banks[14]))
        kp,vp=banks[layer.src]
        raw=F.linear(z,layer.Q)
        taps[l]=raw
        q=h.rotate(graph.rms_norm(raw.view(len(x),graph.H,-1),layer.gq,h.eps),pos,l)
        win=graph.layout['sliding_window'] if graph.layout['layers'][l]['windowed'] else len(cols)
        s=q@kp.transpose(-1,-2)
        m=mask(pos,len(cols),win)
        mix=(s.masked_fill(~m[:,None],-torch.inf).softmax(-1)@vp).flatten(1)
        control[l]=float((mix.detach()-mixtures[l][rows]).abs().max())
        diff=mixtures[l][donors].mean(1)-mixtures[l][rows]
        actions[l]=torch.autograd.grad(mix,raw,diff,retain_graph=True)[0].detach()
        if l==26:
            break
        a=x+layer.write(mix)
        f=a+layer.ffn(a)
        if l in (21,24):
            an=F.normalize(a,dim=-1)
            attn.append(torch.stack([an-F.normalize(x,dim=-1),F.normalize(f,dim=-1)-an],1))
        x=layer.exit(f,h.side(l,True)[ids])
    bif=attn[1]-attn[0]
    t_error=float((bif.detach()-contrast(turns)[rows]).abs().max())
    gradients=torch.autograd.grad(bif,list(taps.values()),target,allow_unused=True)
    bases={tag:{}for tag in targets}
    for l,g in zip(taps,gradients):
        assert (g is None)==(l>24)
        if g is None:
            g=torch.zeros_like(actions[l])
        for tag,u,v in zip(targets,g.detach().chunk(len(targets)),actions[l].chunk(len(targets))):
            bases[tag][l]={'turn':support(u),'bank':support(v),'union':support(torch.cat([u,v]))}
    return bases,dict(max_mix_error=control,max_turn_contrast_error=t_error)

def run(model,rows,qmaps):
    import graph,localizer
    from time import monotonic
    start=monotonic()
    with torch.no_grad():
        h,segments,pick,steps,turns,memory,x13,records,mixtures=capture(model,rows)
        times={'capture':monotonic()-start}
        clean=np.array([z['clean']for z in rows['fit']])
        loc=localizer.localize_cohort_steps(turns,steps,clean,device=torch.device('cpu'))
        times['localized']=monotonic()-start
    targets={}
    for tag,choose in [('peak',np.argmax),('trough',np.argmin)]:
        targets[tag]=torch.tensor([a+int(choose(loc['z_emerge'][a:b])) for i in loc['w_m']
                                   for a,b in [loc['offsets'][i]]])
    outputs,errors=witnesses(model,h,segments,pick,loc,targets,turns,memory,x13,mixtures)
    del memory,mixtures,x13
    correct=np.repeat(clean,steps)
    active=loc['gamma']>0
    groups=[np.flatnonzero(correct),np.flatnonzero(~correct & ~active),np.arange(len(correct),len(pick))]
    inputs={l:projected_inputs(z,targets,groups,0.1)for l,z in records.items()}
    # Freeze both subspaces without inspecting the historical candidate.
    times['spaces_frozen']=monotonic()-start
    saved=qmaps()
    n=len(loc['w_m'])
    results=dict(times=times,replay_error=errors,groups=list(map(len,groups)),n_active=int(active.sum()),
           rows={k:v.tolist() for k,v in targets.items()},complete_support=n,
           peak_scores=loc['z_emerge'][targets['peak'].numpy()].tolist(),
           tau=float(loc['tau_emerge']),layers={})
    for l,w in saved.items():
        base=graph.tensor(model,f'blk.{l}.attn_q').double()
        delta=w.double()-base
        radius=round_radius(w)
        s=torch.linalg.svdvals(delta)
        d=dict(stock_sq=float(base.square().sum()),installed_sq=float(delta.square().sum()),
           changed=int(torch.count_nonzero(delta)),best_rank_n_sq=float(s[:n].square().sum()),
           top_sq=float(s[0]**2),spectrum=s.tolist(),comparisons={})
        for tag in targets:
            d['comparisons'][tag]={}
            for source,u in outputs[tag][l].items():
                d['comparisons'][tag][source]={unit:inspect_space(delta,radius,u,v)
                     for unit,v in zip(('raw','moment'),inputs[l][tag])}
        results['layers'][l]=d
    times['scored']=monotonic()-start
    return results
