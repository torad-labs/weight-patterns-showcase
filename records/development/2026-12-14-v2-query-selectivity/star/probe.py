"""Frozen graph replay and finite changes of existing query activations only."""
import torch
import numpy as np

def paired_masks(q, axis):
    # Cells are little endian (drop, rise); bit h takes the mate on head h.
    i=torch.arange(4)
    mates=torch.stack((i & ~(1<<axis),i | (1<<axis)))
    masks=(torch.arange(256)[:,None] >> torch.arange(8)) & 1
    return torch.where(masks[None,:,None,:,None].bool(),q[mates][:,None],q[None,None])

def order(a):
    b,d,r,j=a.unbind(-2)
    length=lambda x: x.norm(dim=-1)
    return torch.stack([length(r-b)-length(d-b), length(j-d)-length(j-r)],-1)

def describe(m):
    ok=(m>0).all(-1)
    masks=torch.nonzero(ok.all(0)).flatten().tolist()
    n=min((x.bit_count() for x in masks),default=None)
    return dict(min_count=n,minimal_masks=[x for x in masks if x.bit_count()==n],
                all_mask_count=len(masks),by_anchor=ok.sum(1).tolist(),
                by_cardinality=[sum(x.bit_count()==k for x in masks)for k in range(9)],
                ties=int((m==0).sum()),raw=m.tolist())

def query(layer,x,pos,Q):
    from graph import rms_norm,H
    h=rms_norm(x,layer.A,layer.h.eps)
    p=torch.nn.functional.linear(h,Q).view(len(x),H,-1)
    return layer.h.rotate(rms_norm(p,layer.gq,layer.h.eps),pos,layer.l)

def local(layer,x,bank,Q):
    from replay import merge_io
    from graph import keyed_mix
    q=query(layer,x,layer.h.end,Q)
    mix,s=keyed_mix(q,*bank,layer.h.end)
    y=x+layer.write(mix)
    return merge_io(x,y),q,mix.reshape(16,8,-1)

def clamps(layer,x,bank,q,mix,native):
    from graph import keyed_mix
    from replay import merge_io
    ix=torch.arange(2,16,4)
    p=layer.h.end[ix]
    trials={}
    for axis,name in enumerate(('drop','rise')):
        # SDPA factorizes over heads. Only two possible donor queries per
        # head; keys and values are always from the recipient at that cell.
        bits=1<<axis
        donors=[ix[torch.arange(4)&~bits],ix[torch.arange(4)|bits]]
        chosen=[keyed_mix(q[mate],bank[0][ix],bank[1][ix],p)[0].view(4,8,-1)for mate in donors]
        own=mix[ix]
        variants=paired_masks(q[ix],axis)
        m=torch.arange(256)[:,None]>>(torch.arange(8))
        masks=(m&1).bool()[None,:,None,:,None]
        assert torch.equal(variants[:,0],q[ix].expand(2,-1,-1,-1))
        assert all(torch.equal(variants[t,-1],q[z]) for t,z in enumerate(donors))
        read=torch.where(masks,torch.stack(chosen)[:,None],own[None,None])
        w=layer.write(read.flatten(0,2).flatten(1)).view(2,256,4,-1)
        base=x[ix].expand_as(w)
        obs=merge_io(base,base+w)
        margins=order(obs[...,:-3].double())
        gains=order(obs[...,-3:-2].double())
        error=float((obs[:,0]-native[ix]).abs().max())
        trials[name]=dict(turn=describe(margins),gain=describe(gains),no_swap_max=error,
                          max_margin_error=float((margins[:,0]-order(native[ix,:-3].double())).abs().max()))
    return trials

def run(pack,rows,saved):
    import graph, replay, measures
    h=graph.Prefix(pack,rows)
    assert h.index.shape==(16,177) and len(h.ids)==596 and h.end.tolist()==[176,175,175,174]*4
    sites=(22,23,24)
    labels=['live']+list(replay.ROLES)
    recorded={}
    def trace(arm):
        index={l:0 for l in sites}
        class Reader(graph.Layer):
            def query(self,x,pos):
                if arm and self.l in saved:
                    return query(self,x,pos,saved[self.l])
                return super().query(x,pos)
            def read(self,x,kv):
                if self.l in sites:
                    tag=labels[index[self.l]]
                    index[self.l]+=1
                    if tag in ('live','010'):
                        recorded[arm,self.l,tag]=(x,kv)
                return super().read(x,kv)
        cap=replay.propagate(pack,h,Reader,'cpu')
        assert all(k==len(labels) for k in index.values())
        checks={k:[float(a[...,0].max()),int(a[...,1].sum())]for k,a in cap.items()if k.startswith('check_')}
        assert all(x==[0.,0] for x in checks.values())
        return cap,checks

    with torch.inference_mode():
        base,c0=trace(0)
        edit,c1=trace(1)
        assert np.array_equal(base['a0'].view('u4'),edit['a0'].view('u4'))
        assert np.array_equal(base['early'][:26].view('u4'),edit['early'][:26].view('u4'))
        results=dict(controls=[c0,c1],same_prefix_merges=26,zero_a=True,paths=136,
                     tensor_count=len(pack.ts),by_model={},sites={})
        for name,cap in (('stock',base),('V2',edit)):
            metrics=measures.metrics(cap,base)
            curves,counts=measures.readout(metrics)
            results['by_model'][name]=dict(counts=counts,curves={
                key:{k:v.tolist()for k,v in curves[key].items()}for key in ('111','010','110','011','100')})
        for l in sites:
            layer=graph.Layer(h,l,pack,None,'stock')
            for route in ('live','010'):
                key=f'{l}a/{route}'
                cross=results['sites'][key]=dict(factorial={},clamp={})
                natural=[]
                for i in range(8):
                    code=f'{i:03b}'
                    a,b,c=map(int,code)
                    x=recorded[a,l,route][0]
                    bank=recorded[b,l,route][1]
                    op=saved[l] if c else layer.Q
                    z,q,mix=local(layer,x,bank,op)
                    arr=z.double().numpy().reshape(1,4,4,-1)[...,:-2]
                    stat=measures.summarize(arr)
                    g=measures.role_gap(arr)[0]
                    if i==0:
                        ref=g
                        stock_bank=bank
                    item=dict(G=float(np.linalg.norm(g[:-1])),gain=float(g[-1]),
                              dG=float(np.linalg.norm(g[:-1]-ref[:-1])),
                              turn=stat['turn'][0,:,:4].tolist(),signed_gain=stat['gain'][0,:,:4].tolist(),
                              margins=measures.ordering(stat['turn'])[0].tolist())
                    cross['factorial'][code]=item
                    if i in (0,7):
                        tag='stock' if not i else 'V2'
                        live=dict(measures.views(base if not i else edit))['111' if route=='live' else route]
                        j=l*2 if route=='live' else (l-20)*2
                        assert np.array_equal(arr[0],live[j])
                        cross['clamp'][tag]=clamps(layer,x,bank,q,mix,z)
                        natural.append((q,mix))
                cross['bank_max_change']=[float((a-b).abs().max()) for a,b in zip(stock_bank,bank)]
                cross['query_mix_delta_per_head']=[(edited-old).double().norm(dim=-1).reshape(4,4,8).tolist()
                                                    for old,edited in zip(*natural)]
        return results
