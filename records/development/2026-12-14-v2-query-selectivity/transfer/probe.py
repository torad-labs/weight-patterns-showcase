"""Generalization of a single-site activation contrast; no weight changes or decoding."""
import torch

def complete(rows,drop,rise):
    b,d,r=rows
    if drop==rise or not len(b)==len(d)==len(r):
        raise ValueError('not an independent square')
    for y,i in ((d,drop),(r,rise)):
        if [j for j,(u,v) in enumerate(zip(b,y)) if u!=v]!=[i]:
            raise ValueError('an unrelated slot changed')
    j=d.copy()
    j[rise]=r[rise]
    return [b,d,r,j]

def anchors(ix,axis,high):
    bit=2**axis
    return (ix|bit) if high else (ix&~bit)

def margins(x):
    # Leading dimensions optional. Each template: A then R, each 00,10,01,11.
    b,d,r,j=x.unflatten(-2,(-1,2,4)).unbind(-2)
    n=lambda t:t.norm(dim=-1)
    return torch.stack((n(d-b)-n(r-b),n(j-r)-n(j-d)),-1)*x.new_tensor([[1.],[-1.]])

def run(pack,rows,qmaps):
    import graph
    from replay import merge_io
    from star import query
    buf_templates=rows['templates']
    buf=rows['control']
    rows=[buf[i] for i in (1,5,9,13,2,6,10,14)]
    for sample in buf_templates:
        for role in ('A','R'):
            rows.extend(complete(sample[role],sample['drop'],sample['rise']))
    assert len(rows)==15*8
    h=graph.Prefix(pack,rows)
    saved=qmaps()
    result=dict(paths=len(rows),trie_nodes=len(h.ids),arms={})
    with torch.inference_mode():
        init=h.embed[h.rev]
        for l in range(13):
            layer=graph.Layer(h,l,pack,None,'stock')
            k,v=layer.bank(init)
            a=init+layer.write(h.all_mix(layer.query(init,h.pos),k,v))
            init=layer.exit(a+layer.ffn(a),h.side(l,True))
        for name,ops in [('stock',{}),('V2',saved)]:
            x=init
            banks={}
            for l in range(13,25):
                layer=graph.Layer(h,l,pack,None,'stock')
                if l<=14:
                    k,v=layer.bank(x)
                    banks[l]=k[h.index],v[h.index]
                if l==14:
                    x=x[h.last]
                q=query(layer,x,h.pos if l==13 else h.end,ops.get(l,layer.Q))
                if l==13:
                    mix=h.all_mix(q,k,v)
                else:
                    mix=graph.keyed_mix(q,*banks[layer.src],h.end)[0]
                a=x+layer.write(mix)
                if l==24:
                    break
                x=layer.exit(a+layer.ffn(a),h.side(l,l==13))
            levels=merge_io(x,a).double()
            natural=levels[:,:-3]
            key,value=banks[14]
            obs=dict(turn=margins(natural).tolist(),gain=margins(levels[:,-3:-2]).tolist(),
                     crossed={})
            for axis,tag in enumerate(('drop','rise')):
                contrast=[]
                for anchor in (0,1):
                    donor=anchors(torch.arange(len(x)),axis,anchor)
                    assert torch.equal(h.end[donor],h.end)
                    other=graph.keyed_mix(q[donor],key,value,h.end)[0]
                    # Each row uses its own key/value memory and receiving state.
                    # A and R are separate; altering R cannot change an A input.
                    masks=torch.eye(8,dtype=torch.bool)[:,None,:,None]
                    parts=torch.where(masks,other.reshape(len(x),8,-1),mix.reshape(len(x),8,-1))
                    writes=layer.write(parts.flatten(0,1).flatten(1)).reshape(8,len(x),-1)
                    recipient=x.expand_as(writes)
                    observed=merge_io(recipient,recipient+writes).double()
                    contrast.append(dict(turn=margins(observed[...,:-3]).tolist(),
                                         gain=margins(observed[...,-3:-2]).tolist()))
                obs['crossed'][tag]=contrast
            result['arms'][name]=obs
    return result
