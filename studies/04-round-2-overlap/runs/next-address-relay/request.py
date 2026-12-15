"""Field switch extension. The forecast is blind to the designation of the two properties."""
import sys
from pathlib import Path
import itertools
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import HERE, save, read, stage, Pack, LIB, MODEL
from capture import bridge, tokenizer, prefill, field
from pressure import pressure, unrotate

K='Kcur_pos-14'
V='Vcur_normed-14'
Q='Qcur_pos-19'
J='Qcur_pos-24'
H=8
NAMES=('Ann','Bob')
ITEMS=('hat','coat')
COLORS=('red','blue')
TASKS={'scale':('Start at 4. Reply with just the final number.',COLORS,('double','halve'),('8','2')),
       'translate':('Match English colors to Spanish. Face east and turn once. Reply with the final compass direction only.',
                    ('rojo','azul'),('left','right'),('north','south'))}

def bits(n):
    return itertools.product(range(2),repeat=n)

def tag(*xs):return ''.join(map(str,xs))

def prompt(enc,text):
    return [2,105,2364,107]+enc(text)+[106,107,105,4368,107]

def loc(enc,text,block,word):
    cut=text.index(block)+block.index(word)+len(word)
    part=enc(text[:cut])
    assert enc(text)[:len(part)]==part
    return len(part)+3

def build(enc):
    sources={}; menus={}; cases={}
    for i,q,u,j,b in bits(5):
        who,what=NAMES[j],ITEMS[b]
        assignments=[(NAMES[m^i],ITEMS[t^q],COLORS[m^i^t^q^u]) for m,t in bits(2)]
        lines=[f"{person}'s {item} is {color}." for person,item,color in assignments]
        body='\n'.join(lines+[f'Use the {what} color for this person.',f'Name: {who}'])
        pos=[loc(enc,body,line,v[2]) for line,v in zip(lines,assignments)]
        ids=prompt(enc,body)
        key=tag(i,q,u,j,b)
        sources[key]=dict(ids=ids,text=body,facts=pos)
        # Independent table lookup for grading only.
        picked,=[n for n,(person,item,color) in enumerate(assignments) if (person,item)==(who,what)]
        color=assignments[picked][-1]
        for domain,(intro,labels,ops,answers) in TASKS.items():
            for order,assignment in bits(2):
                action=[ops[x^order^assignment] for x in range(2)]
                keys=[labels[x^order] for x in range(2)]
                rules=[f'For {k}, {a} it.' if domain=='scale' else f'For {k}, turn {a}.' for k,a in zip(keys,action)]
                header='\n'.join([intro]+rules)+'\n'
                text=header+body
                rid=domain+tag(order,assignment)
                slots=[loc(enc,text,t,o) for t,o in zip(rules,action)]
                full=prompt(enc,text)
                fixed=dict(ids=full[:slots[-1]+1],rules=slots,text=header)
                assert menus.setdefault(rid,fixed)==fixed
                fp=[loc(enc,text,line,v[2]) for line,v in zip(lines,assignments)]
                addr=keys.index(labels[COLORS.index(color)])
                answer=answers[ops.index(action[addr])]
                cases[rid+'-'+key]=dict(domain=domain,source=key,menu=rid,ids=full,facts=fp,
                    truth=dict(fact=picked,row=addr,answer=answer,alternative=answers[ops.index(action[1-addr])]))
    for book in (sources,cases):
        for key,x in book.items():
            for idx in (-1,-2):
                mate=list(key);mate[idx]=str(1-int(mate[idx]));m=book[''.join(mate)]
                assert x['facts']==m['facts'] and len(x['ids'])==len(m['ids'])
                assert sum(a!=b for a,b in zip(x['ids'],m['ids']))==1
                if book is cases:assert x['truth']['row']!=m['truth']['row']
    return dict(sources=sources,menus=menus,cases=cases)

def observe(t,c,slots=None):
    k=t[K].astype(np.float16).astype(float)
    v=t[V].astype(np.float16).astype(float)
    def attend(l):
        z=t[l][-1].astype(float).reshape(H,-1)@k.T
        e=np.exp(z-z.max(1,keepdims=True))
        return z,e/e.sum(1,keepdims=True)
    z,a=attend(Q)
    fact=c['facts']
    data=dict(values=v[fact],addresses=k[fact],attention=a[:,fact])
    if slots is not None:
        future,p=attend(J)
        def gap(m):return m[:,slots[0]]-m[:,slots[1]]
        data.update(keys=k[slots],sender=gap(z),later=gap(future),mass=gap(p))
    return data

def npz(file,**x):
    with file.open('xb') as fp:np.savez(fp,**x)

def record(part,ctx,m):
    book=HERE/'panel/request.json'
    folder=HERE/'native'/('request-'+part)
    folder.mkdir()
    if part=='split':
        data=build(tokenizer(m))
        save(book,data)
        for key,x in data['sources'].items():
            t,_=prefill(ctx,x['ids'],[K,V,Q])
            npz(folder/(key+'.npz'),**observe(t,x))
        for key,x in data['menus'].items():
            t,_=prefill(ctx,x['ids'],[K])
            npz(folder/(key+'.npz'),keys=t[K][x['rules']].astype(np.float16).astype(float))
    else:
        data=read(book)
        out={}
        for key,x in data['cases'].items():
            t,n=prefill(ctx,x['ids'],[K,V,Q,J],choose=True)
            npz(folder/(key+'.npz'),**observe(t,x,data['menus'][x['menu']]['rules']))
            out[key]=field(ctx,m,n)
        save(HERE/'evaluation/request.json',out)

def predict(part):
    p=Pack('stock')
    out={}
    book=read(HERE/'panel/request.json')
    folder=HERE/'native'/('request-'+part)
    factors=p.fetch('rope_freqs')
    d=2*len(factors)
    base=float(p.gg.fields['gemma4.rope.freq_base'].contents())
    omega=base**(-np.arange(d//2)*2/d)/factors
    O=p.w(19,'attn_output')*p.w(19,'post_attention_norm')[:,None]
    R=p.w(24,'attn_q')*p.w(24,'attn_norm')*np.tile(p.w(24,'attn_q_norm'),H)[:,None]
    def load(key):
        with np.load(folder/(key+'.npz'),allow_pickle=False) as f:
            return {k:f[k] for k in f.files if k in ('attention','values','keys','addresses')}
    pool={}
    def get(key):
        if key not in pool:pool[key]=load(key)
        return pool[key]
    for key,c in book['cases'].items():
        src=get(c['source'] if part=='split' else key)
        dst=get(c['menu'] if part=='split' else key)
        kt=unrotate(dst['keys'],(len(c['ids'])-1)*omega)
        scores=[]
        for ii in ([0,2],[1,3]):
            A=src['attention'][:,ii]
            v=src['values'][ii]
            scores.append(dict(gap=float(pressure(A,v,O,R,kt).sum()),
                               broken=float(pressure(A,v[:,::-1],O,R,kt).sum())))
        out[key]=dict(fields=scores,pressure=sum(z['gap'] for z in scores),
                      reverse=sum(z['broken'] for z in scores),
                      allocation=src['attention'].sum(0).tolist())
    save(HERE/'predictions'/('request-'+part+'.json'),out)

if __name__=='__main__':
    _,label,mode,part=sys.argv
    with stage(label) as ev:
        if mode=='capture':
            api=bridge.API()
            m=api.checked(api.z.ru_load(bytes(MODEL),bytes(LIB)))
            try:
                ctx=bridge.Ctx(api,m)
                try:record(part,ctx,m)
                finally:ctx.close()
            finally:api.z.ru_unload(m)
        else:
            assert mode=='predict'
            predict(part)
