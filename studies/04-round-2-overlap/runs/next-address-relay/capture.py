"""Stock activation acquisition; separate first-line execution record. Never score here."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import HERE, RUN, ROOT, MODEL, LIB, ARCH, USES, read, save, stage
from puzzles import curate
sys.path.insert(0,str(RUN/'repair-memory-use'))
import behavior as bridge

REFERENCE=ROOT/'records/development/2026-12-02-faraday-p2-probe/p2_remote_bundle.json'
BATCH=32
EVENTS=('cue','end')
for s,group in USES.items():
    for j in group:
        w=ARCH['layers'][j]['q_width']
        bridge.DIMS[f'Qcur_pos-{j}']=w
        if j!=group[-1]:
            bridge.DIMS[f'attn_post_norm-{j}']=ARCH['width']
TAPS=[k for k in bridge.DIMS if not k.startswith('l_out')]
KEYS=[k for k in TAPS if k.startswith('Kcur_pos')]

def tokenizer(m):
    dll=ct.CDLL(str(LIB/'libllama.so'))
    V,I=ct.c_void_p,ct.c_int32
    vocab=dll.llama_model_get_vocab
    vocab.argtypes=[V]; vocab.restype=V
    tok=dll.llama_tokenize
    tok.argtypes=[V,ct.c_char_p,I,ct.POINTER(I),I,ct.c_bool,ct.c_bool]; tok.restype=I
    v=vocab(m)
    def encode(text):
        data=text.encode()
        ids=(I*(len(data)+1))()
        n=tok(v,data,len(data),ids,len(ids),False,False)
        assert n>=0
        return list(ids[:n])
    arm=read(REFERENCE)['panel'][0]['arms']['no_hint']['base']
    assert [2,105,2364,107]+encode(arm['prompt'])+[106,107,105,4368,107]==arm['chat_tokens']
    return encode

def prefill(ctx,ids,taps,choose=False,patch=None):
    ctx.reset()
    batches=[]
    for i in range(0,len(ids),BATCH):
        z,n=ctx.step(ids[i:i+BATCH],capture=taps,choose=choose and i+BATCH>=len(ids),
                     patch={k:v[i:i+BATCH] for k,v in (patch or {}).items()})
        batches.append(z)
    return {k:np.concatenate([z[k] for z in batches]) for k in taps},n

def field(ctx,m,n):
    emitted=b''
    reason='batch'
    for t in range(BATCH):
        if ctx.a.z.ru_eog(m,n):
            reason='end';break
        emitted+=ctx.a.token_bytes(m,n)
        if b'\n' in emitted.lstrip():
            reason='line';break
        if t+1<BATCH:
            _,n=ctx.step([n],choose=True)
    return dict(text=emitted.decode(errors='replace'),reason=reason)

def slices(taps,c):
    out={}
    for s,group in USES.items():
        K=taps[f'Kcur_pos-{s}'].astype(np.float16).astype(float)
        for slot,pos in c['positions'].items():
            if slot in ('rules','aliases'):
                out[f'k{s}_{slot}']=K[pos]
        if f'Vcur_normed-{s}' not in taps:continue
        V=taps[f'Vcur_normed-{s}'].astype(np.float16).astype(float)
        for slot in ('facts','owners'):
            out[f'v{s}_{slot}']=V[c['positions'][slot]]
        for l in group:
            H=ARCH['layers'][l]['heads']
            for e in EVENTS:
                j=c[e]
                q=taps[f'Qcur_pos-{l}'][j].astype(float).reshape(H,-1)
                score=q@K[:j+1].T
                exp=np.exp(score-score.max(1,keepdims=True))
                mass=exp/exp.sum(1,keepdims=True)
                for slot,pos in c['positions'].items():
                    out[f'a{l}_{e}_{slot}']=mass[:,pos]
                    out[f'l{l}_{e}_{slot}']=score[:,pos[0]]-score[:,pos[1]]
                if l!=group[-1]:
                    out[f'w{l}_{e}']=taps[f'attn_post_norm-{l}'][j].copy()
    for e in EVENTS:out[e]=c[e]
    return out

def write_npz(path,values):
    with path.open('xb') as fp:np.savez(fp,**values)

def capture(ctx,m,family,part):
    panel=HERE/'panel'/(family+'.json')
    dest=HERE/'native'/family/part
    dest.mkdir(parents=True,exist_ok=True)
    if part=='split':
        cases=curate(family,tokenizer(m))
        panel.parent.mkdir(exist_ok=True)
        save(panel,cases)
        for kind in ['source_only','body']:
            seen={}
            for k,v in cases.items():
                c=v['inputs'][kind]
                if kind=='body':
                    tag='rule'+k[2:4]
                    ids=c['ids'][:c['positions']['rules'][-1]+1]
                    taps=KEYS
                else:
                    tag='source'+k[:2]+k[-1]
                    ids=c['ids']
                    taps=TAPS
                if tag in seen:
                    assert seen[tag]==ids
                    continue
                seen[tag]=ids
                trace,_=prefill(ctx,ids,taps)
                write_npz(dest/(tag+'.npz'),slices(trace,c))
        print(family,'isolated contexts complete',flush=True)
    else:
        answers={}
        for k,v in read(panel).items():
            c=v['inputs']['body']
            trace,n=prefill(ctx,c['ids'],TAPS,True)
            write_npz(dest/(k+'.npz'),slices(trace,c))
            answers[k]=field(ctx,m,n)
        (HERE/'evaluation').mkdir(exist_ok=True)
        save(HERE/'evaluation'/(family+'.json'),answers)
        print(family,'joined',len(answers),flush=True)

if __name__=='__main__':
    _,label,part,*families=sys.argv
    with stage(label) as ev:
        api=bridge.API()
        m=api.checked(api.z.ru_load(bytes(MODEL),bytes(LIB)))
        try:
            ctx=bridge.Ctx(api,m)
            try:
                for f in families:
                    with ev.span('research.invocation',attributes={'phase_name':part,'family':f}):
                        capture(ctx,m,f,part)
            finally:ctx.close()
        finally:api.z.ru_unload(m)
