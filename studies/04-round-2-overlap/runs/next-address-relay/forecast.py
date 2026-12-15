"""Only earlier sender reads, keys, values, and fixed maps. Batch the path expansion."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import HERE, USES, Pack, stage, read, save
from pressure import pressure, unrotate

def load(folder):
    # No labels or emitted answers. Read every supplied ordered pair.
    data=[]
    cases=read(HERE/'panel'/(folder.parent.name+'.json'))
    def arrays(file):
        with np.load(folder/(file+'.npz'),allow_pickle=False) as z:
            return {k:z[k] for k in z.files if not ('_rules' in k or '_aliases' in k) or k.startswith('k')}
    if folder.name=='split':
        from itertools import product
        def keys(n):return [''.join(b) for b in product('01',repeat=n)]
        rules={i:arrays('rule'+i) for i in keys(2)}
        sources={i:arrays('source'+i) for i in keys(3)}
        for key in cases:
            data.append({**sources[key[:2]+key[-1]],**rules[key[2:4]]})
    else:
        data=[arrays(key) for key in cases]
    return {k:np.stack([row[k] for row in data]) for k in data[0]},list(cases)

def compute(p,arr,ev):
    H=p.heads; W=p.width
    result={}
    for bank,readers in USES.items():
        K=arr[f'k{bank}_rules']
        d=K.shape[-1]
        global_bank=d==2*len(p.fetch('rope_freqs'))
        factors=p.fetch('rope_freqs') if global_bank else np.ones(d//2)
        freq='gemma4.rope.freq_base'+('' if global_bank else '_swa')
        omega=float(p.gg.fields[freq].contents())**(-np.arange(d//2)*2/d)/factors
        slow=np.tile(factors!=1,2)
        for a,b in zip(readers,readers[1:]):
            O=p.w(a,'attn_output')*p.w(a,'post_attention_norm')[:,None]
            Q=p.w(b,'attn_q')*p.w(b,'attn_norm')*np.tile(p.w(b,'attn_q_norm'),H)[:,None]
            def route(v,A):
                diff=(A[:,:,0]-A[:,:,1])[:,:,None]*(v[:,0]-v[:,1])[:,None]
                return np.stack([diff[:,h]@m.T for h,m in enumerate(np.split(O,H,axis=1))],axis=1)
            def ask(keys):
                delta=keys[:,0]-keys[:,1]
                return np.stack([delta@m for m in np.split(Q,H,axis=0)],axis=1)
            for e in ('cue','end'):
                label=f'{a}_{e}_'
                phase=arr[e][:,None,None]*omega
                key=unrotate(K,phase)
                V=arr[f'v{bank}_facts']
                A=arr[f'a{a}_{e}_facts']
                write=route(V,A)
                address=ask(key)
                def combine(w,x):return w@x.transpose(0,2,1)
                path=combine(write,address)
                # Numerical equivalence with the scalar expansion on the actual first input.
                np.testing.assert_allclose(path[0],pressure(A[0],V[0],O,Q,key[0]),
                    rtol=np.sqrt(np.finfo(float).eps),atol=np.finfo(float).eps*W*np.max(abs(path[0])))
                result[label+'path']=path
                result[label+'alias']=combine(write,ask(unrotate(arr[f'k{bank}_aliases'],phase)))
                result[label+'reverse']=combine(route(V[:,:,::-1],A),address)
                result[label+'owner']=combine(route(arr[f'v{bank}_owners'],arr[f'a{a}_{e}_owners']),address)
                result[label+'whole']=combine(arr[f'w{a}_{e}'][:,None,:],address)
                result[label+'selection']=A[:,:,0]-A[:,:,1]
                if global_bank:
                    result[label+'slow']=combine(write,ask(key*slow))
                    result[label+'normal']=combine(write,ask(key*(~slow)))
            del O,Q
    ev.metric('forecast_rows',len(K))
    return result

if __name__=='__main__':
    _,name,part,*families=sys.argv
    with stage(name) as ev:
        p=Pack('stock')
        for family in families:
            dest=HERE/'predictions'/family
            dest.mkdir(exist_ok=True,parents=True)
            arr,order=load(HERE/'native'/family/part)
            pred=compute(p,arr,ev)
            with (dest/(part+'.npz')).open('xb') as out:np.savez(out,**pred)
            gaps=pred['19_cue_path'].sum((1,2))
            save(dest/(part+'.json'),{i:dict(pressure=float(x),row=0 if x>0 else 1 if x<0 else None)
                                         for i,x in zip(order,gaps)})
            print('recorded',family,len(gaps),flush=True)
