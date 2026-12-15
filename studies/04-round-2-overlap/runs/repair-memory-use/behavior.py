"""Evaluation only. Continue every counterfactual freely; donors never see or choose the next ID."""
from pathlib import Path
import ctypes as ct, hashlib, sys, random
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from study import *
V=ct.c_void_p; I=ct.c_int; SP=ct.c_char_p; VP=ct.POINTER(V); IP=ct.POINTER(I)
class API:
    def __init__(self):
        z=self.z=ct.CDLL(str(HERE/'behavior_cpu.so'))
        def decl(n,args,ret):fn=getattr(z,'ru_'+n);fn.argtypes=args;fn.restype=ret
        decl('error',[],SP);decl('load',[SP,SP],V);decl('unload',[V],None)
        decl('context',[V,I,I],V);decl('clear',[V],None);decl('free',[V],None)
        decl('step',[V,V,I,I,ct.POINTER(SP),IP,VP,VP,IP],I)
        decl('eog',[V,I],ct.c_bool);decl('piece',[V,I,V,I],I)
    def checked(self,a):
        if not a:raise RuntimeError(self.z.ru_error().decode())
        return a
    def token_bytes(self,m,i):
        buf=ct.create_string_buffer(512);n=self.z.ru_piece(m,i,buf,len(buf))
        if n<0:buf=ct.create_string_buffer(-n);n=self.z.ru_piece(m,i,buf,len(buf))
        assert n>=0;return buf.raw[:n]
B=['Kcur_pos-13','Vcur_normed-13','Kcur_pos-14','Vcur_normed-14']
X='l_out-14';Q=['Qcur_pos-15','Qcur_pos-16']
DIMS=dict(zip(B+[X]+Q,[256,256,512,512,1536,2048,2048]))
class Ctx:
    def __init__(self,a,m):
        self.a=a;self.p=a.checked(a.z.ru_context(m,4,2048))
    def reset(self):self.a.z.ru_clear(self.p)
    def close(self):self.a.z.ru_free(self.p)
    def step(self,ids,*,capture=(),patch=None,choose=False):
        ids=np.ascontiguousarray(ids,np.int32);patch=patch or {};keys=sorted(set(capture)|patch.keys())
        outs={k:np.empty((len(ids),DIMS[k]),np.float32) for k in capture}
        for k,x in patch.items():assert x.shape==(len(ids),DIMS[k]) and x.dtype==np.float32 and x.flags.c_contiguous
        m=len(keys);nm=(SP*m)(*(k.encode() for k in keys));width=(I*m)(*(DIMS[k] for k in keys))
        def ptr(d):return (V*m)(*(d[k].ctypes.data if k in d else None for k in keys))
        nx=I();rc=self.a.z.ru_step(self.p,ids.ctypes.data,len(ids),m,nm,width,ptr(patch),ptr(outs),ct.byref(nx) if choose else None)
        if rc:raise RuntimeError(self.a.z.ru_error().decode())
        return outs,nx.value if choose else None
# A cache hit means the ENTIRE consumed history and numerical batching match.
# If a later step misses, replay skipped chunks on this context with their original shapes.
class Ref:
    def __init__(self,ctx,memo):self.ctx=ctx;self.memo=memo;self.idx=0;ctx.reset()
    def at(self,parts,key):
        if key in self.memo:return self.memo[key]
        for i in range(self.idx,len(parts)-1):self.ctx.step(parts[i])
        out=self.ctx.step(parts[-1],capture=DIMS)[0];self.idx=len(parts)
        self.memo[key]=out
        return out
ARMS={
 'stock':('stock',None),'iter3':('iter3',None),
 'stock_with_iter3_queries':('stock','queries'),'iter3_with_stock_queries':('iter3','queries'),
 'stock_with_iter3_banks':('stock','banks'),'iter3_with_stock_banks':('iter3','banks'),
 'iter3_suffix_on_stock':('iter3','banks_boundary'),'stock_suffix_on_iter3':('stock','banks_boundary')}
def main():
    admit('behavior');rows=read(HERE/'cohort.json');wide={x['id']:x for x in read(RUNS/'wide-overlap/members.json')}
    paths=HERE/'behavior';paths.mkdir();(paths/'raw').mkdir()
    a=API();z=a.z;models={s:a.checked(z.ru_load(bytes(MODELS[s]),bytes(ROOT/'dependencies/llama-cpp-build'))) for s in ('stock','iter3')}
    # Two untouched sources, one independent recipient context per model, not four copies of weights.
    native={s:Ctx(a,m) for s,m in models.items()};mixed={s:Ctx(a,m) for s,m in models.items()}
    ev=recorder('behavior');completed=False;blind={};keymap={};checks={}
    try:
        for c in D['behavior']:
            meta=rows[c];prompt=wide[c]['tokens'];limit=wide[c]['max_tokens']
            assert 0<len(prompt) and len(prompt)+limit<=2048
            memo={s:{} for s in models}
            for arm,(s,mode) in ARMS.items():
                other='stock' if s=='iter3' else 'iter3';refs={v:Ref(native[v],memo[v]) for v in models}
                target=mixed[s];target.reset();parts=[];out=[];h=bytes(32);calls=0;ended=False
                def consume(ids,choose):
                    nonlocal h,calls
                    parts.append(ids);buf=np.asarray(ids,'<i4').tobytes();h=hashlib.sha256(h+buf).digest()
                    if mode is None:
                        got,tok=target.step(ids,capture=DIMS,choose=choose)
                        memo[s][h]=got
                        return tok
                    donor=refs[other].at(parts,h)
                    if mode=='queries':patch={k:donor[k] for k in Q}
                    else:
                        boundary=refs[s].at(parts,h) if mode=='banks' else donor
                        patch={k:donor[k] for k in B}|{X:boundary[X]}
                    calls+=1
                    return target.step(ids,patch=patch,choose=choose)[1]
                with ev.span('research.invocation',attributes={'phase_name':'free_behavior','case':c,'arm':arm}):
                    for i in range(0,len(prompt),32):nxt=consume(prompt[i:i+32],i+32>=len(prompt))
                    while len(out)<limit:
                        out.append(nxt)
                        if z.ru_eog(models[s],nxt):ended=True;break
                        if len(out)<limit:nxt=consume([nxt],True)
                    content=b''.join(a.token_bytes(models[s],t) for t in (out[:-1] if ended else out))
                    uid=hashlib.sha256(c.encode()+b'\0'+content).hexdigest()[:16]
                    result=dict(case=c,arm=arm,tokens=out,ended=ended,stopped_limit=not ended,patched_calls=calls,content=content.decode('utf8','replace'),code=uid)
                    save(paths/'raw'/f'{c}--{arm}.json',result)
                    blind[uid]=dict(code=uid,parameters=meta['parameters'],completed_generation=ended,text=result['content'])
                    keymap[c+'/'+arm]=uid
                    print('completed',c,arm,len(out),'EOG' if ended else 'limit',flush=True)
            # Own-state replacement on every prompt row plus first free decode must reproduce
            # both next choices on each machine-native control (prefix and single-row schedules).
            for s in models:
                control=read(paths/'raw'/f'{c}--{s}.json')['tokens']
                x,y=native[s],mixed[s];x.reset();y.reset()
                first=None
                for i in range(0,len(prompt),32):
                    chunk=prompt[i:i+32];last=i+32>=len(prompt);v,k=x.step(chunk,capture=DIMS,choose=last)
                    _,j=y.step(chunk,patch=v,choose=last);assert k==j
                    if last:first=k
                assert first==control[0]
                v,k=x.step([first],capture=DIMS,choose=True);_,j=y.step([first],patch=v,choose=True)
                assert k==j==control[1];checks[c+'/'+s]=[first,k]
        ordered=list(blind.values());random.SystemRandom().shuffle(ordered)
        save(paths/'masked.json',ordered);save(paths/'arm-key.json',keymap);save(paths/'self-controls.json',checks)
        completed=True
    finally:
        ev.close('FINISHED' if completed else 'FAILED')
        for d in (native,mixed):
            for obj in d.values():obj.close()
        for m in models.values():z.ru_unload(m)
if __name__=='__main__':main()
