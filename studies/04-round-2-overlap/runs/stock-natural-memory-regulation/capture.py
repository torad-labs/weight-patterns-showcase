"""Stock CPU; natural prefix arrays and crossed finite responses. No vocabulary or logits API."""
from pathlib import Path
import ctypes as ct
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"stock-regulatory-relationships"))
from common import ROOT, Pack, Recorder, bf, ranks, rms, gelu, roundbf, read, sha
from census import row_col_norms
import json

LAYERS=(15,16,19)
BANK={15:13,16:13,19:14}
WORDS=("channel","reordered")
AXES={"speed":2,"depth":1}
def name(i): return f"novel-v{(5,7)[(i%4)//2]}-d{1+i%2}-{WORDS[i//4]}"
def key(n,l):return f"{n}-{l}"
def savej(path,d):
    with path.open("x") as f:json.dump(d,f,separators=(",",":"),allow_nan=False);f.write("\n")
def savez(path,d):
    with path.open("xb") as f:np.savez_compressed(f,**d)
def loadz(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def shift(x):return np.concatenate((x[1:],x[-1:]))
def sources(path):
    for item in read(path):
        assert sha(ROOT/item["record"])==item["sha256"],item["record"]
def recorder(out,phase):
    return Recorder(out/f"observability/{phase}/events.jsonl",dict(project="weight-patterns",run=HERE.name,
      operation="natural-memory-"+phase,model_sha256=read(HERE/"declaration.json")["model_sha256"],declaration_sha256=sha(HERE/"declaration.json")))
def weights(p):
    src=HERE.parent/"stock-regulatory-relationships/coordinate-weight-norms.npz"
    rows=[]
    with np.load(src) as f:
        g,w,a=(f[k] for k in ("post_ffn_gain_abs","raw_query_col","attn_input_gain_abs"))
    pattern=p.field("gemma4.attention.sliding_window_pattern")
    first=p.n-int(p.field("gemma4.attention.shared_kv_layers"))
    assert {l:(l if l<first else first-(2 if pattern[l] else 1)) for l in LAYERS}==BANK
    for l in range(p.n):
        rec=dict(layer=l,source=l if l<first else first-(2 if pattern[l] else 1),
                 hidden=p.wt(l,"ffn_gate").shape[0],q_width=p.wt(l,"attn_q").shape[0],
                 heads=p.heads,windowed=bool(pattern[l]),reciprocal_rank=None)
        if l:
            rec["reciprocal_rank"]=float(np.corrcoef(ranks(-g[l-1]),ranks(w[l]*a[l]))[0,1])
        if l in (14,*LAYERS):
            assert np.array_equal(g[l-1],abs(p.g(l-1,"post_ffw_norm")))
            assert np.array_equal(a[l],abs(p.g(l,"attn_norm")))
            assert np.array_equal(w[l],row_col_norms(p.wt(l,"attn_q"),0))
            wo=p.wt(l,"attn_output")
            rec["output_projection_head_frobenius"]=[float(np.sqrt(np.sum(bf(t)**2,dtype=float))) for t in np.split(wo,p.heads,axis=1)]
        rows.append(rec)
    return dict(source_sha=sha(src),first_shared=first,kv_heads=p.field("gemma4.attention.head_count_kv"),
                width=p.width,epsilon=p.eps,sliding_window=p.field("gemma4.attention.sliding_window"),layers=rows)
def taps(p):
    d={}
    for l in (13,14):
        h=p.wt(l,"attn_k").shape[0]
        for n in ("Kcur_pos","Vcur_normed"):d[key(n,l)]=h
    for l in LAYERS:
        d[key("Qcur_pos",l)]=p.wt(l,"attn_q").shape[0]
        for n,i in (("l_out",l-1),("attn_post_norm",l),("ffn_post_norm",l)):d[key(n,i)]=p.width
    return d
class Prefix:
    def __init__(self,p,threads,m):
        self.d=taps(p); self.api=ct.CDLL(str(HERE/"prefix.so"));z=self.api
        z.nr_error.restype=ct.c_char_p;v=ct.c_void_p
        z.nr_open.argtypes=[ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,ct.POINTER(ct.c_char_p),v]
        z.nr_run.argtypes=[v,ct.c_int,ct.POINTER(v),ct.POINTER(v)];z.nr_close.restype=None
        nms=(ct.c_char_p*len(self.d))(*(k.encode() for k in self.d)); dims=np.array(list(self.d.values()),dtype=np.int32)
        self.check(z.nr_open(bytes(p.path),bytes(ROOT/"dependencies/llama-cpp-build"),threads,m,len(dims),nms,dims.ctypes.data))
        self.calls=0
    def check(self,code):
        if code:raise RuntimeError(self.api.nr_error().decode())
    def run(self,ids,patch):
        tok=np.asarray(ids,dtype=np.int32); n=len(tok)
        out={k:np.empty((n,w),np.float32) for k,w in self.d.items()}
        for k,v in patch.items():
            assert v.dtype==np.float32 and v.flags.c_contiguous and v.shape==out[k].shape,k
        pointers=ct.c_void_p*len(out)
        self.check(self.api.nr_run(tok.ctypes.data,n,pointers(*(patch[k].ctypes.data if k in patch else None for k in out)),pointers(*(v.ctypes.data for v in out.values()))))
        for k,v in patch.items():assert np.array_equal(out[k],v),k
        self.calls+=1
        return out

def main(raw,reader,out):
    sources(HERE/"source-bindings.json")
    (out/"baseline").mkdir(parents=True,exist_ok=False);(out/"crosses").mkdir()
    ev=recorder(out,"capture");eng=None;ok=False
    try:
        p=Pack(reader);w=weights(p);savej(out/"weights-read.json",w)
        refs=read(HERE.parent/"frozen-energy-generalization/paired-outcomes.json")["records"]
        prompts=[]; hashes={}
        for i in range(8):
            c=name(i);ref=refs["original/"+c]["records"]["case.json"];f=raw/ref["record"]
            assert sha(f)==ref["sha256"]
            obj=read(f);assert obj["id"]==c
            prompts.append(np.array(obj["tokens"],np.int32));hashes[c]=ref["sha256"]
        eng=Prefix(p,4,max(map(len,prompts))); ck={}
        with ev.span("research.invocation",attributes={"phase_name":"natural_prefix_capture","backend":"CPU"}):
            for i,ids in enumerate(prompts):savez(out/"baseline"/(name(i)+".npz"),eng.run(ids,{}))
        wanted=[key(n,l) for l in LAYERS for n in ("attn_post_norm","ffn_post_norm")]
        for i,ids in enumerate(prompts):
            c=name(i);base=loadz(out/"baseline"/(c+".npz"));n=len(ids)
            with ev.span("research.invocation",attributes={"phase_name":"matched_memory_crosses","formulation":c}):
                fixed={k:v for k,v in base.items() if k not in wanted}
                old={k:(shift(v) if k.startswith(("Qcur_pos-","l_out-")) else v) for k,v in fixed.items()}
                no=eng.run(ids,fixed)
                err=max(float(np.max(abs(no[k]-base[k]))) for k in no);assert err==0,(c,err)
                del no
                shifted=eng.run(ids,old);cross={}; ck[c]=dict(noop_max_abs=err,n=n,slots={})
                for k in wanted:cross["old_"+k]=shifted[k]
                for axis,mask in AXES.items():
                    m=i^mask; pos=np.flatnonzero(ids!=prompts[m]);assert len(pos)==1,(c,axis,pos)
                    j=int(pos[0]); ck[c]["slots"][axis]=j
                    with np.load(out/"baseline"/(name(m)+".npz")) as mate:
                        val={}
                        for s in (13,14):
                            k=key("Vcur_normed",s);val[k]=base[k].copy();val[k][j]=mate[k][j]
                    for route,control,ref in (("new",fixed,base),("old",old,shifted)):
                        resp=eng.run(ids,control|val)
                        for k in wanted:
                            dx=resp[k]-ref[k]
                            assert not np.any(dx[:j]),(c,axis,k,"upstream difference")
                            cross[f"{axis}_{route}_{k}"]=dx
                    ck[c][axis+"_value_norms"]=[float(np.linalg.norm((val[key("Vcur_normed",s)][j]-base[key("Vcur_normed",s)][j]).astype(float))) for s in (13,14)]
                savez(out/"crosses"/(c+".npz"),cross); print("Recorded",c,flush=True)
        savej(out/"native-checks.json",dict(prefix_replays=eng.calls,cases=ck,prompt_hashes=hashes));ok=True
    finally:
        if eng:eng.api.nr_close()
        ev.close("FINISHED" if ok else "FAILED")
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else HERE)
