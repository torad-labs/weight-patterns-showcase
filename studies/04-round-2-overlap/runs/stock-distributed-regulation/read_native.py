"""CPU Stock endpoint replay; no score/answer readout. Supply the verified archive and trusted gguf-py."""
import ctypes as ct
import json
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"stock-regulatory-relationships"))
from common import Pack, Panel, Recorder, ROOT, read, sha, split, compare
Z="l_out-20";Y="pe_in-20";LAYERS=range(21,35)
A,F,P="attn_post_norm","ffn_post_norm","per_layer_embd_out"
TAPS=["l_out-19"]+[f"{k}-{l}" for l in range(20,35) for k in (A,F,P,"attn_out","pe_in","l_out") if not (l==34 and k=="l_out")]
ix={k:i for i,k in enumerate(TAPS)}
def b(x,k,l):return x[ix[f"{k}-{l}"]]
def row(x,k):return x[ix[k]]
def vlen(x):return float(np.linalg.norm(x))
def sim(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    aa,bb=vlen(a),vlen(b)
    return float(a@b/(aa*bb)) if aa and bb else None
def normrel(a,b):
    n=vlen(b);return vlen(a)/n if n else None
def dump(dest,obj):
    with dest.open("x") as f:json.dump(obj,f,allow_nan=False,separators=(",",":"));f.write("\n")
def unit(v):
    n=np.linalg.norm(v,axis=1,keepdims=True)
    return np.divide(v,n,out=np.zeros_like(v),where=n!=0)
def impulse(to,fr):return to.astype(float)-fr.astype(float)
def ptr(x):return x.ctypes.data_as(ct.c_void_p)

class Engine:
    def __init__(self,p,nt):
        self.lib=ct.CDLL(str(HERE/"endpoint.so"));lib=self.lib
        lib.er_error.restype=ct.c_char_p
        lib.er_open.argtypes=[ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_char_p)]
        lib.er_prefix.argtypes=[ct.c_void_p,ct.c_int];lib.er_run.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        lib.er_close.restype=None
        names=(ct.c_char_p*len(TAPS))(*(s.encode() for s in TAPS))
        self.w=self.check(lib.er_open(bytes(p.path),bytes(ROOT/"dependencies/llama-cpp-build"),nt,len(TAPS),names))
        assert self.w==p.width;self.calls=0
    def check(self,ret):
        if ret<0:raise RuntimeError(self.lib.er_error().decode())
        return ret
    def prefix(self,tokens):
        tok=np.ascontiguousarray(tokens,dtype=np.int32);self.check(self.lib.er_prefix(ptr(tok),len(tok)))
    def run(self, patches=None):
        patches=patches or {}
        ids=np.array([ix[k] for k in patches],dtype=np.int32)
        # Caller supplies activation values, never weights or vocabulary tensors.
        val=np.ascontiguousarray(list(patches.values()),dtype=np.float32)
        rows=np.empty((len(ix),self.w),np.float32)
        self.check(self.lib.er_run(ptr(ids),len(ids),ptr(val),ptr(rows)));self.calls+=1
        assert np.isfinite(rows).all()
        for k,target in patches.items():assert np.array_equal(row(rows,k),np.float32(target)),k
        return rows

def gram(t):
    m=t@t.T;g=unit(t)@unit(t).T;e=float(np.trace(m))
    return {"lengths":np.sqrt(m.diagonal()).tolist(),"gram":m.tolist(),"cosines":g.tolist(),
            "cross_over_solo_energy":(float(m.sum())-e)/e if e else None,"net_length":vlen(t.sum(0))}
def geometry(old,new):
    out={}
    for l in LAYERS:
        V=np.stack([b(old,k,l) for k in (A,F,P)]);W=np.stack([b(new,k,l) for k in (A,F,P)])
        oldm,newm=gram(V),gram(W)
        Wamp=unit(V)*np.linalg.norm(W,axis=1,keepdims=True);e=float(np.sum(W*W))
        out[str(l)]={"before":oldm,"after":newm,
          "direction_contribution_to_net_squared_over_solo_energy":float((np.sum(W.sum(0)**2)-np.sum(Wamp.sum(0)**2))/e) if e else None,
          "max_abs_pair_cos_change":float(np.max(abs(np.array(oldm["cosines"])-newm["cosines"])[np.triu_indices(3,1)]))}
    return out

def pair_read(vals):
    base,u,v,joint=[x.astype(float) for x in vals]
    u,v,joint=u-base,v-base,joint-base
    mixed=joint-u-v;scale=vlen(u)+vlen(v);conditional=joint-u
    return dict(u_norm=vlen(u),v_norm=vlen(v),joint_norm=vlen(joint),mixed_norm=vlen(mixed),
                mixed_over_solos=vlen(mixed)/scale if scale else None,
                solo_cos=sim(u,v),conditional_v_cos=sim(v,conditional),
                conditional_v_gain=normrel(conditional,v)),(u,v,mixed)
def compare_pair(x,y):
    U,V,M=x;u,v,m=y;den=float(U@U+V@V)
    k=float((u@U+v@V)/den) if den else 0
    return {"solo_fitted_common_gain":k,"mixed_cos":sim(M,m),"mixed_after_subtracting_scaled_old_over_new_solos":vlen(m-k*M)/(vlen(u)+vlen(v)),
            "mixed_before_after_l2_diff":vlen(m-M)}
def contexts(base,depth,p):
    val=row(base,Y).astype(float);branch=b(base,F,20).astype(float);post=p.g(20,"post_ffw_norm")
    states={"original":val}
    for j in (195,1207):
        s=(branch[j]/post[j])**2/p.width
        db,_=split(branch,j,np.asarray(s),0,branch[j]);states[f"remove_{j}"]=val+db
        if j==195:
            other=(b(depth,F,20)[j]/post[j])**2/p.width
            k=float(np.sqrt((1-other)/(1-s)));d=(k-1)*branch;d[j]=0
            states["mate_share_195"]=val+d
    return states

def main(raw,reader,out,nt):
    dec=read(HERE/"declaration.json")
    for f in dec["source_bindings"]:assert sha(ROOT/f["record"])==f["sha256"],f["record"]
    if any((out/f).exists() for f in ("baseline.npz","path-geometry.json","observability/events.jsonl")):raise RuntimeError("Use a fresh output directory.")
    out.mkdir(parents=True,exist_ok=True)
    tr=Recorder(out/"observability/events.jsonl",dict(project="weight-patterns",run=HERE.name,operation="cpu-distributed-regulation",model_sha256=dec["model_sha256"],declaration_sha256=sha(HERE/"declaration.json")))
    ok=False;engine=None
    try:
        with tr.span("research.invocation",attributes={"backend":"CPU","role":"fixed-history endpoint counterfactual"}):
            p=Pack(reader);panel=Panel(raw);engine=Engine(p,nt);E=engine.run
            mates={k:np.zeros(len(panel.ids),int) for k in ("depth","speed")}
            for key,i,j in panel.edges():
                m=mates["depth" if "depth" in key else "speed"];m[i],m[j]=j,i
            bases=[]
            for cid,_,tokens in panel.cases:
                engine.prefix(tokens);bases.append(E())
            np.savez_compressed(out/"baseline.npz",ids=panel.ids,taps=TAPS,rows=bases)
            path={};rel={};checks={};raw_pairs={};retained={}
            for i,(cid,_,tokens) in enumerate(panel.cases):
                with tr.span("research.invocation",attributes={"phase_name":"endpoint_crosses","formulation":cid}):
                    engine.prefix(tokens);base=bases[i];y=row(base,Y).astype(float)
                    dmate=bases[mates["depth"][i]];dep=impulse(row(dmate,Y),row(base,Y))
                    spd=impulse(row(bases[mates["speed"][i]],Y),row(base,Y))
                    direct=np.zeros_like(y);direct[195]=-float(b(base,F,20)[195])
                    signals={"full_195":direct,"depth":dep,"speed":spd,"axis195_at_depth_size":direct*(vlen(dep)/vlen(direct))}
                    states=contexts(base,dmate,p)
                    ck={"prefix_replay_max_abs":float(abs(E()-base).max()),"noop_write_max_abs":float(abs(E({Y:y})-base).max()),
                        "fresh_vs_archived_y_relative":normrel(y-panel.y[i],panel.y[i]),"max_upstream_drift":0.,
                        "max_native_add_disagreement":0.,"direct_and_depth_norms":[vlen(direct),vlen(dep)],
                        "state_y_shifts":{k:vlen(v-y) for k,v in states.items()}}
                    if ck["prefix_replay_max_abs"]!=0 or ck["noop_write_max_abs"]!=0:raise RuntimeError(f"Nonrepeatable base endpoint {cid}: {ck}")
                    clean={sig:E({Y:y+v}) for sig,v in signals.items()}
                    old={s:impulse(t,base) for s,t in clean.items()};path[cid]={};rel[cid]={}
                    def note(t):
                        ck["max_upstream_drift"]=max(ck["max_upstream_drift"],float(abs(row(t,"l_out-19")-row(base,"l_out-19")).max()))
                        for l in LAYERS:
                            ck["max_native_add_disagreement"]=max(ck["max_native_add_disagreement"],
                                float(np.max(abs(b(t,"attn_out",l)-(b(t,"l_out",l-1)+b(t,A,l))))),
                                float(np.max(abs(b(t,"pe_in",l)-(b(t,"attn_out",l)+b(t,F,l))))))
                    cached_pairs={}
                    for ctxt,ys in states.items():
                        B=base if ctxt=="original" else E({Y:ys});path[cid][ctxt]={};rel[cid][ctxt]={}
                        for sig,v in signals.items():
                            T=clean[sig] if ctxt=="original" else E({Y:ys+v});dv=impulse(T,B)
                            note(T)
                            if ctxt!="original":
                                fixed=E({Y:ys,Z:row(B,Z).astype(float)+row(old[sig],Z)});note(fixed)
                                path[cid][ctxt][sig]={"path":geometry(old[sig],dv),"fixed_entry":geometry(old[sig],impulse(fixed,B))}
                            if sig not in ("full_195","depth") or ctxt not in ("original","remove_195","remove_1207"):continue
                            rel[cid][ctxt][sig]={};o=old[sig]
                            for receiver,key,readtap,u,w in (("ffn21","attn_out-21",F,row(o,Z),b(o,A,21)),("per_layer21","pe_in-21",P,b(o,A,21),b(o,F,21))):
                                anchor=row(B,key).astype(float)
                                vals=[b(B,readtap,21)]+[b(E({Y:ys,key:anchor+shift}),readtap,21) for shift in (u,w,u+w)]
                                rr,vec=pair_read(vals);label=(sig,receiver)
                                if ctxt=="original":cached_pairs[label]=vec
                                rr["vs_original"]=compare_pair(cached_pairs[label],vec)
                                tag=f"{i}_{ctxt}_{sig}_{receiver}";raw_pairs[tag]=np.stack(vals)
                                retained[tag]=np.stack((anchor,u,w))
                                rel[cid][ctxt][sig][receiver]=rr
                    checks[cid]=ck
                    print("Finished",cid,flush=True)
            dump(out/"path-geometry.json",{"taps_order":[A,F,P],"case_order":panel.ids,"data":path,"checks":checks})
            dump(out/"fixed-pairs.json",{"case_order":panel.ids,"data":rel,"native_endpoint_decodes":engine.calls})
            np.savez_compressed(out/"fixed-inputs.npz",**retained);np.savez_compressed(out/"fixed-writes.npz",**raw_pairs)
        ok=True
    finally:
        if engine:engine.lib.er_close()
        tr.close("FINISHED" if ok else "FAILED")
if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else HERE,int(sys.argv[4]) if len(sys.argv)>4 else 4)
