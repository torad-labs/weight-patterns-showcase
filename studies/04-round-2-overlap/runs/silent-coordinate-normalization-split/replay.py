"""Stock-only CPU experiment. No weights are written; no generated history is used.

python -I -B replay.py VERIFIED_ARCHIVE_ROOT TRUSTED_GGUF_PY_DIR [FRESH_OUTPUT_DIR]
The third argument is for reproducing the result without overwriting the first run.
"""
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = ROOT / "studies/04-round-2-overlap/runs/frozen-energy-generalization"
PRIOR = ROOT / "records/development/2026-12-02-frozen-panel-relationships"
sys.path.insert(0, str(PRIOR))
from read_panel import CORNERS, WORDS, read_prefill, name
sys.path.insert(0, str(ROOT / "code/signal-trace"))
from pipeline.observability.recorder import Recorder

L = 20
COORDS = (1207,195)
EDGES = {"depth_at_5": (0,1), "depth_at_7": (2,3), "speed_at_1": (0,2), "speed_at_2": (1,3)}
# First control is a multiplier of a squared term; second is of the final emitted scalar.
CONDS = {"intact":(1,1),"denom_removed":(0,1),"write_muted":(1,0),
         "both_removed":(0,0),"denom_doubled":(2,1),"write_reversed":(1,-1)}
def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def norm(x): return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x): return x/norm(x)
def size(x): return float(np.linalg.norm(x))
def dot(x,y): return float(x@y)
def angle(x,y):
    chord=np.minimum(2,norm(unit(x)-unit(y)))[...,0]
    return np.degrees(2*np.arcsin(chord/2))
def rms(x,eps): return np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)
def gelu(x): return .5*x*(1+np.tanh(np.sqrt(2/np.pi)*x*(1+.044715*x*x)))
def bf(words): return (words.astype("<u4")<<16).view("<f4")
def roundbf(x):
    bits=np.asarray(x,dtype="<f4").view("<u4")
    return ((bits + 0x7fff + ((bits>>16)&1)) & np.uint32(0xffff0000)).view("<f4").astype(float)
def edgecmp(old,new):
    return {"cos":dot(old,new)/(size(old)*size(new)), "change_over_old":size(new-old)/size(old),
            "norm_ratio":size(new)/size(old),"old_norm":size(old),"new_norm":size(new)}
def describe(a):
    return {"min":float(np.min(a)),"median":float(np.median(a)),"max":float(np.max(a))}

def split(b, j, s, mult, emit):
    """s = raw square / (sum of ALL raw squares + width*epsilon).
    Keep the final write j exactly equal to 'emit', not its raw numerator fixed.
    Stable for tiny natural swaps; works rowwise on an entire response batch.
    """
    excess=(mult-1)*s
    log_r=-.5*np.log1p(excess)
    db=np.expm1(log_r)[...,None]*b
    db[...,j]=emit-b[...,j]
    return db,np.exp(log_r)

def matched_cases(raw):
    cases=[]; meta={}; saved=read(SOURCE/"paired-outcomes.json")["records"]
    fixed={c["id"]:c for c in read(SOURCE/"panel.json") if c["role"]=="held-evaluation"}
    for w,(v,d) in itertools.product(WORDS,CORNERS):
        cid=name(v,d,w); refs=saved["original/"+cid]["records"]
        for f,g in refs.items():
            assert sha(raw/g["record"])==g["sha256"],(cid,f)
        path=(raw/refs["case.json"]["record"]).parent
        c=read(path/"case.json"); result=read(path/"result.json")
        assert c["id"]==cid and c["prompt"]==fixed[cid]["prompt"]
        n=len(c["tokens"]);assert n==result["prompt_tokens"]==result["steps"][0]["input_position"]+1
        a,receipt=read_prefill(path,n)
        cases.append((cid,a,c["tokens"]));meta[cid]=dict(boundary_position=n-1,receipt=receipt)
    common=sum(1 for _ in itertools.takewhile(lambda row:len(set(row))==1,zip(*(reversed(t) for _,_,t in cases))))
    assert common>0
    return cases,meta,common

def run(raw,ggufdir,output):
    dec=read(HERE/"declaration.json")
    cases,receipt,common=matched_cases(raw)
    ids=[c for c,_,_ in cases]; N=len(ids); h,bound=np.swapaxes(np.stack([a[-1] for _,a,_ in cases]).astype(float),0,1)
    b=bound-h; width=b.shape[1]
    sys.path.insert(0,str(ggufdir.resolve()))
    from gguf import GGUFReader
    stock=ROOT/dec["inputs"][-1]
    assert sha(stock)==dec["model_sha256"]
    gg=GGUFReader(str(stock),"r"); tensors={t.name:t for t in gg.tensors}
    def bits(name):
        t=tensors[name];assert t.tensor_type.name=="BF16";return t.data.view("<u2")
    def f32(name):
        t=tensors[name];assert t.tensor_type.name=="F32";return t.data.astype(float)
    def blk(i,k):return f"blk.{i}.{k}.weight"
    eps=float(gg.fields["gemma4.attention.layer_norm_rms_epsilon"].contents())
    pre=f32(blk(L,"ffn_norm")); post=f32(blk(L,"post_ffw_norm"))
    # Local raw-square reconstruction for the paired VALUE swaps. No raw square
    # can be measured in absolute units from the two native boundaries alone.
    gate,up,down=[bits(blk(L,k)) for k in ("ffn_gate","ffn_up","ffn_down")]
    x=h/rms(h,eps)*pre; xbf=roundbf(x)
    z64=np.zeros_like(h); zbf=np.zeros_like(h)
    for lo in range(0,gate.shape[0],256):  # I/O tiling only
        sl=slice(lo,lo+256);g,u,D=bf(gate[sl]),bf(up[sl]),bf(down[:,sl])
        z64+=(gelu(x@g.T)*(x@u.T))@D.T
        zbf+=roundbf(gelu(xbf@g.T)*(xbf@u.T))@D.T
    models={"fp64":z64,"bf16_operand_sensitivity":zbf}
    # Reconstruct only the next local PLE merge and the next normalized
    # input. No subsequent attention, tokens, behavior, cache or vocabulary head.
    nextgate=bf(bits(blk(L,"inp_gate"))).astype(float)
    proj=bf(bits(blk(L,"proj"))).astype(float); pnorm=f32(blk(L,"post_norm"))
    outscale=float(f32(blk(L,"layer_output_scale")).item())
    norm21=f32(blk(L+1,"attn_norm")); per=nextgate.shape[0]
    idx=np.array([t[-1] for _,_,t in cases]);assert (idx==idx[0]).all()
    row=int(idx[0])
    emb=bf(bits("token_embd.weight")[row]).astype(float)*math.sqrt(width)
    own=bf(bits("per_layer_token_embd.weight")[row,L*per:(L+1)*per]).astype(float)*math.sqrt(per)
    shared=bf(bits("per_layer_model_proj.weight")[L*per:(L+1)*per]).astype(float)@emb/math.sqrt(width)
    per_in=(shared/rms(shared,eps)*f32("per_layer_proj_norm.weight")+own)/math.sqrt(2)
    def next_local(B):
        G=B@nextgate.T
        v=(gelu(G)*per_in)@proj.T
        postple=(B+v/rms(v,eps)*pnorm)*outscale
        return G,postple,postple/rms(postple,eps)*norm21
    base_gate,post0,n21=next_local(bound)
    T0=unit(bound)-unit(h)
    def obs(db):
        new=bound+db
        G,O,A=next_local(new)
        return new,G,O,A,unit(new)-unit(h)
    def measures(ix,db,scale,new,G,O,A,T):
        rad=bound[ix]*(size(new[ix])/size(bound[ix]))
        _,_,rad21=next_local(rad[None,:])
        return {"other_write_multiplier":float(scale[ix]),"direct_delta":float(db[ix,j]),
                "delta_merge_l2":size(db[ix]),"delta_merge_over_base_write":size(db[ix])/size(b[ix]),
                "branch_norm_ratio":size(b[ix]+db[ix])/size(b[ix]),
                "merge_angle_deg":float(angle(bound[ix],new[ix])),
                "turn_delta_l2":size(T[ix]-T0[ix]),
                "gate_changed_signs":int(sum((G[ix]>0)!=(base_gate[ix]>0))),
                "gate_relative_change":size(G[ix]-base_gate[ix])/size(base_gate[ix]),
                "end_of_block_angle_deg":float(angle(post0[ix],O[ix])),
                "next_normed_angle_deg":float(angle(n21[ix],A[ix])),
                "next_normed_relative_change":size(A[ix]-n21[ix])/size(n21[ix]),
                "matched_norm_radial_only_next_change":size(rad21[0]-n21[ix])/size(n21[ix])}
    knockout={};suffix={};response={};invariants={};attr={};calibration={}
    for mode,z in models.items():
        bh=z/rms(z,eps)*post;t=unit(h+bh)-unit(h)
        calibration[mode]={"endpoint_branch_rel_err":dict(zip(ids,[size(y)/size(x) for x,y in zip(b,bh-b)])),
            "native_turn_edge_rel_err":{},"raw_and_native_epsilon_inclusive_shares":{
                str(j):{cid:{"from_cpu_raw":float(z[i,j]**2/(dot(z[i],z[i])+width*eps)),
                    "from_archive_write":float((b[i,j]/post[j])**2/width)} for i,cid in enumerate(ids)} for j in COORDS}}
        for wi,w in enumerate(WORDS):
            for tag,(a,c) in EDGES.items():
                a+=wi*4;c+=wi*4
                calibration[mode]["native_turn_edge_rel_err"][w+"/"+tag]=edgecmp(T0[c]-T0[a],t[c]-t[a])
    for j in COORDS:
        key=str(j); knockout[key]={};response[key]={};attr[key]={};suffix[key]={}
        s=(b[:,j]/post[j])**2/width
        cdb={};maps={}
        for label,(m,v) in CONDS.items():
            db,scale=split(b,j,s,m,v*b[:,j]);new,G,O,A,T=obs(db)
            cdb[label]=db;maps[label]=(T,A)
            knockout[key][label]={cid:measures(i,db,scale,new,G,O,A,T) for i,cid in enumerate(ids)}
        invariants[key]=dict(no_op=float(np.abs(cdb["intact"]).max()),
            clamp_leak=float(np.max(abs(cdb["denom_removed"][:,j]))),
            off_axis_direct_move=float(np.max(abs(np.delete(cdb["write_muted"],j,axis=1)))),
            branch_factorial_interaction=float(np.max(abs(cdb["both_removed"]-cdb["write_muted"]-cdb["denom_removed"]))))
        for cid,a,_ in cases:
            aa=a[-common:].astype(float);H,Y=aa[:,0],aa[:,1];B=Y-H
            ss=(B[:,j]/post[j])**2/width
            db,rr=split(B,j,ss,0,B[:,j])
            direct=np.abs(B[:,j]); denom=norm(db)[:,0]
            suffix[key][cid]={"rows":common,"square_share":describe(ss),"other_gain_without_term":describe(rr),
                      "denom_over_direct_zero_l2":describe(denom[direct>0]/direct[direct>0]),
                      "zero_direct_rows":int(sum(direct==0)),"merge_angle_when_denom_removed_deg":describe(angle(Y,Y+db))}
        for wi,w in enumerate(WORDS):
            for tag,(a,c) in EDGES.items():
                a+=wi*4;c+=wi*4; edge=w+"/"+tag
                response[key][edge]={k:{"turn":edgecmp(T0[c]-T0[a],T[c]-T[a]),
                        "next_normalized_read":edgecmp(n21[c]-n21[a],A[c]-A[a])} for k,(T,A) in maps.items()}
                attr[key][edge]={}
                for mode,z in models.items():
                    q=z*z; u=q[:,j]; mask=np.arange(width)!=j
                    kret=np.sum(q[:,mask],axis=1)+width*eps
                    nret=q[:,mask]@(post[mask]**2)
                    def E(rest,U):return float(nret[rest]/(kret[rest]+u[U]))
                    baseA,ab,ba,baseB=E(a,a),E(a,c),E(c,a),E(c,c)
                    dj=(post[j]**2)*(u[c]/(kret[c]+u[c])-u[a]/(kret[a]+u[a]))
                    den=(ab-baseA+baseB-ba)/2; rr=(ba-baseA+baseB-ab)/2
                    dt=baseB-baseA+dj
                    # Same TWO directional swaps anchored on the recorded native
                    # writes. The raw donor/source square ratio alone is borrowed from CPU.
                    def change(i,k):
                        frac=u[k]/u[i]; db,sc=split(b[i],j,s[i],frac,b[i,j])
                        net=bound[i]+db;_,_,nextread=next_local(net[None,:]);t1=unit(net)-unit(h[i])
                        # Use (r²−1)*||b_others||²/W without subtracting near-equal large norms.
                        dE=float(np.expm1(-np.log1p((frac-1)*s[i]))*dot(b[i,mask],b[i,mask])/width)
                        return dE,{"raw_square_ratio":float(frac),"other_write_multiplier":float(sc),
                            "merge_angle_deg":float(angle(bound[i],net)),
                            "fraction_along_natural_turn_edge":dot(t1-T0[i],T0[k]-T0[i])/dot(T0[k]-T0[i],T0[k]-T0[i]),
                            "next_normed_angle_deg":float(angle(n21[i],nextread[0]))}
                    f,fw=change(a,c);rv,bw=change(c,a)
                    raw_anchor=(f-rv)/2
                    dEn=(dot(b[c],b[c])-dot(b[a],b[a]))/width
                    djN=(b[c,j]**2-b[a,j]**2)/width
                    # A distinct counterfactual: force the receiver to the donor's
                    # epsilon-inclusive fractional share instead of borrowing its raw square.
                    def share_diff(i,k):
                        return (s[i]-s[k])/(1-s[i])*dot(b[i,mask],b[i,mask])/width
                    share_anchor=(share_diff(a,c)-share_diff(c,a))/2
                    attr[key][edge][mode]=dict(raw_square_A=float(u[a]),raw_square_B=float(u[c]),
                       change_raw_sq_percent=float(100*(u[c]/u[a]-1)),change_other_sum_sq_percent=float(100*(kret[c]/kret[a]-1)),
                       native_share_A=float(s[a]),native_share_B=float(s[c]),
                       cpu_total_delta_mean_square=float(dt),cpu_raw_denom=float(den),
                       cpu_other_changes=float(rr),cpu_emitted=float(dj),cpu_closure_error=float(dt-(den+rr+dj)),
                       native_total_delta_mean_square=float(dEn),native_anchored_raw_denom=float(raw_anchor),
                       native_anchored_raw_fraction=float(raw_anchor/dEn),native_emitted=float(djN),
                       native_remainder=float(dEn-raw_anchor-djN),native_denom_share_swap=float(share_anchor),
                       native_denom_share_swap_fraction=float(share_anchor/dEn),donor_into_A=fw,donor_into_B=bw)
    return dict(source={"model_sha256":dec["model_sha256"],"panel_manifest_sha256":sha(SOURCE/"paired-outcomes.json"),
                    "source_sha256":{p.name:sha(p) for p in (HERE/"Split.lean",HERE/"replay.py",HERE/"declaration.json",PRIOR/"read_panel.py",ROOT/"code/signal-trace/pipeline/observability/recorder.py")},
                    "receipt":receipt,"stock_members_verified":4*N,"shared_suffix_rows":common,
                    "width":width,"next_gate_width":per,"epsilon":eps,"layer_output_scale":outscale,
                    "last_consumed_id_shared":len(set(idx.tolist()))==1},
                invariants=invariants,structural=knockout,suffix=suffix,paired_response=response,
                native_cpu_calibration=calibration,natural_swaps=attr)

if __name__=="__main__":
    raw,gguf=map(Path,sys.argv[1:3]);out=Path(sys.argv[3]) if len(sys.argv)>3 else HERE
    out.mkdir(parents=True,exist_ok=True); dest=out/"measurements.json"
    if dest.exists():raise SystemExit("Use a fresh output folder for a reproduction.")
    tracer=Recorder(out/"observability/events.jsonl",dict(project="weight-patterns",run=HERE.name,operation="archived-path-intervention",
                    model_sha256=read(HERE/"declaration.json")["model_sha256"],declaration_sha256=sha(HERE/"declaration.json")))
    ok=False
    try:
        with tracer.span("research.invocation",attributes={"stock_formulations":8,"block":L,"coordinates":len(COORDS)}):
            data=run(raw,gguf,out)
            with dest.open("x") as f:json.dump(data,f,indent=1,allow_nan=False);f.write("\n")
        ok=True
    finally:tracer.close("FINISHED" if ok else "FAILED")
