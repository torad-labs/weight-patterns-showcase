"""Post-hoc discrimination; see follow-declaration.json. Never overwrites findings."""
from pathlib import Path
import sys
import json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from common import L,COORDS,Panel,Pack,Recorder,rms,gelu,split,roundbf,compare,ranks,sha,read
from drivers import forward
from sensitivity import Receiver
from census import corr_by_shift

def band(x):
    x=np.asarray(x); return [float(x.min()),float(np.median(x)),float(x.max())]

def weight_controls(out):
    v=np.load(out/"coordinate-weight-norms.npz");G=v["post_ffn_gain_abs"][:-1];A=v["attn_input_gain_abs"][1:];Q=v["raw_query_col"][1:]
    d={}
    def normalized(tab):
        t=np.array([ranks(a) for a in tab]);t-=t.mean(1,keepdims=True);n=np.linalg.norm(t,axis=1,keepdims=True)
        return np.divide(t,n,out=np.zeros_like(t),where=n!=0)
    x=normalized(-G)
    for label,r in (("input_gain_only",A),("query_col_only",Q),("composite",Q*A)):
        y=normalized(r); a,b=np.diff(x,axis=0),np.diff(y,axis=0)
        f=[float(np.sum(a*np.roll(b,-j,axis=0))/(np.linalg.norm(a)*np.linalg.norm(b))) for j in range(len(a))]
        d[label]={"rank_correlation_per_true_pair":np.einsum("ij,ij->i",x,y).tolist(),
                  "correlation_between_changes_from_previous_block":f,
                  "rank_score_all_circular_pairings":corr_by_shift(-G,r)["all_ranks"]}
    return d

def swap221(p,panel,c,cast):
    h,b=panel.h,panel.b; pre,post=p.g(L,"ffn_norm"),p.g(L,"post_ffw_norm")
    x=h/rms(h,p.eps)*pre;arms=[x]; key=[]; frac=np.sum(h*h,axis=1)+p.width*p.eps
    for kind in ("depth","speed"):
        mate=np.empty(len(h),dtype=int)
        for label,i,t in panel.edges():
            if kind in label:mate[i]=t;mate[t]=i
        new=h.copy();new[:,c]=h[mate,c]
        X=new/rms(new,p.eps)*pre
        scale=np.sqrt(frac/(frac+new[:,c]**2-h[:,c]**2))
        den=x*scale[:,None];den[:,c]=x[:,c]
        emitted=x.copy();emitted[:,c]=X[:,c]
        arms.extend((den,emitted,X));key.extend((kind+"/denominator",kind+"/emission",kind+"/both"))
    Z,*_=forward(p,arms,cast)
    f=Z**2/(np.sum(Z*Z,axis=2,keepdims=True)+p.width*p.eps); res={}
    for label,i,t in panel.edges():
        kind="depth" if "depth" in label else "speed"
        a={}
        for j in COORDS:
            nat=(b[:,j]/post[j])**2/p.width
            row={"incoming_scalar_relative_change":float((h[t,c]-h[i,c])/h[i,c]),
                 "native_share_change":float(nat[t]-nat[i]),"cpu_share_change":float(f[0,t,j]-f[0,i,j])}
            for mode in ("denominator","emission","both"):
                idx=key.index(kind+"/"+mode)+1
                fw=f[idx,i,j]-f[0,i,j];bw=f[idx,t,j]-f[0,t,j]
                row[mode]={"A_toward_B":float(fw),"B_toward_A":float(bw),
                           "symmetric_delta":float((fw-bw)/2),"over_native":float((fw-bw)/(2*(nat[t]-nat[i]))) if nat[t]!=nat[i] else None}
            a[str(j)]=row
        res[label]=a
    return res

def inspect195(p,panel,cast):
    y,b=panel.y,panel.b;n=len(y);j=195
    r=Receiver(p,panel,cast); base=r.calc(y)
    change,_=split(b,j,(b[:,j]/p.g(L,"post_ffw_norm")[j])**2/p.width,0,b[:,j])
    other=r.calc(y+change)
    def physical(kind):
        v=np.zeros_like(y)
        for k,i,t in panel.edges():
            if kind in k: v[i],v[t]=y[t]-y[i],y[i]-y[t]
        return v
    depth,speed=physical("depth"),physical("speed");nd=np.linalg.norm(depth,axis=1,keepdims=True)
    vfull=np.zeros_like(y);vfull[:,j]=-b[:,j]
    vs={"full_direct_195":vfull,"depth":depth,"speed_at_depth_length":speed*nd/np.linalg.norm(speed,axis=1,keepdims=True)}
    for axis in COORDS:
        V=np.zeros_like(y);V[:,axis]=-np.sign(b[:,axis])*nd[:,0]
        vs[f"axis_{axis}_at_depth_length"]=V
    def lengths(a):return np.linalg.norm(a.reshape(n,-1),axis=1)
    def summarize(a,z):
        ratios=np.linalg.norm(z,axis=2)/np.linalg.norm(a,axis=2)
        return {"ratio_by_head_min_median_max":[band(h) for h in ratios.T],
                "all_heads_ratio":band(lengths(z)/lengths(a)),
                "all_heads_angle_degrees":band([np.degrees(np.arccos(np.clip(compare(x,w)["cosine"],-1,1))) for x,w in zip(a,z)])}
    res={}
    for label,v in vs.items():
        end0=r.calc(y+v);end1=r.calc(y+change+v)
        pulse0=end0["Z"]-base["Z"];pulse1=end1["Z"]-other["Z"]
        f00=end0["Q"]-base["Q"];f11=end1["Q"]-other["Q"]
        f10=r.read_z(other["Z"]+pulse0)["Q"]-other["Q"]
        f01=r.read_z(base["Z"]+pulse1)["Q"]-base["Q"]
        # Receiver first index, changed block-exit signal second index.
        U=((f01-f00)+(f11-f10))/2;R=((f10-f00)+(f11-f01))/2;net=f11-f00
        proj=lambda a:np.sum(a*net,axis=(1,2))/np.sum(net*net,axis=(1,2))
        a={"input_length_over_full_direct_195":band(lengths(v)/lengths(vfull)),
           "actual":summarize(f00,f11),"fixed_pulse_changed_receiver":summarize(f00,f10),
           "changed_pulse_fixed_receiver":summarize(f00,f01),
           "projection_share_of_change_due_to_changed_pulse":band(proj(U)),
           "projection_share_of_change_due_to_changed_receiver":band(proj(R)),
           "allocation_max_abs_error":float(np.max(abs(U+R-net)))}
        if label=="full_direct_195":
            def hidden(st):return cast(gelu(st["g"])*r.per)
            h0,hp,hd,hdp=[hidden(z) for z in (base,end0,other,end1)]
            mixed=(hdp-hd)-(hp-h0); cols=np.linalg.norm(r.P,axis=0)
            local=np.abs(mixed)*cols;k=int(np.argmax(local.mean(0)))
            # Remove the mixed term of just the nominated gate channel before
            # projection. All other channels and the receiver baseline are unchanged.
            hidden_clamped=hdp.copy();hidden_clamped[:,k]=hd[:,k]+(hp[:,k]-h0[:,k])
            z=hidden_clamped@r.P.T
            z=((y+change+v)+z/rms(z,p.eps)*r.pg)*r.scale
            qclamp=r.read_z(z)["Q"]-other["Q"]
            a["gate"]={"posthoc_unit":k,"largest_each_case":np.argmax(local,axis=1).tolist(),
                       "fraction_of_individual_mixed_write_norm_sum":band(local[:,k]/local.sum(1)),
                       "mixed_gate_preactivation_norm_over_full_direct":band(lengths((end1["g"]-other["g"])-(end0["g"]-base["g"]))/lengths(end0["g"]-base["g"])),
                       "single_unit_mixed_response_clamped":summarize(f00,qclamp),
                       "fraction_net_interaction_left_after_clamp":band(lengths(qclamp-f00)/lengths(net))}
        res[label]=a
    return res

def main(raw,reader,out):
    dest=out/"follow-read.json"; dec=HERE/"follow-declaration.json"
    if dest.exists():raise SystemExit("Use a fresh output directory containing the primary readouts.")
    tracer=Recorder(out/"observability/follow/events.jsonl",dict(project="weight-patterns",run=HERE.name,operation="stock-regulatory-follow-through",
                   model_sha256=read(HERE/"declaration.json")["model_sha256"],declaration_sha256=sha(dec)))
    ok=False
    try:
        with tracer.span("research.invocation",attributes={"scope":"post-hoc local read"}):
            p=Pack(reader);panel=Panel(raw);incoming=read(out/"drivers.json")["incoming_coordinate"]
            rec={"case_order":panel.ids,"source_hashes":{v.name:sha(v) for v in (dec,Path(__file__),out/"drivers.json",out/"sensitivity.json",out/"coordinate-weight-norms.npz")},
                 "weight_controls":weight_controls(out),"arithmetic":{}}
            for mode,cast in (("smooth",lambda x:x),("bf16_operands",roundbf)):
                rec["arithmetic"][mode]={"native_size_input_swaps":swap221(p,panel,incoming,cast),
                                         "loud_coordinate_crossover":inspect195(p,panel,cast)}
            with dest.open("x") as f:json.dump(rec,f,separators=(",",":"),allow_nan=False);f.write("\n")
        ok=True
    finally:tracer.close("FINISHED" if ok else "FAILED")
if __name__=="__main__": main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else HERE)
