"""Summaries of common-space writes and smooth re-reading of identical receiver inputs."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from read_native import (Pack, Recorder, ROOT, sha, read, dump, pair_read, compare_pair, sim, vlen)
from common import gelu, rms, bf, roundbf

def band(xs):
    x=np.asarray([a for a in xs if a is not None],dtype=float)
    return [float(x.min()),float(np.median(x)),float(x.max())] if x.size else None

def path_summary(path,ids):
    out={}
    for ctx in ("remove_195","remove_1207","mate_share_195"):
        out[ctx]={}
        for sig in path[ids[0]][ctx]:
            out[ctx][sig]={}
            for route in ("path","fixed_entry"):
                layers={}
                for l in range(21,35):
                    rows=[path[c][ctx][sig][route][str(l)] for c in ids];pairs={}
                    for k,i,j in (("attn_ffn",0,1),("attn_per",0,2),("ffn_per",1,2)):
                        a=np.array([r["before"]["cosines"][i][j] for r in rows])
                        b=np.array([r["after"]["cosines"][i][j] for r in rows])
                        pairs[k]=dict(before=band(a),after=band(b),change=band(b-a),sign_changes=int(np.sum(a*b<0)),
                                    positive_to_negative=int(np.sum((a>0)&(b<0))),negative_to_positive=int(np.sum((a<0)&(b>0))))
                    layers[str(l)]={"pairs":pairs,
                        "directions_only_net_squared_over_solo":band(r["direction_contribution_to_net_squared_over_solo_energy"] for r in rows),
                        "before_net_cross_over_solo":band(r["before"]["cross_over_solo_energy"] for r in rows),
                        "after_net_cross_over_solo":band(r["after"]["cross_over_solo_energy"] for r in rows),
                        "max_abs_pair_cos_change":band(r["max_abs_pair_cos_change"] for r in rows)}
                out[ctx][sig][route]=layers
    return out

def smooth_outputs(p,raw,X,receiver,cast):
    l=21
    if receiver=="ffn21":
        norms=cast(X/rms(X,p.eps)*p.g(l,"ffn_norm"));z=np.zeros_like(X)
        gs,us,ws=[p.wt(l,k) for k in ("ffn_gate","ffn_up","ffn_down")]
        for i in range(0,len(gs),256):
            sl=slice(i,i+256);a=gelu(norms@bf(gs[sl]).T)*(norms@bf(us[sl]).T);z+=cast(a)@bf(ws[:,sl]).T
        return z/rms(z,p.eps)*p.g(l,"post_ffw_norm")
    g,pw=[bf(p.wt(l,k)).astype(float) for k in ("inp_gate","proj")];n=len(g)
    ids_file=read(HERE.parent/"frozen-energy-generalization/paired-outcomes.json")["records"]
    baseid=next(k for k in ids_file if k.startswith("original/novel-"))
    tok=read(raw/ids_file[baseid]["records"]["case.json"]["record"])["tokens"][-1]
    em=bf(p.bits("token_embd.weight")[tok]).astype(float)*p.width**.5
    sl=slice(l*n,(l+1)*n); shared=bf(p.bits("per_layer_model_proj.weight")[sl]).astype(float)@cast(em)/p.width**.5
    own=bf(p.bits("per_layer_token_embd.weight")[tok,sl]).astype(float)*n**.5
    per=(shared/rms(shared,p.eps)*p.gain("per_layer_proj_norm.weight")+own)/2**.5
    z=cast(gelu(cast(X)@g.T)*per)@pw.T
    return z/rms(z,p.eps)*p.g(l,"post_norm")

def pair_summary(p,raw,out,ids):
    inp=np.load(out/"fixed-inputs.npz");native=np.load(out/"fixed-writes.npz")
    rec={};detail={}
    for receiver in ("ffn21","per_layer21"):
        tags=[k for k in inp.files if k.endswith("_"+receiver)]
        X=[]
        for k in tags:
            a,u,v=inp[k];X.extend([a,a+u,a+v,a+u+v])
        X=np.asarray(X,dtype=np.float32).astype(float)   # exact installed native input bits
        ref=np.stack([native[k] for k in tags]).astype(float)
        for mode,ys in (("native",ref),("smooth",smooth_outputs(p,raw,X,receiver,lambda a:a).reshape(ref.shape)),
                        ("bf16_operands",smooth_outputs(p,raw,X,receiver,roundbf).reshape(ref.shape))):
            lookup=dict(zip(tags,ys)); native_lookup=dict(zip(tags,ref))
            for ctxt in ("remove_195","remove_1207"):
                for sig in ("full_195","depth"):
                    rows=[]
                    for i,c in enumerate(ids):
                        k0=f"{i}_original_{sig}_{receiver}";k1=f"{i}_{ctxt}_{sig}_{receiver}"
                        r0,vec0=pair_read(lookup[k0]);r1,vec1=pair_read(lookup[k1])
                        a=compare_pair(vec0,vec1);ma,mb=vec0[2],vec1[2]
                        residual=mb-ma*(ma@mb/(ma@ma)) if ma@ma else mb
                        den=vlen(vec1[0])+vlen(vec1[1]); nr0,nv0=pair_read(native_lookup[k0]); nr1,nv1=pair_read(native_lookup[k1])
                        a.update(before=r0,after=r1,case=c,cos_change=r1["solo_cos"]-r0["solo_cos"],
                            irreducible_mixed_direction_over_new_solos=vlen(residual)/den,
                            change_in_mixed_over_solos=r1["mixed_over_solos"]-r0["mixed_over_solos"],
                            baseline_read_relative_error=vlen(lookup[k1][0]-native_lookup[k1][0])/vlen(native_lookup[k1][0]),
                            singles_diff_vs_native_over_native_solos=(vlen(vec1[0]-nv1[0])+vlen(vec1[1]-nv1[1]))/(vlen(nv1[0])+vlen(nv1[1])),
                            mixed_change_vs_native_over_native_solos=vlen((mb-ma)-(nv1[2]-nv0[2]))/(vlen(nv1[0])+vlen(nv1[1])),
                            cos_of_mixed_change_with_native=sim(mb-ma,nv1[2]-nv0[2]))
                        rows.append(a)
                    name="/".join((ctxt,sig,receiver,mode));detail[name]=rows
                    rec[name]={k:band(v[k] for v in rows) for k in ("cos_change","irreducible_mixed_direction_over_new_solos",
                           "mixed_after_subtracting_scaled_old_over_new_solos","change_in_mixed_over_solos","mixed_cos",
                           "baseline_read_relative_error","singles_diff_vs_native_over_native_solos",
                           "mixed_change_vs_native_over_native_solos","cos_of_mixed_change_with_native")}
                    for k in ("before","after"):
                        rec[name][k]={j:band(v[k][j] for v in rows) for j in ("solo_cos","mixed_over_solos","conditional_v_gain","conditional_v_cos")}
    dump(out/"fixed-pair-precision.json",detail);return rec

def main(raw,reader,out):
    g=read(out/"path-geometry.json"); ids=g["case_order"];p=Pack(reader)
    tr=Recorder(out/"observability/reduction/events.jsonl",dict(project="weight-patterns",run=HERE.name,operation="native-and-smooth-relationship-read",model_sha256=read(HERE/"declaration.json")["model_sha256"]))
    ok=False
    try:
        with tr.span("research.invocation",attributes={"phase_name":"full_dimensional_relationships"}):
            result={"bounds_order":"min, median, max over eight endpoints (not independent replications)",
              "scope":"Native CPU Stock endpoint counterfactuals plus local precision readings; no generation and no behavioral assessment.",
              "prediction_vs_result":{"path":path_summary(g["data"],ids),"fixed_pair_receivers":pair_summary(p,raw,out,ids)},
              "checks":g["checks"],"native_endpoint_decodes":read(out/"fixed-pairs.json")["native_endpoint_decodes"],
              "failures_only":{"outside_scope":"generalization, a semantic function for the relation, a native GPU intervention, or a capability/repair result"},
              "what_this_changes":"Tests direction-only interference in actual writes and nonadditivity for two fixed inputs; see the primary and post-hoc distinctions in the run report."}
            dump(out/"result.json",result)
        ok=True
    finally:tr.close("FINISHED" if ok else "FAILED")
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else HERE)
