"""At a fixed memory bank, separate natural query movement from positional phase and query length."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from capture import Pack,BANK,AXES,name,key,read,savej,savez,loadz,bf,rms,ranks,Recorder,sha,sources
from analyze import soft,nvec,pairs,summary,COLS

def rot(q,theta):
    u,v=np.split(q,2,axis=-1);c,s=np.cos(theta),np.sin(theta)
    return np.concatenate((u*c-v*s,v*c+u*s),axis=-1)
def extra(tab):
    z=summary(tab);w=tab[:,7];a,b,c,d=tab[:,3:7].T
    z["opposite_gain_weight"]=float(w@((c-a)*(d-b)<0)/sum(w)) if w.sum() else None
    z["stronger_reader_switched_weight"]=float(w@((a-b)*(c-d)<0)/sum(w)) if w.sum() else None
    return z
def packrow(row):
    return {k:(float(v) if np.isfinite(v) else None) for k,v in zip(COLS,row)}

def main(reader,out):
    sources(HERE/"query-bindings.json")
    p=Pack(reader);ck=read(out/"native-checks.json")["cases"]
    B=[loadz(out/"baseline"/(name(i)+".npz")) for i in range(8)]
    # Chosen by indicated contribution, *before* localizing query phase/content.
    examples={}
    with np.load(out/"by-position.npz") as primary:
        for metric,col in (("length_redistribution",9),("angle",8)):
            paths=[k for k in primary.files if k.endswith("/smooth/two_readers/query_skip")]
            best=max(((np.nan_to_num(row[7]*abs(row[col])),k,j,int(row[0])) for k in paths
                      for j,row in enumerate(primary[k])),key=lambda a:a[0])
            _,k,j,t=best;case,axis,*_=k.split("/")
            examples[metric]=dict(case=case,axis=axis,t=t,native=packrow(primary[k.replace("/smooth/","/native/")][j]),states={},heads={})
    omega=float(p.field("gemma4.rope.freq_base_swa"))**(-np.arange(p.wt(13,"attn_k").shape[0]//2)*2/p.wt(13,"attn_k").shape[0])
    events=Recorder(out/"observability/query/events.jsonl",dict(project="weight-patterns",run=HERE.name,
           operation="natural-query-selectivity",declaration_sha256=sha(HERE/"query-declaration.json"),model_sha256=read(HERE/"declaration.json")["model_sha256"]))
    tables={};quality={};replay={};ok=False
    try:
        with np.load(HERE.parent/"stock-regulatory-relationships/coordinate-weight-norms.npz") as f:
            G=f["post_ffn_gain_abs"];R=f["raw_query_col"]*f["attn_input_gain_abs"]
        for i,b in enumerate(B):
            case=name(i);T=ck[case]["n"];d=2*len(omega);h=p.heads
            K=b["Kcur_pos-13"].astype(np.float16).astype(float)[:-1];V=b["Vcur_normed-13"].astype(np.float16).astype(float)[:-1]
            mask=np.tri(T-1,dtype=bool);resp={}
            with events.span("research.invocation",attributes={"phase_name":"natural_query_cross","formulation":case}):
                for l in (15,16):
                    native=b[key("Qcur_pos",l)].reshape(T,h,d).astype(float);old=native[:-1];new=native[1:]
                    samerot=rot(new,-omega)
                    l0=nvec(old)[...,None];l1=nvec(samerot)[...,None]
                    assert np.all(l0>0)&np.all(l1>0)
                    qs=dict(old=old,phase_only=rot(old,omega),content=samerot,current=new,
                            direction_at_old_length=samerot*(l0/l1),length_at_old_direction=old*(l1/l0))
                    W=bf(p.wt(l,"attn_output")).astype(float);g=p.g(l,"post_attention_norm")
                    Wq=bf(p.wt(l,"attn_q")).reshape(h,d,p.width).astype(float);ig=p.g(l,"attn_norm");hq=p.g(l,"attn_q_norm")
                    x=b[key("l_out",l-1)].astype(float)
                    X=x/rms(x,p.eps)*ig;z=(X@Wq.reshape(-1,p.width).T).reshape(T,h,d);den=rms(z,p.eps)
                    native_rebuilt=rot(z/den*hq,np.arange(T)[:,None,None]*omega)
                    quality[case+"/"+str(l)]=float(np.linalg.norm(native_rebuilt-native)/np.linalg.norm(native))
                    pre={}
                    for label,q in qs.items():
                        P=soft(q.transpose(1,0,2)@K.T,mask);pre[label]=P
                        raw=(P@V).transpose(1,0,2).reshape(T-1,-1)@W.T
                        base=raw/rms(raw,p.eps)*g
                        for axis,flip in AXES.items():
                            j=ck[case]["slots"][axis];v2=B[i^flip]["Vcur_normed-13"][j].astype(np.float16).astype(float)
                            Phead=(W.reshape(p.width,h,d)@(v2-V[j])).T
                            dz=P[:,:,j].T@Phead;val=raw+dz
                            resp[axis,l,label]=val/rms(val,p.eps)*g-base
                    for e in examples.values():
                        if e["case"]!=case:continue
                        axis=e["axis"];j=ck[case]["slots"][axis];t=e["t"];a=t-1
                        dv=B[i^AXES[axis]]["Vcur_normed-13"][j].astype(np.float16).astype(float)-V[j]
                        Phead=(W.reshape(p.width,h,d)@dv).T*g
                        p0=pre["old"][:,a,:a+1];p1=pre["content"][:,a,:a+1]
                        idx=int(np.argmax(abs(p1[:,j]-p0[:,j])*nvec(Phead)))
                        pc=p0[idx].copy();pc[j]=-1;other=int(pc.argmax())
                        kd=K[j]-K[other]
                        # At fixed old phase, source-vs-competitor log odds is a linear
                        # form of X/its per-head RMS. This is signed endpoint accounting,
                        # not an independent intervention on a coordinate.
                        col=Wq[idx].T@(rot(kd,-a*omega)*hq)
                        terms=col*(X[t]/den[t,idx,0]-X[a]/den[a,idx,0])
                        mags=abs(terms);w=mags/mags.sum();sort=np.argsort(-mags,kind="stable")
                        recon=float((rot(z[t,idx]/den[t,idx,0]*hq,a*omega)-native_rebuilt[a,idx])@kd)
                        rec=dict(head=idx,source=j,old_competitor=other,old_probability=float(p0[idx,j]),content_probability=float(p1[idx,j]),
                                 actual_old_frame_logodds_change=float((samerot[a,idx]-old[a,idx])@kd),reconstructed_logodds_change=recon,
                                 exact_signed_terms_sum=float(terms.sum()),sum_abs=float(mags.sum()),
                                 coordinates_for_half_abs=int(np.searchsorted(np.cumsum(w[sort]),.5)+1),
                                 effective_read_rank_percentile_abs_weighted=float(w@((ranks(R[l])-.5)/p.width)),
                                 small_previous_writer_gain_rank_percentile_abs_weighted=float(w@((ranks(-G[l-1])-.5)/p.width)),
                                 largest_coordinate_index=int(sort[0]),largest_abs_fraction=float(w[sort[0]]))
                        e["heads"][str(l)]=rec
                with np.load(out/"by-position.npz") as primary:
                    for ax in AXES:
                        j=ck[case]["slots"][ax];pos=np.arange(j+1,T)
                        for label in ("phase_only","content","direction_at_old_length","length_at_old_direction","current"):
                            tab=pairs(pos,resp[ax,15,"old"][j:],resp[ax,16,"old"][j:],resp[ax,15,label][j:],resp[ax,16,label][j:])
                            tables["/".join((case,ax,label))]=tab
                            if label=="current":
                                ref=primary["/".join((case,ax,"smooth","two_readers","query_skip"))]
                                replay[case+"/"+ax]=float(np.nanmax(abs(ref[:,1:7]-tab[:,1:7])))
                            for e in examples.values():
                                if (case,ax)==(e["case"],e["axis"]):e["states"][label]=packrow(tab[e["t"]-j-1])
        grouped={}
        for tag in ("current","phase_only","content","direction_at_old_length","length_at_old_direction"):
            tabs=[(k,v) for k,v in tables.items() if k.endswith("/"+tag)]
            grouped[tag]=dict(all=extra(np.vstack([v for _,v in tabs])),groups={})
            for w in ("channel","reordered"):
                for ax in AXES:
                    grouped[tag]["groups"][w+"/"+ax]=extra(np.vstack([v for k,v in tabs if f"-{w}/{ax}/" in k]))
        savez(out/"query-positions.npz",tables)
        savej(out/"query-regulation.json",dict(scope="Post-hoc smooth query phase, content, head magnitude and direction at fixed old memory; no new native replay.",stats=grouped,examples=examples,
             maximum_primary_endpoint_discrepancy=max(replay.values()),query_reconstruction_relative_errors=quality,
             phase_increment="Gemma4 windowed half-split RoPE; native current and previous Qcur_pos; local base and dimensions read from GGUF.",
             coordinate_scope="Only examples, source versus old strongest different slot. Signed decomposition sums to the finite smooth log-odds change, not causal percentages."))
        ok=True
    finally:events.close("FINISHED" if ok else "FAILED")
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE)
