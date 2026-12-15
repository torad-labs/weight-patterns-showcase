"""Compare real write responses in the residual basis. No vocabulary, task scores or learned fit."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from capture import (Pack, LAYERS, BANK, AXES, name, key, loadz, savez, savej,
                     recorder, sources, read, sha, bf, rms, gelu)

def nvec(x):return np.linalg.norm(x,axis=-1)
def div(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan,dtype=float),where=b!=0)
def soft(logits,mask):
    a=np.where(mask,logits,-np.inf);a-=a.max(axis=-1,keepdims=True)
    a=np.exp(a);return a/a.sum(axis=-1,keepdims=True)
def pulse_ffn(p,l,args):
    X=np.concatenate(args); N=X/rms(X,p.eps)*p.g(l,"ffn_norm");z=np.zeros_like(X)
    wg,wu,wd=[p.wt(l,k) for k in ("ffn_gate","ffn_up","ffn_down")]
    for start in range(0,len(wg),256):
        s=slice(start,start+256)
        h=gelu(N@bf(wg[s]).T)*(N@bf(wu[s]).T)
        z+=h@bf(wd[:,s]).T
    return np.split(z/rms(z,p.eps)*p.g(l,"post_ffw_norm"),len(args))

def smooth(p,l,i,B,C,slots):
    """F16 cached K,V, captured post-RoPE F32 Q. Subsequent operations in float64."""
    b=B[i]; s=BANK[l];h=p.heads
    K=b[key("Kcur_pos",s)].astype(np.float16).astype(float)
    V=b[key("Vcur_normed",s)].astype(np.float16).astype(float)
    T,d=V.shape; q=b[key("Qcur_pos",l)].reshape(T,h,d).astype(float)
    assert T <= int(p.field("gemma4.attention.sliding_window"))
    score=q.transpose(1,0,2)@K.T
    t=np.arange(T); causal=t[:,None]>=t[None,:];old=t[:,None]>t[None,:]
    old[0,0]=True # row zero has no predecessor and is never scored
    prob={"new":soft(score,causal),"old":soft(score,old)}
    alpha=prob["new"][:,t,t].T
    skip=b[key("l_out",l-1)].astype(float)
    Wo=bf(p.wt(l,"attn_output")).astype(float)
    gain=p.g(l,"post_attention_norm")
    norm=lambda z:z/rms(z,p.eps)*gain
    base={}; A={};F={};raw={};gate={};ffargs=[];order=[]; base_check={};identity=0.
    for route,w in prob.items():
        mixed=(w@V).transpose(1,0,2).reshape(T,-1)
        z=mixed@Wo.T; base[route]=norm(z)
        order.append((route,None));ffargs.append(skip+base[route])
        if route=="new": an=b[key("attn_post_norm",l)]
        else: an=C["old_"+key("attn_post_norm",l)][:-1]
        dx=base[route] if route=="new" else base[route][1:]
        base_check[route+"_A"]=float(nvec(dx-an).dot(nvec(dx-an))/np.sum(an.astype(float)**2))**.5
        for axis,flip in AXES.items():
            j=slots[axis]
            dv=B[i^flip][key("Vcur_normed",s)][j].astype(np.float16).astype(float)-V[j]
            byhead=(Wo.reshape(p.width,h,d)@dv).T
            coeff=w[:,:,j].T
            dz=coeff@byhead
            raw[axis,route]=dz*gain # learned per-coordinate post gain, no output RMS
            a=norm(z+dz);A[axis,route]=a-base[route]
            order.append((route,axis));ffargs.append(skip+a)
            if route=="old":
                identity=max(identity,float(np.max(abs((1-alpha[j+1:])*coeff[j+1:]-prob["new"][:,:,j].T[j+1:]))))
                gate[axis]=np.column_stack((alpha,coeff,nvec(byhead*gain)[None,:].repeat(T,axis=0)))
    fouts=dict(zip(order,pulse_ffn(p,l,ffargs)))
    for route in prob:
        orig=fouts[route,None]
        fn=b[key("ffn_post_norm",l)] if route=="new" else C["old_"+key("ffn_post_norm",l)][:-1]
        dx=orig if route=="new" else orig[1:]
        base_check[route+"_F"]=float(np.sum((dx-fn)**2)/np.sum(fn.astype(float)**2))**.5
        for axis in AXES:F[axis,route]=fouts[route,axis]-orig
    return A,F,raw,gate,base_check,identity

# Per-position table: response lengths, cosine before/after, and weights are retained.
COLS=["position","cos_before","cos_after","a_before","b_before","a_after","b_after",
      "angle_weight","delta_cos","delta_pair_length_sine","direction_only_cross_energy",
      "new_solo_energy"]
def pairs(pos,a,b,c,d):
    na,nb,nc,nd=map(nvec,(a,b,c,d))
    p0,p1=na*nb,nc*nd
    old=div(np.sum(a*b,axis=1),p0);new=div(np.sum(c*d,axis=1),p1);delta=new-old
    scale=div(na*nd-nb*nc,np.hypot(na,nb)*np.hypot(nc,nd))
    return np.column_stack((pos,old,new,na,nb,nc,nd,np.minimum(p0,p1),delta,scale,2*p1*delta,nc**2+nd**2))

def summary(a):
    ok=(a[:,7]>0)&np.isfinite(a[:,8]);x=a[ok];w=x[:,7];ws=w.sum()
    if not len(x):return dict(n=len(a),defined=0)
    dc=x[:,8];e=x[:,11].sum();perm=np.argsort(abs(dc)); med=abs(dc)[perm][np.searchsorted(np.cumsum(w[perm]),.5*ws)]
    return dict(n=len(a),defined=len(x),angle_weight=float(ws),weighted_abs_cos_change=float(w@abs(dc)/ws),
                weighted_signed_cos_change=float(w@dc/ws),weighted_median_abs_cos_change=float(med),
                weighted_sign_flip_fraction=float(w@((x[:,1]*x[:,2])<0)/ws),
                mean_abs_length_pair_sine=float(w@abs(x[:,9])/ws),new_solo_energy=float(e),
                direction_only_abs_over_new_solo_energy=float(abs(x[:,10]).sum()/e),
                direction_only_signed_over_new_solo_energy=float(x[:,10].sum()/e),
                coverage_new_energy=float(e/a[:,11].sum()) if a[:,11].sum() else None)
def agreement(x,y):
    # Summable sufficient stats for native x and smooth y in the original residual basis.
    return np.array([np.sum(x*x),np.sum(y*y),np.sum(x*y),np.sum((x-y)**2)],float)
def qstats(arr):
    xx,yy,xy,dd=np.sum(arr,axis=0)
    return {"pooled_cosine":float(xy/np.sqrt(xx*yy)) if xx*yy else None,
            "relative_vector_error_over_smooth":float(np.sqrt(dd/yy)) if yy else None,
            "native_rms_over_smooth":float(np.sqrt(xx/yy)) if yy else None}
def off_scalar(a,b):
    factor=np.nan_to_num(div(np.sum(a*b,axis=1),np.sum(a*a,axis=1)))[:,None]
    return np.array([np.sum((b-factor*a)**2),np.sum(b*b)])

def main(reader,out):
    sources(HERE/"source-bindings.json");sources(HERE/"analysis-bindings.json")
    ck=read(out/"native-checks.json")["cases"];p=Pack(reader)
    B=[loadz(out/"baseline"/(name(i)+".npz")) for i in range(8)]
    E=recorder(out,"analysis");ok=False
    try:
        positions={};terms={};checks={};quality={};scalar={}; maxid=0.
        with E.span("research.invocation",attributes={"phase_name":"full_dimensional_selectivity"}):
            for i,base in enumerate(B):
                case=name(i);C=loadz(out/"crosses"/(case+".npz"));slots=ck[case]["slots"]
                vectors={};checks[case]={}
                for l in LAYERS:
                    a,f,raw,gate,ckb,ident=smooth(p,l,i,B,C,slots);maxid=max(maxid,ident);checks[case][l]=ckb
                    for axis in AXES:
                        pos=np.arange(slots[axis]+1,len(base[key("attn_post_norm",l)]))
                        positions[f"heads/{case}/{axis}/{l}"]=gate[axis][pos]
                        for branch,nm,sv in (("A","attn_post_norm",a),("F","ffn_post_norm",f),("raw","attn_post_norm",raw)):
                            k=key(nm,l); nnew=C[f"{axis}_new_{k}"]; nold=C[f"{axis}_old_{k}"]
                            snew,sold=sv[axis,"new"],sv[axis,"old"]
                            sm={"prev":snew[pos-1],"old":sold[pos],"new":snew[pos]}
                            vectors[axis,"smooth",l,branch]=sm
                            scalar.setdefault((axis,"smooth",l,branch),[]).append(off_scalar(sm["old"],sm["new"]))
                            if branch=="raw":continue
                            nat={"prev":nnew[pos-1].astype(float),"old":nold[pos-1].astype(float),"new":nnew[pos].astype(float)}
                            vectors[axis,"native",l,branch]=nat
                            scalar.setdefault((axis,"native",l,branch),[]).append(off_scalar(nat["old"],nat["new"]))
                            for state in ("old","new"):quality.setdefault((axis,l,branch,state),[]).append(agreement(nat[state],sm[state]))
                for axis in AXES:
                    pos=np.arange(slots[axis]+1,ck[case]["n"])
                    relations=[("two_readers",15,"A",16,"A"),("two_readers_before_RMS",15,"raw",16,"raw")]
                    relations.extend((f"attention_FFN_{l}",l,"A",l,"F") for l in LAYERS)
                    for label,l,b,k,d in relations:
                        for mode in (("smooth",) if b=="raw" else ("native","smooth")):
                            X,Y=(vectors[axis,mode,z,h] for z,h in ((l,b),(k,d)))
                            for label2,o,n in (("slot","old","new"),("natural","prev","new"),("query_skip","prev","old")):
                                tab=pairs(pos,X[o],Y[o],X[n],Y[n])
                                path="/".join((case,axis,mode,label,label2));positions[path]=tab
                                terms.setdefault((mode,label,label2),[]).append((case,axis,path))
                print("Reduced",case,flush=True)
            grouped={};illustrations={}
            for key0,rows in terms.items():
                mode,rel,transition=key0;keyid="/".join(key0)
                alltab=np.vstack([positions[path] for _,_,path in rows]);grouped[keyid]=dict(all=summary(alltab),groups={})
                for word in ("channel","reordered"):
                    for axis in AXES:
                        tabs=[positions[path] for c,s,path in rows if c.endswith("-"+word) and s==axis]
                        grouped[keyid]["groups"][word+"/"+axis]=summary(np.vstack(tabs))
                if mode=="smooth" and transition=="slot":
                    pick=max(((float(np.nan_to_num(t[7]*abs(t[8]))),case,axis,int(t[0]),r,path) for case,axis,path in rows
                              for r,t in enumerate(positions[path])),key=lambda row:row[0])
                    _,case,axis,t,r,path=pick
                    def asrow(tab):return {nm:float(v) if np.isfinite(v) else None for nm,v in zip(COLS,tab)}
                    ex={"case":case,"axis":axis,"position":t,"source":ck[case]["slots"][axis],"smooth":asrow(positions[path][r])}
                    npth=path.replace("/smooth/","/native/")
                    if npth in positions:ex["native"]=asrow(positions[npth][r])
                    illustrations[rel]=ex
            def srate(rows):
                num,den=np.sum(rows,axis=0);return float(np.sqrt(num/den)) if den else None
            savez(out/"by-position.npz",positions)
            savej(out/"result.json",dict(scope="Eight unedited natural Stock prompt histories and controlled finite replays. Positions are not independent replicates.",
                 prediction_vs_result=grouped,example_selection="largest weight times absolute cosine change in the smooth isolated slot comparison; not a typicality estimate",
                 examples=illustrations,table_columns=COLS,heads_columns="8 new-slot probabilities, 8 old source probabilities, 8 learned-gain-weighted projected source-value norms, by head",
                 native_to_smooth={"/".join(map(str,k)):qstats(v) for k,v in quality.items()},
                 residual_after_best_per_position_scalar_over_new_norm={"/".join(map(str,k)):srate(v) for k,v in scalar.items()},
                 natural_or_crossed_baseline_relative_replay_error=checks,attention_probability_identity_max_abs=maxid,
                 failures_only={"scope":"not a capability, behavior or population-level inference"},what_this_changes="Separates the native natural transition from arrival of a single shared memory item under the same receiving conditions."))
        ok=True
    finally:E.close("FINISHED" if ok else "FAILED")
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE)
