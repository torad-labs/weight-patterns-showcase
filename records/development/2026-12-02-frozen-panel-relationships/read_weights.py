"""CPU reading of Stock and native overlay bytes, not an inference or an edit.
Args: trusted gguf-py directory, verified archive root, endpoint .npz, output .json.
The number of rows per I/O tile has no scientific meaning.
"""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
P=ROOT/"studies/04-round-2-overlap/runs/frozen-energy-generalization"
L=20
TEMPLATES=("channel","reordered")
CORNERS=((5,1),(5,2),(7,1),(7,2))
STATES=("original","175","189","390")
EDGES={"d5":(0,1),"d7":(2,3),"k1":(0,2),"k2":(1,3)}


def read(p): return json.loads(p.read_bytes())
def mag(x): return float(np.linalg.norm(x))
def cosine(x,y):
    n=mag(x)*mag(y)
    return float(np.vdot(x,y)/n) if n else None
def unit(a): return a/np.linalg.norm(a,axis=-1,keepdims=True)
def stats(a):
    a=np.ravel(a)
    return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),
                argmin=int(np.argmin(a)),argmax=int(np.argmax(a)),zeros=int(np.count_nonzero(a==0)))
def spectrum(s):
    s=np.sort(abs(s))[::-1]; p=s*s/(s@s); pp=p[p>0]
    return dict(singular_values=s.tolist(),effective_rank_power=float(np.exp(-sum(pp*np.log(pp)))),
                top1=float(p[0]),top16=float(sum(p[:16])))
def bf(bits):
    return np.left_shift(bits.astype("<u4"),16).view("<f4")
def rel(y,target): return mag(y-target)/mag(target) if mag(target) else None
def fn(v,d,w): return f"novel-v{v}-d{d}-{w}"


def main(gguf_dir,rawroot,endfile,outfile):
    sys.path.insert(0,str(gguf_dir.resolve()))
    from gguf import GGUFReader
    dec=read(P/"declaration.json")
    stock=next(f for f in dec["inputs"] if f.startswith("models/") and f.endswith(".gguf"))
    r=GGUFReader(str(ROOT/stock),"r"); ts={t.name:t for t in r.tensors}
    eps=float(r.fields["gemma4.attention.layer_norm_rms_epsilon"].contents())
    meta={t.name:dict(gguf_shape=t.shape.tolist(),type=t.tensor_type.name) for t in ts.values() if t.name.startswith("blk.20.")}
    def vec(i,label):
        t=ts[f"blk.{i}.{label}.weight"]; assert t.tensor_type.name=="F32"
        return np.array(t.data,dtype=np.float64)
    def words(label):
        t=ts[label];assert t.tensor_type.name=="BF16" and t.data.dtype==np.uint8
        return t.data.view("<u2")  # stored (output,input) axes
    layers=int(r.fields["gemma4.block_count"].contents())
    gains={k:np.stack([vec(i,k) for i in range(layers)]) for k in ("ffn_norm","post_ffw_norm")}
    gain_read={}
    for label,A in gains.items():
        uniq={}
        for i,row in enumerate(A):uniq.setdefault(hashlib.sha256(row.tobytes()).hexdigest(),[]).append(i)
        gain_read[label]={"values_at_20":A[L].tolist(),"rows":[{
            **stats(g),"l2":mag(g),"negative":int(sum(g<0)),"max_abs_index":int(np.argmax(abs(g))),
            "max_abs_weight":float(g[np.argmax(abs(g))]),"diag_top1_energy":float(max(g*g)/(g@g))} for g in A],
            "spectrum_across_layers":spectrum(np.linalg.svd(A,compute_uv=False)),
            "diag_spectrum_at_20":spectrum(abs(A[L])),
            "identical_layer_profiles":[g for g in uniq.values() if len(g)>1],
            "adjacent_profile_cosines":[cosine(a,b) for a,b in zip(A,A[1:])]}
    ids=[fn(v,d,w) for w in TEMPLATES for v,d in CORNERS]
    with np.load(endfile,allow_pickle=False) as npz:
        bounds={s:np.stack([npz[s+"/"+k] for k in ids]).astype(float) for s in STATES}
    h,native=np.swapaxes(bounds["original"],0,1)
    hscale=np.sqrt((h*h).mean(1,keepdims=True)+eps)
    x=h/hscale*gains["ffn_norm"][L]
    gp,up,dn=(words(f"blk.20.ffn_{t}.weight") for t in ("gate","up","down"))
    H,W=gp.shape; assert up.shape==(H,W) and dn.shape==(W,H) and W==h.shape[1]
    ey=np.zeros_like(h); norms=np.zeros((3,H)); dots=np.zeros((3,H)); dn_out_energy=np.zeros(W)
    # Read both input rows and their architecturally matched output column for every hidden unit.
    ew=[(wi*4+a,wi*4+b) for wi in range(2) for a,b in EDGES.values()]
    gate_delta=np.zeros((len(ew),W));up_delta=gate_delta.copy()
    drives=np.empty((len(ew),H))
    for lo in range(0,H,256):
        sl=slice(lo,min(lo+256,H))
        g,u,d=bf(gp[sl]),bf(up[sl]),bf(dn[:,sl]).T
        def diag(A,B):return np.einsum("ij,ij->i",A,B,dtype=np.float64)
        norms[:,sl]=[diag(m,m) for m in (g,u,d)]
        dots[:,sl]=[diag(g,u),diag(g,d),diag(u,d)]
        dn_out_energy+=np.einsum("ij,ij->j",d,d,dtype=np.float64)
        z=x@g.T
        f=.5*z*(1+np.tanh(np.sqrt(2/np.pi)*z*(1+.044715*z*z)))
        uval=x@u.T
        act=f*uval
        ey+=act@d
        for j,(a,b) in enumerate(ew):
            gate_delta[j]+=((f[b]-f[a])*(uval[b]+uval[a])/2)@d
            up_delta[j]+=((uval[b]-uval[a])*(f[b]+f[a])/2)@d
            drives[j,sl]=abs(act[b]-act[a])*np.sqrt(norms[2,sl])
    normvec=np.sqrt(norms)
    # Exact spectrum of each two-row input read, not a truncated estimate of the large FFN.
    lo,hi=(norms[0]+norms[1])/2,np.hypot((norms[0]-norms[1])/2,dots[0])
    ev=np.stack([np.maximum(0,lo+hi),np.maximum(0,lo-hi)])
    p=ev/ev.sum(0)
    entropy=-np.sum(p*np.log(np.where(p>0,p,1)),axis=0)
    pairs={}
    for i,(a,b,label) in enumerate(((0,1,"gate_up"),(0,2,"gate_down"),(1,2,"up_down"))):
        den=normvec[a]*normvec[b]
        cs=np.divide(dots[i],den,out=np.full(H,np.nan),where=den>0)
        pairs[label]={"values":[float(t) if np.isfinite(t) else None for t in cs],
                      "defined":int(np.isfinite(cs).sum()),"summary":stats(cs[np.isfinite(cs)]),
                      "max_abs_id":int(np.nanargmax(abs(cs)))}
    Hstat={}
    for label,row in zip(("gate_input_rows","up_input_rows","down_output_columns","down_output_rows"),
                         [*normvec,np.sqrt(dn_out_energy)]):
        sr=stats(row);mn=float(min(row[row>0]));med=float(np.median(row))
        Hstat[label]={"per_unit":row.tolist(),"summary":sr,"min_positive_over_median":mn/med,
                      "frobenius":mag(row)}
    post=gains["post_ffw_norm"][L];sc=1/np.sqrt((ey*ey).mean(1,keepdims=True)+eps)
    bhat=ey*sc*post; observed=native-h; pred=h+bhat
    t_hat=unit(pred)-unit(h);t_cap=unit(native)-unit(h)
    replay_cases={k:dict(branch_relative_error=rel(bhat[i],observed[i]),branch_cosine=cosine(bhat[i],observed[i]),
            turn_relative_error=rel(t_hat[i],t_cap[i])) for i,k in enumerate(ids)}
    replay_edges={}
    for j,(a,b) in enumerate(ew):
        edge=TEMPLATES[j//4]+"/"+list(EDGES)[j%4]; dt=t_hat[b]-t_hat[a]; dcap=t_cap[b]-t_cap[a]
        db=bhat[b]-bhat[a]; obs=observed[b]-observed[a]
        # Algebraic expansion of a product difference, not a causal intervention.
        mul=(sc[b]+sc[a])/2*post
        dg,du=gate_delta[j]*mul,up_delta[j]*mul
        dr=(sc[b]-sc[a])*(ey[b]+ey[a])/2*post
        assert np.allclose(dg+du+dr,db,atol=1e-10,rtol=1e-9)
        replay_edges[edge]=dict(turn_relative_error=rel(dt,dcap),turn_cosine=cosine(dt,dcap),
            branch_relative_error=rel(db,obs),branch_cosine=cosine(db,obs),
            gate_change_norm=mag(dg),up_change_norm=mag(du),post_rms_change_norm=mag(dr),
            gate_up_change_cosine=cosine(dg,du),predicted_branch_change_norm=mag(db),
            largest_pre_normalization_hidden_drive=int(np.argmax(drives[j])),
            largest_drive_share_of_sum=float(max(drives[j])/sum(drives[j])))
    # Four actual input IDs only, read without a vocabulary decoder. This is a lexical control.
    paired=read(P/"paired-outcomes.json")["records"]
    tokenlists=[]
    for cid in ids:
        row=paired["original/"+cid]["records"]["case.json"]["record"]
        tokenlists.append(read(rawroot/row)["tokens"])
    role_ids={}
    for j,(a,b) in enumerate(ew):
        dif=[(x,y) for x,y in zip(tokenlists[a],tokenlists[b]) if x!=y]
        assert len(dif)==1
        role=list(EDGES)[j%4][0]; assert role_ids.setdefault(role,dif[0])==dif[0]
    lex={"changed_prompt_ids":role_ids}
    for tab in ("token_embd.weight","per_layer_token_embd.weight"):
        ss=words(tab);ds={k:bf(ss[b]).astype(float)-bf(ss[a]).astype(float) for k,(a,b) in role_ids.items()}
        lex[tab]={"width":ss.shape[1],"descent_delta_norm":mag(ds["d"]),"speed_delta_norm":mag(ds["k"]),
                   "ratio_per_joule":(mag(ds["d"])/20)/(mag(ds["k"])/24),
                   "substitutions_cosine":cosine(ds["d"],ds["k"])}
        if tab=="token_embd.weight":
            lex[tab]["same_role_cosine_with_captured_turn_response"]={TEMPLATES[j//4]+"/"+list(EDGES)[j%4]:
                cosine(ds[list(EDGES)[j%4][0]],t_cap[b]-t_cap[a]) for j,(a,b) in enumerate(ew)}
    # Never fill an unobserved seed entry with a Stock value. Compare absolute
    # BF16 words at shared overlay addresses, enumerating one-sided addresses separately.
    old=read(ROOT/dec["previous_profile"]["record"]);states=[]
    for s in ("175","189"):
        rec=old["states"][s]; cp=read(ROOT/rec["checkpoint"]["record"])
        states.append((cp,np.load(ROOT/rec["overrides"]["record"],allow_pickle=False)))
    assert states[0][0]["base_seed"]==states[1][0]["base_seed"]
    delta={}
    try:
        for i,(r0,r1) in enumerate(zip(states[0][0]["inventory"],states[1][0]["inventory"],strict=True)):
            assert r0["name"]==r1["name"]
            ix=[z[f"index_{i}"] for _,z in states]; bits=[z[f"value_{i}"] for _,z in states]
            assert all(np.all(idx[1:]>idx[:-1]) for idx in ix)
            common,i0,i1=np.intersect1d(*ix,assume_unique=True,return_indices=True)
            a,b=bits[0][i0],bits[1][i1]; mask=a!=b
            diff=bf(b[mask]).astype(float)-bf(a[mask]).astype(float)
            row={"shared_addresses":len(common),"shared_words_changed":int(mask.sum()),
                 "only_175":len(ix[0])-len(common),"only_189":len(ix[1])-len(common),
                 "shared_change_l2":mag(diff)}
            if r0["name"].startswith("blk.20.") and mask.any():
                shape=words(r0["name"]).shape
                k=int(np.argmax(abs(diff)));idx=int(common[mask][k])
                row.update(largest_shared_change={"row":idx//shape[1],"column":idx%shape[1],
                      "175":float(bf(a[mask][k:k+1])[0]),"189":float(bf(b[mask][k:k+1])[0])},
                      touched_output_rows=len(np.unique(common[mask]//shape[1])))
            delta[r0["name"]]=row
    finally:
        for _,z in states:z.close()
    radius={}
    for s,B in bounds.items():
        A,Z=B[:,0],B[:,1]; F=Z-A; xx=(A*A).sum(1)
        selfterm=(F*F).sum(1)/xx;inter=2*(F*A).sum(1)/xx
        assert np.allclose(1+selfterm+inter,(Z*Z).sum(1)/xx)
        for j,(a,b) in enumerate(ew):
            k=s+"/"+TEMPLATES[j//4]+"/"+list(EDGES)[j%4]
            radius[k]=dict(delta_branch_squared_over_input_squared=float(selfterm[b]-selfterm[a]),
               delta_twice_input_branch_dot_over_input_squared=float(inter[b]-inter[a]),
               delta_log_branch_norm=float(np.log(mag(F[b])/mag(F[a]))),
               delta_log_input_norm=float(np.log(mag(A[b])/mag(A[a]))))
    result={"source":stock,"declared_and_checked_stock_sha256":dec["model_sha256"],"metadata":{"block_count":layers,
            "tensor_count":len(ts),"ffn20":meta,"epsilon":eps},"gains":gain_read,"hidden_unit_norms":Hstat,
            "small_spectra":{"object":"two input rows of each matched gate/up hidden unit; power entropy effective rank",
            "effective_rank":np.exp(entropy).tolist(),"top1_power":p[0].tolist()},
            "architectural_cosines":pairs,"embedding_control":lex,
            "local_cpu_readback":{"cases":replay_cases,"edges":replay_edges,"arithmetic":"FP64 accumulation, tanh GELU, native BF16/F32 stored weights; not bit-exact accelerator emulation"},
            "175_to_189_overlay_read":{"shared_seed_sha256":states[0][0]["base_seed"]["model_sha256"],
                  "source_npz":{s:old["states"][s]["overrides"] for s in ("175","189")},"by_matrix":delta},
            "radial_energy_decomposition":radius}
    outfile.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":main(*(Path(a) for a in sys.argv[1:]))
