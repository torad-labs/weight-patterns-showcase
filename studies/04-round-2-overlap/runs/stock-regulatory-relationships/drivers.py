"""What feeds a denominator coordinate? Follow the native input through the gated FFN."""
import numpy as np
from common import L,COORDS,bf,rms,gelu,roundbf,split,describe,compare

def halves(abs_terms):
    a=np.sort(abs_terms,axis=-1)[:,::-1]
    return (1+(np.cumsum(a,axis=-1)<a.sum(axis=-1,keepdims=True)/2).sum(axis=-1)).tolist()

def forward(p, inputs, cast):
    # Retain hidden factors only for the native arm; project all intervention arms.
    X=cast(np.concatenate(inputs)); width=X.shape[-1]; n=len(inputs[0])
    gw,uw,dw=[p.wt(L,k) for k in ("ffn_gate","ffn_up","ffn_down")]
    G,U,H=[np.empty((n,len(gw))) for _ in range(3)]
    Z=np.zeros((len(X),width))
    for lo in range(0,len(gw),256):
        sl=slice(lo,lo+256)
        g=gelu(X@bf(gw[sl]).T); u=X@bf(uw[sl]).T; h=cast(g*u)
        G[:,sl],U[:,sl],H[:,sl]=g[:n],u[:n],h[:n]
        Z+=h@bf(dw[:,sl]).T
    return Z.reshape(len(inputs),n,width),G,U,H

def read_unit(p,k,X,uc):
    out={}
    for path in ("ffn_gate","ffn_up"):
        v=bf(p.wt(L,path)[k]).astype(float)
        c=X*v
        order=np.argsort(-np.mean(np.abs(c),axis=0),kind="stable")
        out[path]={"signed_sum":np.sum(c,axis=1).tolist(),
                   "half_absolute_mass_n_inputs":halves(np.abs(c)),
                   "largest_by_mean_absolute_value":[{"input":int(i),"contribution":c[:,i].tolist()} for i in order[:5]],
                   "selected_input_contribution":c[:,uc].tolist()}
    return out

def run(p, panel):
    h,y,b=panel.h,panel.y,panel.b
    pre,post=p.g(L,"ffn_norm"),p.g(L,"post_ffw_norm")
    inshare=h*h/np.sum(h*h,axis=1,keepdims=True)
    uc=int(np.argmax(inshare.mean(axis=0)))       # declared, before checking either outcome
    s=h[:,uc]**2/(np.sum(h*h,axis=1)+p.width*p.eps)
    X=h/rms(h,p.eps)*pre
    drop,k=split(X,uc,s,0,X[:,uc])
    twice,_=split(X,uc,s,2,X[:,uc]); mute=np.zeros_like(X);mute[:,uc]=-X[:,uc]
    arms={"intact":X,"remove_denominator":X+drop,"mute_emission":X+mute,
          "remove_both":X+drop+mute,"double_denominator":X+twice,"common_scale_all":X*k[:,None]}
    out={"case_order":panel.ids,"incoming_coordinate":uc,
         "highest_individually":np.argmax(inshare,axis=1).tolist(),"input_fraction":inshare[:,uc].tolist(),
         "input_ffn_gain":float(pre[uc]),"input_emitted_energy_fraction":
             (X[:,uc]**2/np.sum(X**2,axis=1)).tolist(),
         "denominator_only_other_multiplier":k.tolist(),"common_suffix_length":panel.suffix,
         "suffix":{},"arithmetic":{}}
    for cid,a,_ in panel.cases:
        hS,yS=a[-panel.suffix:].astype(float).transpose(1,0,2); bs=yS-hS
        ic=hS[:,uc]**2/np.sum(hS**2,axis=1)
        out["suffix"][cid]={"incoming_share":describe(ic),"incoming_wins_positions":int(sum(np.argmax(hS*hS,axis=1)==uc)),
                            "outgoing_denominator_shares":{str(j):describe((bs[:,j]/post[j])**2/p.width) for j in COORDS}}
    dw=p.wt(L,"ffn_down")
    for mode,cast in (("smooth",lambda a:a),("bf16_operands",roundbf)):
        Z,G,U,H=forward(p,list(arms.values()),cast);base=Z[0];den=np.sum(base**2,axis=1)+p.width*p.eps
        orig=base/rms(base,p.eps)*post
        rec={"base_native_write_relative_error":(np.linalg.norm(orig-b,axis=1)/np.linalg.norm(b,axis=1)).tolist(),
             "inputs":{},"outgoing":{}}
        for arm,z in zip(arms,Z):
            zz=np.sum(z*z,axis=1)+p.width*p.eps;cc=[compare(a,c) for a,c in zip(base,z)]
            rec["inputs"][arm]={"raw_vector_l2_ratio":[a["ratio"] for a in cc],
                                "nonparallel_over_base":[a["nonparallel_over_old"] for a in cc],
                                "per_coordinate":{str(j):{"raw":z[:,j].tolist(),"eps_denom_share":(z[:,j]**2/zz).tolist()}
                                                  for j in COORDS}}
        for j in COORDS:
            w=bf(dw[j]).astype(float)
            c=H*w; ac=np.abs(c); total=ac.sum(axis=1)
            order=np.argsort(-ac.mean(axis=0),kind="stable")
            k0=int(order[0]); column=bf(dw[:,k0]).astype(float);za=base-H[:,k0,None]*column
            zz=np.sum(za*za,axis=1)+p.width*p.eps
            info={"sum_check_max_abs":float(abs(c.sum(axis=1)-base[:,j]).max()),
                  "native_eps_share":((b[:,j]/post[j])**2/p.width).tolist(),
                  "cancellation_abs_sum_over_abs_net":(total/abs(base[:,j])).tolist(),
                  "half_absolute_mass_n_units":halves(ac),
                  "top_unit_per_case":np.argmax(ac,axis=1).tolist(),
                  "largest_units":[{"unit":int(i),"write_weight":float(w[i]),"post_gelu":G[:,i].tolist(),
                      "up":U[:,i].tolist(),"signed_contribution":c[:,i].tolist(),
                      "fraction_of_net":(c[:,i]/base[:,j]).tolist(),"fraction_of_absolute":(ac[:,i]/total).tolist()}
                                      for i in order[:5]],
                  "top_unit_input_factors":read_unit(p,k0,cast(X),uc),
                  "top_unit_muted":{"unit":k0,"whole_raw_l2_ratio":(np.linalg.norm(za,axis=1)/np.linalg.norm(base,axis=1)).tolist(),
                      "per_coordinate":{str(i):{"raw":za[:,i].tolist(),"eps_denom_share":(za[:,i]**2/zz).tolist()} for i in COORDS}},
                  "edges":{}}
            for key,i,t in panel.edges():
                # Symmetric product difference, before the rounding of the hidden product.
                gate=(G[t]-G[i])*(U[t]+U[i])/2*w
                up=(G[t]+G[i])*(U[t]-U[i])/2*w
                diff=c[t]-c[i]
                info["edges"][key]={"raw_change":float(base[t,j]-base[i,j]),"gate":float(gate.sum()),"up":float(up.sum()),
                                    "rounding":float((diff-gate-up).sum()),"largest_changing_unit":int(np.argmax(abs(diff))),
                                    "contribution_of_base_top_unit":float(diff[k0])}
            rec["outgoing"][str(j)]=info
        out["arithmetic"][mode]=rec
    return out
