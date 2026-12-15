"""Replay identical perturbations in different receiving states; stop at pre-RoPE queries."""
import math
import numpy as np
from common import L,COORDS,bf,rms,gelu,roundbf,split,compare,read,SPLIT

def nr_jvp(z,v,eps,gain):
    r=rms(z,eps)
    return (v-z*np.mean(z*v,axis=-1,keepdims=True)/(r*r))*(gain/r)

def d_gelu(x):
    c=np.sqrt(2/np.pi); t=np.tanh(c*x*(1+.044715*x*x))
    return (1+t)/2+x*(1-t*t)*c*(1+3*.044715*x*x)/2

class Receiver:
    def __init__(self,p,panel,cast):
        self.eps,self.cast=p.eps,cast
        self.gs,self.P,self.W=[bf(p.wt(i,k)).astype(float) for i,k in
                          ((L,"inp_gate"),(L,"proj"),(L+1,"attn_q"))]
        self.pg=p.g(L,"post_norm")
        self.scale=float(p.g(L,"layer_output_scale").item())
        self.ag=p.g(L+1,"attn_norm");self.qg=p.g(L+1,"attn_q_norm")
        self.heads=p.heads; ns=len(self.qg)
        assert self.W.shape==(self.heads*ns,p.width)
        key=panel.last_id; a=self.gs.shape[0]
        token=bf(p.bits("token_embd.weight")[key]).astype(float)*math.sqrt(p.width)
        sl=slice(L*a,(L+1)*a)
        shared=bf(p.bits("per_layer_model_proj.weight")[sl]).astype(float)@cast(token)/math.sqrt(p.width)
        own=bf(p.bits("per_layer_token_embd.weight")[key,sl]).astype(float)*math.sqrt(a)
        self.per=(shared/rms(shared,p.eps)*p.gain("per_layer_proj_norm.weight")+own)/math.sqrt(2)
    def heads_of(self,v):
        return v.reshape(len(v),self.heads,-1)
    def query_norm(self,q):
        return q/rms(q,self.eps)*self.qg
    def read_z(self,z):
        a=z/rms(z,self.eps)*self.ag
        q=self.heads_of(self.cast(a)@self.W.T)
        return {"A":a,"Qraw":q,"Q":self.query_norm(q)}
    def calc(self,y):
        g=self.cast(y)@self.gs.T
        v=self.cast(gelu(g)*self.per)@self.P.T
        ple=v/rms(v,self.eps)*self.pg
        z=(y+ple)*self.scale
        return {"Y":y,"g":g,"v":v,"P":ple,"Z":z,**self.read_z(z)}
    def tangent(self,S,dy):
        # A JVP of the smooth calculation, not a derivative of BF16 rounding.
        dg=dy@self.gs.T;dv=(d_gelu(S["g"])*dg*self.per)@self.P.T
        dp=nr_jvp(S["v"],dv,self.eps,self.pg);dz=(dy+dp)*self.scale
        da=nr_jvp(S["Z"],dz,self.eps,self.ag)
        dq=self.heads_of(da@self.W.T)
        return {"Y":dy,"P":dp,"Z":dz,"A":da,"Qraw":dq,"Q":nr_jvp(S["Qraw"],dq,self.eps,self.qg)}
    def canceled_q(self,z):
        # Same fixed z, no operand rounding at the query multiply. In the first
        # RMS divisor's place only epsilon*r(z)^2 remains after head normalization.
        raw=self.heads_of((z*self.ag)@self.W.T)
        s=np.mean(raw*raw,axis=-1,keepdims=True)
        eps2=self.eps*rms(z,self.eps)[:,None,:]**2
        return raw*self.qg/np.sqrt(s+eps2),eps2/(s+eps2)

STAGES=("Y","P","Z","A","Qraw","Q")
def delta(a,b,keys):
    return {k:b[k]-a[k] for k in keys}

def comp(old,new,i,keys,common=None):
    stats={k:compare(old[k][i],new[k][i]) for k in keys}
    if "Q" in keys:
        stats["heads"]=[compare(a,b) for a,b in zip(old["Q"][i],new["Q"][i])]
    if common is not None:
        a,b=old["A"][i],new["A"][i]
        stats["A"]["residual_after_rms_scalar_over_old"]=float(np.linalg.norm(b-common*a)/np.linalg.norm(a))
    return stats

def two_directions(old,new,i):
    v,w=old["depth"]["Q"][i],old["speed"]["Q"][i]
    V,W=new["depth"]["Q"][i],new["speed"]["Q"][i]
    n,m=np.linalg.norm(v),np.linalg.norm(w)
    joint=compare(np.r_[v.ravel()/n,w.ravel()/m],np.r_[V.ravel()/n,W.ravel()/m])
    return {"both_equal_weight":joint,"cos_between_operand_responses_before":compare(v,w)["cosine"],
            "cos_between_operand_responses_after":compare(V,W)["cosine"]}

def run(p,panel):
    y,b=panel.y,panel.b;n=len(y); ix=np.arange(n)
    def mates(kind):
        out=np.full(n,-1)
        for key,i,j in panel.edges():
            if kind in key: out[i]=j;out[j]=i
        assert min(out)>=0
        return out
    phys={k:y[mates(k)]-y for k in ("depth","speed")}
    saved=read(SPLIT/"read-through.json")["by_arithmetic"]
    ans={"case_order":panel.ids,"head_width":len(p.g(L+1,"attn_q_norm")),"query_heads":p.heads,
         "observation_stops":"learned per-head RMS-normalized query, before RoPE; no keys, scores, output or behavior",
         "physical_fixed_input_definition":"For each endpoint use exactly the signed FFN merge difference to its depth or speed mate, identically in both receiving states. No comparison frames are aligned.",
         "arithmetic":{}}
    for mode,cast,prior in (("smooth",lambda a:a,"fp64"),("bf16_operands",roundbf,"bf16_operand_sensitivity")):
        R=Receiver(p,panel,cast); S0=R.calc(y); nq,epsfraction=R.canceled_q(S0["Z"])
        md={"epsilon_share_max_by_head":epsfraction[:,:,0].max(axis=0).tolist(),
            "analytic_canceled_vs_calculated_Q_max_rel":float(np.max(np.linalg.norm(nq-S0["Q"],axis=-1)/np.linalg.norm(S0["Q"],axis=-1))),
            "coordinates":{}}
        for j in COORDS:
            sh=(b[:,j]/p.g(L,"post_ffw_norm")[j])**2/p.width
            direct=np.zeros_like(y);direct[:,j]=-b[:,j]
            perturb={"direct":direct,**phys}
            base={k:delta(S0,R.calc(y+v),STAGES) for k,v in perturb.items()}
            smooth=mode=="smooth"
            if smooth: j0={k:R.tangent(S0,v) for k,v in perturb.items()}
            site={}
            for arm,mult in (("removed",0),("doubled",2)):
                d,_=split(b,j,sh,mult,b[:,j]); Sr=R.calc(y+d)
                k=(rms(S0["Z"],p.eps)/rms(Sr["Z"],p.eps))[:,0]
                new={}; fZ={}; jR={}
                for name,v in perturb.items():
                    new[name]=delta(Sr,R.calc(y+d+v),STAGES)
                    # Challenge the downstream normalization/query alone with the *same* physical dz.
                    fZ[name]=delta(Sr,R.read_z(Sr["Z"]+base[name]["Z"]),("A","Qraw","Q"))
                    if smooth:jR[name]=R.tangent(Sr,v)
                ed={}
                for i,cid in enumerate(panel.ids):
                    q={"reciprocal_rms_ratio":float(k[i]),"response":{}}
                    for name in perturb:
                        c=comp(base[name],new[name],i,STAGES,k[i])
                        c["same_delta_Z_in_both_receivers"]=comp(base[name],fZ[name],i,("A","Qraw","Q"),k[i])
                        c["baseline_relative_normalized_query_displacement_by_head"]=(
                            np.linalg.norm(base[name]["Q"][i],axis=1)/np.linalg.norm(S0["Q"][i],axis=1)).tolist()
                        if smooth:c["smooth_tangent"]=comp(j0[name],jR[name],i,STAGES,k[i])
                        q["response"][name]=c
                    q["physical_selectivity"]=two_directions(base,new,i)
                    if smooth:q["tangent_selectivity"]=two_directions(j0,jR,i)
                    ed[cid]=q
                site[arm]=ed
                if arm=="removed":
                    z=saved[prior][str(j)]["direct_delta_after_denom_removed_by_case"]
                    site["old_record_max_abs_diff_in_direct_next_read_l2"]=max(abs(z[c]-float(np.linalg.norm(new["direct"]["A"][i]))) for i,c in enumerate(panel.ids))
            md["coordinates"][str(j)]=site
        ans["arithmetic"][mode]=md
    return ans
