"""Post-hoc: locate the small direct write at the next read and test factorial mixing.
Uses the same eight Stock endpoints. No downstream native recording exists for this panel.
Args: verified archive root, trusted gguf-py, output file.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay import (SOURCE,ROOT,HERE,COORDS,WORDS,CORNERS,split,roundbf,bf,read,gelu,rms,
                    size,unit,angle,read_prefill,name)

def main(raw,ggufdir,out):
    sys.path.insert(0,str(ggufdir))
    from gguf import GGUFReader
    dec=read(HERE/"declaration.json");ref=read(SOURCE/"paired-outcomes.json")["records"]
    src=read(out.parent/"measurements.json")["source"]
    g=GGUFReader(str(ROOT/dec["inputs"][-1]),"r");ts={t.name:t for t in g.tensors}
    def W(k):return bf(ts[k].data.view("<u2")).astype(float)
    def G(k):return ts[k].data.astype(float)
    eps=src["epsilon"];width=src["width"];l=20;p=src["next_gate_width"]
    ids=[];hh=[];yy=[];tokens=[]
    for w in WORDS:
        for v,d in CORNERS:
            cid=name(v,d,w); ids.append(cid)
            folder=(raw/ref["original/"+cid]["records"]["case.json"]["record"]).parent
            ct=read(folder/"case.json")["tokens"];aa,_=read_prefill(folder,len(ct))
            x,y=aa[-1].astype(float);hh.append(x);yy.append(y);tokens.append(ct[-1])
    y0=np.stack(yy); b=y0-np.stack(hh); assert len(set(tokens))==1
    key=tokens[0];gain21=G("blk.21.attn_norm.weight");postgain=G("blk.20.post_ffw_norm.weight")
    gg=W("blk.20.inp_gate.weight");proj=W("blk.20.proj.weight");pn=G("blk.20.post_norm.weight")
    scale=src["layer_output_scale"]
    tok=bf(ts["token_embd.weight"].data.view("<u2")[key]).astype(float)*math.sqrt(width)
    own=bf(ts["per_layer_token_embd.weight"].data.view("<u2")[key,l*p:(l+1)*p]).astype(float)*math.sqrt(p)
    sharedmat=bf(ts["per_layer_model_proj.weight"].data.view("<u2")[l*p:(l+1)*p]).astype(float)
    gshared=G("per_layer_proj_norm.weight")
    def summary(a):return {"min":float(np.min(a)),"median":float(np.median(a)),"max":float(np.max(a))}
    def magn(a):return np.linalg.norm(a,axis=1)
    def cos(a,b):return np.sum(a*b,axis=1)/(magn(a)*magn(b))
    def cum(a):return np.sum(a*a,axis=1)
    findings={};ncol=np.linalg.norm(gg,axis=0)
    for mode,cast in (("fp64",lambda a:a),("bf16_operand_sensitivity",roundbf)):
        shared=sharedmat@cast(tok)/math.sqrt(width)
        per=(shared/rms(shared,eps)*gshared+own)/math.sqrt(2)
        def f(y):
            gate=cast(y)@gg.T
            projected=cast(gelu(gate)*per)@proj.T
            P=projected/rms(projected,eps)*pn
            Z=scale*(y+P);A=Z/rms(Z,eps)*gain21
            return P,Z,A
        P,Z,A=f(y0);rows={}
        for j in COORDS:
            s=(b[:,j]/postgain[j])**2/width
            mden,_=split(b,j,s,0,b[:,j]);direct=np.zeros_like(b);direct[:,j]=-b[:,j]
            Pd,Zd,Ad=f(y0+mden); Pw,Zw,Aw=f(y0+direct); Pdw,Zdw,Adw=f(y0+mden+direct)
            before=Aw-A;after=Adw-Ad;inter=after-before
            # This is the same normalized tensor split into its value at the
            # selected coordinate and the other coordinates; no fitted readout.
            rows[str(j)]={
                "gate_column_l2":float(ncol[j]),"gate_column_rank":int(1+sum(ncol>ncol[j])),
                "next_read_gain":float(gain21[j]),"next_gain_rank":int(1+sum(abs(gain21)>abs(gain21[j]))),
                "postgain":float(postgain[j]),
                "direct_mute_merge_angle":summary(angle(y0,y0+direct)),
                "direct_mute_end_angle":summary(angle(Z,Zw)),
                "direct_mute_next_angle":summary(angle(A,Aw)),
                "direct_mute_direct_coord_fraction_of_next_delta_sq":summary(before[:,j]**2/cum(before)),
                "direct_mute_ple_delta_over_skip_delta":summary(magn(Pw-P)/magn(direct)),
                "denom_removed_next_angle":summary(angle(A,Ad)),
                "direct_mute_next_relative_change":summary(magn(before)/magn(A)),
                "denom_removed_next_relative_change":summary(magn(Ad-A)/magn(A)),
                "joint_interaction_over_native_direct_delta":summary(magn(inter)/magn(before)),
                "direct_delta_after_denom_removed_norm_ratio":summary(magn(after)/magn(before)),
                "direct_delta_cos_across_denom_conditions":summary(cos(before,after)),
                "direct_delta_after_denom_removed_by_case":{c:float(n) for c,n in zip(ids,magn(after))}}
        findings[mode]=rows
    res={"why":"Unexpected increase in the small direct-write angle between the end of block 20 and the normalized layer-21 read. This is a post-hoc local propagation check, not a new cohort.",
         "next_gain_layer_median":float(np.median(gain21)),"next_gate_column_median":float(np.median(ncol)),
         "by_arithmetic":findings}
    with out.open("x") as f:json.dump(res,f,indent=1,allow_nan=False);f.write("\n")

if __name__=="__main__": main(*(Path(a) for a in sys.argv[1:]))
