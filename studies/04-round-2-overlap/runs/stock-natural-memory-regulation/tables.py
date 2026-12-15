"""All-natural physical crosses and readable views of the prespecified comparisons."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from analyze import pairs,summary,qstats,agreement
from capture import LAYERS,AXES,name,read,loadz,savej,savez,key,sha

def natural(out):
    ck=read(out/"native-checks.json")["cases"]; bases=[loadz(out/"baseline"/(name(i)+".npz")) for i in range(8)]
    rows={}; result={}; ratios={}; pooled={}
    relations=[("two_readers","attn_post_norm",15,"attn_post_norm",16)]
    relations.extend((f"attention_FFN_{l}","attn_post_norm",l,"ffn_post_norm",l) for l in LAYERS)
    for start,w in ((0,"channel"),(4,"reordered")):
        c=ck[name(start)]; pos=np.arange(1+max(c["slots"].values()),c["n"])
        for axis,flip in AXES.items():
            other=3^flip
            for label,n,l,m,k in relations:
                zz=[]; reference=[]
                for side in (0,other):
                    i=start+side; a=bases[i];b=bases[i^flip]
                    for f,g in ((n,l),(m,k)):
                        q=key(f,g);x=a[q][pos].astype(float);zz.append(b[q][pos].astype(float)-x);reference.append(np.sum(x*x))
                tab=pairs(pos,*zz); tag="/".join((w,axis,label)); rows[tag]=tab;result[tag]=summary(tab)
                ratios[tag]=[float(np.sqrt(np.sum(z*z)/r)) for z,r in zip(zz,reference)]
                pooled.setdefault(label,[]).append(tab)
    savej(out/"all-natural-panel.json",dict(scope="Native complete prompt counterfactuals, all four corners natural; all pathways may change. No inference of a particular mediator.",groups=result,pooled={k:summary(np.vstack(v)) for k,v in pooled.items()},relative_response_norms=ratios,relative_norm_order="lower other-operand first/second write, higher other-operand first/second write"))
    savez(out/"all-natural-positions.npz",rows)
    return result,pooled
def main(out):
    panel,pp=natural(out)
    s=read(out/"result.json");z=s["prediction_vs_result"]
    lines=["# Relationship measurements","","All angles are represented by cosines between full 1,536-dimensional finite response vectors. The change column is the signal-weighted mean absolute **difference of cosines**, not a percentage of tasks. Flip weight is the fraction of the same signal weight whose cosine crossed zero. Cross energy is the absolute direction-only discrepancy summed over positions / new solo energy; only attention–FFN writes literally add in one block.","","## Same older memory value pulse: arrival of one slot","",
           "| Pair | Arithmetic | Mean |Δcos| | Signed Δcos | Flip weight | Abs cross energy | Relative-length sine |",
           "|---|---|---:|---:|---:|---:|---:|"]
    lines[-2]=lines[-2].replace("Mean |Δcos|","Mean absolute Δcos")
    rels=["two_readers_before_RMS","two_readers"]+[f"attention_FFN_{l}" for l in LAYERS]
    for rel in rels:
        for mode in ("native","smooth"):
            k=f"{mode}/{rel}/slot"
            if k not in z:continue
            a=z[k]["all"]
            lines.append(f'| {rel} | {mode} | {a["weighted_abs_cos_change"]:.5f} | {a["weighted_signed_cos_change"]:+.5f} | {a["weighted_sign_flip_fraction"]:.2%} | {a["direction_only_abs_over_new_solo_energy"]:.2%} | {a["mean_abs_length_pair_sine"]:.4f} |')
    lines+=["","## Natural successive states versus the controlled parts","",
            "Same pulse; mean absolute cosine change. The natural step changes both the receiving state and the available memory. The two parts do not have to add in absolute value.","",
            "| Pair | Arithmetic | Natural transition | Query and skip only | Slot only |","|---|---|---:|---:|---:|"]
    for rel in rels:
        for mode in ("native","smooth"):
            pref=f"{mode}/{rel}/"
            if pref+"slot" in z:lines.append("| "+rel+" | "+mode+" | "+" | ".join(f'{z[pref+t]["all"]["weighted_abs_cos_change"]:.5f}' for t in ("natural","query_skip","slot"))+" |")
    lines+=["","## Entire physical perturbations: every state natural","",
            "Change one physical variable at both settings of the other, in unmodified prefixes. Unlike the isolated pulse, **all** pathways can change.","",
            "| Pair | Channel speed | Reordered speed | Channel depth | Reordered depth | Pooled |","|---|---:|---:|---:|---:|---:|"]
    for rel,ts in pp.items():
        xs=[panel[f"{w}/{a}/{rel}"]["weighted_abs_cos_change"] for a in AXES for w in ("channel","reordered")]+[summary(np.vstack(ts))["weighted_abs_cos_change"]]
        lines.append("| "+rel+" | "+" | ".join(f"{v:.5f}" for v in xs)+" |")
    lines+=["","[Every controlled condition and precision check](result.json) · [Every isolated position](by-position.npz) · [Natural panel](all-natural-panel.json) · [Every natural comparison](all-natural-positions.npz)"]
    with (out/"tables.md").open("x") as f:f.write("\n".join(lines)+"\n")
if __name__=="__main__":main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
