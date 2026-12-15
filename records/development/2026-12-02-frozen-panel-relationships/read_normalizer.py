"""Follow-up to the weight reading: is the quiet output coordinate large inside RMS norm?
Args: trusted gguf-py path, verified members directory, weights-read.json, geometry.json, output.
Only Stock is used: no assumption that Stock gains apply to later checkpoints.
"""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from read_panel import read_prefill, PANEL, ROOT, WORDS, CORNERS, name, load, obs, edgemap
from read_weights import bf, EDGES


def main(gguf_dir, rawroot, weights, geometry, out):
    w=load(weights);g=load(geometry);n=g["suffix_rows"]
    post=np.array(w["gains"]["post_ffw_norm"]["values_at_20"])
    pre=np.array(w["gains"]["ffn_norm"]["values_at_20"])
    down_norm=np.array(w["hidden_unit_norms"]["down_output_rows"]["per_unit"])
    j=int(np.argmax(down_norm)); assert j==np.argmin(post) and np.all(post>0)
    dec=load(ROOT/PANEL/"paired-outcomes.json")["records"]
    eps=w["metadata"]["epsilon"];W=len(post); curves={};tt={};xs=[]; ends=[];wt=[]
    for template in WORDS:
        for v,d in CORNERS:
            cid=name(v,d,template); key="original/"+cid
            loc=rawroot/Path(dec[key]["records"]["case.json"]["record"]).parent
            A=read_prefill(loc,g["cases"][key]["n_prompt"])[0][-n:].astype(float)
            x=A[:,0]; b=A[:,1]-x
            ps=(b/post)**2;bs=b*b
            # Native readback of y^2 / (mean(y^2)+eps); no arbitrary unit projection.
            total=ps.sum(1); frac=ps[:,j]/total; write=bs[:,j]/bs.sum(1)
            complement=(bs.sum(1)-bs[:,j])/(total-ps[:,j])
            curves[cid]=dict(denominator_share=frac.tolist(),branch_write_share=write.tolist(),
                pre_rms_energy_mean=(total/W).tolist(),gain_other=float(complement[-1]),
                branch_energy_per_dimension=float(bs[-1].mean()),peak_write_id=int(bs[-1].argmax()),
                peak_denominator_id=int(ps[-1].argmax()),peak_write_share=float(bs[-1].max()/bs[-1].sum()),
                fraction_of_log_rms_elasticity=float(ps[-1,j]/W),
                branch_coordinate=[float(b[-1,j])],ffn_input_rms=float(np.sqrt(np.mean(x[-1]**2))))
            tt[v,d,template]=obs(A[-1])["turn"];xs.append(x[-1]);ends.append(ps[-1]/total[-1]);wt.append(bs[-1]/bs[-1].sum())
    edges={}; native=curves
    for template in WORDS:
        e=edgemap({(v,d):tt[v,d,template] for v,d in CORNERS})
        for edge,(i,k) in EDGES.items():
            a,b=[native[name(*CORNERS[c],template)] for c in (i,k)]
            pa,pb=[v["denominator_share"][-1] for v in (a,b)]
            ma,mb=[v["gain_other"] for v in (a,b)];sa,sb=[v["pre_rms_energy_mean"][-1] for v in (a,b)]
            G0=post[j]**2*pa+ma*(1-pa);G1=post[j]**2*pb+mb*(1-pb)
            # b^2/W = S * (gamma_j^2*p + mu_others*(1-p)). Symmetric
            # product differences separate share migration, other-gain mix and S.
            sbar=(sa+sb)/2
            by_coord=sbar*(post[j]**2-(ma+mb)/2)*(pb-pa)
            by_other=sbar*(1-(pa+pb)/2)*(mb-ma)
            by_total=(G1+G0)/2*(sb-sa)
            total=b["branch_energy_per_dimension"]-a["branch_energy_per_dimension"]
            assert np.isclose(by_coord+by_other+by_total,total,rtol=1e-10,atol=1e-13)
            edges[template+"/"+edge]=dict(delta_denominator_share=pb-pa,delta_branch_energy=total,
                contribution_of_share_shift=by_coord,contribution_of_other_mix=by_other,
                contribution_of_total=by_total,share_shift_over_total=by_coord/total if total else None,
                coordinate_share_of_turn_edge=float(e[edge][j]**2/(e[edge]@e[edge])))
    # Check the inverse readout independently at the two salient coordinates
    # using actual Stock gate/up weights and only TWO rows of the down matrix.
    # Their pre-norm energy ratio is independent of the unknown common RMS.
    sys.path.insert(0,str(gguf_dir.resolve()))
    from gguf import GGUFReader
    r=GGUFReader(str(ROOT/w["source"]),"r");ts={t.name:t for t in r.tensors}
    gp,up,dn=[ts[f"blk.20.ffn_{z}.weight"].data.view("<u2") for z in ("gate","up","down")]
    leading={v["peak_denominator_id"] for v in curves.values()}
    coords=sorted({j}|leading)
    x=np.stack(xs); xr=x*pre/np.sqrt((x*x).mean(1,keepdims=True)+eps)
    direct=np.zeros((len(x),len(coords)))
    for lo in range(0,gp.shape[0],256):
        sl=slice(lo,lo+256); gate=xr@bf(gp[sl]).T;upact=xr@bf(up[sl]).T
        act=(.5*gate*(1+np.tanh(np.sqrt(2/np.pi)*gate*(1+.044715*gate**2))))*upact
        direct+=act@bf(dn[coords,sl]).T
    direct_ratios={}
    for i,(cid,v) in enumerate(curves.items()):
        k=v["peak_denominator_id"]
        pr=float((direct[i,coords.index(j)]/direct[i,coords.index(k)])**2)
        obs_ratio=float(ends[i][j]/ends[i][k])
        direct_ratios[cid]=dict(compare_coordinate=k,weight_replay_ratio=pr,native_inverted_ratio=obs_ratio,
                                relative_discrepancy=abs(pr/obs_ratio-1))
    summary=dict(selection="Post-hoc: Stock FFN20 down matrix row with largest unscaled Euclidean norm; ties absent.",
        j=j,write_gain=float(post[j]),modal_max_gain=float(post.max()),count_at_mode=int(sum(post==post.max())),
        raw_row_norm=float(down_norm[j]),after_gain_row_norm=float(down_norm[j]*post[j]),
        after_gain_rank_descending=int(1+sum(down_norm*post>down_norm[j]*post[j])),
        suffix_length=n,curves=curves,edges=edges,direct_pre_rms_two_row_check=direct_ratios)
    out.write_text(json.dumps(summary,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":main(*(Path(a) for a in sys.argv[1:]))
