"""Post-hoc FFN21 read; reuse the measured original/both corners, run only the two crosses."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from read_native import Engine, Pack, Recorder, ROOT, TAPS, Y, Z, A, F, b, row, dump, read, sha, sim, split
from common import bf, gelu, rms

STATES = ("original", "remove_195")
CORNERS = ("neither", "radius", "direction", "both")
PROBES = ("full", "full_U_depth_V_equal_length", "full_directions_at_depth_lengths", "depth")
length = np.linalg.norm


def crossed(a, u, v):
    """Replace radius and unit direction independently, then add the same V at each corner."""
    end = a + u
    ratio = length(end) / length(a)
    centers = np.stack((a, ratio*a, end/ratio, end))
    pairs = np.stack((centers, centers+v), axis=1)
    pairs[-1, 1] = a + (u+v)  # original native installation order
    return pairs.astype(np.float32).astype(float)


def allocation(s):
    """Symmetric two-order allocation, in units of the no-U response to V."""
    s = np.asarray(s, dtype=float)
    if not s[0] > 0:
        raise ValueError("No response to the reference V; conditional gain is undefined.")
    k = s/s[0]
    a,b,c,d = k
    return dict(solo_lengths=s.tolist(), relative_lengths=k.tolist(), K=float(d),
                radius=float(((b-a)+(d-c))/2), direction=float(((c-a)+(d-b))/2),
                order_interaction=float(d-b-c+a))


def pulse_lengths(ys):
    return length(ys[:,:,1,:] - ys[:,:,0,:], axis=-1)


def read_smooth(p, tags, X, records):
    # The frozen reduction's tiled GGUF FFN21 arithmetic, now retaining intermediate
    # lengths. No hidden vectors are pooled across cases or projected into a display space.
    full = [j for j,t in enumerate(tags) if t[-1]=="full"]
    in_rms = rms(X,p.eps)
    pre_gain,post_gain = p.g(21,"ffn_norm"),p.g(21,"post_ffw_norm")
    ns = X/in_rms*pre_gain
    # For an off/on V pair, reuse the respective off/on divisor at *no U*.
    # The reference V response is preserved, not frozen to one arbitrary denominator.
    N = np.concatenate((ns, X[full]/in_rms[full,:1]*pre_gain))
    Zraw = np.zeros_like(N)
    N2, Z2 = N.reshape(-1,p.width), Zraw.reshape(-1,p.width)
    hidden_energy = np.zeros(N.shape[:2])
    wg,wu,wd = (p.wt(21,q) for q in ("ffn_gate","ffn_up","ffn_down"))
    for i in range(0,len(wg),256):  # storage tile, not a measurement parameter
        sl = slice(i,i+256)
        hidden = gelu(N2@bf(wg[sl]).T)*(N2@bf(wu[sl]).T)
        tiles = hidden.reshape(*N.shape[:3],-1)
        hidden_energy += np.sum((tiles[:,:,1,:]-tiles[:,:,0,:])**2, axis=-1)
        Z2 += hidden@bf(wd[:,sl]).T
    out_rms = rms(Zraw,p.eps)
    weighted = Zraw*post_gain
    values = dict(normalized_input=pulse_lengths(N), gated_hidden=np.sqrt(hidden_energy),
                  raw_down=pulse_lengths(Zraw), weighted_raw=pulse_lengths(weighted),
                  write=pulse_lengths(weighted/out_rms),
                  write_no_U_post_divisor=pulse_lengths(weighted/out_rms[:,:1]))
    for j,(case,ctx,probe) in enumerate(tags):
        dst = records[case][ctx][probe]
        dst["smooth"] = {s:allocation(values[s][j]) for s in values}
        dst["rms_without_V"] = dict(input=in_rms[j,:,0,0].tolist(), raw_down=out_rms[j,:,0,0].tolist())
    for off,j in enumerate(full,start=len(tags)):
        case,ctx,probe = tags[j]
        records[case][ctx][probe]["smooth_no_U_input_divisor"] = {
            s:allocation(values[s][off]) for s in ("normalized_input","gated_hidden","raw_down","weighted_raw","write","write_no_U_post_divisor")
        }


def read_native_crosses(p, raw, out, ids, records, x_lookup, prior, nt):
    joined = read(HERE.parent/"frozen-energy-generalization/paired-outcomes.json")["records"]
    captured = {}
    with np.load(HERE/"baseline.npz", allow_pickle=False) as f:
        assert f["ids"].tolist()==ids and f["taps"].tolist()==TAPS
        baseline=f["rows"]
    engine=Engine(p,nt)
    try:
        for i,case in enumerate(ids):
            ref=joined["original/"+case]["records"]["case.json"]
            casepath=raw/ref["record"]
            assert sha(casepath)==ref["sha256"]
            prompt=read(casepath)
            assert prompt["id"]==case
            engine.prefix(prompt["tokens"])
            y=row(baseline[i],Y).astype(float)
            branch=b(baseline[i],F,20).astype(float)
            s=(branch[195]/p.g(20,"post_ffw_norm")[195])**2/p.width
            d,_=split(branch,195,np.asarray(s),0,branch[195])
            for ctx,prior_y in zip(STATES,(y,y+d)):
                X=x_lookup[(case,ctx,"full")]
                outputs=np.empty_like(X)
                tag=f"{i}_{ctx}_full_195_ffn21"
                old=prior[tag]
                outputs[0],outputs[3]=old[[0,2]],old[[1,3]]
                for j in (1,2):
                    for k in (0,1):
                        t=engine.run({Y:prior_y,"attn_out-21":X[j,k]})
                        # Both sides must be the *old measured context* upstream of the cross.
                        assert np.array_equal(row(t,Z)+b(t,A,21),X[0,0]),(case,ctx)
                        outputs[j,k]=b(t,F,21)
                captured[tag]=outputs[1:3].astype(np.float32)
                records[case][ctx]["full"]["native"]={"write":allocation(pulse_lengths(outputs[None])[0])}
        with (out/"conditional-cross-writes.npz").open("xb") as f:
            np.savez_compressed(f,**captured)
        return engine.calls
    finally:
        engine.lib.er_close()


def stats(xs):
    xs=np.array(xs)
    return dict(min=float(xs.min()),median=float(np.median(xs)),max=float(xs.max()))


def summarize(ids,records):
    summary={}
    for probe in PROBES:
        example=records[ids[0]]["original"][probe]
        for mode in ("native","smooth","smooth_no_U_input_divisor"):
            for stage in example.get(mode,{}):
                pair=[(records[c]["original"][probe][mode][stage],
                       records[c]["remove_195"][probe][mode][stage]) for c in ids]
                cell={}
                for metric in ("K","radius","direction","order_interaction"):
                    a,b=np.asarray([(s[metric],t[metric]) for s,t in pair]).T
                    cell[metric]=dict(original=stats(a),remove_195=stats(b),paired_change=stats(b-a),
                                      decreases=int(np.sum(b<a)),increases=int(np.sum(b>a)))
                summary["/".join((probe,mode,stage))]=cell
    return summary


def main(raw,reader,out,nt):
    out.mkdir(parents=True,exist_ok=True)
    dec=read(HERE/"conditional-declaration.json"); parent=read(HERE/"declaration.json")
    for fname,h in dec["sha256"].items(): assert sha(HERE/fname)==h,fname
    for item in parent["source_bindings"]: assert sha(ROOT/item["record"])==item["sha256"],item["record"]
    result=out/"conditional-geometry.json"; events=out/"observability/conditional/events.jsonl"
    if any(f.exists() for f in (result,events,out/"conditional-cross-writes.npz")):
        raise FileExistsError("Use a fresh output directory; original evidence is never overwritten.")
    ids=read(HERE/"fixed-pairs.json")["case_order"]
    prior_stats=read(HERE/"fixed-pair-precision.json")
    p=Pack(reader); ok=False
    rc=Recorder(events,dict(project="weight-patterns",run=HERE.name,operation="conditional-geometry",
                model_sha256=parent["model_sha256"],declaration_sha256=sha(HERE/"conditional-declaration.json")))
    try:
        records={c:{ctx:{} for ctx in STATES} for c in ids};x_lookup={}
        with np.load(HERE/"fixed-inputs.npz",allow_pickle=False) as ins, np.load(HERE/"fixed-writes.npz",allow_pickle=False) as prior:
            for i,case in enumerate(ids):
                for ctx in STATES:
                    a,u,v=ins[f"{i}_{ctx}_full_195_ffn21"]
                    ad,ud,vd=ins[f"{i}_{ctx}_depth_ffn21"]
                    assert np.array_equal(a,ad)
                    for sig,vec in (("full_195",(u,v)),("depth",(ud,vd))):
                        assert np.array_equal(vec,ins[f"{i}_original_{sig}_ffn21"][1:])
                    challenges=((u,v),(u,vd*length(v)/length(vd)),
                                (u*length(ud)/length(u),v*length(vd)/length(v)),(ud,vd))
                    for probe,(U,V) in zip(PROBES,challenges):
                        x=crossed(a,U,V)
                        x_lookup[case,ctx,probe]=x
                        records[case][ctx][probe]=dict(input_geometry={
                            "U_length":float(length(U)), "V_length":float(length(V)),
                            "new_over_old_radius":float(length(a+U)/length(a)),
                            "old_new_cosine":sim(a,a+U), "V_cosine_with_full_attention":sim(V,v),
                            "max_F32_relative_pulse_difference":float(max(length(x[:,1]-x[:,0]-V,axis=1))/length(V))})
            with rc.span("research.invocation",attributes={"phase_name":"crossed_native_endpoints","backend":"CPU"}):
                calls=read_native_crosses(p,raw,out,ids,records,x_lookup,prior,nt)
        with rc.span("research.invocation",attributes={"phase_name":"smooth_receiver_stages_and_divisors"}):
            tags=list(x_lookup)
            read_smooth(p,tags,np.stack(list(x_lookup.values())),records)
        err={}
        for mode,probe,oldprobe in (("native","full","full_195"),("smooth","full","full_195"),("smooth","depth","depth")):
            old=prior_stats[f"remove_195/{oldprobe}/ffn21/{mode}"]
            assert [r["case"] for r in old]==ids
            err[mode+"/"+probe]=max(abs(records[c][ctx][probe][mode]["write"]["K"]-row[k]["conditional_v_gain"])
                                      for c,row in zip(ids,old) for ctx,k in zip(STATES,("before","after")))
        import resource
        dump(result,dict(scope=dec["scope"],case_order=ids,corner_order=CORNERS,
                         allocation_units="unitless gain relative to no-U V response at this endpoint and state",
                         native_endpoint_decodes=calls, native_prompt_prefills=len(ids),
                         primary_K_max_abs_difference=err, summary=summarize(ids,records), cases=records,
                         process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        ok=True
    finally:
        rc.close("FINISHED" if ok else "FAILED")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else HERE,
         int(sys.argv[4]) if len(sys.argv)>4 else 4)
