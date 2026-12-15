"""Read the two archived FFN20 merges; no inference, fitted axes or answer grading.

Run with python -I, verified archive destination as argv[1], output JSON as argv[2].
Optional argv[3] saves just the two native endpoint rows per case for the weight reading.
"""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PANEL = Path("studies/04-round-2-overlap/runs/frozen-energy-generalization")
STATES = ("original", "175", "189", "390")
WORDS = ("channel", "reordered")
CORNERS = ((5, 1), (5, 2), (7, 1), (7, 2))
LABELS = ("attn_out-20", "pe_in-20")


def load(p):
    return json.loads(p.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def norm(x):
    return float(np.linalg.norm(x))


def cos(x, y):
    n = norm(x) * norm(y)
    return float(np.vdot(x, y) / n) if n else None


def compare(x, y):
    return dict(old_norm=norm(x), new_norm=norm(y), cosine=cos(x, y),
                change_norm=norm(y-x), relative_change=norm(y-x)/norm(x) if norm(x) else None)


def name(v, d, w):
    return f"novel-v{v}-d{d}-{w}"


def read_prefill(raw, n):
    # The top-level input_position is the last row in a whole call, NOT this
    # callback's selected row. The explicit positions are in storage order.
    A = np.empty((n, 2, 1536), np.float32)
    seen = np.zeros((n, 2), bool)
    receipts = {}
    with (raw/"stream.jsonl").open() as idx, (raw/"stream.f32").open("rb") as data:
        for ln in idx:
            e = json.loads(ln)
            if e["phase"] != "prefill":
                break
            j = LABELS.index(e["label"])
            pp = e["positions"]
            count = len(pp)
            assert e["native_type"] == "f32" and e["shape"] == [1536, count, 1, 1]
            assert e["token_axis"] == 1 and e["strides"][:2] == [4, 6144]
            assert e["values"] == 1536 * count and e["operation"] == "ADD"
            assert e["source_names"] == (["attn_post_norm-20","l_out-19"],
                                         ["ffn_post_norm-20","attn_out-20"])[j]
            assert min(pp)>=0 and max(pp)<n and len(set(pp))==count and not seen[pp,j].any()
            data.seek(e["offset_bytes"])
            A[pp,j] = np.frombuffer(data.read(4*e["values"]), "<f4").reshape(count,1536)
            seen[pp,j] = True
            if n-1 in pp:
                receipts[e["label"]] = dict(event=e["event"], call=e["call"],
                        row_in_event=pp.index(n-1), byte_offset=e["offset_bytes"]+6144*pp.index(n-1))
    assert seen.all() and np.isfinite(A).all()
    return A, receipts


def obs(a):
    # Last two axes are the paired incoming/outgoing endpoints and coordinates.
    a = np.asarray(a, np.float64)
    n = np.linalg.norm(a, axis=-1)
    assert (n>0).all()
    u = a / n[...,None]
    return {"turn": u[...,1,:]-u[...,0,:], "unit_in": u[...,0,:], "unit_out": u[...,1,:],
            "log_gain": np.log(n[...,1]/n[...,0])}


def edgemap(grid):
    return {"d5": (grid[5,2]-grid[5,1])/20, "d7": (grid[7,2]-grid[7,1])/20,
            "k1": (grid[7,1]-grid[5,1])/24, "k2": (grid[7,2]-grid[5,2])/24}


def grid_readout(e):
    labels=list(e)
    vs=np.stack(list(e.values()))
    return dict(labels=labels, norms={k:norm(v) for k,v in e.items()},
                gram=(vs @ vs.T).tolist(), cosines={a+":"+b:cos(e[a],e[b]) for a,b in itertools.combinations(labels,2)},
                mixed_difference=norm(20*(e["d7"]-e["d5"])))


def row_cos(a,b):
    # Vectorized over consumed positions. Undefined directions stay missing.
    dot=np.einsum("ij,ij->i",a,b)
    den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    return [float(d/n) if n else None for d,n in zip(dot,den)]


def main(rawroot, out, endpoint_file=None):
    p=ROOT/PANEL
    panel={c["id"]:c for c in load(p/"panel.json") if c["role"]=="held-evaluation"}
    paired=load(p/"paired-outcomes.json")
    reads, responses, unblind=(load(p/f) for f in ["blinded-readings.json","blinded-responses.json","unblinding.json"])
    assert paired["declaration_sha256"]==sha((p/"declaration.json").read_bytes())
    raw_arrays, tokens, case_rows, endpoints, grades={}, {}, {}, {}, {}
    for s,w,(v,d) in itertools.product(STATES, WORDS, CORNERS):
        cid=name(v,d,w); key=s+"/"+cid; c=panel[cid]; refs=paired["records"][key]
        assert c["physics"]==dict(m=2,v=v,drop=d,friction=13,rise=3,g=10)
        raw=rawroot/Path(refs["records"]["stream.f32"]["record"]).parent
        case=load(raw/"case.json"); res=load(raw/"result.json")
        blind=refs["blind_id"]; g=reads[blind]
        assert blind==unblind[key] and sha(res["content"].encode())==g["response_sha256"]
        assert res["content"]==responses[blind]["generated"] and c["prompt"]==case["prompt"]
        assert case["id"]==res["id"]==cid
        tt=case["tokens"]; n=len(tt)
        assert n==res["prompt_tokens"] and res["steps"][0]["input_position"]==n-1
        assert tokens.setdefault(cid,tt)==tt
        A, last=read_prefill(raw,n)
        raw_arrays[s,w,v,d]=A
        endpoints[key]=A[-1].copy()
        o=obs(A[-1])
        grades[key]=g
        case_rows[key]=dict(blind_id=blind, position=n-1, n_prompt=n, receipts=last,
               prompt_token_sha256=sha(np.asarray(tt,"<i4").tobytes()), norm_in=norm(A[-1,0].astype(float)),
               norm_out=norm(A[-1,1].astype(float)),turn_norm=norm(o["turn"]),log_gain=float(o["log_gain"]),
               grades={k:g[k] for k in ["initial","downhill","bottom","friction","available","required","verdict","full_numerical_chain"]})
    # One changed prompt ID per physical contrast, never aligned by response.
    controls={}
    ends={"d5":((5,1),(5,2)), "d7":((7,1),(7,2)), "k1":((5,1),(7,1)), "k2":((5,2),(7,2))}
    for w in WORDS:
        for edge,(a,b) in ends.items():
            ids=[tokens[name(*x,w)] for x in (a,b)]
            assert len(ids[0])==len(ids[1])
            diff=np.flatnonzero(np.asarray(ids[0])!=np.asarray(ids[1])).tolist()
            assert len(diff)==1
            i=diff[0]
            controls[w+"/"+edge]={"different_prompt_index":i,
                "max_pre_difference_raw_entry":{s:float(np.max(np.abs(raw_arrays[s,w,*a][:i]-raw_arrays[s,w,*b][:i]))) for s in STATES}}
    # Native-space quantities; all statistics below use all 1536 coordinates.
    endobs={key:obs(a) for key,a in endpoints.items()}
    edge_cache={}; within={}; cross_word={}; across_weights={}
    for s in STATES:
        for w in WORDS:
            key=s+"/"+w
            e={q:edgemap({(v,d):endobs[s+"/"+name(v,d,w)][q] for v,d in CORNERS})
               for q in ("turn","unit_in","unit_out","log_gain")}
            edge_cache[s,w]=e
            within[key]={q:grid_readout(vals) for q,vals in e.items() if q!="log_gain"}
            within[key]["log_gain_per_joule"]={k:float(x) for k,x in e["log_gain"].items()}
            within[key]["downhill_edge_grades"]={k:[grades[s+"/"+name(*x,w)]["downhill"]["status"] for x in ends[k]] for k in ends}
        cross_word[s]={q:{a+":"+b:cos(edge_cache[s,WORDS[0]][q][a],edge_cache[s,WORDS[1]][q][b])
                          for a,b in itertools.product(ends,repeat=2)} for q in ("turn","unit_in","unit_out")}
    for a,b in itertools.combinations(STATES,2):
        key=a+"->"+b
        across_weights[key]={}
        for w in WORDS:
            ae,be=edge_cache[a,w],edge_cache[b,w]
            corners={name(v,d,w):compare(endobs[a+"/"+name(v,d,w)]["turn"],endobs[b+"/"+name(v,d,w)]["turn"]) for v,d in CORNERS}
            across_weights[key][w]={"turn_edges":{k:compare(ae["turn"][k],be["turn"][k]) for k in ends},
                "turn_at_corners":corners, "signed_gain_response_change":{k:float(be["log_gain"][k]-ae["log_gain"][k]) for k in ends}}
    # Exploratory temporal control: every row of the common suffix, not a
    # behavior-selected best position. Within wording the prompts differ only
    # in the two known operands; positions across wordings are suffix-relative.
    common=0
    for vals in zip(*(reversed(x) for x in tokens.values())):
        if len(set(vals))!=1:break
        common+=1
    assert common>0
    profiles={}
    for s in STATES:
        ee={}
        for w in WORDS:
            ee[w]=edgemap({(v,d):obs(raw_arrays[s,w,v,d][-common:])["turn"] for v,d in CORNERS})
        profiles[s]={w:{a+":"+b:row_cos(ee[w][a],ee[w][b]) for a,b in itertools.combinations(ends,2)} for w in WORDS}
        profiles[s]["cross_word"]={a+":"+b:row_cos(ee[WORDS[0]][a],ee[WORDS[1]][b]) for a,b in itertools.product(ends,repeat=2)}
    result=dict(source=str(PANEL),source_digests={f:sha((p/f).read_bytes()) for f in ("declaration.json","paired-outcomes.json","panel.json","blinded-readings.json","blinded-responses.json","unblinding.json")},
        units={"turn":"difference of unit residual directions, dimensionless","edges":"per additional physical joule",
               "radial":"natural log of norm_out/norm_in; response per additional joule","k":"extra initial kinetic energy, not a model parameter"},
        boundary="last consumed prefill row, before the first generated token; FFN20 attn_out-20 -> pe_in-20",
        cases=case_rows,prefix_controls=controls,within=within,cross_word=cross_word,across_weights=across_weights,
        suffix_rows=common,suffix_profiles=profiles)
    out.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    if endpoint_file: np.savez(endpoint_file,**endpoints)


if __name__=="__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
