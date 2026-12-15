"""Descriptive readback of the four already-computed states of the nominated PLE unit.
No additional treatment or selection. Values are before multiplication by the fixed per-layer input.
"""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from common import L,Pack,Panel,bf,split,roundbf,gelu,read,sha,Recorder

def run(raw,reader,out):
    f=read(out/"follow-read.json");p=Pack(reader);panel=Panel(raw);b,y=panel.b,panel.y;j=195
    k=f["arithmetic"]["smooth"]["loud_coordinate_crossover"]["full_direct_195"]["gate"]["posthoc_unit"]
    w=bf(p.wt(L,"inp_gate")[k]).astype(float);dd,_=split(b,j,(b[:,j]/p.g(L,"post_ffw_norm")[j])**2/p.width,0,b[:,j])
    v=np.zeros_like(y);v[:,j]=-b[:,j]
    rez={"unit":k,"case_order":panel.ids,"weight_reading_195":float(w[j]),"abs_weight_rank":int(1+sum(abs(w)>abs(w[j]))),
         "arithmetic":{}}
    for m,cast in (("smooth",lambda x:x),("bf16_operands",roundbf)):
        g=np.stack([cast(yy)@w for yy in (y,y+v,y+dd,y+dd+v)]);h=gelu(g)
        c=cast(y)*w
        slope=(h[1]-h[0])/(g[1]-g[0])
        alt=(h[3]-h[2])/(g[3]-g[2])
        rez["arithmetic"][m]={"pre_gelu_by_state":dict(zip(("base","mute","denominator_removed","both"),g.tolist())),
                               "unscaled_post_gelu_by_state":dict(zip(("base","mute","denominator_removed","both"),h.tolist())),
                               "secant_slope_before":slope.tolist(),"secant_slope_after":alt.tolist(),
                               "largest_abs_input_each":np.argmax(abs(c),axis=1).tolist(),"signed_195_input":c[:,j].tolist()}
    return rez
if __name__=="__main__":
    raw,reader=map(Path,sys.argv[1:3]);out=Path(sys.argv[3]) if len(sys.argv)>3 else HERE
    dest=out/"gate-read.json"
    if dest.exists():raise SystemExit("Use a fresh output directory containing follow-read.json.")
    tr=Recorder(out/"observability/gate-read/events.jsonl",dict(run=HERE.name,project="weight-patterns",
               operation="read-nominated-gate",model_sha256=read(HERE/"declaration.json")["model_sha256"],
               parent_declaration_sha256=sha(HERE/"follow-declaration.json")))
    ok=False
    try:
        with tr.span("research.invocation",attributes={"scope":"post-hoc values of previously replayed gate"}):
            data=run(raw,reader,out)
            with dest.open("x") as fp:json.dump(data,fp,indent=1,allow_nan=False);fp.write("\n")
        ok=True
    finally:tr.close("FINISHED" if ok else "FAILED")
