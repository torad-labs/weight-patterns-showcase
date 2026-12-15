"""Run the three parts of one Stock CPU observation. Use a fresh directory to reproduce.
python3 -I -B study.py VERIFIED_ARCHIVE_ROOT TRUSTED_GGUF_PY [FRESH_OUTPUT]
The paths above are data and the user's trusted gguf-py, respectively.
"""
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from common import Pack,Panel,ROOT,read,sha,Recorder
import census, drivers, sensitivity

def write(dest,result):
    with dest.open("x") as fp:
        json.dump(result,fp,allow_nan=False,separators=(",",":"));fp.write("\n")

def main(raw,reader,out):
    dec=read(HERE/"declaration.json")
    for f in dec["source_bindings"]:
        assert sha(ROOT/f["record"])==f["sha256"], f["record"]
    out.mkdir(parents=True,exist_ok=True)
    if any((out/f).exists() for f in ("census.json","coordinate-weight-norms.npz","drivers.json",
                                      "sensitivity.json","observability/events.jsonl")):
        raise SystemExit("Use a fresh output directory; existing results are retained.")
    env=dict(project="weight-patterns",run=HERE.name,operation="stock-regulatory-relationships",
             model_sha256=dec["model_sha256"],declaration_sha256=sha(HERE/"declaration.json"))
    recorder=Recorder(out/"observability/events.jsonl",env)
    finished=False
    try:
        with recorder.span("research.invocation",attributes={"role":"standalone CPU diagnostic"}):
            p=Pack(reader)
            with recorder.span("research.invocation",attributes={"phase_name":"weight_census","blocks":p.n}):
                write(out/"census.json",census.run(p,out))
            panel=Panel(raw)
            with recorder.span("research.invocation",attributes={"phase_name":"drivers","endpoints":len(panel.ids)}):
                write(out/"drivers.json",drivers.run(p,panel))
            with recorder.span("research.invocation",attributes={"phase_name":"receiver_sensitivity","heads":p.heads}):
                write(out/"sensitivity.json",sensitivity.run(p,panel))
        finished=True
    finally: recorder.close("FINISHED" if finished else "FAILED")
    print(f"Stock: {p.n} layers, {len(panel.ids)} endpoints, {p.heads} receiving heads; CPU only.")

if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else HERE)
