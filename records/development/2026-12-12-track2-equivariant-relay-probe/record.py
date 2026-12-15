"""Local archived-data admission and source bindings. No native inference or solver."""
from contextlib import contextmanager
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
R=ROOT/'studies/04-round-2-overlap/runs'
S=R/'receiver-state-function'
N=R/'next-address-relay'
D=H.parent
J=D/'2026-12-12-joint-deliberation-and-proposal'
P=D/'2026-12-02-faraday-p2-probe'
A=D/'2026-12-02-stage3-primitive-double-dissociation'
B=D/'2026-12-02-stage4-crossdomain-primitive-organization'
T5=J/'carbon_test5_round3a_results.json'
T6=J/'carbon_test6_fisher_star_69core_results.json'
C=D/'2026-12-02-stage1b-relational-and-ple-ablation'
G=ROOT/'code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py'
sys.path.insert(0,str(S))
from readback import Pack,Recorder,check_native_run,read,save,sha
ARCH=R/'stock-natural-memory-regulation/weights-read.json'
TOKEN=ROOT/'models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json'
FAMILIES=('number','north','south','capital')

@contextmanager
def study(name,paths):
    check_native_run(S,S/'declaration.json')
    old=read(S/'source-bindings.json')
    files=[ROOT/z for z in old if Path(z).name in {'readback.py','models.json','recorder.py',
      'run_declaration.py','replay.py','gguf_reader.py','gemma4.cpp','read_panel.py'}]
    files += [S/'declaration.json',H/'declaration.json',H/'Relay.lean',H/'record.py',
              ROOT/'spec/lean/CapabilityRelationships.lean',ARCH]+list(paths)
    bindings={str(p.relative_to(ROOT)):sha(p) for p in files}
    for f,d in bindings.items():
        if f in old: assert old[f]==d,f
    m=H/(name+'-bindings.json')
    save(m,bindings)
    ev=Recorder(H/(name+'-events.jsonl'),dict(project='weight-patterns',run=H.name,
      operation='equivariant-'+name,phase_name='archive_comparison',declaration_sha256=sha(H/'declaration.json'),
      source_bindings_sha256=sha(m),reference_model_sha256=read(S/'models.json')['stock']['sha256']))
    ok=False
    try:
        with ev.span('research.invocation',attributes={'phase_name':name}):yield ev
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
