"""Local development records. Reuse sealed Track V inventory; never write a model."""
import sys
from pathlib import Path
from contextlib import contextmanager
H=Path(__file__).resolve().parent
D=H.parent
V=D/'2026-12-12-track5-sealed-69core-attribution'
E=D/'2026-12-12-track1a-v3-69core-fisher-eval'
P=D/'2026-12-02-faraday-p2-probe'
J=D/'2026-12-12-joint-deliberation-and-proposal'
S4=D/'2026-12-02-stage4-crossdomain-primitive-organization'
sys.path.insert(0,str(V))
from study5 import ROOT,II,III,IV,G,ARCH,PACKS,S,read,save,sha,reopen,receipt,Recorder,check_native_run
from record import TOKEN
CONFIG=TOKEN.parent/'generation_config.json'
BUNDLE=P/'p2_remote_bundle.json'
S4B=S4/'stage4b_zone_isolation_results.json'
S4C=S4/'stage4c_part2_nonceiling_results.json'
SUITE=S4/'stage4c_part2_nonceiling_probe.py'
EVAL=J/'carbon_test5_round3a_counterexamples_and_scope.py'
GRAPH=[II/'graph.py',G,ARCH]
@contextmanager
def stage(name,paths):
    # Remote replays use an already verified worker, not the historical local
    # receiver experiment. Run the same native admission on the actual inputs.
    worker = name.startswith('remote-') and name != 'remote-verify'
    declaration = (H/'remote' if worker else S)/'declaration.json'
    plan = check_native_run(declaration.parent, declaration)
    if worker:
        stamp = H/'remote/remote-receipt.json'
        assert sha(stamp) == plan['worker_receipt_sha256']
        models = read(stamp)['models']
        paths = [*paths, declaration, stamp, H/'remote/staging.json', H/'remote/study6-initial.txt', H/'remote-0-bindings.json']
    binding=read(V/'factorial-bindings.json')
    keys={'study5.py','record.py','readback.py','models.json','gguf_reader.py','replay.py','read_panel.py',
          'gemma4.cpp','run_declaration.py','recorder.py','result.json','inventory.json','graph.py',
          'weights-read.json','gemma4_trace_graph.py','declaration.json'}
    sources={ROOT/k for k in binding if Path(k).name in keys}
    sources.update([Path(__file__),H/'declaration.json',H/'Roles.lean',H/'proof.txt',V/'factorial-bindings.json',
        ROOT/'code/signal-trace/pipeline/research_guard/verify_round2.py',*paths])
    bound={str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)}
    for k,d in bound.items():
        if k in binding:assert binding[k]==d,k
    for tag,(p,d) in PACKS.items():
        item=read(V/'inventory.json')['files'][tag]
        assert item['sha256']==d
        if worker:
            # cpu_worker.reopen checks device/inode/size/mtime on the reading host.
            assert plan['worker_models'][tag]['origin']==str(p.relative_to(ROOT))
            assert models[tag]['sha256']==plan['worker_models'][tag]['sha256']==d
        else:
            assert item['receipt']==receipt(p)
    file=H/(name+'-bindings.json');save(file,bound)
    rec=Recorder(H/(name+'-events.jsonl'),dict(project='weight-patterns',run=H.name,
        operation='roles-'+name,phase_name='archive_comparison',declaration_sha256=sha(declaration if worker else H/'declaration.json'),
        source_bindings_sha256=sha(file),reference_model_sha256=PACKS['stock'][1],
        model_sha256=PACKS.get(name.split('-')[-1],PACKS['best'])[1]))
    ok=False
    try:
        with rec.span('research.invocation',attributes={'phase_name':name}):yield rec
        ok=True
    finally:rec.close('FINISHED' if ok else 'FAILED')
