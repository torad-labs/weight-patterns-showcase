"""Source freeze and local native admission. Run as a script to bind a stage first."""
import hashlib, json, sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(RUN/'receiver-state-function')]
from readback import Pack, Recorder, check_native_run, read, save, sha, rms, roundbf
D = read(HERE/'declaration.json')
MODEL = ROOT/D['inputs'][0]
LIB = ROOT/'dependencies/llama-cpp-build'
ARCH = read(RUN/'stock-natural-memory-regulation/weights-read.json')
USES = {s:[l['layer'] for l in ARCH['layers'] if l['source']==s]
        for s in sorted({l['source'] for l in ARCH['layers'][ARCH['first_shared']:]})}

def rel(p):
    return str(p.relative_to(ROOT))

def bind(stage, extra):
    src = read(RUN/'receiver-state-function/source-bindings.json')
    paths = [ROOT/q for q in src if Path(q).name in {
        'readback.py','models.json','recorder.py','run_declaration.py','replay.py',
        'read_panel.py','gguf_reader.py','gemma4.cpp'}]
    paths += [HERE/q for q in ('record.py','declaration.json','Relay.lean','lean-output.txt')]
    paths += [ROOT/q for q in D['inputs'][1:]]
    for x in extra:
        path = (HERE/x).resolve()
        paths.extend(sorted(f for f in path.rglob('*') if f.is_file()) if path.is_dir() else [path])
    dest = HERE/'bindings'
    dest.mkdir(exist_ok=True)
    save(dest/(stage+'.json'), {rel(q):sha(q) for q in paths})

@contextmanager
def stage(name):
    check_native_run(HERE,HERE/'declaration.json')
    f = HERE/'bindings'/(name+'.json')
    for q,h in read(f).items():
        assert sha(ROOT/q)==h, q
    row = read(RUN/'receiver-state-function/models.json')['stock']
    assert row['sha256']==D['model_sha256'] and MODEL==ROOT/row['path']
    if (MODEL.stat().st_size,MODEL.stat().st_mtime_ns)!=(row['size'],row['mtime_ns']):
        assert sha(MODEL)==row['sha256']
    ev = Recorder(HERE/'observability'/name/'events.jsonl',dict(
        project='weight-patterns',run=HERE.name,operation='address-'+name,phase_name=name,
        declaration_sha256=sha(HERE/'declaration.json'),reference_model_sha256=D['model_sha256'],
        model_sha256=D['model_sha256'],source_bindings_sha256=sha(f)))
    ok = False
    try:
        with ev.span('research.invocation',attributes={'phase_name':name}):
            yield ev
        ok = True
    finally:
        ev.close('FINISHED' if ok else 'FAILED')

if __name__=='__main__':
    bind(sys.argv[1],sys.argv[2:])
