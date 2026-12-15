"""Isolated read-only input receipts and local Recorder."""
from pathlib import Path
from contextlib import contextmanager
import sys
H=Path(__file__).resolve().parent
II=H.parent/'2026-12-12-track2-equivariant-relay-probe'
III=H.parent/'2026-12-12-track3-downstream-rule-composition'
sys.path.insert(0,str(II))
from record import ROOT,S,G,ARCH,read,save,sha,Pack,Recorder,check_native_run
U=S.parent/'repair-memory-use'
D1=ROOT/'studies/03-round-1-single-pair-edits/D-background-sensitivity/run'
W=S.parent/'wide-overlap/source/original-gpu0'
@contextmanager
def study(name,paths):
    check_native_run(S,S/'declaration.json')
    old=read(S/'source-bindings.json')
    files={ROOT/k for k in old if Path(k).name in {'readback.py','models.json','run_declaration.py',
           'recorder.py','replay.py','read_panel.py','gguf_reader.py','gemma4.cpp'}}
    files.update([H/'declaration.json',H/'Gate.lean',H/'proof.txt',Path(__file__),S/'declaration.json',
                  II/'record.py',ARCH,*paths])
    bound={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
    for k,v in bound.items():
        if k in old:assert old[k]==v,k
    manifest=H/(name+'-bindings.json')
    save(manifest,bound)
    ev=Recorder(H/(name+'-events.jsonl'),dict(project='weight-patterns',run=H.name,
        operation='physics-conditioning-'+name,phase_name='archive_comparison',
        declaration_sha256=sha(H/'declaration.json'),source_bindings_sha256=sha(manifest),
        reference_model_sha256=read(S/'models.json')['stock']['sha256']))
    ok=False
    try:
        with ev.span('research.invocation',attributes={'phase_name':name}):yield ev
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
