"""Local source receipts and event scopes for frozen-data analysis only."""
import sys
from contextlib import contextmanager
from pathlib import Path
HERE=Path(__file__).resolve().parent
II=HERE.parent/'2026-12-12-track2-equivariant-relay-probe'
sys.path.insert(0,str(II))
from record import ROOT,N,S,G,ARCH,TOKEN,read,save,sha,Pack,Recorder,check_native_run
DOM=('north','south')

@contextmanager
def study(stage, paths):
    check_native_run(S,S/'declaration.json')
    old={}
    for name in ('read','receivers','compare','inputs'):
        old.update(read(II/(name+'-bindings.json')))
    sources={HERE/'declaration.json',HERE/'Composition.lean',HERE/'proof.txt',
        Path(__file__),S/'declaration.json',II/'record.py',ARCH, *paths}
    sources.update(ROOT/k for k in old if Path(k).name in
        ('readback.py','models.json','gguf_reader.py','gemma4.cpp','recorder.py',
         'replay.py','run_declaration.py','read_panel.py'))
    receipt={str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)}
    for k,v in receipt.items():
        if k in old:assert v==old[k],k
    manifest=HERE/(stage+'-bindings.json')
    save(manifest,receipt)
    ev=Recorder(HERE/(stage+'-events.jsonl'),dict(project='weight-patterns',run=HERE.name,
        operation='composition-'+stage,phase_name='archive_comparison',
        source_bindings_sha256=sha(manifest),declaration_sha256=sha(HERE/'declaration.json'),
        reference_model_sha256=read(S/'models.json')['stock']['sha256']))
    ok=False
    try:
        with ev.span('research.invocation',attributes={'phase_name':stage}):yield ev
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
