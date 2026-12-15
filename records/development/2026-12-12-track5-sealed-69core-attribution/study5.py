"""Source-bound local stage records and read-only GGUF access."""
from pathlib import Path
import sys
from contextlib import contextmanager
H=Path(__file__).resolve().parent
D=H.parent
II=D/'2026-12-12-track2-equivariant-relay-probe'
III=D/'2026-12-12-track3-downstream-rule-composition'
IV=D/'2026-12-12-track4-physics-conditioning-gate'
sys.path.insert(0,str(II))
from record import ROOT,S,N,G,ARCH,read,save,sha,Recorder,check_native_run,FAMILIES
from readback import GGUFReader
RUN=S.parent/'layerwise-harmony-clean60-v3-69core-fisher'
SEAL=read(RUN/'result.json')
OLD=read(S/'models.json')['stock']
PACKS={'stock':(ROOT/OLD['path'],OLD['sha256']),
       'best':(ROOT/SEAL['best_model_path'],SEAL['best_model_sha256']),
       'current':(RUN/'working/current.gguf',SEAL['steps'][-1]['model_sha256'])}
assert SEAL['steps'][SEAL['best_step']-1]['model_sha256']==PACKS['best'][1]
assert SEAL['tensor_scope']=='core69_output_only' and SEAL['best_step']==2 and SEAL['final_step']==4
INDEX=ROOT/SEAL['baseline_integrity']['baseline_dir']/'index.json'
O='attn_output';F='ffn_down'
def key(i,kind):return f'blk.{i}.{kind}.weight'
def names():return [key(i,t) for i in range(35) for t in [O,F] if not (i==0 and t==O)]

class Frozen:
    def __init__(self,tag):
        path,digest=PACKS[tag]
        self.path=path;self.key=tag
        self.gg=GGUFReader(str(path),'r')
        self.ts={t.name:t for t in self.gg.tensors}
        self.eps=float(self.gg.fields['gemma4.attention.layer_norm_rms_epsilon'].contents())
        self.width=int(self.gg.fields['gemma4.embedding_length'].contents())

def receipt(p):
    x=p.stat()
    return dict(size=x.st_size,mtime_ns=x.st_mtime_ns,device=x.st_dev,inode=x.st_ino)
def reopen(tag):
    p,s=PACKS[tag]
    r=read(H/'inventory.json')['files'][tag]
    assert r['sha256']==s and receipt(p)==r['receipt'],tag
    return Frozen(tag)

@contextmanager
def study(name,paths):
    check_native_run(S,S/'declaration.json')
    old=read(S/'source-bindings.json')
    sources={ROOT/k for k in old if Path(k).name in {'readback.py','models.json','gguf_reader.py',
          'recorder.py','run_declaration.py','replay.py','gemma4.cpp','read_panel.py'}}
    sources.update([H/'declaration.json',H/'Slices.lean',H/'proof.txt',Path(__file__),S/'declaration.json',
        RUN/'result.json',RUN/'declaration.json',II/'record.py',ARCH,*paths])
    if name!='inventory':sources.add(H/'inventory.json')
    bound={str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)}
    for k,v in bound.items():
        if k in old:assert old[k]==v,k
    manifest=H/(name+'-bindings.json')
    save(manifest,bound)
    ev=Recorder(H/(name+'-events.jsonl'),dict(project='weight-patterns',run=H.name,
        operation='sealed69-'+name,phase_name='archive_comparison',
        declaration_sha256=sha(H/'declaration.json'),source_bindings_sha256=sha(manifest),
        reference_model_sha256=PACKS['stock'][1],model_sha256=PACKS['best'][1]))
    ok=False
    try:
        with ev.span('research.invocation',attributes={'phase_name':name}):yield ev
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
