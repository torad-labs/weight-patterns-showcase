"""Numerical worker for a private SSH job. The project-side controller owns admission and Recorder."""
import hashlib,json,sys,time,platform,os
from pathlib import Path
from types import SimpleNamespace
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))

def read(path):return json.loads(path.read_text())
def save(path,data):
    with path.open('x') as stream:json.dump(data,stream,separators=(',',':'),allow_nan=False)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def identity(p):
    v=p.stat()
    return [v.st_size,v.st_mtime_ns,v.st_dev,v.st_ino]

def verify():
    import torch,numpy,tokenizers
    files=read(H/'assets.json')
    scans={}
    for tag,expected in files.items():
        p=H/(tag+'.gguf')
        before=identity(p)
        d=digest(p)
        assert d==expected and identity(p)==before,tag
        scans[tag]=dict(sha256=d,stat=before)
        print('verified',tag,d,flush=True)
    cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),None)
    save(H/'remote-receipt.json',dict(models=scans,python=platform.python_version(),torch=torch.__version__,
        numpy=numpy.__version__,tokenizers=tokenizers.__version__,threads=torch.get_num_threads(),cpu=cpu,
        capability=torch.backends.cpu.get_cpu_capability(),payload=digest(H/'contents.sha256')))

def reopen(tag):
    from gguf.gguf_reader import GGUFReader
    entry=read(H/'remote-receipt.json')['models'][tag];p=H/(tag+'.gguf')
    assert entry['stat']==identity(p) and entry['sha256']==read(H/'assets.json')[tag]
    gg=GGUFReader(str(p),'r')
    return SimpleNamespace(gg=gg,ts={t.name:t for t in gg.tensors},eps=float(gg.fields['gemma4.attention.layer_norm_rms_epsilon'].contents()))

def main(phase):
    if phase=='verify':verify();return
    import torch
    assert torch.version.cuda is None and torch.get_num_threads()==4
    receipt=read(H/'remote-receipt.json')
    assert receipt['payload']==digest(H/'contents.sha256')
    with torch.inference_mode():
        if phase=='natural':
            import transport
            transport.run('natural')
        elif phase=='audit':
            import read6
            read6.main('natural')
        elif phase in ('0','1','8','32','62','63'):
            import continuation
            continuation.capture(phase)
        else:raise ValueError(phase)

if __name__=='__main__':
    stage=sys.argv[1];start=time.monotonic()
    main(stage)
    print('finished',stage,round(time.monotonic()-start,1),flush=True)
