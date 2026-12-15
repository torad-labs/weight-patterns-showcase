"""Private Mac CPU only. The GGUF is immutable; q.npz contains replacement operators, not deltas."""
from pathlib import Path
import hashlib, json, sys, resource, time, platform
from types import SimpleNamespace
import torch
import numpy as np

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from gguf.gguf_reader import GGUFReader
import graph, probe

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    start=time.monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    pack=H.parent/'stock.gguf'
    query=H.parent/'q.npz'
    inputs=json.loads((H/'identity.json').read_bytes())
    def check_contents():
        for path,tag in [(query,'queries'),(pack,'stock')]:
            assert not path.stat().st_mode & 0o222 and sha(path)==inputs[tag]
    check_contents()
    gg=GGUFReader(str(pack),'r')
    model=SimpleNamespace(gg=gg,ts={t.name:t for t in gg.tensors},
        eps=float(gg.fields['gemma4.attention.layer_norm_rms_epsilon'].contents()))
    assert len(model.ts)==601
    def qmaps():
        saved={}
        with np.load(query,allow_pickle=False) as q:
            assert sorted(q.files)==[f'blk.{l}.attn_q.weight' for l in range(13,27)]
            for l in range(13,27):
                key=f'blk.{l}.attn_q.weight'
                arr=q[key]
                assert arr.dtype==np.dtype('<u2') and arr.shape==model.ts[key].data.view('<u2').shape
                op=torch.from_numpy(arr).view(torch.bfloat16).float()
                assert torch.isfinite(op).all()
                saved[l]=op
        return saved
    rows=json.loads((H/'inputs.json').read_bytes())
    if inputs['part']=='star':
        results=probe.run(model,rows,qmaps())
    else:
        # Neither the localizer nor the two internal spans see the comparison map.
        results=probe.run(model,rows,qmaps)
    check_contents()
    results['run']=dict(inputs=inputs,seconds=time.monotonic()-start,device='cpu',
            max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,system=platform.system(),
            threads=torch.get_num_threads(),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__)
    print(json.dumps(results,allow_nan=False,separators=(',',':')))

if __name__=='__main__':
    main()
