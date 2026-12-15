"""Pick one backend before reading model observations, using dimensional surrogates only."""
import os
import time
import torch
import json

torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
torch.set_float32_matmul_precision('highest')
torch.manual_seed(0)


def time_layer(device):
    # FP32 dense products dominate: one local merge pair at real width,
    # one trie and then all 13 endpoint batches (including the independent run).
    d = 1536
    weights = [torch.randn(n, m).bfloat16() for n,m in
               [(2048,d),(d,2048),(4*d,d),(4*d,d),(d,4*d)]]
    rows = torch.randn(596, d)
    def compute():
        q, o, g, u, f = [w.to(device).float() for w in weights]
        x = rows.to(device)
        def pair(y):
            a = y + (y @ q.T) @ o.T
            return a + (torch.nn.functional.gelu(a @ g.T)*(a @ u.T)) @ f.T
        return torch.stack([pair(x)[:16]] + [pair(x[:16]) for _ in range(13)]).cpu()
    compute()
    start = time.monotonic()
    result = compute()
    seconds = time.monotonic()-start
    assert torch.isfinite(result).all()
    return seconds


with torch.inference_mode():
    measures = {name: time_layer(name) for name in ('cpu','cuda')}
    print(json.dumps(dict(seconds=measures, selected=min(measures, key=measures.get),
                          torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                          cpu_threads=torch.get_num_threads(), precision=torch.get_float32_matmul_precision())))
