"""Offline receiver arithmetic. No inference context, token scoring or edits."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT/'code/signal-trace'), str(ROOT/'dependencies/llama.cpp-f089c9c/gguf-py'),
                str(RUN/'silent-coordinate-normalization-split')]
from pipeline.native_records.run_declaration import check_native_run
from pipeline.observability.recorder import Recorder
from gguf import GGUFReader
from replay import bf, gelu, roundbf, rms, sha, read

def save(file, value):
    with file.open('x') as f:
        json.dump(value, f, indent=1, allow_nan=False)
        f.write('\n')

def norm(x):
    return np.linalg.norm(x, axis=-1)

def unit(x):
    return x / norm(x)[..., None]

def cos(x, y):
    return (unit(x)*unit(y)).sum(axis=-1)

def stats(x):
    return dict(min=float(np.min(x)), median=float(np.median(x)), max=float(np.max(x)))

def mag(x):
    return float(np.linalg.norm(x))

def ratio(x, y):
    return mag(x)/mag(y)

def admit(folder, stage):
    check_native_run(HERE, HERE/'declaration.json')
    for src, expected in read(folder/'source-bindings.json').items():
        assert sha(ROOT/src) == expected, src
    events = folder/'observability'
    if folder != HERE:
        events = events/stage
    return Recorder(events/'events.jsonl', dict(project='weight-patterns', run=folder.name,
        operation='receiver-'+stage, phase_name=stage, declaration_sha256=sha(folder/'declaration.json'),
        reference_model_sha256=read(HERE/'declaration.json')['model_sha256'],
        source_bindings_sha256=sha(folder/'source-bindings.json')))

class Pack:
    def __init__(self, name):
        row = read(HERE/'models.json')[name]
        path = ROOT/row['path']
        if (path.stat().st_size, path.stat().st_mtime_ns) != (row['size'], row['mtime_ns']):
            assert sha(path) == row['sha256']
        self.gg = GGUFReader(str(path), 'r')
        self.ts = {t.name:t for t in self.gg.tensors}
        self.eps = float(self.gg.fields['gemma4.attention.layer_norm_rms_epsilon'].contents())
        self.heads = int(self.gg.fields['gemma4.attention.head_count'].contents())
        self.width = int(self.gg.fields['gemma4.embedding_length'].contents())
        self.key = name

    def fetch(self, k, idx=...):
        t = self.ts[k+'.weight']
        if t.tensor_type.name == 'F32':
            return t.data[idx].astype(float)
        assert t.tensor_type.name == 'BF16', k
        return bf(t.data.view('<u2')[idx]).astype(float)

    def w(self, l, k):
        return self.fetch(f'blk.{l}.{k}')

def mix(d, positions, heads):
    # Reader 19 is global, reads the single block-14 bank. Scale is 1.
    keys, values = [d[k+'-14'].astype(np.float16).astype(float) for k in ('Kcur_pos','Vcur_normed')]
    q = d['Qcur_pos-19'][positions].astype(float).reshape(len(positions), heads, keys.shape[1])
    l = q.transpose(1,0,2) @ keys.T
    l = np.where(np.arange(len(keys))[None,None,:] <= positions[None,:,None], l, -np.inf)
    e = np.exp(l-l.max(axis=-1,keepdims=True))
    return ((e/e.sum(axis=-1,keepdims=True)) @ values).transpose(1,0,2).reshape(len(positions),-1)

def records():
    folder = RUN/'stock-natural-memory-regulation'
    slots = read(folder/'native-checks.json')['cases']
    labels, rows = [], []
    for case in slots:
        with np.load(folder/'baseline'/f'{case}.npz',allow_pickle=False) as d:
            sites = slots[case]['slots']
            pos = np.array([sites['speed'],sites['depth'],slots[case]['n']-1])
            labels.extend([(case,role,int(t)) for role,t in zip(('speed','depth','prompt'),pos)])
            rows.append((mix(d,pos,8), *(d[k][pos].astype(float) for k in
                         ('l_out-18','attn_post_norm-19','ffn_post_norm-19'))))
    return labels, *(np.concatenate(z) for z in zip(*rows))

def identity(x):
    return x
