"""Isolated numerical worker. All sealed weights open read-only. No output head."""
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE))
from gguf.gguf_reader import GGUFReader
from replay import run, ROUTES, ROLES
from measures import metrics, readout, vectors

WORK = SOURCE.parents[1]
MODELS = json.loads((SOURCE/'assets.json').read_bytes())


def save(name, row):
    with (WORK/name).open('x') as out:
        json.dump(row, out, separators=(',',':'), allow_nan=False)


def load(name):
    return json.loads((WORK/name).read_bytes())


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def identity(p):
    s = p.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def prepare():
    files = {}
    for name, expected in MODELS.items():
        p = WORK/'packs'/(name+'.gguf')
        stamp = identity(p)
        assert not p.is_symlink() and not (p.stat().st_mode & 0o222)
        actual = digest(p)
        assert stamp == identity(p) and actual == expected, name
        files[name] = dict(sha256=actual,stat=stamp)
    save('verified.json', dict(files=files, platform=platform.platform(),
         python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
         gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
         contents=digest(SOURCE/'contents.sha256')))


def packed(name, cap):
    path = WORK/(name+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f, **cap)
    return dict(sha256=digest(path),bytes=path.stat().st_size,
                arrays=len(cap),scalars=sum(a.size for a in cap.values()))


def unpack(name):
    with np.load(WORK/(name+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z}


def controls(cap, orig):
    checks = {}
    for k, a in cap.items():
        if k.startswith('check_'):
            checks[k[6:]] = dict(rows=a.shape[0]*a.shape[1],max_abs=a[...,0].max().item(),
                                 unequal_bits=int(a[...,1].sum()))
    for k in ('a0','turn','gain','norms'):
        def get(obs):
            if k=='a0':
                return obs[k]
            return obs['early'][0,:,{'turn':slice(None,-3),'gain':slice(-3,-2),'norms':slice(-2,None)}[k]]
        a,b = get(cap),get(orig)
        checks['stock_0a_'+k] = dict(rows=len(a),max_abs=float(np.abs(a-b).max()),
                                    unequal_bits=int(np.count_nonzero(a.view('u4')!=b.view('u4'))))
    return checks


def compute(name, device):
    start = time.monotonic()
    info = load('verified.json')
    receipt = info['files'][name]
    path = WORK/'packs'/(name+'.gguf')
    assert receipt['stat'] == identity(path) and receipt['sha256'] == MODELS[name]
    assert info['contents'] == digest(SOURCE/'contents.sha256')
    gg = GGUFReader(str(path),'r')
    pack = SimpleNamespace(gg=gg,ts={t.name:t for t in gg.tensors},
                           eps=float(gg.fields['gemma4.attention.layer_norm_rms_epsilon'].contents()))
    assert len(pack.ts)==601
    rows = json.loads((SOURCE/'inputs.json').read_bytes())
    with torch.inference_mode():
        cap = run(pack,rows,device)
    assert identity(path) == receipt['stat']
    runtime = time.monotonic() - start
    original = cap if name=='stock' else unpack('stock')
    checks = controls(cap,original)
    pairs = sum(np.prod(cap[k].shape[:2]).item() for k in ('early','late'))
    report = dict(name=name,sha256=MODELS[name], device=device, paths=cap['late'].shape[1],
                  pairs=pairs,controls=checks,raw=packed(name,cap),
                  clamp_count=sum(int((cap[k][...,-2:]<1e-12).sum()) for k in ('early','late')),
                  min_norm=min(float(cap[k][...,-2:].min()) for k in ('early','late')),
                  replay_seconds=runtime,threads=torch.get_num_threads(),
                  fp32=torch.get_float32_matmul_precision(),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0)
    if any(v['unequal_bits'] or v['max_abs'] for v in checks.values()):
        save(name+'-failed.json',report)
        raise ValueError('Inspect identity differences before analysis: '+name)
    m = metrics(cap,original)
    report['metrics'] = packed(name+'-metrics',m)
    curves, report['order'] = readout(m)
    dashboard = {}
    for i in range(70):
        merge = str(i//2) + ('f' if i%2 else 'a')
        def fields(route, j):
            return {k:v[j].tolist() for k,v in curves[route].items()}
        row = dict(live=fields('111',i))
        if i >= 40:
            j = i-40
            row['prompt_only'] = fields('010', j)
            row['other_G'] = {k:curves[k]['G'][j].tolist() for k in
                              ('001','011','100','101','110','H111','I111','H010','I010')}
            for k in ('write111','write010','factorial'):
                row[k] = curves[k]['G'][j].tolist()
        dashboard[merge] = row
    save(name+'-curves.json',dashboard)
    report['seconds'] = time.monotonic()-start
    report['rss_KiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save(name+'.json',report)
    print(name, pairs, 'pairs', runtime, 'replay seconds', flush=True)


def review():
    # Reopen the saved original arrays, not the capture tensors. Independently
    # re-index every donor, parallel edge, G vector and checkpoint contrast.
    check = {}
    stock = unpack('stock')
    prior = None
    for name in MODELS:
        report = load(name+'.json')
        cap, m = unpack(name), unpack(name+'-metrics')
        assert report['raw']['sha256'] == digest(WORK/(name+'.npz'))
        assert report['metrics']['sha256'] == digest(WORK/(name+'-metrics.npz'))
        assert report['controls'] == controls(cap,stock)
        assert all(np.isfinite(v).all() for rec in (cap,m) for v in rec.values())
        W = cap['writes']
        for i, route in enumerate(ROLES):
            if route[0] in ('I','H'):
                donor = route[1:] if route[0]=='I' else '000'
                assert np.array_equal(W[:,i],W[:,int(donor,2)])
        stored = np.concatenate([cap['early'],cap['late'][:,:16]],axis=0)
        baseline = stored[:, :4]
        n = 0
        for j,k in enumerate(ROUTES):
            z = stored if not j else np.concatenate([baseline[-30:],cap['late'][:,4+12*j:16+12*j]],1)
            z = z[...,:-2].astype('f8')
            g = (z[:,5]-z[:,9]) - (z[:,6]-z[:,10])
            assert np.array_equal(g,m[k+'__G'])
            if prior is None:
                assert not np.any(m[k+'__delta_G'])
            else:
                assert np.array_equal(g-prior[k+'__G'],m[k+'__delta_G'])
            diffs = np.stack([z[:,a:a+4]-z[:,b:b+4] for a,b in
                              [(4,0),(12,8),(8,0),(12,4),(12,0)]],axis=2)
            assert np.array_equal(diffs[..., -1],m[k+'__gain'][...,:5])
            assert np.array_equal(np.linalg.norm(diffs[...,:-1],axis=-1),m[k+'__turn'][...,:5])
            assert np.array_equal(m[k+'__gram'],diffs[:,:,:4,:-1] @ diffs[:,:,:4,:-1].swapaxes(-1,-2))
            n += len(g)
        assert n == 70+10*30
        if prior is None:
            prior = m
        check[name] = dict(G_vectors=n, signed_edges=n*4*5,grams=n*4,donor_writes=7*4*16,
                           scalar_count=sum(a.size for a in cap.values())+sum(a.size for a in m.values()))
    save('audit.json',check)


if __name__=='__main__':
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_float32_matmul_precision('highest')
    if sys.argv[1]=='verify':
        prepare()
    elif sys.argv[1]=='audit':
        review()
    else:
        compute(sys.argv[1],sys.argv[2])
