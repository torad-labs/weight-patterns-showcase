"""Reassemble only the numerical layer graph from the frozen Track II sources."""
import ast
from hashlib import sha256
from io import BytesIO
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport import ROOT, HERE, PROTOCOL, RUNS, load, sha

OLD = HERE.parent/'2026-12-12-track6-dna-transfer-and-climb-polarity'/'kit.json'
PREFIX = HERE.parent/'2026-12-12-track2-equivariant-relay-probe'/'graph.py'
G = ROOT/'code/signal-trace/pipeline/weight_edit'
GGUF = ROOT/'dependencies/llama.cpp-f089c9c/gguf-py/gguf'


def definitions(path, names):
    raw = path.read_text()
    selected = []
    for v in ast.parse(raw).body:
        if isinstance(v, (ast.FunctionDef, ast.ClassDef)) and v.name in names:
            selected.append(ast.get_source_segment(raw, v))
        if isinstance(v, ast.Assign) and isinstance(v.targets[0], ast.Name) and v.targets[0].id in names:
            selected.append(ast.get_source_segment(raw, v))
    assert len(selected) == len(names)
    return '\n'.join(selected)+'\n'


def package():
    layout = RUNS/'stock-natural-memory-regulation/weights-read.json'
    deps = [PREFIX, layout, G/'a2.py', G/'gemma4_trace_graph.py']
    deps += [GGUF/(n+'.py') for n in ('gguf_reader','constants','lazy','quants')]
    ledger = load(OLD)['sources']
    for p in deps:
        assert sha(p) == ledger[str(p.relative_to(ROOT))], p
    arch = load(layout)
    data = {k: arch[k] for k in ('sliding_window','width')}
    data['layers'] = [{k: x[k] for k in ('heads','windowed','source')} for x in arch['layers']]
    source = ('import torch, numpy as np\nimport torch.nn.functional as F\n'
              f'layout = {data!r}\nH=layout["layers"][0]["heads"]\nD=layout["width"]\n')
    source += definitions(G/'a2.py', {'NORM_EPSILON'})
    source += definitions(G/'gemma4_trace_graph.py', {'_GELU_A','_GELU_C','gelu_exact','rms_norm','apply_rope'})
    source += definitions(PREFIX, {'SOURCES','OUT','INNER','histories','tensor','keyed_mix','Prefix','Layer'})
    items = {'graph.py':source.encode(), 'gguf/__init__.py': b''}
    items.update({'gguf/'+p.name:p.read_bytes() for p in deps if p.parent == GGUF})
    files = [HERE/n for n in ('replay.py','measures.py','test_readout.py','worker.py')]
    files += [PROTOCOL/'inputs.json']
    items.update({p.name:p.read_bytes() for p in files})
    observations = {k: v['sha256'] for k,v in load(HERE/'seals.json')['models'].items()}
    items['assets.json'] = json.dumps(observations).encode()
    for name, raw in items.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
            assert b'/home/' not in raw and b'/Users/' not in raw
    hashes = {k: sha256(v).hexdigest() for k,v in sorted(items.items())}
    items['contents.sha256'] = ''.join(f'{v}  {k}\n' for k,v in hashes.items()).encode()
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        for name, content in sorted(items.items()):
            item = tarfile.TarInfo(name)
            item.mode = 0o400
            item.size = len(content)
            tar.addfile(item, BytesIO(content))
    blob = buf.getvalue()
    return blob, dict(files=hashes, sources={str(p.relative_to(ROOT)):sha(p) for p in deps+files+[OLD]},
                      sha256=sha256(blob).hexdigest(), bytes=len(blob))
