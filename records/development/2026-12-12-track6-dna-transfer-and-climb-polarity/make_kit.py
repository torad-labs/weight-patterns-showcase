"""Bundle only approved replay inputs and exact numerical functions, never host paths or accounts."""
import ast,hashlib,io,json,sys,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent
D=H.parent;root=H.parents[2]
V=D/'2026-12-12-track5-sealed-69core-attribution'
II=D/'2026-12-12-track2-equivariant-relay-probe'
G=root/'code/signal-trace/pipeline/weight_edit'
R=root/'studies/04-round-2-overlap/runs'
M=root/'models/gemma4/gemma4-e2b/tq4-e2m1-nvme'
GG=root/'dependencies/llama.cpp-f089c9c/gguf-py/gguf'
def read(p):return json.loads(p.read_text())
def sha(bytes0):return hashlib.sha256(bytes0).hexdigest()
items={};sources={}
def source(p):
    data=p.read_bytes()
    name=str(p.relative_to(root));d=sha(data)
    sources[name]=d
    if name in prior:assert d==prior[name],name
    return data
def put(name,data):
    if isinstance(data,str):data=data.encode()
    if not isinstance(data,bytes):data=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
    if name.endswith('.py'):
        compile(data,name,'exec')
        assert b'/home/' not in data and b'/Users/' not in data and b'PRIVATE KEY' not in data
    items[name]=data
def functions(path,names):
    body=source(path).decode();lines=body.splitlines(keepends=True)
    code={k.name:''.join(lines[k.lineno-1:k.end_lineno]) for k in ast.parse(body).body if isinstance(k,(ast.FunctionDef,ast.ClassDef))}
    return '\n'.join(code[n] for n in names)+'\n'
def data(p):return json.loads(source(p))
def constants(path,keys):
    tree=ast.parse(source(path))
    result=[]
    for v in tree.body:
        if isinstance(v,ast.Assign) and isinstance(v.targets[0],ast.Name) and v.targets[0].id in keys:
            value=ast.literal_eval(v.value)
            literal=f'set({sorted(value)!r})' if isinstance(value,set) else repr(value)
            result.append(f'{v.targets[0].id}={literal}\n')
    return ''.join(result)

prior={}
for name in ('replay-natural','audit-fixed','continuation-1','archive','fresh-best'):
    prior.update(read(H/(name+'-bindings.json')))
for name in ('gguf_reader','lazy','constants','quants'):
    put('gguf/'+name+'.py',source(GG/(name+'.py')))
put('gguf/__init__.py',b'')
put('cpu_worker.py',source(H/'cpu_worker.py'))
put('assets.json',{t:v['sha256'] for t,v in data(V/'inventory.json')['files'].items()})
for name in ('prompts.json','natural-ids.json','natural-events.json'):put(name,source(H/name))
put('tokenizer.json',source(M/'tokenizer.json'));put('generation_config.json',source(M/'generation_config.json'))
a=data(H/'archive.json')
put('archive.json',{key:a[key] for key in ('index','physics')})
put('factorial.json',dict(sites={k:v for k,v in data(V/'factorial.json')['sites'].items() if k in ['0','1','62','8','32','63']}))
layout=data(R/'stock-natural-memory-regulation/weights-read.json')
put('layout.json',dict(width=layout['width'],sliding_window=layout['sliding_window'],
     layers=[{k:v[k] for k in ('heads','source','windowed')} for v in layout['layers']]))
graph=II/'graph.py'
put('graph.py','import torch,numpy as np\nimport torch.nn.functional as F\nfrom cpu_worker import read,H as HERE\nlayout=read(HERE/"layout.json")\nH=layout["layers"][0]["heads"]; D=layout["width"]\n'+
    constants(G/'a2.py',{'NORM_EPSILON'})+constants(G/'gemma4_trace_graph.py',{'_GELU_C','_GELU_A'})+
    functions(G/'gemma4_trace_graph.py',['gelu_exact','rms_norm','apply_rope'])+
    constants(graph,{'SOURCES','OUT','INNER'})+functions(graph,['histories','tensor','keyed_mix','Prefix','Layer']))
put('replay5.py','from copy import copy\nfrom graph import torch,np,layout,tensor\nEND=len(layout["layers"])\n'+
    constants(V/'study5.py',{'O','F'})+functions(V/'study5.py',['key'])+constants(V/'replay5.py',{'SPECIAL'})+
    functions(V/'replay5.py',['choice','maps','archive']))
intro='from cpu_worker import read,save,H,reopen\nimport time,resource,torch,numpy as np\n'
capacity=sum(map(len,data(II/'inputs.json')['ids']))
transport=functions(H/'transport.py',['masks','active','routes','local_mask','History','early','post','groups','run'])
old="    capacity=read(II/'inputs.json')['ids']\n    limit=sum(map(len,capacity))"
assert transport.count(old)==1
put('transport.py',intro+'from graph import layout,histories,Layer,Prefix,D,H as HEADS,tensor,F as fn\nfrom replay5 import choice,maps,archive,O,F,END\nWINDOW=layout["sliding_window"]\n'+
    transport.replace(old,'    limit='+str(capacity)))
inputs='CONFIG=H/"generation_config.json"; TOKEN=H/"tokenizer.json"; V=H\n'
put('continuation.py',intro+inputs+'from types import SimpleNamespace\nfrom tokenizers import Tokenizer\nimport re\n'+
    'from graph import Prefix,Layer,tensor,F,layout,rms_norm,D\nWINDOW=layout["sliding_window"]\n'+
    functions(H/'fresh.py',['visibility','update','gather','advance'])+
    functions(H/'fresh_fields.py',['number','physics'])+functions(H/'continuation.py',['capture']))
put('read6.py',intro+inputs+'from tokenizers import Tokenizer\nfrom graph import tensor,rms_norm\n'+
    functions(H/'read6.py',['effects','scores','main']))
put('contents.sha256',''.join(sha(b)+'  '+k+'\n' for k,b in sorted(items.items())))
stream=io.BytesIO()
with tarfile.open(fileobj=stream,mode='w',format=tarfile.USTAR_FORMAT) as tar:
    for k,b in sorted(items.items()):
        info=tarfile.TarInfo(k);info.mode=0o600;info.size=len(b)
        tar.addfile(info,io.BytesIO(b))
blob=stream.getvalue()
meta=dict(sources=sources,files={k:sha(b) for k,b in items.items()},sha256=sha(blob),bytes=len(blob),
          max_batch_positions=capacity)
if __name__=='__main__':
    if sys.argv[1]=='describe':
        with (H/'kit.json').open('x') as out:json.dump(meta,out,indent=1)
        print(len(items),len(blob),meta['sha256'])
    elif sys.argv[1]=='send':
        assert read(H/'kit.json')==meta
        sys.stdout.buffer.write(blob)
