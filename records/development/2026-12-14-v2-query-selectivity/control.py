"""Controller for two read-only diagnostics. Only numerical code and fitting IDs as arrays go to the private CPU."""
import ast, base64, datetime, hashlib, io, json, re, subprocess, sys, tarfile
from pathlib import Path

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
F=H.parent/'2026-12-13-four-mate-receiver-readout'
A=H.parent/'2026-12-14-v-subspace-unblocking-and-coupling'
P=ROOT/'code/signal-trace/pipeline'
C=ROOT/'studies/04-round-2-overlap/inputs/clean-60-v2'
sys.path[:0]=[str(F),str(P.parent)]
import bundle
from pipeline.native_records.run_declaration import check_native_run
from pipeline.observability import Recorder

def read(p):
    return json.loads(p.read_bytes())

def sha(x):
    return hashlib.sha256(x).hexdigest()

def save(p,x):
    with p.open('x') as f:
        json.dump(x,f,allow_nan=False,indent=1)
        f.write('\n')

def inputs(part):
    src=[F/'kit.json',F/'bundle.py',F/'transport.py',F/'seals.json',bundle.PROTOCOL/'protocol.json',
         A/'armV2_13to26WQ.npz',A/'run_v_subspace_unblocking_and_coupling.py',H/'control.py',
         H/'scope.md',H/'Query.lean',H/'proof.txt',H/'worker.py',H/part/'probe.py',H/part/'test_probe.py',
         P/'observability/recorder.py',P/'research_guard/verify_round2.py',P/'native_records/run_declaration.py']
    raw,kit=bundle.package()
    assert kit==read(F/'kit.json')
    src += [ROOT/n for n in kit['sources']]
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        payload={t.name:tf.extractfile(t).read() for t in tf if t.name.startswith('gguf/') or
                 t.name in ('graph.py','replay.py','measures.py','inputs.json')}
    assert sha(payload['inputs.json'])==read(bundle.PROTOCOL/'protocol.json')['provenance']['input_only']['sha256']
    if part=='internal':
        code=P/'weight_edit/io_influence_path.py'
        src.extend([C/'clean-60-v2-observe-tokens.json',C/'background-anchor-8.json',code])
        # No evaluation member is exported. IDs are input-only, not decoded.
        fit=[dict(prefix=v['tokens'],continuation=v['recorded_tokens'],clean=v['correct'])
             for v in read(src[-3]) if v['half']==0]
        bg=[dict(prefix=v['tokens'],continuation=v['recorded']) for v in read(src[-2])]
        assert len(fit)==30 and sum(v['clean']for v in fit)==15 and len(bg)==8
        payload['inputs.json']=json.dumps(dict(fit=fit,background=bg),separators=(',',':')).encode()
        payload['localizer.py']=('from __future__ import annotations\nimport torch, numpy as np, math\n'+
                bundle.definitions(code,{'_apply_causal_w2_window','localize_cohort_steps'})).encode()
    for p in (H/'worker.py',H/part/'probe.py',H/part/'test_probe.py'):
        payload[p.name]=p.read_bytes()
    for k,v in payload.items():
        if k.endswith('.py'):
            compile(v,k,'exec')
            assert b'/home/' not in v and b'/Users/' not in v
    stock=read(F/'seals.json')['models']['stock']
    hashes={str(x.relative_to(ROOT)):sha(x.read_bytes())for x in src}
    hashes[stock['origin']]=stock['sha256']
    q=hashes[str((A/'armV2_13to26WQ.npz').relative_to(ROOT))]
    assert q=='3d74471b58583c292e116830445288865f357ee79bb48554d5be22ee2a40899c'
    identity=dict(part=part,stock=stock['sha256'],queries=q,stimulus=sha(payload['inputs.json']))
    payload['identity.json']=json.dumps(identity).encode()
    return payload,dict(sources=hashes,worker={k:sha(v)for k,v in payload.items()})

# Exclusive remote scratch files, via a trusted bootstrap (not code from input archives).
STAGE="""import base64,hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
root.mkdir(mode=0o700)
for key,(binary,digest) in json.load(sys.stdin).items():
    p=root/key
    p.parent.mkdir(exist_ok=True)
    with p.open('xb') as f:
        f.write(base64.b64decode(binary))
    p.chmod(0o400)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
print('verified')
"""

def main():
    part,path=sys.argv[1:]
    assert part in ('star','internal') and re.fullmatch(r'/tmp/vq\.[a-zA-Z0-9]+',path)
    work=H/part
    payload,ledger=inputs(part)
    proof=(H/'proof.txt').read_text()
    assert sha((H/'Query.lean').read_bytes()) in proof and 'compiler exit 0' in proof
    save(work/'bindings.json',ledger)
    digest=sha((work/'bindings.json').read_bytes())
    why,pred,weak=read(work/'question.json')
    plan=dict(format='fixed-query-observation/1',part=part,declared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
       why_this_direction=why,hypothesis=pred,prediction=pred,would_weaken_it=weak,
       repeating_pattern_check='Equal levels and equal changes are different; separate both height backgrounds, full and prompt-only propagation, and the installed BF16 map from a low-rank continuous proposal. No evaluation examples or output-axis site choices as inputs.',
       inputs=list(ledger['sources']),parameters=read(work/'parameters.json'),
       bindings_sha256=digest,events='events.jsonl',operation='v2-'+part+'-observation')
    save(work/'declaration.json',plan)
    assert check_native_run(work,work/'declaration.json')==plan
    ssh=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ForwardAgent=no','-o','ServerAliveInterval=30','secondary-test-host']
    def cpu(cmd,stdin=b''):
        return subprocess.check_output(ssh+[f'cd {path} && export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=4 && nice -n 10 env/bin/python -I -B '+cmd],input=stdin)
    rec=Recorder(work/'events.jsonl',dict(project='weight-patterns',run=H.name+'-'+part,
        operation=plan['operation'],phase_name='fixed_query_measurement',source_bindings_sha256=digest,
        declaration_sha256=sha((work/'declaration.json').read_bytes())))
    ok=False
    try:
        import shlex
        with rec.span('research.invocation',attributes={'phase_name':'stage'}):
            blob=json.dumps({k:[base64.b64encode(v).decode(),sha(v)]for k,v in payload.items()}).encode()
            assert cpu('-c '+shlex.quote(STAGE)+' '+part,blob).strip()==b'verified'
        with rec.span('research.invocation',attributes={'phase_name':'unit'}):
            test=f'import sys,runpy; sys.path.insert(0,"{part}"); runpy.run_path("{part}/test_probe.py")'
            msg=cpu('-c '+shlex.quote(test)).decode()
            save(work/'test.json',dict(result=msg))
            print(msg,flush=True)
        with rec.span('research.invocation',attributes={'phase_name':'readback'}):
            data=cpu(part+'/worker.py')
            out=json.loads(data)
            assert out['run']['inputs']==json.loads(payload['identity.json'])
            with (work/'result.json').open('xb') as f:
                f.write(data)
            print(sha(data),len(data),out['run'],flush=True)
        ok=True
    finally:
        rec.close('FINISHED' if ok else 'FAILED')

if __name__=='__main__':
    main()
