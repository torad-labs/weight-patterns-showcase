"""Build exactly the isolated synthetic worker, and bind the host-side development record."""
import ast
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = ROOT/'code/signal-trace/pipeline'
W = P/'weight_edit'
sys.path.insert(0,str(P.parent))
from pipeline.native_records.run_declaration import check_native_run
from pipeline.observability import Recorder


def sha(s):
    return hashlib.sha256(s).hexdigest()


def record(name, data):
    with (H/name).open('x') as f:
        json.dump(data,f,allow_nan=False,indent=1)
        f.write('\n')


def defs(path, names):
    raw = path.read_text()
    lines = raw.splitlines(keepends=True)
    out=[]
    for v in ast.parse(raw).body:
        if isinstance(v, (ast.FunctionDef,ast.ClassDef)) and v.name in names:
            start = min([v.lineno]+[d.lineno for d in v.decorator_list])
            out += [''.join(lines[start-1:v.end_lineno])]
        if isinstance(v,ast.Assign) and isinstance(v.targets[0],ast.Name) and v.targets[0].id in names:
            out += [''.join(lines[v.lineno-1:v.end_lineno])]
    assert len(names)==len(out)
    return '\n'.join(out)+'\n'


def source(what):
    head = """from __future__ import annotations
import types, sys, torch, numpy as np
from dataclasses import dataclass,field
from typing import Any
import math
action = types.ModuleType('action')
sys.modules['action'] = action
"""
    head += 'exec('+repr((H/'action.py').read_text())+',action.__dict__)\n'
    if what=='test':
        return head+(H/'test_action.py').read_text()
    head += defs(W/'a2.py',{'NORM_EPSILON'})
    head += defs(W/'io_influence_path.py',{'FLT_MIN_NORMAL','MergeIO','rounded_bf16_exact'})
    head += 'core=types.SimpleNamespace(MergeIO=MergeIO,rounded_bf16_exact=rounded_bf16_exact)\nplanted=[]\n'
    ts = defs(W/'trace_simulator.py',{'Cohort','Simulation','block_names','make_simulation','forward'})
    # Expose the generated direction by observation only. No change to random
    # draws, coefficients, causal propagation or reference computation.
    hook = '        w_stock = w_star +'
    assert ts.count(hook)==1
    ts = ts.replace(hook,'        if b in fault_blocks: planted.append(out_dir.clone())\n'+hook)
    return head+ts+(H/'fixture.py').read_text()


def main():
    mode, directory = sys.argv[1:]
    assert re.fullmatch(r'/tmp/action-[A-Za-z0-9]+',directory)
    body = source(mode)
    compile(body,'<synthetic>','exec')
    assert not any(k in body for k in ('/home/','/Users/','credential','PRIVATE KEY','gguf_reader'))
    args = ['ssh','-T','-o','BatchMode=yes','-o','ForwardAgent=no','-o','StrictHostKeyChecking=yes',
            'buildbox','cd '+directory+' && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && nice -n 12 libs/env/bin/python -I -B -']
    if mode=='test':
        test = subprocess.run(args,input=body.encode(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        print(test.stdout.decode())
        if test.returncode:
            raise SystemExit(test.returncode)
        record('tests.json',dict(worker_sha256=sha(body.encode()),result=test.stdout.decode()))
        return
    assert mode=='execute'
    proof = (H/'proof.txt').read_text()
    assert sha((H/'ConditionalAction.lean').read_bytes()) in proof and 'compiler exit 0' in proof
    assert json.loads((H/'tests.json').read_text())['worker_sha256']==sha(source('test').encode())
    inputs=[H/n for n in ('action.py','fixture.py','ConditionalAction.lean','proof.txt','proof.py',
                          'test_action.py','tests.json','design-plan.md','run_fixture.py')]
    inputs += [W/n for n in ('a2.py','io_influence_path.py','trace_simulator.py')]
    inputs += [P/'native_records/run_declaration.py',P/'research_guard/verify_round2.py',P/'observability/recorder.py']
    ledger = {str(k.relative_to(ROOT)):sha(k.read_bytes()) for k in inputs}
    record('bindings.json',ledger)
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    plan = dict(format='synthetic-input-action/1',declared_utc=now,
        why_this_direction='Contrast one fixed output removal with the same action restricted by incoming computation. Evaluate causal suffix response as well as direct cancellation.',
        repeating_pattern_check='Equal fitting action need not generalize and input nulls may duplicate a covariance penalty. Use both complementary answer folds, both channels, controls and the common ungated reference.',
        hypothesis='The conditional right action reduces collateral while retaining the desired response.',
        prediction='Control movement falls on held histories, with lower active trace error than unchanged, at and after the synthetic defect. A moment built entirely on hard-null inputs gives no extra selectivity.',
        would_weaken_it='Matching the fitting action but losing it outside the fitted span, inducing more drift, or one channel improving at the cost of the other.',
        scope='No real data, model, hypothesis change, training, checkpoint, or outcome-based selection. The generator exposes one planted direction to define the common intervention only.',
        inputs=list(ledger),worker_sha256=sha(body.encode()),
        parameters={
          'simulation':dict(measured_from='Frozen simulator defaults; original architecture and fitting counts in design-plan.md',
            derivation='Width 1536, 70 merges, 15 clean and 15 wrong. Defect at 2 * 13 (first eligible attention index). All other generator defaults unchanged.',
            scales_with='Model depth, input width and fitting cohort.'),
          'metric':dict(measured_from='Fitting synthetic clean, intact wrong, and prompt rows only',
            derivation='Mean of the three uncentered group second moments plus trace divided by dimension times identity (canonical trace ridge); compare identity, no null vs intact null vs full null. No extra scale.',
            scales_with='Number and scale of input groups and width.'),
          'groups':dict(measured_from='trace_simulator.make_simulation fold and fault metadata',
            derivation='Each preassigned fold predicts the other. Active versus spotless; clean, intact wrong and prompt versus unchanged. RMS Euclidean turn error and signed-gain RMS error per row and site, separately.',
            scales_with='Rows of the held group and sites in the interval.')},
        observability=dict(operation='conditional-action-synthetic',phase_name='synthetic_comparison',
            bindings='bindings.json',bindings_sha256=sha((H/'bindings.json').read_bytes()),events='events.jsonl'))
    record('declaration.json',plan)
    assert check_native_run(H,H/'declaration.json')==plan
    rec=Recorder(H/'events.jsonl',dict(project='weight-patterns',run=H.name,operation='conditional-action-synthetic',
             phase_name='synthetic_comparison',source_bindings_sha256=plan['observability']['bindings_sha256'],
             declaration_sha256=sha((H/'declaration.json').read_bytes()),worker_sha256=plan['worker_sha256']))
    ok=False
    try:
        with rec.span('research.invocation',attributes={'phase_name':'synthetic_comparison'}):
            blob=subprocess.check_output(args,input=body.encode())
            out=json.loads(blob)
            assert len(out['folds'])==2
            record('simulation.json',out)
            print(out['width'],out['merges'],out['seconds'],out['peak_kib'])
        ok=True
    finally:
        rec.close('FINISHED' if ok else 'FAILED')


if __name__=='__main__':
    main()
