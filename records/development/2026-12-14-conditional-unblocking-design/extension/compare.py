"""One change to the numerical fixture: use the existing blind proposal outside fit span."""
import json
import sys
import datetime
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
import run_fixture as original
from pipeline.native_records.run_declaration import check_native_run
from pipeline.observability import Recorder


def save(name, obj):
    with (H/name).open('x') as f:
        json.dump(obj,f,indent=1,allow_nan=False)


def main():
    prior = json.loads((H.parent/'declaration.json').read_bytes())
    body = original.source('execute')
    assert original.sha(body.encode())==prior['worker_sha256']
    assert original.sha((H/'Extension.lean').read_bytes()) in (H/'proof.txt').read_text()
    ext = (H/'extension_action.py').read_text()
    # Keep the identical synthetic generator, planted direction, row and
    # scoring schedule; evaluate just the changed map once in each fold.
    start = body.index('        variants = ')
    end = body.index('        for name,d in variants.items():',start)
    body = body[:start]+"        variants = {'retain':retain(x,control,blind)}\n"+body[end:]
    body = body.replace('def run():',ext+'\n\ndef run():')
    compile(body,'<extension>','exec')
    test = ("import types,sys\nextension_action = types.ModuleType('extension_action')\n"
            "sys.modules['extension_action']=extension_action\nexec("+repr(ext)+",extension_action.__dict__)\n"
            +(H/'test_extension.py').read_text())
    sources = [H/n for n in ['Extension.lean','proof.txt','compare.py','extension_action.py','test_extension.py']]
    sources += [H.parent/n for n in ['declaration.json','simulation.json','bindings.json','run_fixture.py']]
    bound = {str(s.relative_to(original.ROOT)):original.sha(s.read_bytes()) for s in sources}
    save('bindings.json',bound)
    binding_hash=original.sha((H/'bindings.json').read_bytes())
    plan = dict(format='synthetic-extension/1',declared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                why_this_direction='Exact fitting nulls raised clean movement about threefold in both folds. Separate matching on observed rows from arbitrary extrapolation to unobserved inputs.',
                repeating_pattern_check='Do not reselect a mechanism from a panel. Hold the same fitting action, controls, generator, two folds and BF16 measurement as identity_joint_null; change only the unconstrained extension.',
                hypothesis='Discarding the existing action off the observed span contributes to the transfer penalty.',
                prediction='Retaining that action reduces both held active and held clean downstream turn errors vs identity_joint_null.',
                would_weaken_it='Failure on either fold or group weakens this account. Compare against blind too; report every tradeoff, not just intended gains.',
                parameters=prior['parameters'],variant='Only the Euclidean all-controls case, retaining the proposal outside the row span. No scale parameter.',
                inputs=prior['inputs']+list(bound),bindings_sha256=binding_hash,worker_sha256=original.sha(body.encode()),
                test_sha256=original.sha(test.encode()),events='events.jsonl',operation='conditional-extension-synthetic')
    save('declaration.json',plan)
    assert check_native_run(H,H/'declaration.json')==plan
    directory=sys.argv[1]
    assert original.re.fullmatch('/tmp/action-[A-Za-z0-9]+',directory)
    cmd=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ForwardAgent=no',
         'buildbox','cd '+directory+' && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && nice -n 12 libs/env/bin/python -I -B -']
    rec=Recorder(H/'events.jsonl',dict(project='weight-patterns',run=H.parent.name+'-extension',
        operation=plan['operation'],phase_name='synthetic_comparison',source_bindings_sha256=binding_hash,
        declaration_sha256=original.sha((H/'declaration.json').read_bytes())))
    ok=False
    try:
        with rec.span('research.invocation',attributes={'phase_name':'extension-test'}):
            verdict=subprocess.check_output(cmd,input=test.encode()).decode()
            save('test.json',dict(result=verdict))
        with rec.span('research.invocation',attributes={'phase_name':'extension-readback'}):
            obs=json.loads(subprocess.check_output(cmd,input=body.encode()))
            save('simulation.json',obs)
            print(verdict,obs['seconds'],obs['peak_kib'])
        ok=True
    finally:
        rec.close('FINISHED' if ok else 'FAILED')


if __name__=='__main__':
    main()
