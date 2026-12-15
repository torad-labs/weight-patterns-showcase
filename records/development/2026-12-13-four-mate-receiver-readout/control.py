"""Project-side declaration, native admission, Recorder and read-only replay controller."""
from pathlib import Path
import datetime
import hashlib
import subprocess as sp
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport import HERE, ROOT, PROTOCOL, assets, load, record, remote, ssh, sha, fetch
from bundle import package
sys.path.insert(0, str(ROOT/'code/signal-trace'))
from pipeline.native_records.run_declaration import check_native_run
from pipeline.observability import Recorder

PIPE = ROOT/'code/signal-trace/pipeline'
DECL = HERE/'declaration.json'
LEDGER = HERE/'source-bindings.json'
ENV = 'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8'


def prepare():
    spec = load(PROTOCOL/'protocol.json')
    data = load(HERE/'seals.json')
    prior = HERE/'initial-admission'
    initial = load(prior/'source-bindings.json')
    assert sha(HERE/'seals.json') == initial[str((HERE/'seals.json').relative_to(ROOT))]
    kit = load(HERE/'kit.json')
    assert kit == package()[1]
    # The training solver is a citation defining the observable. It has no
    # executable role in this package. Preserve both revisions as provenance.
    binding = {**data['sources'],**kit['sources']}
    citation = str((PIPE/'weight_edit/layerwise_harmony_path.py').relative_to(ROOT))
    assert citation not in kit['sources']
    history = dict(path=citation, frozen_sha256=binding.pop(citation),
                   at_redeclaration=sha(ROOT/citation), excerpt='initial-admission/cited-merge.txt',
                   reason='Initial local binding assertion rejected a simultaneous Track I-D solver change before any measurement. Same formula, inputs, compiled numerical package, seals, roles and native checks.')
    for name in ('declaration.json','source-bindings.json','control.py.txt','cited-merge.txt'):
        binding[str((prior/name).relative_to(ROOT))] = sha(prior/name)
    paths = [HERE/p for p in ('run-plan.md','transport.py','seals.json','bundle.py','control.py',
                               'kit.json','benchmark.py','provision.sh','timing.json','rental.json','assemble.py')]
    paths += [PROTOCOL/n for n in ('README.md','protocol.json','PairedControl.lean','proof.txt','inputs.json')]
    paths += [PIPE/x for x in ('native_records/run_declaration.py','observability/recorder.py',
                                'research_guard/verify_round2.py','research_guard/input_archives.py',
                                'research_guard/recorded_losses.py','research_guard/purity_guard.py','research_guard/lean_spec.py')]
    for p in paths:
        binding[str(p.relative_to(ROOT))] = sha(p)
    record(LEDGER.name,binding)
    timing = load(HERE/'timing.json')
    device = min(timing['seconds'],key=timing['seconds'].get)
    assert device == timing['selected'] and device in ('cpu','cuda')
    record(DECL.name,dict(
        format='four-mate-receiver-readout/1',declared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scope='Frozen fitting-side development diagnostic. No native solver, decoding, scoring or fitting.',
        why_this_direction='Similar interventions changed the quantity received, the sign used, or the input level. Cross the same stored prompt changes into two independently fixed receivers before any generated completion.',
        repeating_pattern_check='A right response can hide a wrong level; a new trajectory can avoid an old decision point. Hold full supplied prefixes, report all levels and both parallel edges, do not pool related cases or infer arithmetic correctness.',
        hypothesis='The available and required receivers use the same prompt change differently, including at a fixed residual and fixed suffix memory.',
        prediction='In turn length, A drop exceeds A rise and R rise exceeds R drop on both backgrounds; inspect the two absolute gain comparisons independently. Report every merge in live, prompt-only and remaining crossings, with K and V separate.',
        would_weaken_it='Same-axis dominance, reversed ordering, absence of the predicted discrimination at fixed X and S, or a level change hidden by responses. Holding and importing can differ. No receiver measurement is a target or a proof of execution.',
        parameters=dict(
            schedule=dict(measured_from='Frozen protocol.json rows and interventions; graph.py and layout hash in kit.json',
                          derivation='16 natural paths plus 3 mates times 4 receivers times (6 mixed corners + 4 reciprocal exchanges). Full natural to 34f, hybrids from 20a. Self-corners and exchanges are checks. Suffix begins at 173; write exchange at 20f..26f.',
                          scales_with='Bound causal prefixes, shared bank topology and declared intervention interval.'),
            arithmetic=dict(measured_from='Bound MergeIO source and CPU graph, timing.json for device only',
                            derivation='Unit-output minus unit-input, natural log norm difference, clamp norm at 1e-12. FP32 work, BF16 operands, FP16 K/V round trip. Fastest synthetic FP32 backend once for every pack. FP64 contrasts, no direction search.',
                            scales_with='Actual merge width, observed raw norms, and the single worker.'),
            reporting=dict(measured_from='PairedControl.lean, frozen measures and intervention labels',
                           derivation='Exact per-role vectors, four edge Gram entries by pair, lengths and signed gains. Strict inequalities on each background, not a threshold. Report all merges and the prespecified post-write interval 27a..34f. Medians over sites are descriptive only.',
                           scales_with='All measured sites and cells on the same schedule.')),
        solver_reference=history, models=data['models'],inputs=[v['origin'] for v in data['models'].values()]+list(binding),
        device=device, package=kit['sha256'], observability=dict(
            phase_name='archive_comparison', operation='four-mate-receiver', events='events.jsonl',
            bindings=LEDGER.name,source_bindings_sha256=sha(LEDGER)),
        frozen_measures=spec['measures'], output='data/ (returned from isolated device); result.json and receiver_star_summary.json',
        rejected_comparisons='No interpretation if common P, 0a, coherent corners, self exchanges or imported writes disagree. Preserve observed differences.'))


def admit():
    plan = check_native_run(HERE,DECL)
    assert sha(LEDGER) == plan['observability']['source_bindings_sha256']
    assert package()[1]['sha256'] == plan['package']
    # Concurrent training may change a historical solver. The worker's own
    # sources and every declared version are checked against the frozen ledger.
    for p, h in load(LEDGER).items():
        assert sha(ROOT/p) == h, p
    print('round-2 verifier: no drift; bindings and package match',flush=True)
    return plan


def execute():
    plan = admit()
    job = load(HERE/'rental.json')['instanceId']
    models = plan['models']
    for k,v in models.items():
        staged = load(HERE/('staged-'+k+'.json'))
        assert staged['instance_id'] == job and v['sha256'] == staged['sha256'] and v['bytes']==staged['bytes']
    assert not (HERE/'events.jsonl').exists()
    rec = Recorder(HERE/'events.jsonl',dict(project='weight-patterns',run=HERE.name,
        phase_name='archive_comparison',operation='four-mate-receiver',device=plan['device'],
        declaration_sha256=sha(DECL),source_bindings_sha256=sha(LEDGER),
        reference_model_sha256=models['stock']['sha256']))
    ok = False
    got = {}
    try:
        conn = ssh()
        folder = 'src/'+plan['package'][:16]
        command = f'(cd {folder} && sha256sum --check --quiet contents.sha256) && {ENV} && env/bin/python -I -B {folder}/worker.py '
        with rec.span('research.invocation',attributes={'phase_name':'receiver-comparison'}):
            with rec.span('research.invocation',attributes={'phase_name':'worker-input-identity'}):
                sp.run(remote(conn,command+'verify'),check=True)
                got['verified.json'] = fetch(conn,'verified.json')
                observed = load(HERE/'data/verified.json')
                for k,v in models.items():
                    assert observed['files'][k]['sha256'] == v['sha256']
                content = ''.join(f'{v}  {k}\n' for k,v in load(HERE/'kit.json')['files'].items())
                assert observed['contents']==hashlib.sha256(content.encode()).hexdigest()
            for name, entry in models.items():
                with rec.span('research.invocation',attributes=dict(phase_name='receiver-replay',
                              model_sha256=entry['sha256'],role=entry['arm'],training_step=entry['pass_idx'])):
                    sp.run(remote(conn,command+name+' '+plan['device']),check=True)
                    for ext in ('.json','-curves.json','.npz','-metrics.npz'):
                        got[name+ext] = fetch(conn,name+ext)
                    report = load(HERE/'data'/(name+'.json'))
                    assert report['sha256']==entry['sha256'] and report['paths']==136 and report['pairs']==4720
                    assert not any(x['unequal_bits'] or x['max_abs'] for x in report['controls'].values())
                    for kind, ext in [('raw','.npz'),('metrics','-metrics.npz')]:
                        assert report[kind]['sha256']==got[name+ext]['sha256']
            with rec.span('research.invocation',attributes={'phase_name':'independent-array-readback'}):
                sp.run(remote(conn,command+'audit'),check=True)
                got['audit.json'] = fetch(conn,'audit.json')
                assert list(load(HERE/'data/audit.json'))==list(models)
            record('return.json',got)
        ok = True
    finally:
        rec.close('FINISHED' if ok else 'FAILED')


if __name__=='__main__':
    {'prepare':prepare, 'admit':admit, 'run':execute}[sys.argv[1]]()
