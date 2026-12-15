"""Read-only generation-0 gradient-cone calibration for whole-trace + pre-choice training.

Acquires one native-K-anchored free generation from pristine stock (`joint-pristine-stock-origin`),
corroborates the pre-choice FFN20 event (reference row 312, merge 61) with both the frozen landmark
matcher and native full-trace DTW correspondence, computes exact 538-tensor gradients for `L_trace`
and raw `s_pre^2`, verifies dual-descent admissibility, and writes `gradient-calibration.json`,
`policy.json` (when admissible), and `result.json` inside the declared calibration run directory.
Installs no weights.
"""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import sys

import torch

from pipeline.weight_edit import (
    final_experiment as baseline,
    native_key_driver,
    prechoice_trace_driver as driver,
    prechoice_trace_objective as prechoice,
)


def run_calibration(run_dir):
    run = baseline.run_path(run_dir)
    declaration_path = run / 'declaration.json'
    declaration = baseline.read(declaration_path)
    app = baseline.controller(baseline.MEASURED)
    app.held.check_native_run(run, declaration_path)

    if os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID' or os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError(
            'Generation-0 calibration runs on physical GPU0 (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0)'
        )
    if declaration.get('program') != baseline.binding(Path(__file__)):
        raise ValueError('Calibration program differs from its declared binding')
    if declaration.get('implementation'):
        baseline.sources(declaration)
    if declaration.get('retired_input_admission'):
        from pipeline.weight_edit import retired_admission
        retired_admission.bind(app, declaration)

    cal_spec = declaration['calibration_target']
    axis_src = baseline.ROOT / cal_spec['axis']['record']

    # Copy axis locally inside run folder and verify exact SHA-256 so downstream runs cite only run paths.
    axis_dst = run / 'axis-row312-merge61.npy'
    if not axis_dst.exists():
        shutil.copyfile(axis_src, axis_dst)
    if baseline.digest(axis_dst) != cal_spec['axis']['sha256']:
        raise ValueError('Copied axis SHA-256 differs from frozen witness axis')

    draft_policy = dict(
        format=prechoice.FORMAT,
        member=cal_spec['member'],
        operation='downhill_prechoice',
        role='failing',
        reference_position=cal_spec['reference_position'],
        merge=cal_spec['merge'],
        target=cal_spec['target'],
        axis=baseline.binding(axis_dst),
        matcher=cal_spec['matcher'],
        inputs=[],
    )
    draft_path = run / 'calibration-policy-unweighted.json'
    if not draft_path.exists():
        app.save(draft_path, draft_policy)

    obj = prechoice.Objective.from_binding(baseline.binding(draft_path), calibration_mode=True)

    inputs, original, reading = app.load_inputs(declaration)
    candidate = app.held.checked(baseline.ROOT, declaration['resume_checkpoint'])
    initial = app.held.checked(baseline.ROOT, declaration['start_fresh'])
    app.continuation.validate(candidate, initial, declaration['start_fresh'], declaration['loss_identity'])
    initial_capture = app.held.checked(baseline.ROOT, initial['capture'])
    cases_binding = initial_capture['cases']
    cases = app.held.checked(baseline.ROOT, cases_binding)
    if len(cases) != 1 or cal_spec['member'] != cases[0]['id'] or cases[0]['id'] != inputs['member']:
        raise ValueError(
            f"Calibration member {cal_spec['member']!r} disagrees with acquired case "
            f"{[c['id'] for c in cases]!r} / native input {inputs['member']!r}"
        )
    tensors = app.held.checked(baseline.ROOT, original['tensors'])
    architecture = app.held.checked(baseline.ROOT, original['architecture'])
    _, specs = app.state_specs(tensors, architecture)
    reference, loss_identity = app.load_reference(declaration)
    module = app.load_module('final_experiment_cpu_model', baseline.ROOT / original['forward']['record'])

    torch.set_num_threads(declaration['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    engine = app.held.generation_engine.Generation()
    reading = driver.verify_engine(engine.record, reading, declaration)

    seed = app.continuation.seed(candidate)
    retained = app.continuation.remainder_inventory(baseline.ROOT, candidate, app.held.checked)
    budget = app.storage_budget(specs, retained, declaration['native_context'], declaration['storage'])
    model_identity = dict(
        kind=app.held.working_identity.KIND,
        run=str(run.relative_to(baseline.ROOT)),
        generation=0,
        original_sha256=original['model_sha256'],
    )

    recorder = app.Recorder(
        run / 'observability/events.jsonl',
        dict(
            project='weight-patterns',
            folder=run.name,
            operation=declaration['operation'],
            entrypoint=declaration['program']['record'],
            declaration_sha256=baseline.binding(declaration_path)['sha256'],
            original_model_sha256=declaration['model_sha256'],
            reference_sha256=declaration['reference']['sha256'],
        ),
    )
    status = 'FAILED'
    fd = None
    try:
        with (run / 'owner.lock').open('a') as owner, ExitStack() as stack:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stack.enter_context(native_key_driver.connected(app, declaration))
            with recorder.span('state.restore', detached=True):
                fd = app.factory.memory_model(baseline.ROOT / seed['file'], seed['model_sha256'])
                state = app.continuation.restore(
                    baseline.ROOT,
                    fd,
                    candidate,
                    declaration['resume_checkpoint'],
                    specs,
                    chunk_elements=max(s.size for s in specs if not s.sparse_rows),
                    journal=run / 'working-state.json',
                    checked=app.held.checked,
                )
                state.rebind_complete_identity(model_identity, provenance=declaration['resume_checkpoint'])
            with recorder.span('model.load', detached=True):
                model = module.Model(
                    f'/proc/{os.getpid()}/fd/{fd}',
                    tensors,
                    architecture,
                    device='cpu',
                    leaves=lambda name: False,
                    cache='float16',
                )
            with recorder.span('calibration.baseline', detached=True):
                native, pairs, history, measured, raw, meas_binding, ended, _ = app.acquire(
                    run,
                    0,
                    fd,
                    reference,
                    loss_identity,
                    cases[0],
                    cases_binding,
                    engine,
                    inputs,
                    reading,
                    model_identity,
                    None,
                    recorder,
                    budget,
                )
            if not ended:
                raise RuntimeError('Calibration baseline generation did not end naturally')
            registered = obj.register(native, prompt_events=len(cases[0]['tokens']), full_trace_pairs=pairs)
            if not registered.accepted:
                raise RuntimeError(f'Pre-choice site not corroborated at pristine stock: {registered.receipt}')

            with app.legacy.card(), recorder.span('calibration.gradients', detached=True):
                graph = app.graph_for(model, state, history, native, raw, declaration)
                cal = driver.calibrate_gradients(graph, history, reference, pairs, registered)
                del graph
                gc.collect()
                torch.cuda.empty_cache()

            recorder.metric('calibration.g_trace_norm_sq', cal['g_trace_norm_sq'], step=0)
            recorder.metric('calibration.g_pre_norm_sq', cal['g_pre_norm_sq'], step=0)
            recorder.metric('calibration.gradient_cosine', cal['gradient_cosine'], step=0)
            recorder.metric('calibration.lambda_balanced', cal['lambda_balanced'], step=0)
            recorder.metric('calibration.admissible', int(cal['admissible']), step=0)

            cal_record = dict(
                cal,
                measured_at=app.now(),
                source_measurement=meas_binding,
                model_identity=model_identity,
                loss_identity=declaration['loss_identity'],
                program=baseline.binding(Path(__file__)),
            )
            cal_path = run / 'gradient-calibration.json'
            app.save(cal_path, cal_record)

            policy_binding = None
            if cal['admissible']:
                final_policy = dict(
                    draft_policy,
                    calibration=baseline.binding(cal_path),
                    inputs=[meas_binding],
                )
                policy_path = run / 'policy.json'
                app.save(policy_path, final_policy)
                policy_binding = baseline.binding(policy_path)
                # Validate full policy loading end-to-end before writing result.json.
                prechoice.Objective.from_binding(policy_binding, calibration_mode=False)

            result_record = dict(
                prediction_vs_result=(
                    f"Stock generation 0 corroborated pre-choice event {cal['event']} (signed error "
                    f"{cal['prechoice_signed_error']:+.6f}); ||g_trace||_2={cal['g_trace_norm_sq']**0.5:.6e}, "
                    f"||g_pre||_2={cal['g_pre_norm_sq']**0.5:.6e}, cos={cal['gradient_cosine']:+.6f}, "
                    f"lambda_balanced={cal['lambda_balanced']:.6e}, admissible={cal['admissible']}."
                ),
                failures_only=(
                    'None; read-only calibration installed no weights and verified dual-descent admissibility.'
                    if cal['admissible']
                    else f"Gradients are not jointly descendable (cos={cal['gradient_cosine']:+.6f}); no training policy emitted."
                ),
                what_this_changes=(
                    'Supplies the record-derived lambda_prechoice binding and frozen policy.json for Stage A '
                    'whole-trace + pre-choice descent + carried-loss training.'
                    if cal['admissible']
                    else 'Blocks Stage A launch because generation-0 gradients are not simultaneously descendable.'
                ),
                calibration=baseline.binding(cal_path),
                policy=policy_binding,
                source_measurement=meas_binding,
            )
            app.save(run / 'result.json', result_record)
            status = 'FINISHED'
            print(json.dumps(cal_record, indent=2, allow_nan=False))
    finally:
        recorder.close(status)
        if fd is not None:
            os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run_calibration(args.run)


if __name__ == '__main__':
    main()
