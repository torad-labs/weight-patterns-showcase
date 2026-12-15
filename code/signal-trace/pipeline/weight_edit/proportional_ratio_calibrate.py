"""Read-only generation-0 gradient-cone calibration for `proportional-ratio/1` + `L_pre` training.

Acquires one native-K-anchored free generation from pristine stock (`joint-pristine-stock-origin`),
corroborates the pre-choice FFN20 event (reference row 312, merge 61), and measures the exact
538-tensor Stock gradients for:
  1. `g_amp`   — proportional amplitude loss `L_amp = (1/105) sum_m max(0, e_m)^2`
  2. `g_shape` — depth-proportionality shape loss `L_shape = (1/69) sum_{e in mat70} (e_{k+1} - e_k)^2`
  3. `g_pre`   — corroborated FFN20 pre-choice squared residual `s_pre^2`
  4. `g_sig`   — read-only comparison gradient of `subspace-signal/2` `L_sig`

From those exact gradients, derives zero-magic-constant balanced bisectors:
  - `lambda_shape = ||g_amp||_2 / ||g_shape||_2` (with dual-descent cone check on `(g_amp, g_shape)`)
  - `g_prop = g_amp + lambda_shape * g_shape`
  - `lambda_pre   = ||g_prop||_2 / ||g_pre||_2`   (with dual-descent cone check on `(g_prop, g_pre)`)

Writes `gradient-calibration.json`, `policy.json` (when admissible), and `result.json` inside the
declared calibration run directory. Installs no weights.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from pipeline.weight_edit import (
    common_prefix_objective as prefix,
    final_experiment as baseline,
    full_graph,
    native_key_driver,
    prechoice_trace_driver as driver,
    prechoice_trace_objective as prechoice,
    proportional_ratio,
    proportional_ratio_driver as prop_driver,
    subspace_signal,
    subspace_trace_experiment as sub_exp,
)


def _cone_summary(norm_a_sq: float, norm_b_sq: float, inner_ab: float) -> dict:
    """Compute exact dual-descent cone `(lambda_min, lambda_max)` and balanced bisector `||a||/||b||`."""
    norm_a = math.sqrt(max(norm_a_sq, 0.0))
    norm_b = math.sqrt(max(norm_b_sq, 0.0))
    if norm_a == 0.0 or norm_b == 0.0:
        return dict(
            norm_a_sq=norm_a_sq,
            norm_b_sq=norm_b_sq,
            inner=inner_ab,
            cosine=0.0,
            lambda_min=None,
            lambda_max=None,
            lambda_balanced=None,
            admissible=False,
        )
    cos = inner_ab / (norm_a * norm_b)
    admissible = bool(cos > -1.0 + 1e-12)
    if not admissible:
        return dict(
            norm_a_sq=norm_a_sq,
            norm_b_sq=norm_b_sq,
            inner=inner_ab,
            cosine=cos,
            lambda_min=None,
            lambda_max=None,
            lambda_balanced=None,
            admissible=False,
        )
    lam_bal = norm_a / norm_b
    if inner_ab >= 0.0:
        lam_min = 0.0
        lam_max = None
    else:
        # <a + lam b, a> > 0 => lam < ||a||^2 / (-<a,b>)
        # <a + lam b, b> > 0 => lam > (-<a,b>) / ||b||^2
        lam_min = (-inner_ab) / norm_b_sq
        lam_max = norm_a_sq / (-inner_ab)
        if not (lam_min < lam_bal < lam_max):
            admissible = False
    return dict(
        norm_a_sq=norm_a_sq,
        norm_b_sq=norm_b_sq,
        inner=inner_ab,
        cosine=cos,
        lambda_min=lam_min,
        lambda_max=lam_max,
        lambda_balanced=lam_bal,
        admissible=admissible,
    )


def _vjp_capture(graph, history, objective_fn) -> tuple[dict[str, torch.Tensor], dict, float, dict]:
    grads: dict[str, torch.Tensor] = {}

    def sink(name, grad):
        grads[name] = grad.detach().cpu().float().clone()

    _, before, norm_sq, diag = full_graph._derivative(graph, history, objective_fn, sink=sink)
    return grads, before, float(norm_sq), diag


def calibrate_four_way(
    graph,
    history,
    sub_ref: subspace_signal.SubspaceReference,
    pairs,
    registered,
    *,
    shape_mode: str = 'mat70_only',
) -> dict:
    """Measure exact 538-tensor gradients for `L_amp`, `L_shape`, `s_pre^2`, and read-only `L_sig`."""
    if not registered.accepted:
        raise ValueError('Generation-0 calibration requires a corroborated pre-choice registration')

    ref_amp = proportional_ratio.ProportionalRatioReference(
        sub_ref, lambda_shape=0.0, amp_weight=1.0, shape_mode=shape_mode
    )
    ref_shape = proportional_ratio.ProportionalRatioReference(
        sub_ref, lambda_shape=1.0, amp_weight=0.0, shape_mode=shape_mode
    )

    def make_ref_obj(ref_obj):
        def fn(forward):
            terms, outside = [], 0
            for obs in ref_obj.measure(forward, pairs):
                terms.append(obs.residual.double().square().sum())
                outside += int(obs.outside.sum())
            val = math.fsum(float(t.detach()) for t in terms)
            return torch.stack(terms).sum(), dict(objective=val, outside=outside)
        return fn

    def pre_obj(forward):
        raw = registered.raw_residual(forward)
        if raw is None:
            raise ValueError('Pre-choice residual vanished during calibration')
        term = raw.double().square()
        return term, dict(raw_squared_error=float(term.detach()), signed_error=float(raw.detach()))

    # 1. Capture g_pre (sparse, layers 0..20) and g_shape (538 tensors, ~4.5 GB CPU float32)
    g_pre, pre_before, _, pre_diag = _vjp_capture(graph, history, pre_obj)
    g_shape, shape_before, _, shape_diag = _vjp_capture(graph, history, make_ref_obj(ref_shape))

    # Exact float64 norms & <g_shape, g_pre>
    norm_pre_sq = math.fsum(float(v.double().square().sum()) for v in g_pre.values())
    norm_shape_sq = math.fsum(float(v.double().square().sum()) for v in g_shape.values())
    inner_shape_pre = math.fsum(
        float((g_shape[n].double() * g_pre[n].double()).sum()) for n in g_pre if n in g_shape
    )

    # 2. Capture g_amp (and fold against g_shape and g_pre in float64)
    g_amp, amp_before, _, amp_diag = _vjp_capture(graph, history, make_ref_obj(ref_amp))
    norm_amp_sq = math.fsum(float(v.double().square().sum()) for v in g_amp.values())
    inner_amp_shape = math.fsum(
        float((g_amp[n].double() * g_shape[n].double()).sum()) for n in g_amp if n in g_shape
    )
    inner_amp_pre = math.fsum(
        float((g_amp[n].double() * g_pre[n].double()).sum()) for n in g_pre if n in g_amp
    )

    # Derive lambda_shape from (g_amp, g_shape) cone
    shape_cone = _cone_summary(norm_amp_sq, norm_shape_sq, inner_amp_shape)
    lam_shape = shape_cone['lambda_balanced'] if shape_cone['admissible'] else 0.0

    # Derive combined g_prop = g_amp + lam_shape * g_shape and its cone with g_pre
    norm_prop_sq = norm_amp_sq + 2.0 * lam_shape * inner_amp_shape + (lam_shape ** 2) * norm_shape_sq
    inner_prop_pre = inner_amp_pre + lam_shape * inner_shape_pre
    pre_cone = _cone_summary(norm_prop_sq, norm_pre_sq, inner_prop_pre)

    # 3. Fold read-only L_sig gradient (subspace-signal/2) against g_amp, g_shape, g_prop, g_pre without storing g_sig
    sig_norms: list[float] = []
    dot_sig_amp: list[float] = []
    dot_sig_shape: list[float] = []
    dot_sig_pre: list[float] = []

    def fold_sig(name, grad):
        g_s = grad.detach().cpu().double()
        sig_norms.append(float(g_s.square().sum()))
        if name in g_amp:
            dot_sig_amp.append(float((g_s * g_amp[name].double()).sum()))
        if name in g_shape:
            dot_sig_shape.append(float((g_s * g_shape[name].double()).sum()))
        if name in g_pre:
            dot_sig_pre.append(float((g_s * g_pre[name].double()).sum()))

    _, sig_before, _, _ = full_graph._derivative(graph, history, make_ref_obj(sub_ref), sink=fold_sig)
    norm_sig_sq = math.fsum(sig_norms)
    in_sig_amp = math.fsum(dot_sig_amp)
    in_sig_shape = math.fsum(dot_sig_shape)
    in_sig_pre = math.fsum(dot_sig_pre)
    in_sig_prop = in_sig_amp + lam_shape * in_sig_shape

    def _cos(dot_val, na_sq, nb_sq):
        d = math.sqrt(max(na_sq, 0.0) * max(nb_sq, 0.0))
        return (dot_val / d) if d > 0.0 else 0.0

    del g_amp, g_shape, g_pre
    gc.collect()

    admissible = bool(shape_cone['admissible'] and pre_cone['admissible'])
    return dict(
        format=prechoice.CALIBRATION_FORMAT,
        calibration_kind='proportional-ratio-gradient-calibration/1',
        shape_mode=shape_mode,
        event=int(registered.event),
        merge=int(registered.merge),
        prechoice_signed_error=float(pre_before['signed_error']),
        prechoice_raw_squared_error=float(pre_before['raw_squared_error']),
        l_amp_origin=float(amp_before['objective']),
        l_amp_outside=int(amp_before['outside']),
        l_shape_origin=float(shape_before['objective']),
        l_prop_origin=float(amp_before['objective']) + lam_shape * float(shape_before['objective']),
        readonly_l_sig_origin=float(sig_before['objective']),
        shape_cone=shape_cone,
        prechoice_cone=pre_cone,
        lambda_shape_balanced=lam_shape,
        lambda_balanced=pre_cone['lambda_balanced'],
        lambda_pre=pre_cone['lambda_balanced'],
        # Keys expected by prechoice_trace_objective.Objective.from_binding:
        g_trace_norm_sq=norm_prop_sq,
        g_pre_norm_sq=norm_pre_sq,
        gradient_inner_product=inner_prop_pre,
        gradient_cosine=pre_cone['cosine'],
        lambda_min=pre_cone['lambda_min'],
        lambda_max=pre_cone['lambda_max'],
        admissible=admissible,
        pairwise_cosines=dict(
            cos_amp_shape=_cos(inner_amp_shape, norm_amp_sq, norm_shape_sq),
            cos_amp_pre=_cos(inner_amp_pre, norm_amp_sq, norm_pre_sq),
            cos_shape_pre=_cos(inner_shape_pre, norm_shape_sq, norm_pre_sq),
            cos_prop_pre=pre_cone['cosine'],
            cos_amp_sig=_cos(in_sig_amp, norm_amp_sq, norm_sig_sq),
            cos_shape_sig=_cos(in_sig_shape, norm_shape_sq, norm_sig_sq),
            cos_prop_sig=_cos(in_sig_prop, norm_prop_sq, norm_sig_sq),
            cos_sig_pre=_cos(in_sig_pre, norm_sig_sq, norm_pre_sq),
        ),
        connected_tensors=dict(
            amp=sum(1 for r in amp_diag.values() if not r['gradient_was_none']),
            shape=sum(1 for r in shape_diag.values() if not r['gradient_was_none']),
            pre=sum(1 for r in pre_diag.values() if not r['gradient_was_none']),
            total=len(amp_diag),
        ),
    )


def run_calibration(run_dir: Path) -> None:
    run = baseline.run_path(run_dir)
    if (run / 'gradient-calibration.json').exists() or (run / 'loop').exists():
        raise ValueError(f'Calibration run directory already used: {run}')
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
    pre_site = (int(cal_spec['reference_position']), int(cal_spec['merge']))
    sub_cfg = declaration['subspace_signal_objective']
    shape_mode = str(declaration.get('proportional_ratio_objective', {}).get('shape_mode', 'mat70_only'))
    loaded = sub_exp.validate_artifact_binding(
        sub_cfg['artifact_metadata'],
        prechoice_site=pre_site,
        verify_hashes=True,
    )
    art_dir = prefix.checked(sub_cfg['artifact_metadata']).parent
    stock_aligned = (
        np.load(prefix.checked(sub_cfg['stock_ref_aligned_turns']), allow_pickle=False)
        if sub_cfg.get('stock_ref_aligned_turns') is not None else None
    )

    axis_src = baseline.ROOT / cal_spec['axis']['record']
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

    transition = declaration['loss_version_transition']
    validate_fn = sub_exp.admit_stock_loss_transition(
        app.continuation.validate,
        declaration['loss_identity'],
        transition['prior_loss_identity'],
    )
    validate_fn(candidate, initial, declaration['start_fresh'], declaration['loss_identity'])

    initial_capture = app.held.checked(baseline.ROOT, initial['capture'])
    cases_binding = initial_capture['cases']
    cases = app.held.checked(baseline.ROOT, cases_binding)
    tensors = app.held.checked(baseline.ROOT, original['tensors'])
    architecture = app.held.checked(baseline.ROOT, original['architecture'])
    _, specs = app.state_specs(tensors, architecture)

    sphere_chance = sub_exp.load_readonly_sphere_chance(declaration, app.held.checked, root=baseline.ROOT)
    # Use lambda_shape=1.0 placeholder during acquisition to collect full proportional diagnostics,
    # then measure exact g_amp, g_shape, g_pre, and g_sig independently in calibrate_four_way.
    hook = prop_driver.ProportionalTrainingHook(
        app,
        run,
        art_dir,
        lambda_shape=1.0,
        amp_weight=1.0,
        shape_mode=shape_mode,
        sphere_chance=sphere_chance,
        stock_ref_aligned_turns=stock_aligned,
        verify_hashes=False,
    )
    original_ref_doc = app.held.checked(baseline.ROOT, declaration['reference'])
    app.held.checked(baseline.ROOT, original_ref_doc['trace'], parse=False)
    ref_turns = np.load(baseline.ROOT / original_ref_doc['trace']['record'], mmap_mode='r', allow_pickle=False)
    reference, loss_identity = hook.make_reference(ref_turns, reference_sha256=declaration['reference']['sha256'])
    if json.loads(json.dumps(loss_identity.__dict__)) != declaration['loss_identity']:
        raise ValueError(f'Runtime loss_identity {loss_identity} differs from declaration')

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
            subspace_artifact_sha256=sub_cfg['artifact_metadata']['sha256'],
        ),
    )
    status = 'FAILED'
    fd = None
    try:
        with (run / 'owner.lock').open('a') as owner, ExitStack() as stack:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stack.enter_context(native_key_driver.connected(app, declaration))
            stack.enter_context(hook.connected())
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
                native, pairs, history, measured, raw, meas_binding, ended, maps = app.acquire(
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
                cal = calibrate_four_way(graph, history, reference._subspace, pairs, registered, shape_mode=shape_mode)
                del graph
                gc.collect()
                torch.cuda.empty_cache()

            # Verify exact STE-graph vs native parity for L_amp + 1.0 * L_shape == measured['objective']
            ste_unit = cal['l_amp_origin'] + cal['l_shape_origin']
            if (cal['l_amp_outside'] != measured['outside']
                    or not math.isclose(ste_unit, measured['objective'], rel_tol=1e-9, abs_tol=1e-15)):
                raise ValueError(
                    f"Calibration STE-graph origin ({ste_unit:.12e}, outside={cal['l_amp_outside']}) "
                    f"differs from fresh native measurement ({measured['objective']:.12e}, outside={measured['outside']})"
                )

            diag_path = run / 'loop/0/proportional-diagnostics.json'
            cal_record = dict(
                cal,
                measured_at=app.now(),
                source_measurement=meas_binding,
                model_identity=model_identity,
                loss_identity=declaration['loss_identity'],
                subspace_artifact=sub_cfg['artifact_metadata'],
                subspace_rho_at_prechoice=float(loaded['arrays']['rho'][pre_site[0], pre_site[1]]),
                proportional_diagnostics=baseline.binding(diag_path) if diag_path.is_file() else None,
                proportional_readonly=maps.summary if maps is not None else None,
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
                prechoice.Objective.from_binding(policy_binding, calibration_mode=False)

            pw = cal['pairwise_cosines']
            result_record = dict(
                prediction_vs_result=(
                    f"Stock generation 0 corroborated pre-choice event {cal['event']} (signed error "
                    f"{cal['prechoice_signed_error']:+.6f}); L_amp={cal['l_amp_origin']:.6f}, "
                    f"L_shape={cal['l_shape_origin']:.6f}, cos(g_amp, g_shape)={pw['cos_amp_shape']:+.6f}, "
                    f"lambda_shape={cal['lambda_shape_balanced']:.6e}, cos(g_prop, g_pre)={pw['cos_prop_pre']:+.6f}, "
                    f"lambda_pre={cal['lambda_balanced']:.6e}, cos(g_prop, g_sig)={pw['cos_prop_sig']:+.6f}, "
                    f"admissible={cal['admissible']}."
                ),
                failures_only=(
                    'None; read-only calibration installed no weights and verified dual-descent admissibility.'
                    if cal['admissible']
                    else 'Generation-0 gradients are not jointly descendable; no training policy emitted.'
                ),
                what_this_changes=(
                    'Supplies record-derived lambda_shape and lambda_prechoice bindings for Stage A '
                    'proportional-ratio/1 + pre-choice descent + carried-loss training.'
                    if cal['admissible']
                    else 'Blocks proportional-ratio/1 Stage A launch pending gradient analysis.'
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run_calibration(args.run)


if __name__ == '__main__':
    main()
