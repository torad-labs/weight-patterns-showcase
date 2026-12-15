"""Prepare, check, and launch the `proportional-ratio/1` + corroborated `L_pre` + `CarriedLedger` learner.

Non-invasively composes `proportional_ratio.py` and `proportional_ratio_driver.py` onto
`prechoice_trace_driver.py` and `records/development/2026-11-17-final-experiment/run.py`
without modifying any sealed Paper 1 file.

Zero magic constants: `lambda_shape` and `lambda_prechoice` are both read directly from the
SHA-256 bound generation-0 Stock `gradient-calibration.json` + `policy.json` produced by
`proportional_ratio_calibrate.py`.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import shlex
import sys
from unittest.mock import patch

import numpy as np

from pipeline.weight_edit import (
    carried_ledger,
    common_prefix_objective as prefix,
    final_experiment as baseline,
    native_key_driver,
    prechoice_trace_driver as pre_driver,
    prechoice_trace_experiment as pre_experiment,
    prechoice_trace_objective as pre_objective,
    proportional_ratio,
    proportional_ratio_driver as prop_driver,
    subspace_signal,
    subspace_trace_experiment as sub_exp,
)

MODE = 'final-experiment-proportional-ratio-prechoice-trace-carried-training'
MODULE = 'pipeline.weight_edit.proportional_ratio_experiment'
DISPLAY_VARIABLES = pre_experiment.DISPLAY_VARIABLES
USED_RUN_MARKERS = sub_exp.USED_RUN_MARKERS


def _proportional_config(
    artifact_meta_binding: dict,
    policy_binding: dict,
    *,
    prechoice_site: tuple[int, int],
    stock_ref_aligned_binding: dict | None = None,
    verify_hashes: bool = True,
) -> tuple[dict, dict, dict]:
    loaded = sub_exp.validate_artifact_binding(
        artifact_meta_binding, prechoice_site=prechoice_site, verify_hashes=verify_hashes
    )
    policy_doc = baseline.read(prefix.checked(policy_binding))
    cal_binding = policy_doc.get('calibration')
    if not isinstance(cal_binding, dict):
        raise ValueError('Proportional-ratio policy must bind a generation-0 calibration record')
    cal_doc = baseline.read(prefix.checked(cal_binding))
    if cal_doc.get('calibration_kind') != 'proportional-ratio-gradient-calibration/1':
        raise ValueError('Bound calibration record is not a proportional-ratio-gradient-calibration/1 record')
    if not cal_doc.get('admissible'):
        raise ValueError('Bound proportional-ratio calibration is not admissible')
    if cal_doc.get('subspace_artifact') != artifact_meta_binding:
        raise ValueError('Bound calibration subspace_artifact disagrees with artifact_metadata')

    lam_shape = float(cal_doc['lambda_shape_balanced'])
    shape_mode = str(cal_doc.get('shape_mode', 'mat70_only'))
    if not (lam_shape >= 0.0 and np.isfinite(lam_shape)):
        raise ValueError(f'Invalid calibrated lambda_shape: {lam_shape!r}')

    if stock_ref_aligned_binding is not None:
        prefix.checked(stock_ref_aligned_binding)
    sources = [
        baseline.binding(Path(mod.__file__))
        for mod in (
            subspace_signal,
            sub_exp.sub_driver,
            sub_exp,
            proportional_ratio,
            prop_driver,
            sys.modules[__name__],
        )
    ]
    meta = loaded['metadata']
    cfg = dict(
        format=proportional_ratio.FORMAT,
        loss_version=proportional_ratio.LOSS_VERSION,
        tolerance_policy=proportional_ratio.TOLERANCE_POLICY,
        shape_mode=shape_mode,
        lambda_shape=lam_shape,
        amp_weight=1.0,
        calibration=dict(cal_binding),
        artifact_metadata=dict(artifact_meta_binding),
        stock_ref_aligned_turns=dict(stock_ref_aligned_binding) if stock_ref_aligned_binding is not None else None,
        prompt_mask_len=int(meta['prompt_mask_len']),
        excluded_cells=[list(c) for c in meta['excluded_cells']],
        reference=dict(meta['reference']),
        sources=sources,
    )
    return cfg, loaded, cal_doc


def make_proportional_reference_loader(
    hook: prop_driver.ProportionalTrainingHook, held_checked, *, root: Path = baseline.ROOT
):
    """Build `app.load_reference` replacement verifying exact reference and `loss_identity` parity."""
    def prop_load_reference(decl: dict):
        original = held_checked(root, decl['reference'])
        held_checked(root, original['trace'], parse=False)
        expected_ref = hook.loaded['metadata']['reference']
        if (original['trace'].get('record') != expected_ref.get('record')
                or original['trace'].get('sha256') != expected_ref.get('sha256')):
            raise ValueError('Declaration reference trace differs from artifact coordinate reference')
        turns = np.load(root / original['trace']['record'], mmap_mode='r', allow_pickle=False)
        ref, identity = hook.make_reference(turns, reference_sha256=decl['reference']['sha256'])
        if asdict(identity) != decl['loss_identity']:
            raise ValueError(
                f'Runtime proportional loss_identity {asdict(identity)!r} disagrees with '
                f"declaration loss_identity {decl['loss_identity']!r}"
            )
        return ref, identity

    return prop_load_reference


def prepare(
    run: Path,
    prior: Path,
    review: Path,
    intent: dict,
    policy_path: Path,
    artifact_metadata_path: Path,
    *,
    stock_ref_aligned_path: Path | None = None,
    evaluate_after: Path | None = None,
    development_origin: Path | None = None,
    prior_carried_ledger: Path | None = None,
    engine_qualification: Path | None = None,
) -> dict:
    """Build a prospective declaration binding `proportional-ratio/1` + `L_pre` + `CarriedLedger`."""
    art_binding = baseline.binding(artifact_metadata_path)
    policy_binding = baseline.binding(policy_path)
    stock_binding = baseline.binding(stock_ref_aligned_path) if stock_ref_aligned_path is not None else None
    policy_spec = baseline.read(prefix.checked(policy_binding))
    pre_site = (int(policy_spec['reference_position']), int(policy_spec['merge']))
    prop_cfg, loaded, cal_doc = _proportional_config(
        art_binding,
        policy_binding,
        prechoice_site=pre_site,
        stock_ref_aligned_binding=stock_binding,
        verify_hashes=True,
    )

    declaration = pre_experiment.prepare(
        run,
        prior,
        review,
        intent,
        policy_path,
        evaluate_after=evaluate_after,
        development_origin=development_origin,
        prior_carried_ledger=prior_carried_ledger,
        engine_qualification=engine_qualification,
    )

    prior_loss_identity = dict(declaration['loss_identity'])
    new_loss_identity = dict(
        loss_version=proportional_ratio.LOSS_VERSION,
        reference_sha256=declaration['reference']['sha256'],
        tolerance_sha256=art_binding['sha256'],
        tolerance_policy=proportional_ratio.TOLERANCE_POLICY,
    )
    declaration['loss_identity'] = new_loss_identity
    if prior_loss_identity != new_loss_identity:
        if declaration.get('group_development_origin') is None:
            raise ValueError(
                'loss_version_transition into proportional-ratio-v1 requires a pristine group_development_origin'
            )
        declaration['loss_version_transition'] = dict(
            from_loss_version=prior_loss_identity['loss_version'],
            to_loss_version=new_loss_identity['loss_version'],
            prior_loss_identity=prior_loss_identity,
            reason=(
                'Prospective transition from pristine stock single-original-vector-chance/1 '
                'to proportional-ratio-v1 (log-RMS Reference floor + mat70_only depth proportionality lock).'
            ),
        )

    declaration.update(
        operation=MODE,
        proportional_ratio_objective=prop_cfg,
        description=(
            'Proportionality Ratio Depth Loss (proportional-ratio/1: L_amp + lambda_shape * L_shape) '
            'with corroborated pre-choice descent pullback, carried-loss ledger, and read-only regional L_O watchdog.'
        ),
    )
    for container, field in ((declaration, 'implementation'), (declaration['observability'], 'sources')):
        container[field] = list({r['record']: r for r in [*container[field], *prop_cfg['sources']]}.values())

    obs = declaration['observability']
    obs['entrypoint'] = baseline.binding(Path(__file__))['record']
    obs['context_fields'] = list(dict.fromkeys([*obs.get('context_fields', []), 'subspace_artifact_sha256']))
    obs['additional_metrics'] = list(
        dict.fromkeys([
            *obs.get('additional_metrics', []),
            *proportional_ratio.METRICS.values(),
            *subspace_signal.METRICS.values(),
        ])
    )

    study_root = baseline.RUNS.parent
    extra_inputs = [art_binding, prop_cfg['calibration']] + ([stock_binding] if stock_binding is not None else [])
    declared_extra = [
        r['record']
        for r in extra_inputs
        if (baseline.ROOT / r['record']).is_relative_to(baseline.RUNS)
        or (baseline.ROOT / r['record']).is_relative_to(study_root / 'inputs')
    ]
    declaration['inputs'] = sorted(set(declaration['inputs']) | set(declared_extra))

    declaration['parameters']['proportional_lambda_shape'] = dict(
        value=float(cal_doc['lambda_shape_balanced']),
        measured_from=prop_cfg['calibration']['record'],
        derivation=(
            'Generation-0 stock balanced bisector ||g_amp||_2 / ||g_shape||_2 verified inside the '
            'strictly positive dual-descent cone (cos(g_amp, g_shape) > 0).'
        ),
        scales_with='Model layer count, reference RMS floor, and generation-0 gradient norms.',
    )
    declaration['parameters']['proportional_shape_mode'] = dict(
        value=prop_cfg['shape_mode'],
        measured_from=prop_cfg['calibration']['record'],
        derivation='Couples the 69 attn/ffn depth transitions (0a->0f->...->34f) without pe_out bypass contamination while keeping all 105 merges connected in L_amp.',
        scales_with='Model layer count (2*L - 1 weight-matrix depth transitions).',
    )
    declaration['commands'] = [
        shlex.join(['env', f"PYTHONPATH={baseline.ENV['PYTHONPATH']}", *baseline.RUNTIME, '-m', MODULE, 'run', str(run)])
    ]
    return declaration


def check(run: Path, declaration: dict, *, verify_artifact_hashes: bool = True) -> dict:
    """Validate a `proportional-ratio/1` declaration and all upstream invariants."""
    if declaration.get('operation') != MODE:
        raise ValueError(f'Run declaration does not bind {MODE}')
    recorded = declaration.get('proportional_ratio_objective')
    if not isinstance(recorded, dict):
        raise ValueError('Missing proportional_ratio_objective binding')
    pre_cfg = declaration.get('prechoice_trace_objective')
    if not isinstance(pre_cfg, dict):
        raise ValueError('Missing prechoice_trace_objective binding')
    pre_site = (int(pre_cfg['reference_position']), int(pre_cfg['merge']))

    expected, _, _ = _proportional_config(
        recorded['artifact_metadata'],
        pre_cfg['policy'],
        prechoice_site=pre_site,
        stock_ref_aligned_binding=recorded.get('stock_ref_aligned_turns'),
        verify_hashes=verify_artifact_hashes,
    )
    if recorded != expected:
        raise ValueError('Changed proportional_ratio_objective artifact, calibration, or source bindings')

    expected_loss_id = dict(
        loss_version=proportional_ratio.LOSS_VERSION,
        reference_sha256=declaration['reference']['sha256'],
        tolerance_sha256=recorded['artifact_metadata']['sha256'],
        tolerance_policy=proportional_ratio.TOLERANCE_POLICY,
    )
    if declaration.get('loss_identity') != expected_loss_id:
        raise ValueError('Declaration loss_identity disagrees with bound proportional-ratio/1 config')

    impl_map = {row['record']: row for row in declaration.get('implementation', ())}
    for row in recorded['sources']:
        if impl_map.get(row['record']) != row:
            raise ValueError(f"Declaration implementation omits or disagrees on {row['record']}")

    upstream_decl = dict(declaration, operation=pre_experiment.MODE)
    transition = declaration.get('loss_version_transition')
    if transition is not None:
        if declaration.get('group_development_origin') is None:
            raise ValueError('loss_version_transition requires group_development_origin (pristine stock origin)')
        prior_id = transition.get('prior_loss_identity')
        if (not isinstance(prior_id, dict)
                or transition.get('from_loss_version') != prior_id.get('loss_version')
                or transition.get('to_loss_version') != expected_loss_id['loss_version']):
            raise ValueError('loss_version_transition endpoints disagree with loss_identity')
        upstream_decl['loss_identity'] = prior_id

    preflight = pre_experiment.check(run, upstream_decl)
    return dict(preflight, proportional_ratio_objective=recorded)


def execute(run: Path) -> None:
    """Launch a verified `proportional-ratio/1` + `L_pre` + `CarriedLedger` run."""
    run = baseline.run_path(run)
    declaration = baseline.read(run / 'declaration.json')
    summary = check(run, declaration, verify_artifact_hashes=True)
    sub_exp._assert_unused_and_ready(run, summary)

    pre_cfg = declaration['prechoice_trace_objective']
    prop_cfg = declaration['proportional_ratio_objective']
    objective = pre_objective.Objective.from_binding(pre_cfg['policy'])
    initial_ledger = None
    if pre_cfg.get('prior_carried_ledger'):
        initial_ledger = carried_ledger.CarriedLedger.from_dict(
            baseline.read(prefix.checked(pre_cfg['prior_carried_ledger']))['ledger']
        )

    art_dir = prefix.checked(prop_cfg['artifact_metadata']).parent
    stock_aligned = (
        np.load(prefix.checked(prop_cfg['stock_ref_aligned_turns']), allow_pickle=False)
        if prop_cfg.get('stock_ref_aligned_turns') is not None else None
    )

    app = baseline.controller(baseline.MEASURED)
    sphere_chance = sub_exp.load_readonly_sphere_chance(declaration, app.held.checked, root=baseline.ROOT)
    recorder = app.Recorder

    def recording(path, attributes):
        return recorder(
            path,
            dict(
                attributes,
                entrypoint=declaration['observability']['entrypoint'],
                prechoice_objective_sha256=pre_cfg['policy']['sha256'],
                subspace_artifact_sha256=prop_cfg['artifact_metadata']['sha256'],
            ),
        )

    hook = prop_driver.ProportionalTrainingHook(
        app,
        run,
        art_dir,
        lambda_shape=float(prop_cfg['lambda_shape']),
        amp_weight=float(prop_cfg.get('amp_weight', 1.0)),
        shape_mode=str(prop_cfg.get('shape_mode', 'mat70_only')),
        sphere_chance=sphere_chance,
        stock_ref_aligned_turns=stock_aligned,
        verify_hashes=False,
    )
    prop_load_reference = make_proportional_reference_loader(hook, app.held.checked, root=baseline.ROOT)

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, 'argv', [str(__file__), str(run)]))
        stack.enter_context(patch.object(app, 'Recorder', recording))
        stack.enter_context(patch.object(app, 'load_reference', prop_load_reference))
        if declaration.get('loss_version_transition') is not None:
            transition = declaration['loss_version_transition']
            wrapped_validate = sub_exp.admit_stock_loss_transition(
                app.continuation.validate,
                declaration['loss_identity'],
                transition['prior_loss_identity'],
            )
            stack.enter_context(patch.object(app.continuation, 'validate', wrapped_validate))
        stack.enter_context(native_key_driver.connected(app, declaration))
        training = pre_driver.Training(
            app,
            run,
            pre_cfg,
            objective,
            declaration.get('prechoice_evaluation_boundary'),
            ledger=initial_ledger,
        )
        # Order matters: `hook.connected()` wraps `residuals` inside/outside cleanly.
        # Put `hook.connected()` INSIDE `training.connected()` for `residuals` so `training.requested`
        # wraps `hook.residuals_without_cell_selection` (suppressing cell-373 indexing in `run.residuals`),
        # and `acquire` in `training.fresh` calls `hook.acquire_with_proportional` (producing proportional LossMaps
        # BEFORE `training.fresh` appends pre-choice & carried ledger!).
        # Wait: in `subspace_trace_experiment.py`, `training.connected()` enters BEFORE `hook.connected()`,
        # so `hook.acquire_with_proportional` wraps `training.fresh` (so `hook` sees combined_carried!),
        # and `hook.residuals_without_cell_selection` wraps `training.requested` (which forwards `selected_moments=None`
        # right into `run.residuals`!). That order works cleanly for BOTH `acquire` AND `residuals`!
        stack.enter_context(training.connected())
        stack.enter_context(hook.connected())
        if declaration.get('prechoice_evaluation_boundary'):
            stack.enter_context(training.evaluation(declaration['prechoice_evaluation_boundary']))
        if declaration.get('retired_input_admission'):
            from pipeline.weight_edit import retired_admission
            retired_admission.bind(app, declaration)
        if declaration.get('engine_qualification'):
            orig_load_inputs = app.load_inputs

            def qualified_load_inputs(decl):
                inputs, original, reading = orig_load_inputs(decl)
                live_engine = app.held.generation_engine.Generation()
                reading = pre_driver.verify_engine(live_engine.record, reading, decl)
                return inputs, original, reading

            stack.enter_context(patch.object(app, 'load_inputs', qualified_load_inputs))
        app.main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='action', required=True)
    prep = cmd.add_parser('prepare')
    prep.add_argument('run', type=Path)
    prep.add_argument('--from-run', type=Path, required=True)
    prep.add_argument('--review', type=Path, required=True)
    prep.add_argument('--intent', type=Path, required=True)
    prep.add_argument('--prechoice-objective', type=Path, required=True)
    prep.add_argument('--subspace-artifact', type=Path, required=True)
    prep.add_argument('--stock-ref-aligned', type=Path)
    prep.add_argument('--evaluate-after', type=Path)
    prep.add_argument('--development-origin', type=Path)
    prep.add_argument('--prior-carried-ledger', type=Path)
    prep.add_argument('--engine-qualification', type=Path)
    prep.add_argument('--write', action='store_true')

    verify = cmd.add_parser('check')
    verify.add_argument('run', type=Path)
    verify.add_argument('--declaration', type=Path)

    cmd.add_parser('run').add_argument('run', type=Path)
    args = parser.parse_args()
    run = baseline.run_path(args.run)

    if args.action == 'prepare':
        dec = prepare(
            run,
            baseline.run_path(args.from_run),
            args.review,
            baseline.read(args.intent),
            args.prechoice_objective,
            args.subspace_artifact,
            stock_ref_aligned_path=args.stock_ref_aligned,
            evaluate_after=args.evaluate_after,
            development_origin=args.development_origin,
            prior_carried_ledger=args.prior_carried_ledger,
            engine_qualification=args.engine_qualification,
        )
        if not args.write:
            print(json.dumps(dec, indent=2, allow_nan=False))
            return
        check(run, dec)
        encoded = json.dumps(dec, indent=2, allow_nan=False) + '\n'
        run.mkdir()
        with (run / 'declaration.json').open('x') as handle:
            handle.write(encoded)
        print(run / 'declaration.json')
        return

    declaration = baseline.read(getattr(args, 'declaration', None) or run / 'declaration.json')
    summary = check(run, declaration)
    if args.action == 'check':
        print(json.dumps(summary, indent=2))
        return
    try:
        sub_exp._assert_unused_and_ready(run, summary)
    except ValueError as exc:
        parser.error(str(exc))
    os.chdir(baseline.ROOT)
    env = {k: v for k, v in os.environ.items() if k not in DISPLAY_VARIABLES} | baseline.ENV
    env['MPLBACKEND'] = 'Agg'
    # 3-arg direct-script execve so wp_training.declared_script matches live during storage.check_publication
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), str(run)], env)


if __name__ == '__main__':
    if len(sys.argv) == 2 and Path(sys.argv[1]).is_absolute():
        execute(Path(sys.argv[1]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'run-direct':
        execute(Path(sys.argv[2]))
    else:
        main()
