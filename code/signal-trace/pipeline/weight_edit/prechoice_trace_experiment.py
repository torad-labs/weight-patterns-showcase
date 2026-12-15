"""Prepare, check, and launch the whole-trace + pre-choice descent + carried-loss learner."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from pipeline.weight_edit import (
    carried_ledger,
    common_prefix_driver as prefix_driver,
    common_prefix_objective as prefix,
    final_experiment as baseline,
    native_key_experiment as native,
    prechoice_trace_driver as driver,
    prechoice_trace_objective as objective,
)

MODE = 'final-experiment-prechoice-trace-carried-training'
MODULE = 'pipeline.weight_edit.prechoice_trace_experiment'
DISPLAY_VARIABLES = ('DISPLAY', 'WAYLAND_DISPLAY', 'XAUTHORITY')
RUNTIME_HELPER_RECORDS = (
    'code/signal-trace/pipeline/research_guard/recorded_losses.py',
    'code/signal-trace/pipeline/weight_edit/host_pages.py',
    'code/signal-trace/pipeline/weight_edit/group_development_origin.py',
    'code/signal-trace/pipeline/weight_edit/joint_stock_lineage.py',
    'code/signal-trace/pipeline/weight_edit/validation_stopping.py',
)


def _build_configuration(policy_binding, *, prior_carried_ledger=None):
    spec, target_data, _, calibration, inputs = objective.specification(policy_binding, require_calibration=True)
    core_sources = [
        baseline.binding(Path(m.__file__))
        for m in (driver, objective, carried_ledger, prefix_driver, prefix)
    ]
    helper_sources = [baseline.binding(baseline.ROOT / record) for record in RUNTIME_HELPER_RECORDS]
    all_sources = list(
        {
            row['record']: row
            for row in [
                baseline.binding(Path(__file__)),
                *core_sources,
                spec['matcher']['program'],
                *helper_sources,
            ]
        }.values()
    )
    if prior_carried_ledger is not None:
        prior_doc = baseline.read(prefix.checked(prior_carried_ledger))
        ledger_obj = carried_ledger.CarriedLedger.from_dict(prior_doc.get('ledger'))
        if ledger_obj.last_generation is None:
            raise ValueError('Prior carried ledger must record at least one completed generation')
        inputs = list({r['record']: r for r in [*inputs, prior_carried_ledger]}.values())
    config = dict(
        policy=policy_binding,
        driver=core_sources[0],
        sources=all_sources,
        inputs=inputs,
        member=spec['member'],
        reference_position=spec['reference_position'],
        merge=spec['merge'],
        target_projection=target_data['absolute_turn_projection'],
        lambda_pre=calibration['lambda_pre'],
        calibration=spec['calibration'],
        prior_carried_ledger=prior_carried_ledger,
    )
    return spec, target_data, config


def configuration(policy_binding, *, prior_carried_ledger=None):
    _, _, config = _build_configuration(policy_binding, prior_carried_ledger=prior_carried_ledger)
    return config


def prepare(
    run,
    prior,
    review,
    intent,
    policy_path,
    *,
    evaluate_after=None,
    development_origin=None,
    prior_carried_ledger=None,
    engine_qualification=None,
):
    declaration = native.prepare(
        run,
        prior,
        review,
        intent,
        development_origin=development_origin,
        refresh_implementation=True,
    )
    if development_origin is None and prior_carried_ledger is None:
        prior_decl_path = prior / 'declaration.json'
        if prior_decl_path.is_file() and baseline.read(prior_decl_path).get('operation') == MODE:
            inherited = prior / 'loop' / str(declaration['resume_predecessor_generation']) / 'carried-ledger.json'
            if not inherited.is_file():
                raise ValueError(
                    f'Continuing a {MODE} run requires its prior carried ledger at {inherited}'
                )
            prior_carried_ledger = inherited

    policy_binding = baseline.binding(policy_path)
    ledger_binding = baseline.binding(prior_carried_ledger) if prior_carried_ledger is not None else None
    spec, target_data, config = _build_configuration(policy_binding, prior_carried_ledger=ledger_binding)
    if declaration['functional_loop']['training_members'] != [config['member']]:
        raise ValueError(
            f"Pre-choice member {config['member']!r} differs from declared training_members "
            f"{declaration['functional_loop']['training_members']!r}"
        )
    if ledger_binding is not None:
        prior_doc = baseline.read(prefix.checked(ledger_binding))
        if prior_doc.get('measurement') != declaration['start_fresh']:
            raise ValueError('Prior carried ledger measurement differs from start_fresh checkpoint measurement')
    declaration.update(
        operation=MODE,
        prechoice_trace_objective=config,
        description='Whole-trace reference learner with corroborated pre-choice descent pullback and carried-loss ledger.',
    )
    for container, field in ((declaration, 'implementation'), (declaration['observability'], 'sources')):
        container[field] = list({r['record']: r for r in [*container[field], *config['sources']]}.values())
    obs = declaration['observability']
    obs['entrypoint'] = config['driver']['record']
    obs['context_fields'] = list(dict.fromkeys([*obs.get('context_fields', []), 'prechoice_objective_sha256']))
    obs['additional_metrics'] = list(
        dict.fromkeys(
            [
                *obs.get('additional_metrics', []),
                *objective.METRICS.values(),
                *objective.OPTIONAL_METRICS.values(),
                objective.COMBINED_DIFF_METRIC,
                objective.COMBINED_CARRIED_METRIC,
            ]
        )
    )
    study_root = baseline.RUNS.parent
    declared_inputs = [
        r['record']
        for r in config['inputs']
        if (baseline.ROOT / r['record']).is_relative_to(baseline.RUNS)
        or (baseline.ROOT / r['record']).is_relative_to(study_root / 'inputs')
    ]
    declaration['inputs'] = sorted(set(declaration['inputs']) | set(declared_inputs))

    witness_count = target_data.get('witness_count', len(target_data.get('witnesses', ())))
    family_count = target_data.get('family_count', len(target_data.get('family_means', ())))
    declaration['parameters']['prechoice_target'] = dict(
        value=config['target_projection'],
        measured_from=spec['target']['record'],
        derivation=(
            f'Equal-family mean projection along the frozen FFN20 unit axis across '
            f'{witness_count} phase-confirmed correct witnesses in {family_count} energy families.'
        ),
        scales_with='Normalized merge-61 turn geometry and witness family inventory on the base model.',
    )
    declaration['parameters']['lambda_prechoice'] = dict(
        value=config['lambda_pre'],
        measured_from=spec['calibration']['record'],
        derivation='Balanced bisector ||g_trace||_2 / ||g_pre||_2 verified inside the generation-0 strict dual-descent cone (lambda_min, lambda_max).',
        scales_with='Ratio of exact 538-tensor L2 gradient norms of L_trace and raw s_pre^2 at generation 0.',
    )
    declaration['parameters']['carried_cell_charge'] = dict(
        value='ell_c(last_seen(c)) for unmatched cells',
        measured_from='records/development/2026-11-22-joint-loss-recheck/recheck.py',
        derivation='Each registered cell absent at generation s retains its most recent measured weighted squared loss in L_carried; found cells use their fresh measured loss.',
        scales_with='Declared cell support mass and last observed squared residual of unmatched operations.',
    )

    if evaluate_after is not None:
        boundary = prefix_driver.evaluation_boundary(baseline.binding(evaluate_after), declaration['loss_identity'])
        declaration['prechoice_evaluation_boundary'] = boundary
        source = boundary['derivation_source']
        for container, field in ((declaration, 'implementation'), (declaration['observability'], 'sources')):
            container[field] = list({r['record']: r for r in [*container[field], source]}.values())
        boundary_inputs = [
            r['record']
            for r in [boundary['calibration'], *boundary['measurements']]
            if (baseline.ROOT / r['record']).is_relative_to(baseline.RUNS)
            or (baseline.ROOT / r['record']).is_relative_to(study_root / 'inputs')
        ]
        declaration['inputs'] = sorted(set(declaration['inputs']) | set(boundary_inputs))
        declaration['parameters']['evaluation_interval'] = dict(
            value=boundary['completed_updates'],
            measured_from=boundary['calibration']['record'],
            derivation='One more update than the longest dry spell ending at a new low in the bound fitted trajectory.',
            scales_with='Recovered drawdowns of the bound historical ordinary objective.',
        )
        declaration['stopping'] = (
            'Exit cleanly after the measured evaluation interval (or manual stop / terminal condition), '
            'retaining final weights, remainders, and carried-ledger history.'
        )

    if engine_qualification is not None:
        qual_binding = baseline.binding(engine_qualification)
        qual_doc = baseline.read(prefix.checked(qual_binding))
        if qual_doc.get('format') != driver.QUALIFICATION_FORMAT:
            raise ValueError(f'Expected a {driver.QUALIFICATION_FORMAT} engine qualification record')
        if qual_doc.get('base_reading') != declaration.get('native_reading'):
            raise ValueError('Engine qualification base_reading differs from declaration native_reading')
        declaration['engine_qualification'] = qual_binding

    declaration['commands'] = [
        shlex.join(['env', f"PYTHONPATH={baseline.ENV['PYTHONPATH']}", *baseline.RUNTIME, '-m', MODULE, 'run', str(run)])
    ]
    return declaration


def check(run, declaration):
    if declaration.get('operation') != MODE:
        raise ValueError('Run declaration does not bind the prechoice-trace carried-loss learner')
    recorded = declaration.get('prechoice_trace_objective')
    if not isinstance(recorded, dict):
        raise ValueError('Missing prechoice_trace_objective binding')
    expected = configuration(recorded['policy'], prior_carried_ledger=recorded.get('prior_carried_ledger'))
    if recorded != expected:
        raise ValueError('Changed prechoice_trace_objective policy, calibration, or source bindings')
    if declaration['functional_loop']['training_members'] != [recorded['member']]:
        raise ValueError(
            f"Pre-choice member {recorded['member']!r} differs from declared training_members "
            f"{declaration['functional_loop']['training_members']!r}"
        )
    parent_run = (baseline.ROOT / declaration['resume_checkpoint']['record']).parent
    parent_decl_path = parent_run / 'declaration.json'
    if (parent_decl_path.is_file() and baseline.read(parent_decl_path).get('operation') == MODE
            and not recorded.get('prior_carried_ledger')):
        raise ValueError(f'Continuation of a {MODE} run must bind prior_carried_ledger')
    if recorded.get('prior_carried_ledger') is not None:
        prior_doc = baseline.read(prefix.checked(recorded['prior_carried_ledger']))
        if prior_doc.get('measurement') != declaration['start_fresh']:
            raise ValueError('Prior carried ledger measurement differs from start_fresh checkpoint measurement')
    impl_map = {row['record']: row for row in declaration.get('implementation', ())}
    for row in recorded['sources']:
        if impl_map.get(row['record']) != row:
            raise ValueError(f"Declaration implementation omits or disagrees on {row['record']}")
    boundary = declaration.get('prechoice_evaluation_boundary')
    if boundary is not None:
        expected_boundary = prefix_driver.evaluation_boundary(boundary['calibration'], declaration['loss_identity'])
        if boundary != expected_boundary:
            raise ValueError('Changed prechoice evaluation boundary calibration')
    if declaration.get('engine_qualification') is not None:
        qual_doc = baseline.read(prefix.checked(declaration['engine_qualification']))
        if (qual_doc.get('format') != driver.QUALIFICATION_FORMAT
                or qual_doc.get('base_reading') != declaration.get('native_reading')
                or not qual_doc.get('bitwise_parity_reference', {}).get('bitwise_equal')):
            raise ValueError('Invalid or changed engine_qualification binding')
    preflight = native.check(run, {**declaration, 'operation': native.MODE})
    objective.Objective.from_binding(recorded['policy'])
    return dict(preflight, prechoice_trace_objective=recorded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='action', required=True)
    prep = cmd.add_parser('prepare')
    prep.add_argument('run', type=Path)
    prep.add_argument('--from-run', type=Path, required=True)
    prep.add_argument('--review', type=Path, required=True)
    prep.add_argument('--intent', type=Path, required=True)
    prep.add_argument('--prechoice-objective', type=Path, required=True)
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
    if any(
        (run / name).exists()
        for name in ('working-state.json', 'progress.jsonl', 'loop', 'launcher-exit.json', 'observability', 'owner.lock')
    ):
        parser.error('A used run directory requires a new continuation declaration.')
    if not summary['storage_ready']:
        parser.error(
            f"Pre-choice trace continuation needs {summary['storage_needed_bytes']} bytes; "
            f"{summary['storage_available_bytes']} available."
        )
    os.chdir(baseline.ROOT)
    entry = baseline.ROOT / declaration['prechoice_trace_objective']['driver']['record']
    env = {k: v for k, v in os.environ.items() if k not in DISPLAY_VARIABLES} | baseline.ENV
    env['MPLBACKEND'] = 'Agg'
    os.execve(sys.executable, [sys.executable, str(entry), str(run)], env)


if __name__ == '__main__':
    main()
