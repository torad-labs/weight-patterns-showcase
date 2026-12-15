"""Prepare, check, and launch the `subspace-signal/2` + corroborated `L_pre` + `CarriedLedger` learner.

Non-invasively composes `subspace_signal.py` and `subspace_trace_driver.py` onto
`prechoice_trace_driver.py` and `records/development/2026-11-17-final-experiment/run.py`
without modifying any file used by live spherical `cont5`.

Scope note (Stage A pristine-stock origin):
  Currently supports prospective Stage A runs starting from pristine stock
  (`group_development_origin` with `loss_version_transition` from
  `single-original-vector-chance/1` -> `subspace-signal-v2`). Continuing an already-running
  `subspace-signal-v2` checkpoint (Stage B continuation) requires explicit continuation
  plumbing in `final_experiment` / `prechoice_evaluation_boundary` and is explicitly guarded
  until wired.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from functools import wraps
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
    subspace_signal,
    subspace_trace_driver as sub_driver,
)

MODE = 'final-experiment-subspace-prechoice-trace-carried-training'
MODULE = 'pipeline.weight_edit.subspace_trace_experiment'
DISPLAY_VARIABLES = pre_experiment.DISPLAY_VARIABLES
USED_RUN_MARKERS = ('working-state.json', 'progress.jsonl', 'loop', 'launcher-exit.json', 'observability', 'owner.lock')


def validate_artifact_binding(
    artifact_meta_binding: dict,
    *,
    prechoice_site: tuple[int, int] | None = None,
    verify_hashes: bool = True,
) -> dict:
    """Verify SHA-256 bound `subspace-signal/2` artifact and `(312, 61)` exclusion invariant."""
    meta_path = prefix.checked(artifact_meta_binding)
    art_dir = meta_path.parent
    loaded = subspace_signal.load_artifact(art_dir, verify_hashes=verify_hashes)
    meta = loaded['metadata']
    if meta.get('format') != subspace_signal.FORMAT:
        raise ValueError(f"Expected {subspace_signal.FORMAT} artifact, got {meta.get('format')!r}")
    if meta.get('loss_version') != subspace_signal.LOSS_VERSION:
        raise ValueError(f"Expected loss_version {subspace_signal.LOSS_VERSION}, got {meta.get('loss_version')!r}")
    if prechoice_site is not None:
        ref_i, merge_m = prechoice_site
        rho_val = float(loaded['arrays']['rho'][ref_i, merge_m])
        if rho_val != 0.0:
            raise ValueError(
                f'Subspace artifact must exclude bound pre-choice site {(ref_i, merge_m)} '
                f'(expected rho=0.0, got {rho_val})'
            )
    return loaded


def _subspace_config(
    artifact_meta_binding: dict,
    *,
    prechoice_site: tuple[int, int],
    stock_ref_aligned_binding: dict | None = None,
    verify_hashes: bool = True,
) -> tuple[dict, dict]:
    loaded = validate_artifact_binding(artifact_meta_binding, prechoice_site=prechoice_site, verify_hashes=verify_hashes)
    meta = loaded['metadata']
    sources = [
        baseline.binding(Path(mod.__file__))
        for mod in (subspace_signal, sub_driver, sys.modules[__name__])
    ]
    if stock_ref_aligned_binding is not None:
        prefix.checked(stock_ref_aligned_binding)
    cfg = dict(
        format=subspace_signal.FORMAT,
        loss_version=meta['loss_version'],
        tolerance_policy=meta['tolerance_policy'],
        artifact_metadata=dict(artifact_meta_binding),
        stock_ref_aligned_turns=dict(stock_ref_aligned_binding) if stock_ref_aligned_binding is not None else None,
        prompt_mask_len=int(meta['prompt_mask_len']),
        excluded_cells=[list(c) for c in meta['excluded_cells']],
        reference=dict(meta['reference']),
        sources=sources,
    )
    return cfg, loaded


def load_readonly_sphere_chance(declaration: dict, held_checked, *, root: Path = baseline.ROOT) -> np.ndarray | None:
    """Load read-only spherical `chance.npy` from either binary `.npy` or JSON tolerance bindings.

    Mirrors `records/development/2026-11-17-final-experiment/run.py:99-118`, handling both
    `retained-original-chance` direct `.npy` bindings (with `shape`/`dtype` keys) and
    `final-experiment-tolerance/1` JSON tolerance records (resolving Reviewer Blocker 1).
    """
    tol_binding = declaration.get('tolerance')
    if tol_binding is None:
        return None
    record = str(tol_binding.get('record', ''))
    if declaration.get('tolerance_policy') == 'retained-original-chance' or record.endswith('.npy'):
        held_checked(root, tol_binding, parse=False)
        return np.load(root / record, allow_pickle=False)
    tol_doc = held_checked(root, tol_binding)
    chance_binding = tol_doc.get('chance')
    if chance_binding is None:
        return None
    held_checked(root, chance_binding, parse=False)
    return np.load(root / chance_binding['record'], allow_pickle=False)


def make_subspace_reference_loader(hook: sub_driver.SubspaceTrainingHook, held_checked, *, root: Path = baseline.ROOT):
    """Build `app.load_reference` replacement verifying exact coordinate-reference and `loss_identity` parity."""
    def subspace_load_reference(decl: dict):
        original = held_checked(root, decl['reference'])
        held_checked(root, original['trace'], parse=False)
        expected_ref = hook.loaded['metadata']['reference']
        if (original['trace'].get('record') != expected_ref.get('record')
                or original['trace'].get('sha256') != expected_ref.get('sha256')):
            raise ValueError(
                'Declaration reference trace differs from subspace-signal/2 artifact coordinate reference: '
                f"{original['trace']!r} vs {expected_ref!r}"
            )
        turns = np.load(root / original['trace']['record'], mmap_mode='r', allow_pickle=False)
        ref, identity = hook.make_reference(turns, reference_sha256=decl['reference']['sha256'])
        if asdict(identity) != decl['loss_identity']:
            raise ValueError(
                f'Runtime subspace loss_identity {asdict(identity)!r} disagrees with '
                f"declaration loss_identity {decl['loss_identity']!r}"
            )
        return ref, identity

    return subspace_load_reference


def admit_stock_loss_transition(orig_validate, expected_new_identity: dict, expected_prior_identity: dict):
    """Wrap `continuation.validate` to admit ONLY a pristine iteration-0 stock-origin transition."""
    @wraps(orig_validate)
    def validated(candidate, initial, expected_start, expected_loss_identity=None):
        if expected_loss_identity is not None:
            if expected_loss_identity != expected_new_identity:
                raise ValueError('Unexpected target loss_identity during stock-origin transition')
            if candidate.get('loss_identity') != expected_prior_identity:
                raise ValueError('Stock-origin candidate loss_identity differs from declared prior_loss_identity')
            if candidate.get('iteration') != 0:
                raise ValueError(
                    f"Stock-origin loss_version_transition requires iteration 0 candidate (got {candidate.get('iteration')!r})"
                )
            return orig_validate(
                candidate,
                initial,
                expected_start,
                expected_loss_identity=expected_prior_identity,
            )
        return orig_validate(candidate, initial, expected_start, expected_loss_identity=None)

    return validated


def _assert_unused_and_ready(run: Path, summary: dict) -> None:
    if any((run / name).exists() for name in USED_RUN_MARKERS):
        raise ValueError(f'A used run directory ({run}) requires a new continuation declaration.')
    if not summary.get('storage_ready'):
        raise ValueError(
            f"Subspace trace run needs {summary.get('storage_needed_bytes')} bytes; "
            f"{summary.get('storage_available_bytes')} available."
        )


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
    """Build a prospective declaration binding `subspace-signal/2` + `L_pre` + `CarriedLedger`.

    Supports both pristine-stock Stage A (`development_origin` with `loss_version_transition`)
    and same-artifact open-ended continuation from a completed `subspace-signal/2` run
    (requiring matching artifact/loss_identity and binding the predecessor's `carried-ledger.json`).
    """
    prior_decl_path = prior / 'declaration.json'
    prior_decl = baseline.read(prior_decl_path) if prior_decl_path.is_file() else {}
    continuing_subspace = (development_origin is None and prior_decl.get('operation') == MODE)
    if continuing_subspace:
        if evaluate_after is not None:
            raise ValueError(
                'Subspace continuation is open-ended; do not pass historical spherical --evaluate-after'
            )
        if prior_carried_ledger is None:
            prior_state = baseline.read(prior / 'final-state.json')
            inherited = prior / 'loop' / str(prior_state['iteration']) / 'carried-ledger.json'
            if not inherited.is_file():
                raise ValueError(f'Continuing a {MODE} run requires its prior carried ledger at {inherited}')
            prior_carried_ledger = inherited

    art_binding = baseline.binding(artifact_metadata_path)
    stock_binding = baseline.binding(stock_ref_aligned_path) if stock_ref_aligned_path is not None else None
    policy_spec = baseline.read(prefix.checked(baseline.binding(policy_path)))
    pre_site = (int(policy_spec['reference_position']), int(policy_spec['merge']))
    sub_cfg, loaded = _subspace_config(
        art_binding,
        prechoice_site=pre_site,
        stock_ref_aligned_binding=stock_binding,
        verify_hashes=True,
    )
    meta = loaded['metadata']

    if continuing_subspace:
        prior_art = (prior_decl.get('subspace_signal_objective') or {}).get('artifact_metadata')
        if prior_art != art_binding:
            raise ValueError('Continuation artifact_metadata differs from predecessor subspace-signal/2 artifact')
        expected_cont_loss_id = dict(
            loss_version=meta['loss_version'],
            reference_sha256=prior_decl['reference']['sha256'],
            tolerance_sha256=art_binding['sha256'],
            tolerance_policy=meta['tolerance_policy'],
        )
        if prior_decl.get('loss_identity') != expected_cont_loss_id:
            raise ValueError('Predecessor loss_identity disagrees with bound subspace-signal/2 artifact')
        evidence_decl = (baseline.EVIDENCE / 'declaration.json').resolve()
        orig_read = baseline.read

        def _read_with_subspace_lineage(path):
            doc = orig_read(path)
            if Path(path).resolve() == evidence_decl:
                return dict(doc, loss_identity=expected_cont_loss_id)
            return doc

        with patch.object(baseline, 'read', side_effect=_read_with_subspace_lineage):
            declaration = pre_experiment.prepare(
                run,
                prior,
                review,
                intent,
                policy_path,
                evaluate_after=None,
                development_origin=None,
                prior_carried_ledger=prior_carried_ledger,
                engine_qualification=engine_qualification,
            )
        declaration.pop('loss_version_transition', None)
    else:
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
        loss_version=meta['loss_version'],
        reference_sha256=declaration['reference']['sha256'],
        tolerance_sha256=art_binding['sha256'],
        tolerance_policy=meta['tolerance_policy'],
    )
    declaration['loss_identity'] = new_loss_identity
    if prior_loss_identity != new_loss_identity:
        if declaration.get('group_development_origin') is None:
            raise ValueError(
                'loss_version_transition into subspace-signal-v2 requires a pristine group_development_origin'
            )
        declaration['loss_version_transition'] = dict(
            from_loss_version=prior_loss_identity['loss_version'],
            to_loss_version=new_loss_identity['loss_version'],
            prior_loss_identity=prior_loss_identity,
            reason=(
                'Prospective transition from historical spherical single-reference L_trace '
                'to unbanded two-group subspace-signal/2 (Reviewer Round 2 + Carbon approved).'
            ),
        )

    declaration.update(
        operation=MODE,
        subspace_signal_objective=sub_cfg,
        description=(
            'Unbanded two-group subspace-signal/2 whole-trace learner with corroborated '
            'pre-choice descent pullback, carried-loss ledger, and read-only regional L_O watchdog.'
        ),
    )
    for container, field in ((declaration, 'implementation'), (declaration['observability'], 'sources')):
        container[field] = list({r['record']: r for r in [*container[field], *sub_cfg['sources']]}.values())

    obs = declaration['observability']
    obs['entrypoint'] = baseline.binding(Path(__file__))['record']
    obs['context_fields'] = list(dict.fromkeys([*obs.get('context_fields', []), 'subspace_artifact_sha256']))
    obs['additional_metrics'] = list(
        dict.fromkeys([*obs.get('additional_metrics', []), *subspace_signal.METRICS.values()])
    )

    study_root = baseline.RUNS.parent
    extra_inputs = [art_binding] + ([stock_binding] if stock_binding is not None else [])
    declared_extra = [
        r['record']
        for r in extra_inputs
        if (baseline.ROOT / r['record']).is_relative_to(baseline.RUNS)
        or (baseline.ROOT / r['record']).is_relative_to(study_root / 'inputs')
    ]
    declaration['inputs'] = sorted(set(declaration['inputs']) | set(declared_extra))

    declaration['parameters']['subspace_rho_sum'] = dict(
        value='max(1 - (C_gap + v_pool_g) / ||mu_w - mu_c||^2, 0)',
        measured_from=art_binding['record'],
        derivation=meta['parameters']['rho_sum']['derivation'],
        scales_with=meta['parameters']['rho_sum']['scales_with'],
    )
    declaration['parameters']['subspace_prompt_mask_len'] = dict(
        value=int(meta['prompt_mask_len']),
        measured_from=art_binding['record'],
        derivation='Prompt positions 0..prompt_mask_len-1 masked to rho=0 under full R-row weights.',
        scales_with='Coordinate reference prompt token length.',
    )
    declaration['commands'] = [
        shlex.join(['env', f"PYTHONPATH={baseline.ENV['PYTHONPATH']}", *baseline.RUNTIME, '-m', MODULE, 'run', str(run)])
    ]
    return declaration


def check(run: Path, declaration: dict, *, verify_artifact_hashes: bool = True) -> dict:
    """Validate a `subspace-signal/2` declaration and all upstream prechoice/native invariants."""
    if declaration.get('operation') != MODE:
        raise ValueError(f'Run declaration does not bind {MODE}')
    recorded = declaration.get('subspace_signal_objective')
    if not isinstance(recorded, dict):
        raise ValueError('Missing subspace_signal_objective binding')
    pre_cfg = declaration.get('prechoice_trace_objective')
    if not isinstance(pre_cfg, dict):
        raise ValueError('Missing prechoice_trace_objective binding')
    pre_site = (int(pre_cfg['reference_position']), int(pre_cfg['merge']))

    expected, loaded = _subspace_config(
        recorded['artifact_metadata'],
        prechoice_site=pre_site,
        stock_ref_aligned_binding=recorded.get('stock_ref_aligned_turns'),
        verify_hashes=verify_artifact_hashes,
    )
    if recorded != expected:
        raise ValueError('Changed subspace_signal_objective artifact or source bindings')

    meta = loaded['metadata']
    expected_loss_id = dict(
        loss_version=meta['loss_version'],
        reference_sha256=declaration['reference']['sha256'],
        tolerance_sha256=recorded['artifact_metadata']['sha256'],
        tolerance_policy=meta['tolerance_policy'],
    )
    if declaration.get('loss_identity') != expected_loss_id:
        raise ValueError('Declaration loss_identity disagrees with bound subspace-signal/2 artifact')

    parent_run = (baseline.ROOT / declaration['resume_checkpoint']['record']).parent
    parent_decl_path = parent_run / 'declaration.json'
    if parent_decl_path.is_file() and baseline.read(parent_decl_path).get('operation') == MODE:
        parent_decl = baseline.read(parent_decl_path)
        if not pre_cfg.get('prior_carried_ledger'):
            raise ValueError(f'Continuation of a {MODE} run must bind prior_carried_ledger')
        if (parent_decl.get('subspace_signal_objective') or {}).get('artifact_metadata') != recorded['artifact_metadata']:
            raise ValueError(f'Continuation of a {MODE} run must retain the exact predecessor subspace artifact')
        if parent_decl.get('loss_identity') != expected_loss_id:
            raise ValueError(f'Continuation of a {MODE} run must retain the exact predecessor loss_identity')
        if declaration.get('loss_version_transition') is not None:
            raise ValueError(f'Same-loss continuation of a {MODE} run must not bind loss_version_transition')

    if pre_cfg.get('calibration') is not None:
        cal_doc = baseline.read(prefix.checked(pre_cfg['calibration']))
        if cal_doc.get('subspace_artifact') != recorded['artifact_metadata']:
            raise ValueError(
                'Bound prechoice policy calibration subspace_artifact disagrees with declaration subspace_signal_objective'
            )

    impl_map = {row['record']: row for row in declaration.get('implementation', ())}
    for row in recorded['sources']:
        if impl_map.get(row['record']) != row:
            raise ValueError(f"Declaration implementation omits or disagrees on {row['record']}")

    # Validate upstream prechoice + native + storage checks using the prior loss_identity if transitioning
    upstream_decl = dict(declaration, operation=pre_experiment.MODE)
    transition = declaration.get('loss_version_transition')
    if transition is not None:
        if declaration.get('group_development_origin') is None:
            raise ValueError('loss_version_transition requires group_development_origin (pristine stock origin)')
        prior_id = transition.get('prior_loss_identity')
        if not isinstance(prior_id, dict):
            raise ValueError('loss_version_transition requires prior_loss_identity')
        if (transition.get('from_loss_version') != prior_id.get('loss_version')
                or transition.get('to_loss_version') != expected_loss_id['loss_version']):
            raise ValueError('loss_version_transition endpoints disagree with loss_identity')
        upstream_decl['loss_identity'] = prior_id

    preflight = pre_experiment.check(run, upstream_decl)
    return dict(preflight, subspace_signal_objective=recorded)


def execute(run: Path) -> None:
    """Launch a verified `subspace-signal/2` + `L_pre` + `CarriedLedger` run."""
    run = baseline.run_path(run)
    declaration = baseline.read(run / 'declaration.json')
    summary = check(run, declaration, verify_artifact_hashes=True)
    _assert_unused_and_ready(run, summary)

    pre_cfg = declaration['prechoice_trace_objective']
    sub_cfg = declaration['subspace_signal_objective']
    objective = pre_objective.Objective.from_binding(pre_cfg['policy'])
    initial_ledger = None
    if pre_cfg.get('prior_carried_ledger'):
        initial_ledger = carried_ledger.CarriedLedger.from_dict(
            baseline.read(prefix.checked(pre_cfg['prior_carried_ledger']))['ledger']
        )

    art_meta_path = prefix.checked(sub_cfg['artifact_metadata'])
    art_dir = art_meta_path.parent
    stock_aligned = None
    if sub_cfg.get('stock_ref_aligned_turns') is not None:
        stock_aligned = np.load(prefix.checked(sub_cfg['stock_ref_aligned_turns']), allow_pickle=False)

    app = baseline.controller(baseline.MEASURED)
    sphere_chance = load_readonly_sphere_chance(declaration, app.held.checked, root=baseline.ROOT)
    recorder = app.Recorder

    def recording(path, attributes):
        return recorder(
            path,
            dict(
                attributes,
                entrypoint=declaration['observability']['entrypoint'],
                prechoice_objective_sha256=pre_cfg['policy']['sha256'],
                subspace_artifact_sha256=sub_cfg['artifact_metadata']['sha256'],
            ),
        )

    hook = sub_driver.SubspaceTrainingHook(
        app,
        run,
        art_dir,
        sphere_chance=sphere_chance,
        stock_ref_aligned_turns=stock_aligned,
        verify_hashes=False,
    )
    subspace_load_reference = make_subspace_reference_loader(hook, app.held.checked, root=baseline.ROOT)

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, 'argv', [str(__file__), str(run)]))
        stack.enter_context(patch.object(app, 'Recorder', recording))
        stack.enter_context(patch.object(app, 'load_reference', subspace_load_reference))
        if declaration.get('loss_version_transition') is not None:
            transition = declaration['loss_version_transition']
            wrapped_validate = admit_stock_loss_transition(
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
        # Order matters: `training.connected()` wraps `app.acquire` (adds carried ledger to measured);
        # `hook.connected()` wraps outside so `build_loss_maps` is patched and rolling_best sees combined_carried.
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
        _assert_unused_and_ready(run, summary)
    except ValueError as exc:
        parser.error(str(exc))
    os.chdir(baseline.ROOT)
    env = {k: v for k, v in os.environ.items() if k not in DISPLAY_VARIABLES} | baseline.ENV
    env['MPLBACKEND'] = 'Agg'
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), str(run)], env)


if __name__ == '__main__':
    if len(sys.argv) == 2 and Path(sys.argv[1]).is_absolute():
        execute(Path(sys.argv[1]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'run-direct':
        execute(Path(sys.argv[2]))
    else:
        main()
