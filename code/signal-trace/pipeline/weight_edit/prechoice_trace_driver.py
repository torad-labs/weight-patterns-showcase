"""Connect whole-trace L_trace + corroborated pre-choice L_pre + CarriedLedger to the learner."""

from contextlib import ExitStack, contextmanager
from functools import wraps
import inspect
import math
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import torch

from pipeline.weight_edit import (
    carried_ledger,
    common_prefix_driver as prefix_driver,
    common_prefix_objective as prefix,
    final_experiment as baseline,
    full_graph,
    prechoice_trace_objective as prechoice,
)


QUALIFICATION_FORMAT = 'host-libgomp-engine-qualification/1'


def verify_engine(engine_record, reading, declaration):
    """Verify the live native generation engine against `reading`, or a bitwise-qualified host libgomp update."""
    qual_binding = declaration.get('engine_qualification')
    if qual_binding is None:
        if (engine_record['sha256'] != reading['generation_sha256']
                or engine_record['engine_sha256'] != reading['libraries_sha256']):
            raise ValueError('Native generation engine changed')
        return reading
    qual = baseline.read(prefix.checked(qual_binding))
    if qual.get('format') != QUALIFICATION_FORMAT:
        raise ValueError(f'Expected a {QUALIFICATION_FORMAT} engine qualification record')
    if qual.get('base_reading') != declaration.get('native_reading'):
        raise ValueError('Engine qualification base_reading differs from declaration native_reading')
    if not qual.get('bitwise_parity_reference', {}).get('bitwise_equal'):
        raise ValueError('Engine qualification lacks bitwise parity verification')
    prior_libs = reading['engine']['libraries']
    live_libs = engine_record['libraries']
    if set(live_libs) != set(prior_libs):
        raise ValueError('Live native engine library inventory differs from base reading')
    for lib_name, prior_entry in prior_libs.items():
        if lib_name == 'libgomp.so.1':
            if live_libs[lib_name]['sha256'] != qual.get('libgomp_sha256'):
                raise ValueError('Host libgomp.so.1 hash differs from bound engine qualification')
        elif live_libs[lib_name] != prior_entry:
            raise ValueError(f'Research engine library {lib_name} changed; libgomp qualification does not admit it')
    if (engine_record['settings'] != reading['engine']['settings']
            or engine_record['generation']['recorder_sha256'] != reading['engine']['generation']['recorder_sha256']):
        raise ValueError('Native recorder binary or scheduler settings changed')
    if (engine_record['sha256'] != qual.get('qualified_generation_sha256')
            or engine_record['engine_sha256'] != qual.get('qualified_libraries_sha256')):
        raise ValueError('Live native generation engine digest differs from bound engine qualification')
    return dict(
        reading,
        generation_sha256=qual['qualified_generation_sha256'],
        libraries_sha256=qual['qualified_libraries_sha256'],
    )


def weight_gradient(graph, history, reference, pairs, registered, measured):
    """Joint 538-tensor VJP of L_trace + corroborated lambda_pre * s_pre^2."""
    started = time.monotonic()

    def objective(forward):
        ordinary, outside = [], 0
        for observed in reference.measure(forward, pairs):
            ordinary.append(observed.residual.double().square().sum())
            outside += int(observed.outside.sum())
        if len(ordinary) != reference.merges or not ordinary:
            raise ValueError('The full objective must account for every declared ordinary merge')
        original_value = math.fsum(float(term.detach()) for term in ordinary)
        terms = list(ordinary)
        pre_value = 0.0
        pre_res = registered.residual(forward)
        if pre_res is not None:
            pre_term = pre_res.double().square()
            pre_value = float(pre_term.detach())
            terms.append(pre_term)
        expected_pre = measured['prechoice_objective']['weighted_loss']
        if not math.isclose(pre_value, expected_pre, rel_tol=1e-9, abs_tol=1e-15):
            raise ValueError(
                f'Pre-choice derivative origin ({pre_value:.12e}) differs from fresh native measurement ({expected_pre:.12e})'
            )
        scalar = torch.stack(terms).sum()
        return scalar, dict(
            objective=original_value + pre_value,
            ordinary_objective=original_value,
            prechoice_objective=pre_value,
            prechoice_corroborated=int(registered.accepted),
            outside=outside,
            pair_merge_cells=len(pairs) * reference.merges,
        )

    direction, before, norm, diagnostics = full_graph._derivative(graph, history, objective)
    return full_graph.Gradient(direction, before, norm, time.monotonic() - started, diagnostics)


def calibrate_gradients(graph, history, reference, pairs, registered):
    """Measure exact generation-0 538-tensor gradients for L_trace and raw s_pre^2.

    Computes ||g_tr||^2, ||g_pre||^2, <g_tr, g_pre>, cos(g_tr, g_pre), and the exact
    admissible dual-descent interval (lambda_min, lambda_max) with balanced bisector
    lambda_balanced = ||g_tr||_2 / ||g_pre||_2.
    """
    if not registered.accepted:
        raise ValueError('Generation-0 calibration requires a corroborated pre-choice registration')

    def trace_objective(forward):
        ordinary, outside = [], 0
        for observed in reference.measure(forward, pairs):
            ordinary.append(observed.residual.double().square().sum())
            outside += int(observed.outside.sum())
        if len(ordinary) != reference.merges or not ordinary:
            raise ValueError('Calibration requires all declared ordinary merges')
        value = math.fsum(float(t.detach()) for t in ordinary)
        return torch.stack(ordinary).sum(), dict(ordinary_objective=value, outside=outside)

    def pre_objective(forward):
        raw = registered.raw_residual(forward)
        if raw is None:
            raise ValueError('Pre-choice residual vanished during calibration')
        term = raw.double().square()
        return term, dict(raw_squared_error=float(term.detach()), signed_error=float(raw.detach()))

    # Capture the smaller pre-choice gradient first (nonzero only on layers 0..20 + embeddings)
    # and fold the full 538-tensor whole-trace gradient against it to minimize peak host RAM.
    g_pre = {}
    pre_norms = []

    def capture_pre(name, grad):
        g_p = grad.detach().clone()
        pre_norms.append(float(g_p.double().square().sum()))
        g_pre[name] = g_p

    _, pre_before, pre_norm_sq_reported, pre_diag = full_graph._derivative(
        graph, history, pre_objective, sink=capture_pre
    )

    inner_terms = []
    trace_norms = []
    overlap_tensors = 0

    def fold_trace(name, grad):
        nonlocal overlap_tensors
        g_t = grad.detach().double()
        trace_norms.append(float(g_t.square().sum()))
        if name in g_pre:
            g_p = g_pre[name].double()
            inner_terms.append(float((g_t * g_p).sum()))
            overlap_tensors += 1

    _, trace_before, trace_norm_sq_reported, trace_diag = full_graph._derivative(
        graph, history, trace_objective, sink=fold_trace
    )
    del g_pre
    if any(row['gradient_was_none'] for row in trace_diag.values()):
        raise ValueError('Disconnected eligible tensor during whole-trace gradient calibration')

    trace_norm_sq = math.fsum(trace_norms)
    pre_norm_sq = math.fsum(pre_norms)
    inner = math.fsum(inner_terms)
    if not (math.isfinite(trace_norm_sq) and trace_norm_sq > 0.0 and math.isfinite(pre_norm_sq) and pre_norm_sq > 0.0):
        raise ValueError(
            f'Both component gradients must be finite and nonzero (trace={trace_norm_sq}, pre={pre_norm_sq})'
        )
    denom = math.sqrt(trace_norm_sq * pre_norm_sq)
    cosine = max(-1.0, min(1.0, inner / denom))
    lambda_balanced = math.sqrt(trace_norm_sq / pre_norm_sq)
    if cosine < 0.0:
        lambda_min = (-inner) / pre_norm_sq
        lambda_max = trace_norm_sq / (-inner)
    else:
        lambda_min = 0.0
        lambda_max = None

    dot_tr_at_bal = trace_norm_sq + lambda_balanced * inner
    dot_pre_at_bal = inner + lambda_balanced * pre_norm_sq
    admissible = bool(abs(cosine) < 1.0 - 1e-12 and dot_tr_at_bal > 0.0 and dot_pre_at_bal > 0.0)
    return dict(
        format=prechoice.CALIBRATION_FORMAT,
        member=registered.member,
        reference_position=registered.reference_position,
        merge=registered.merge,
        event=registered.event,
        ordinary_objective=trace_before['ordinary_objective'],
        ordinary_outside=trace_before['outside'],
        prechoice_signed_error=pre_before['signed_error'],
        prechoice_raw_squared_error=pre_before['raw_squared_error'],
        g_trace_norm_sq=trace_norm_sq,
        g_trace_norm_sq_reported=trace_norm_sq_reported,
        g_pre_norm_sq=pre_norm_sq,
        g_pre_norm_sq_reported=pre_norm_sq_reported,
        gradient_inner_product=inner,
        gradient_cosine=cosine,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
        lambda_balanced=lambda_balanced,
        lambda_pre=lambda_balanced,
        dot_trace_at_lambda_pre=dot_tr_at_bal,
        dot_pre_at_lambda_pre=dot_pre_at_bal,
        admissible=admissible,
        eligible_tensors=len(trace_diag),
        prechoice_connected_tensors=sum(not row['gradient_was_none'] for row in pre_diag.values()),
        overlap_tensors=overlap_tensors,
        registration=registered.receipt,
    )


class Training:
    """Connects whole-trace + corroborated pre-choice pullback + carried-loss ledger."""

    def __init__(self, app, run, config, objective, boundary=None, ledger=None):
        self.app = app
        self.run = run
        self.config = config
        self.objective = objective
        self.boundary = boundary
        self.resumed = ledger is not None
        if ledger is not None:
            if ledger.last_generation is None:
                raise ValueError('Continuation CarriedLedger must hold at least one recorded generation')
            self.ledger = ledger
            self.generation_offset = ledger.last_generation
        else:
            self.ledger = carried_ledger.CarriedLedger()
            self.generation_offset = 0
        self.current = None
        self.active = None
        self.generation = None

    @contextmanager
    def connected(self):
        app = self.app
        acquire, propose, residuals = app.acquire, app.propose, app.residuals

        @wraps(acquire)
        def fresh(*args, **kwargs):
            invocation = inspect.signature(acquire).bind(*args, **kwargs)
            bound = invocation.arguments
            if bound['run'] != self.run:
                return acquire(*args, **kwargs)
            measurement = app.held.turn_correction.measurement
            registered = None
            observed_pre = None
            ledger_snapshot = None

            @wraps(measurement)
            def measure(reference, native, pairs):
                nonlocal registered, observed_pre, ledger_snapshot
                if registered is not None:
                    raise ValueError('A fresh acquisition must bind one pre-choice registration')
                ordinary = measurement(reference, native, pairs)
                with torch.no_grad():
                    turns_fn = getattr(app, 'current_turns_for', None)
                    precomputed = turns_fn(native) if callable(turns_fn) else None
                    reuse = {'precomputed_turns': precomputed} if precomputed is not None else {}
                    registered = self.objective.register(
                        native,
                        prompt_events=len(bound['case']['tokens']),
                        full_trace_pairs=pairs,
                        **reuse,
                    )
                    observed_pre = registered.measure(native)
                local_step = bound['number']
                if not self.resumed and local_step == 0 and observed_pre['corroborated'] != 1:
                    raise ValueError(
                        'Fresh pre-choice training start requires corroborated generation-0 registration '
                        f"(got {registered.receipt})"
                    )
                if self.resumed and local_step == 0:
                    ledger_snapshot = self.ledger.resume_baseline(
                        observed_pre['cells'],
                        anchor_loss=ordinary['objective'],
                    )
                else:
                    lineage_step = self.generation_offset + local_step
                    ledger_snapshot = self.ledger.update(
                        lineage_step,
                        observed_pre['cells'],
                        anchor_loss=ordinary['objective'],
                    )
                    if self.resumed:
                        ledger_snapshot = dict(ledger_snapshot, local_generation=local_step)
                result = dict(
                    ordinary,
                    prechoice_objective=observed_pre,
                    carried_ledger=ledger_snapshot,
                    combined_differentiated_objective=ledger_snapshot['combined_differentiated'],
                    combined_carried_objective=ledger_snapshot['combined_carried'],
                )
                return result

            with patch.object(app.held.turn_correction, 'measurement', measure):
                result = acquire(*invocation.args, **invocation.kwargs)
            if registered is None or ledger_snapshot is None:
                raise ValueError('Fresh acquisition omitted the declared pre-choice and carried-ledger measurement')
            self.current = result[3], registered, result[5], result[-2], ledger_snapshot
            step = self.generation = bound['number']
            app.save(
                self.run / 'loop' / str(step) / 'prechoice-correspondence.json',
                dict(
                    measurement=result[5],
                    complete=result[-2],
                    policy=self.config['policy'],
                    registration=registered.receipt,
                    prechoice_objective=observed_pre,
                ),
            )
            app.save(
                self.run / 'loop' / str(step) / 'carried-ledger.json',
                dict(
                    measurement=result[5],
                    snapshot=ledger_snapshot,
                    ledger=self.ledger.to_dict(),
                ),
            )
            recorder = bound.get('recorder')
            if recorder is not None:
                recorder.metric(prechoice.METRICS['weighted_loss'], observed_pre['weighted_loss'], step=step)
                recorder.metric(prechoice.METRICS['corroborated'], observed_pre['corroborated'], step=step)
                recorder.metric(prechoice.METRICS['carried_charge'], ledger_snapshot['carried_charge'], step=step)
                recorder.metric(prechoice.METRICS['carried_loss'], ledger_snapshot['carried_total'], step=step)
                for key, metric_name in prechoice.OPTIONAL_METRICS.items():
                    if observed_pre[key] is not None:
                        recorder.metric(metric_name, observed_pre[key], step=step)
                recorder.metric(prechoice.COMBINED_DIFF_METRIC, ledger_snapshot['combined_differentiated'], step=step)
                recorder.metric(prechoice.COMBINED_CARRIED_METRIC, ledger_snapshot['combined_carried'], step=step)
            return result

        def gradient(graph, history, reference, *, pairs):
            measured, registered, _, _, _ = self.current
            return weight_gradient(graph, history, reference, pairs, registered, measured)

        @wraps(residuals)
        def requested(reference, pairs, ordinary_moments, selected_moments=None):
            ordinary = residuals(reference, pairs, ordinary_moments, selected_moments)
            if self.active is None:
                return ordinary
            phase = self.active['recorder'].context_attributes['response_kind']
            extra_moments = self.active['responses'][phase] = []
            _, registered, _, _, _ = self.current

            def combined(forward):
                yield from ordinary(forward)
                pre_res = registered.residual(forward)
                if pre_res is not None:
                    extra_moments.append(prefix_driver.moments(registered.merge, pre_res))
                    yield pre_res

            return combined

        @wraps(propose)
        def proposal(*args, **kwargs):
            bound = inspect.signature(propose).bind(*args, **kwargs).arguments
            if self.current is None:
                raise ValueError('A pre-choice trace update requires a fresh native acquisition')
            measured, registered, source, complete, ledger_snapshot = self.current
            if bound['measured'] is not measured or not complete:
                raise ValueError('A pre-choice update needs its own complete immediately preceding native acquisition')
            self.active = dict(recorder=bound['recorder'], responses={})
            try:
                result, direction = propose(*args, **kwargs)
                groups = {}
                for phase, extra in self.active['responses'].items():
                    continuous = phase == 'continuous_direction'
                    coefficient = result.get('applied_length') if continuous else 1.0
                    ordinary = result['continuous_moments' if continuous else 'installed_moments']
                    groups[phase] = dict(
                        ordinary=prefix_driver.predicted_group(ordinary, coefficient),
                        prechoice=prefix_driver.predicted_group(extra, coefficient) if extra else None,
                    )
                return (
                    dict(
                        result,
                        gradient_scalar_reduction_difference=(
                            result['before']['objective'] - measured['combined_differentiated_objective']
                        ),
                        prechoice_objective=dict(
                            policy=self.config['policy'],
                            source_measurement=source,
                            corroborated=registered.accepted,
                            carried_charge=ledger_snapshot['carried_charge'],
                            combined_carried_objective=ledger_snapshot['combined_carried'],
                            response_groups=groups,
                        ),
                    ),
                    direction,
                )
            finally:
                self.active = None

        with (
            patch.object(app, 'acquire', fresh),
            patch.object(app, 'propose', proposal),
            patch.object(app, 'residuals', requested),
            patch.object(app.full_graph, 'weight_gradient', gradient),
        ):
            yield

    @contextmanager
    def evaluation(self, config):
        app = self.app
        requested = config['completed_updates']
        execute = app.execute

        @wraps(execute)
        def bounded(run, declaration, recorder, capture, completion):
            archive = app.archive_source.archive_previous
            reached = None

            @wraps(archive)
            def archived(run, previous_step, current_step, declaration, *, stop_requested=None):
                nonlocal reached
                receipt = archive(run, previous_step, current_step, declaration, stop_requested=stop_requested)
                if run == self.run and current_step == requested:
                    if self.generation != current_step or self.current is None or not self.current[3]:
                        raise ValueError('Evaluation boundary requires its complete fresh native acquisition')
                    reached = self.current[2]
                    signal.raise_signal(signal.SIGUSR1)
                return receipt

            with patch.object(app.archive_source, 'archive_previous', archived):
                result = execute(run, declaration, recorder, capture, completion)
            if reached is not None:
                state = app.binding(run / 'final-state.json')
                exit_record = app.binding(run / 'launcher-exit.json')
                final = baseline.read(run / 'final-state.json')
                terminal = baseline.read(run / 'launcher-exit.json')
                if (final['status'] != 'complete' or final['iteration'] != requested or terminal['exit_code'] != 0
                        or final['last_measurement'] != reached or terminal['last_measurement'] != reached):
                    raise ValueError('Evaluation boundary did not finish at its declared clean measured checkpoint')
                app.save(
                    run / 'evaluation-boundary.json',
                    dict(
                        completed_updates=requested,
                        measurement=reached,
                        carried_ledger=app.binding(run / 'loop' / str(requested) / 'carried-ledger.json'),
                        final_state=state,
                        launcher_exit=exit_record,
                        calibration=config['calibration'],
                    ),
                )
            return result

        with patch.object(app, 'execute', bounded):
            yield


def execute(run):
    from pipeline.weight_edit import native_key_driver, prechoice_trace_experiment as launcher

    run = baseline.run_path(run)
    declaration = baseline.read(run / 'declaration.json')
    launcher.check(run, declaration)
    config = declaration['prechoice_trace_objective']
    objective = prechoice.Objective.from_binding(config['policy'])
    initial_ledger = None
    if config.get('prior_carried_ledger'):
        initial_ledger = carried_ledger.CarriedLedger.from_dict(
            baseline.read(prefix.checked(config['prior_carried_ledger']))['ledger']
        )
    app = baseline.controller(baseline.MEASURED)
    recorder = app.Recorder

    def recording(path, attributes):
        return recorder(
            path,
            dict(
                attributes,
                entrypoint=config['driver']['record'],
                prechoice_objective_sha256=config['policy']['sha256'],
            ),
        )

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, 'argv', [str(__file__), str(run)]))
        stack.enter_context(patch.object(app, 'Recorder', recording))
        stack.enter_context(native_key_driver.connected(app, declaration))
        training = Training(
            app,
            run,
            config,
            objective,
            declaration.get('prechoice_evaluation_boundary'),
            ledger=initial_ledger,
        )
        stack.enter_context(training.connected())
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
                reading = verify_engine(live_engine.record, reading, decl)
                return inputs, original, reading

            stack.enter_context(patch.object(app, 'load_inputs', qualified_load_inputs))
        app.main()


if __name__ == '__main__':
    execute(Path(sys.argv[1]))
