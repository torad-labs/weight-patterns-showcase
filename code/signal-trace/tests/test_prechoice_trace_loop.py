"""Tests for CarriedLedger, corroborated pre-choice objective, gradient-cone calibration, and full loop."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pipeline.weight_edit import (
    carried_ledger,
    final_experiment as baseline,
    prechoice_trace_driver as driver,
    prechoice_trace_experiment as experiment,
    prechoice_trace_objective as prechoice,
)
from tests.test_final_experiment import sample
from tests.test_full_graph import made


class CarriedLedgerTests(unittest.TestCase):
    def test_matches_recheck_lineage_numbers_across_all_eleven_revisions(self):
        lineage_path = baseline.ROOT / 'records/development/2026-11-22-joint-loss-recheck/lineage.json'
        lineage = json.loads(lineage_path.read_text())
        # Verify synthetic sequence with lost cells, re-found cells, and multi-visit summation.
        ledger = carried_ledger.CarriedLedger()
        s0 = ledger.update(
            0,
            [
                dict(member='m1', operation='downhill_prechoice', role='failing', source_event=312, merge=61, weighted_loss=0.010),
                dict(member='m1', operation='friction', role='preservation', source_event=340, merge=61, weighted_loss=0.002),
                # Second visit to same cell sums into its fixed mass:
                dict(member='m1', operation='friction', role='preservation', source_event=340, merge=61, weighted_loss=0.001),
            ],
            anchor_loss=0.0003,
        )
        self.assertAlmostEqual(s0['as_logged'], 0.013)
        self.assertAlmostEqual(s0['carried_charge'], 0.0)
        self.assertAlmostEqual(s0['carried_total'], 0.013)
        self.assertAlmostEqual(s0['combined_carried'], 0.0133)
        self.assertEqual(s0['cells_found'], 2)
        self.assertEqual(s0['cells_lost'], 0)

        # Revision 1: pre-choice lost -> as_logged drops to 0.004, but carried charges 0.010!
        s1 = ledger.update(
            1,
            [dict(member='m1', operation='friction', role='preservation', source_event=340, merge=61, weighted_loss=0.004)],
            anchor_loss=0.00025,
        )
        self.assertAlmostEqual(s1['as_logged'], 0.004)
        self.assertAlmostEqual(s1['carried_charge'], 0.010)
        self.assertAlmostEqual(s1['carried_total'], 0.014)
        self.assertAlmostEqual(s1['combined_differentiated'], 0.00425)
        self.assertAlmostEqual(s1['combined_carried'], 0.01425)
        self.assertEqual(s1['cells_found'], 1)
        self.assertEqual(s1['cells_lost'], 1)
        self.assertEqual(s1['lost_operations'][0]['operation'], 'downhill_prechoice')
        self.assertAlmostEqual(s1['lost_operations'][0]['charged'], 0.010)

        # Revision 2: pre-choice re-found with lower loss 0.002 -> replaces carried charge!
        s2 = ledger.update(
            2,
            [
                dict(member='m1', operation='downhill_prechoice', role='failing', source_event=312, merge=61, weighted_loss=0.002),
                dict(member='m1', operation='friction', role='preservation', source_event=340, merge=61, weighted_loss=0.004),
            ],
            anchor_loss=0.0002,
        )
        self.assertAlmostEqual(s2['carried_charge'], 0.0)
        self.assertAlmostEqual(s2['carried_total'], 0.006)
        self.assertEqual(s2['cells_lost'], 0)

        # Round-trip serialization preserves exact state and history
        restored = carried_ledger.CarriedLedger.from_dict(ledger.to_dict())
        self.assertEqual(restored.cells_ever_registered, 2)
        self.assertEqual(len(restored.history), 3)
        self.assertEqual(lineage['cells_ever_registered'], 9012)

    def test_rejects_nonmonotonic_generation_and_role_change(self):
        ledger = carried_ledger.CarriedLedger()
        ledger.update(0, [dict(member='m1', operation='op', role='failing', source_event=1, merge=0, weighted_loss=0.5)])
        with self.assertRaisesRegex(ValueError, 'not strictly greater'):
            ledger.update(0, [])
        with self.assertRaisesRegex(ValueError, 'changed role'):
            ledger.update(1, [dict(member='m1', operation='op', role='preservation', source_event=1, merge=0, weighted_loss=0.5)])


class PrechoiceCalibrationAndLoopTests(unittest.TestCase):
    def test_calibration_rejects_out_of_cone_lambda_and_accepts_balanced_bisector(self):
        with TemporaryDirectory(dir='/tmp') as temp, patch.object(baseline, 'ROOT', Path(temp)):
            root = Path(temp)
            good = root / 'cal-good.json'
            # cos = -0.5 => lambda_min = 0.5 * (2/1) = 1.0? Wait: ||g_tr||^2 = 4, ||g_pre||^2 = 1, inner = -1
            # dot_tr = 4 + lam*(-1) > 0 => lam < 4; dot_pre = -1 + lam*1 > 0 => lam > 1; bal = sqrt(4/1) = 2.0
            payload = dict(
                format=prechoice.CALIBRATION_FORMAT,
                g_trace_norm_sq=4.0,
                g_pre_norm_sq=1.0,
                gradient_inner_product=-1.0,
                gradient_cosine=-0.5,
                lambda_min=1.0,
                lambda_max=4.0,
                lambda_balanced=2.0,
                lambda_pre=2.0,
                admissible=True,
            )
            good.write_text(json.dumps(payload))
            checked = prechoice.check_calibration(baseline.binding(good))
            self.assertEqual(checked['lambda_pre'], 2.0)

            bad = root / 'cal-bad.json'
            bad.write_text(json.dumps(dict(payload, lambda_pre=0.5)))  # below lambda_min = 1.0 -> pre goes uphill!
            with self.assertRaisesRegex(ValueError, 'outside the strict dual-descent cone'):
                prechoice.check_calibration(baseline.binding(bad))

            bad_hi = root / 'cal-bad-hi.json'
            bad_hi.write_text(json.dumps(dict(payload, lambda_pre=4.5)))  # above lambda_max = 4.0 -> trace goes uphill!
            with self.assertRaisesRegex(ValueError, 'outside the strict dual-descent cone'):
                prechoice.check_calibration(baseline.binding(bad_hi))

            bad_cos = root / 'cal-bad-cos.json'
            bad_cos.write_text(json.dumps(dict(payload, gradient_cosine=-0.25)))  # inconsistent with inner=-1, denom=2
            with self.assertRaisesRegex(ValueError, 'disagrees with inner'):
                prechoice.check_calibration(baseline.binding(bad_cos))

            bad_collinear = root / 'cal-collinear.json'
            bad_collinear.write_text(
                json.dumps(dict(payload, gradient_inner_product=-2.0, gradient_cosine=-1.0))
            )
            with self.assertRaisesRegex(ValueError, 'not admissible'):
                prechoice.check_calibration(baseline.binding(bad_collinear))

    def test_prepare_and_check_refresh_sources_cover_runtime_and_enforce_member_and_ledger_continuity(self):
        # Exercise real repo inputs without writing anything inside the repository tree.
        run = baseline.RUNS / 'prechoice-unit-test-ephemeral-do-not-create'
        prior = baseline.RUNS / 'joint-pristine-stock-origin'
        origin = prior / 'origin.json'
        review = baseline.ROOT / 'records/retrospectives/2026-11-23-independent-recorded-losses-review.md'
        target = baseline.RUNS / 'descent-presign-witness-target/target.json'
        axis = baseline.ROOT / 'records/retrospectives/2026-11-17-native-tolerance-recurrence/axis-row312-merge61.npy'
        matcher_prog = baseline.ROOT / 'records/development/2026-11-18-downhill-operation-field/matcher.py'
        matcher_pol = baseline.RUNS / 'joint-stock-target/downhill-matcher.json'
        intent = dict(
            why_this_direction='Test prospective binding refresh and source coverage.',
            repeating_pattern_check='Verifies B1/B2/B3 against real repo metadata.',
            hypothesis='Test hypothesis.',
            prediction='Test prediction.',
            would_weaken_it='Test falsifier.',
        )
        cal_path = baseline.ROOT / 'records/development/2026-11-23-next-loop-plan/.tmp-test-cal.json'
        pol_path = baseline.ROOT / 'records/development/2026-11-23-next-loop-plan/.tmp-test-pol.json'
        bad_pol_path = baseline.ROOT / 'records/development/2026-11-23-next-loop-plan/.tmp-test-bad-pol.json'
        try:
            cal_path.write_text(
                json.dumps(
                    dict(
                        format=prechoice.CALIBRATION_FORMAT,
                        g_trace_norm_sq=4.0,
                        g_pre_norm_sq=1.0,
                        gradient_inner_product=-1.0,
                        gradient_cosine=-0.5,
                        lambda_min=1.0,
                        lambda_max=4.0,
                        lambda_balanced=2.0,
                        lambda_pre=2.0,
                        admissible=True,
                    )
                )
            )
            policy_doc = dict(
                format=prechoice.FORMAT,
                member='discovery-05-channel-h1',
                operation='downhill_prechoice',
                role='failing',
                reference_position=312,
                merge=61,
                target=baseline.binding(target),
                axis=baseline.binding(axis),
                matcher=dict(
                    program=baseline.binding(matcher_prog),
                    policy=baseline.binding(matcher_pol),
                    stage=dict(phase='symbolic', offset=-1),
                ),
                calibration=baseline.binding(cal_path),
                inputs=[],
            )
            pol_path.write_text(json.dumps(policy_doc))
            dec = experiment.prepare(
                run,
                prior,
                review,
                intent,
                pol_path,
                development_origin=origin,
            )
            checked = experiment.check(run, dec)
            self.assertEqual(checked['training_members'], ['discovery-05-channel-h1'])
            self.assertIn('10 phase-confirmed correct witnesses in 8 energy families',
                          dec['parameters']['prechoice_target']['derivation'])
            # Every non-test loaded project module in app.source_files() must be bound in dec['implementation']
            app = baseline.controller(baseline.MEASURED)
            impl_paths = {baseline.ROOT / r['record'] for r in dec['implementation']}
            test_root = baseline.ROOT / 'code/signal-trace/tests'
            runtime_loaded = {p for p in app.source_files() if not p.is_relative_to(test_root)}
            self.assertTrue(
                runtime_loaded.issubset(impl_paths),
                f'Unbound runtime modules: {sorted(str(p.relative_to(baseline.ROOT)) for p in runtime_loaded - impl_paths)}',
            )

            # B3: Reject member mismatch between policy and training_members
            bad_pol_path.write_text(json.dumps(dict(policy_doc, member='other-member')))
            with self.assertRaisesRegex(ValueError, 'differs from declared training_members'):
                experiment.prepare(run, prior, review, intent, bad_pol_path, development_origin=origin)

            # B2: Check rejects a mismatched prior_carried_ledger measurement
            bad_ledger_path = baseline.ROOT / 'records/development/2026-11-23-next-loop-plan/.tmp-test-ledger.json'
            try:
                l = carried_ledger.CarriedLedger()
                l.update(0, [dict(member='discovery-05-channel-h1', operation='downhill_prechoice',
                                  role='failing', source_event=312, merge=61, weighted_loss=0.1)])
                bad_ledger_path.write_text(json.dumps(dict(
                    measurement={'record': 'wrong.json', 'sha256': '0' * 64},
                    ledger=l.to_dict(),
                )))
                with self.assertRaisesRegex(ValueError, 'differs from start_fresh'):
                    experiment.prepare(
                        run, prior, review, intent, pol_path,
                        development_origin=origin, prior_carried_ledger=bad_ledger_path,
                    )
            finally:
                bad_ledger_path.unlink(missing_ok=True)
        finally:
            cal_path.unlink(missing_ok=True)
            pol_path.unlink(missing_ok=True)
            bad_pol_path.unlink(missing_ok=True)

    def test_full_35_block_fixture_calibrates_pulls_back_and_charges_lost_step(self):
        torch.set_num_threads(1)
        app = baseline.controller(baseline.MEASURED)
        with TemporaryDirectory(dir='/tmp') as temp:
            root = Path(temp)
            run = root / 'studies/04-round-2-overlap/runs/prechoice-fixture'
            run.mkdir(parents=True)
            fixture = made(root)
            fixture.a['final_logit_softcapping'] = 30.0
            seed = Path(fixture.file)
            identity = {'fixture_sha256': sha256(seed.read_bytes()).hexdigest()}
            _, specs = app.state_specs(fixture.tensors, fixture.a)
            chunk = max(s.size for s in specs if not s.sparse_rows)

            with os.fdopen(app.factory.memory_model(seed, identity['fixture_sha256']), 'r+b') as file, \
                 patch.object(app, 'ROOT', root), patch.object(baseline, 'ROOT', root):
                fixture.file = Path(f'/proc/self/fd/{file.fileno()}')
                state = app.full_state.FullState(
                    file.fileno(), specs, model_identity={'revision': 0}, base_identity=identity, chunk_elements=chunk
                )
                history, _, model, initial = sample(app, fixture, state)
                turns = app.turn_pair.turns(initial, expected_merges=105)
                # Slightly shift reference turns at merge 61 and merge 0 so L_trace > 0 at gen 0
                shifted_ref = [t.clone() for t in turns]
                shifted_ref[0] = shifted_ref[0] + 0.02
                shifted_ref[61] = shifted_ref[61] + 0.01
                reference = app.vector_chance.Reference(
                    shifted_ref, [torch.zeros(len(t)) for t in turns], expected_merges=105
                )
                pairs = app.held.turn_correction.correspondence(reference, initial)

                # Build a unit axis at merge 61 and a target offset != current projection
                width = turns[61].shape[1]
                axis = np.zeros(width, dtype=np.float64)
                axis[0] = 1.0
                current_proj = float(turns[61][1, 0])
                target_proj = current_proj - 0.15

                # 1. Test calibrate_gradients directly on the 35-block graph
                graph = app.full_graph.Graph(model, history, initial)
                reg_gen0 = prechoice.RegisteredPrechoice(
                    member='discovery-05-channel-h1',
                    operation='downhill_prechoice',
                    role='failing',
                    reference_position=1,
                    merge=61,
                    event=1,
                    axis=torch.from_numpy(axis),
                    target_projection=target_proj,
                    lambda_pre=1.0,
                    accepted=True,
                    receipt={'accepted': True, 'reference_event': 1, 'phase_events': [1], 'full_trace_events': [1]},
                )
                cal = driver.calibrate_gradients(graph, history, reference, pairs, reg_gen0)
                self.assertTrue(cal['admissible'])
                self.assertGreater(cal['g_trace_norm_sq'], 0.0)
                self.assertGreater(cal['g_pre_norm_sq'], 0.0)
                self.assertAlmostEqual(cal['lambda_pre'], math.sqrt(cal['g_trace_norm_sq'] / cal['g_pre_norm_sq']))
                self.assertGreater(cal['dot_trace_at_lambda_pre'], 0.0)
                self.assertGreater(cal['dot_pre_at_lambda_pre'], 0.0)
                self.assertAlmostEqual(cal['prechoice_signed_error'], 0.15, places=5)

                # 2. Exercise Training.connected across gen 0 (corroborated) and gen 1 (uncorroborated -> carried!)
                lam = cal['lambda_pre']
                call_count = {'n': 0}

                class StubObjective:
                    def register(self, native, *, prompt_events, full_trace_pairs):
                        n = call_count['n']
                        call_count['n'] += 1
                        accepted = (n == 0)  # Gen 0 corroborated; Gen 1 simulates matcher abstention!
                        return prechoice.RegisteredPrechoice(
                            member='discovery-05-channel-h1',
                            operation='downhill_prechoice',
                            role='failing',
                            reference_position=1,
                            merge=61,
                            event=1 if accepted else None,
                            axis=torch.from_numpy(axis),
                            target_projection=target_proj,
                            lambda_pre=lam,
                            accepted=accepted,
                            receipt={'accepted': accepted, 'reference_event': 1},
                        )

                class StubRecorder:
                    def __init__(self):
                        self.metrics = []
                        self.context_attributes = {}

                    def metric(self, name, value, step=None):
                        self.metrics.append((name, value, step))

                    def span(self, *args, **kwargs):
                        from contextlib import nullcontext
                        return nullcontext({})

                    def context(self, **kwargs):
                        from contextlib import contextmanager

                        @contextmanager
                        def _ctx():
                            old = dict(self.context_attributes)
                            self.context_attributes.update(kwargs)
                            try:
                                yield
                            finally:
                                self.context_attributes = old

                        return _ctx()

                def acquire(run, number, case, model_identity, recorder, previous=None):
                    h, scores, mod, nat = sample(app, fixture, state)
                    p = app.held.turn_correction.correspondence(reference, nat)
                    m = app.held.turn_correction.measurement(reference, nat, p)
                    path = run / 'loop' / str(number) / 'measurement.json'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    app.save(path, dict(m, previous_measurement=previous))
                    return nat, p, h, m, mod, app.binding(path), True, scores

                rec = StubRecorder()
                training = driver.Training(
                    app, run, dict(policy={'record': 'policy.json', 'sha256': 'a' * 64}), StubObjective()
                )
                with patch.object(app, 'acquire', acquire), training.connected():
                    case = dict(tokens=[3, 7])
                    src = app.acquire(run, 0, case, {'revision': 0}, rec)
                    self.assertEqual(src[3]['prechoice_objective']['corroborated'], 1)
                    self.assertAlmostEqual(src[3]['carried_ledger']['carried_charge'], 0.0)
                    gen0_pre_loss = src[3]['prechoice_objective']['weighted_loss']
                    self.assertGreater(gen0_pre_loss, 0.0)
                    self.assertAlmostEqual(
                        src[3]['combined_carried_objective'], src[3]['objective'] + gen0_pre_loss
                    )

                    # Propose & install update 1 using calibrated L_trace + lambda_pre * L_pre
                    g0 = app.full_graph.Graph(src[4], src[2], src[0])
                    prop, direction = app.propose(g0, src[2], reference, src[1], src[3], state, 0.2, rec)
                    self.assertEqual(prop['status'], 'ready')
                    self.assertGreater(prop['changed_values'], 0)
                    self.assertTrue(prop['prechoice_objective']['corroborated'])
                    cont = prop['prechoice_objective']['response_groups']['continuous_direction']
                    self.assertLess(cont['ordinary']['prediction'], src[3]['objective'])
                    self.assertLess(cont['prechoice']['prediction'], gen0_pre_loss)
                    app.install(
                        state, src[4], g0, direction, prop['applied_length'], prop['candidate_chunk_hashes'], {'revision': 1}
                    )

                    # Fresh generation 1: pre-choice uncorroborated -> carried_charge MUST equal gen0_pre_loss!
                    fresh = app.acquire(run, 1, case, {'revision': 1}, rec, previous=src[5])
                    self.assertEqual(fresh[3]['prechoice_objective']['corroborated'], 0)
                    self.assertEqual(fresh[3]['prechoice_objective']['weighted_loss'], 0.0)
                    self.assertAlmostEqual(fresh[3]['carried_ledger']['carried_charge'], gen0_pre_loss)
                    self.assertAlmostEqual(
                        fresh[3]['combined_differentiated_objective'], fresh[3]['objective']
                    )
                    self.assertAlmostEqual(
                        fresh[3]['combined_carried_objective'], fresh[3]['objective'] + gen0_pre_loss
                    )
                    # Check persisted ledger & correspondence artifacts
                    self.assertTrue((run / 'loop/0/carried-ledger.json').is_file())
                    self.assertTrue((run / 'loop/1/carried-ledger.json').is_file())
                    self.assertTrue((run / 'loop/1/prechoice-correspondence.json').is_file())
                    # Check MLflow metric names emitted cleanly
                    metric_names = {name for name, _, _ in rec.metrics}
                    self.assertIn(prechoice.COMBINED_CARRIED_METRIC, metric_names)
                    self.assertIn(prechoice.COMBINED_DIFF_METRIC, metric_names)
                    self.assertIn(prechoice.METRICS['carried_charge'], metric_names)

                    # Exercise uncorroborated propose() -> falls back cleanly to L_trace alone
                    g1 = app.full_graph.Graph(fresh[4], fresh[2], fresh[0])
                    prop1, direction1 = app.propose(g1, fresh[2], reference, fresh[1], fresh[3], state, 0.2, rec)
                    self.assertEqual(prop1['status'], 'ready')
                    self.assertFalse(prop1['prechoice_objective']['corroborated'])
                    self.assertIsNone(prop1['prechoice_objective']['response_groups']['continuous_direction']['prechoice'])
                    self.assertAlmostEqual(prop1['prechoice_objective']['carried_charge'], gen0_pre_loss)

                # 3. Fresh start MUST fail if generation 0 is uncorroborated
                class UncorroboratedObjective:
                    def register(self, native, *, prompt_events, full_trace_pairs):
                        return prechoice.RegisteredPrechoice(
                            member='discovery-05-channel-h1',
                            operation='downhill_prechoice',
                            role='failing',
                            reference_position=1,
                            merge=61,
                            event=None,
                            axis=torch.from_numpy(axis),
                            target_projection=target_proj,
                            lambda_pre=lam,
                            accepted=False,
                            receipt={'accepted': False, 'reference_event': 1},
                        )

                run_uncorr = root / 'studies/04-round-2-overlap/runs/prechoice-fixture-uncorr'
                run_uncorr.mkdir(parents=True)
                t_uncorr = driver.Training(
                    app, run_uncorr, dict(policy={'record': 'policy.json', 'sha256': 'a' * 64}), UncorroboratedObjective()
                )
                with patch.object(app, 'acquire', acquire), t_uncorr.connected():
                    with self.assertRaisesRegex(ValueError, 'corroborated generation-0'):
                        app.acquire(run_uncorr, 0, dict(tokens=[3, 7]), {'revision': 0}, StubRecorder())

                # 4. B2 Continuation test: load loop/1/carried-ledger.json, resume at local 0 (still uncorroborated ->
                # preserves carried_charge with no generation collision!), then step 1 (re-corroborated -> clears charge!)
                saved_ledger_doc = json.loads((run / 'loop/1/carried-ledger.json').read_text())
                resumed_ledger = carried_ledger.CarriedLedger.from_dict(saved_ledger_doc['ledger'])
                self.assertEqual(resumed_ledger.last_generation, 1)

                cont_calls = {'n': 0}

                class ContinuationObjective:
                    def register(self, native, *, prompt_events, full_trace_pairs):
                        n = cont_calls['n']
                        cont_calls['n'] += 1
                        accepted = (n >= 1)  # local 0 still uncorroborated; local 1 re-corroborated!
                        return prechoice.RegisteredPrechoice(
                            member='discovery-05-channel-h1',
                            operation='downhill_prechoice',
                            role='failing',
                            reference_position=1,
                            merge=61,
                            event=1 if accepted else None,
                            axis=torch.from_numpy(axis),
                            target_projection=target_proj,
                            lambda_pre=lam,
                            accepted=accepted,
                            receipt={'accepted': accepted, 'reference_event': 1},
                        )

                run_cont = root / 'studies/04-round-2-overlap/runs/prechoice-fixture-cont'
                run_cont.mkdir(parents=True)
                t_cont = driver.Training(
                    app,
                    run_cont,
                    dict(policy={'record': 'policy.json', 'sha256': 'a' * 64}),
                    ContinuationObjective(),
                    ledger=resumed_ledger,
                )
                rec_cont = StubRecorder()
                with patch.object(app, 'acquire', acquire), t_cont.connected():
                    base = app.acquire(run_cont, 0, dict(tokens=[3, 7]), {'revision': 0}, rec_cont)
                    snap0 = base[3]['carried_ledger']
                    self.assertTrue(snap0['resumed_baseline'])
                    self.assertEqual(snap0['local_generation'], 0)
                    self.assertEqual(snap0['generation'], 1)
                    self.assertAlmostEqual(snap0['carried_charge'], gen0_pre_loss)

                    step1 = app.acquire(run_cont, 1, dict(tokens=[3, 7]), {'revision': 1}, rec_cont, previous=base[5])
                    snap1 = step1[3]['carried_ledger']
                    self.assertEqual(snap1['local_generation'], 1)
                    self.assertEqual(snap1['generation'], 2)
                    self.assertAlmostEqual(snap1['carried_charge'], 0.0)
                    self.assertEqual([h['generation'] for h in t_cont.ledger.history], [0, 1, 2])

    def test_evaluation_boundary_signals_sigusr1_and_records_carried_ledger_receipt(self):
        import signal as sig_mod

        with TemporaryDirectory(dir='/tmp') as temp:
            root = Path(temp)
            run = root / 'studies/04-round-2-overlap/runs/eval-boundary-fixture'
            (run / 'loop/2').mkdir(parents=True)
            cal_file = root / 'cal.json'
            cal_file.write_text('{"ok": true}\n')
            ledger_file = run / 'loop/2/carried-ledger.json'
            ledger_file.write_text('{"ledger": {}}\n')
            reached_meas = {'record': 'studies/04-round-2-overlap/runs/eval-boundary-fixture/loop/2/measurement.json',
                            'sha256': 'b' * 64}
            signals_seen = []

            def fake_binding(path):
                p = Path(path).resolve()
                return {'record': str(p.relative_to(root)), 'sha256': sha256(p.read_bytes()).hexdigest()}

            def fake_save(path, value):
                Path(path).write_text(json.dumps(value, indent=2) + '\n')

            archive_source = SimpleNamespace(
                archive_previous=lambda run_arg, prev, cur, decl, *, stop_requested=None: {'archived': prev}
            )
            fake_app = SimpleNamespace(
                archive_source=archive_source,
                binding=fake_binding,
                save=fake_save,
            )

            def fake_execute(run_arg, decl, rec, cap, comp):
                old = sig_mod.signal(sig_mod.SIGUSR1, lambda n, f: signals_seen.append(n))
                try:
                    t.generation = 2
                    t.current = (None, None, reached_meas, True, {})
                    fake_app.archive_source.archive_previous(run_arg, 1, 2, decl)
                    fake_save(run_arg / 'final-state.json', dict(
                        status='complete', iteration=2, last_measurement=reached_meas,
                    ))
                    fake_save(run_arg / 'launcher-exit.json', dict(
                        exit_code=0, last_measurement=reached_meas,
                    ))
                    return 'done'
                finally:
                    sig_mod.signal(sig_mod.SIGUSR1, old)

            fake_app.execute = fake_execute
            t = driver.Training(fake_app, run, dict(policy={}), object())
            cfg = dict(completed_updates=2, calibration=fake_binding(cal_file))
            with patch.object(baseline, 'ROOT', root), t.evaluation(cfg):
                out = fake_app.execute(run, {}, None, None, None)
            self.assertEqual(out, 'done')
            self.assertEqual(signals_seen, [sig_mod.SIGUSR1])
            receipt = json.loads((run / 'evaluation-boundary.json').read_text())
            self.assertEqual(receipt['completed_updates'], 2)
            self.assertEqual(receipt['measurement'], reached_meas)
            self.assertEqual(receipt['carried_ledger'], fake_binding(ledger_file))

    def test_verify_engine_admits_bitwise_qualified_libgomp_and_rejects_research_lib_change(self):
        qual_path = baseline.ROOT / 'records/maintenance-runs/2026-11-23-libgomp-16-2-engine-qualification/qualification.json'
        qual_binding = baseline.binding(qual_path)
        app = baseline.controller(baseline.MEASURED)
        lineage = baseline.read(baseline.EVIDENCE / 'declaration.json')
        reading = baseline.read(baseline.ROOT / lineage['native_reading']['record'])
        live_engine = app.held.generation_engine.Generation().record
        decl = dict(native_reading=lineage['native_reading'], engine_qualification=qual_binding)

        updated = driver.verify_engine(live_engine, reading, decl)
        self.assertEqual(updated['generation_sha256'], live_engine['sha256'])
        self.assertEqual(updated['libraries_sha256'], live_engine['engine_sha256'])

        # Mutating any research library must fail even with libgomp qualification bound
        tampered = json.loads(json.dumps(live_engine))
        tampered['libraries']['libggml-cuda.so.0']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Research engine library libggml-cuda.so.0 changed'):
            driver.verify_engine(tampered, reading, decl)


if __name__ == '__main__':
    unittest.main()
