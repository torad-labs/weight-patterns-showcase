"""Exercise the measured runner on CPU and temporary files; no real bucket or device."""
import ast
from contextlib import ExitStack, contextmanager, nullcontext
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pipeline.research_guard import archive_inputs as shared_archive
from pipeline.weight_edit import final_experiment as baseline, prechoice_trace_driver, trace_response
from tests.guard_fixture import copy_method
from tests.test_final_experiment import made, sample, signature


class RunnerArchiveTests(unittest.TestCase):
    def setUp(self):
        self.app = app = baseline.controller(baseline.MEASURED)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.run = self.root / 'fixture'
        self.run.mkdir()
        self.events = []
        self.state = SimpleNamespace(status='complete', iteration=0)
        self.state.rebind_complete_identity = lambda identity, **_: setattr(self.state, 'model_identity', identity)
        self.state.receipt = lambda: dict(status=self.state.status, iteration=self.state.iteration,
                                          model_identity=self.state.model_identity)
        self.completion = {}
        self.training = None
        self.declaration = dict(program=self.bind(app.__file__), implementation=[], whole_build_review={},
            plan={}, resume_checkpoint={}, start_fresh={}, loss_identity={}, eta=1.0,
            parameter_inventory=[], cpu_threads=1, native_context=1,
            storage=dict(capture_reserve_bytes=0, free_floor_bytes=0))
        spec = app.full_state.TensorSpec('fixture.weight', (1,), 'f32', 0)
        archive_source = SimpleNamespace(archive_previous=lambda *_, **__: dict(archives=[]))
        engine_record = dict(sha256='fixture', engine_sha256='libraries')
        held = SimpleNamespace(working_identity=app.held.working_identity,
            checked=lambda root, receipt, **_: json.loads((root / receipt['record']).read_text()) if 'record' in receipt
                                             else dict(eta=1.0, capture={}),
            frozen=lambda _: None,
            generation_engine=SimpleNamespace(Generation=lambda: SimpleNamespace(record=engine_record)))
        reference = SimpleNamespace(merges=1)
        ident = app.full_loss_maps.LossIdentity('fixture', 'a'*64, 'b'*64, 'fixture')
        inputs = dict(member='fixture')
        original = dict(model_sha256='c'*64, tensors={}, architecture={}, forward=dict(record='model.py'))
        reading = dict(merges=[0], generation_sha256='fixture', libraries_sha256='libraries')
        cases = [dict(id='fixture', tokens=[0], max_tokens=1)]

        def checked(root, receipt, **kwargs):
            if receipt is self.declaration['start_fresh']:
                return {'capture': {'synthetic_capture': True}}
            if receipt.get('synthetic_capture'):
                return {'cases': {'synthetic_cases': True}}
            if receipt.get('synthetic_cases'):
                return cases
            return old_checked(root, receipt, **kwargs)

        old_checked = held.checked
        held.checked = checked

        def local_path(name):
            return self.root / 'controller.lock' if str(name).endswith('/weight-patterns-controller.lock') else Path(name)

        def checkpoint(path):
            self.events.append(('checkpoint', self.state.iteration))
            path.mkdir()
            app.save(path / 'state.json', self.state.receipt())

        self.state.checkpoint = checkpoint
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.multiple(app, ROOT=self.root, Path=local_path, binding=self.bind,
            source_files=lambda: [], held=held, load_inputs=lambda _: (inputs, original, reading),
            continuation=SimpleNamespace(validate=lambda *_: True, seed=lambda _: dict(file='seed', model_sha256='seed'),
                remainder_inventory=lambda *_: None, restore=lambda *_, **__: self.state),
            factory=SimpleNamespace(memory_model=lambda *_: os.open(os.devnull, os.O_RDONLY)),
            state_specs=lambda *_: ([], [spec]), load_reference=lambda _: (reference, ident),
            load_module=lambda *_: SimpleNamespace(Model=lambda *_, **__: SimpleNamespace(width=1, layers=1)),
            graph_for=lambda *_: SimpleNamespace(parameter_model=None), propose=self.propose, install=self.install,
            acquire=self.acquire, publish_maps=lambda *_, **__: None, parameter_report=lambda *_: []))
        patches.enter_context(patch.object(app, 'archive_source', archive_source, create=True))
        # Feed the declaration guard its synthetic fixture configuration without
        # ever exposing a GPU to the process or using the live controller lock.
        patches.enter_context(patch.object(app, 'os', SimpleNamespace(
            environ=dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0'),
            getuid=os.getuid, getpid=os.getpid, close=os.close)))
        patches.enter_context(patch.object(app.legacy, 'card', nullcontext))
        patches.enter_context(patch.object(app.legacy.reclaim, 'free', self.reclaim))
        patches.enter_context(patch.object(app.full_parameters, 'inventory', return_value=()))
        patches.enter_context(patch.object(app.full_loss_maps, 'response_comparison', return_value={}))
        patches.enter_context(patch.object(app.full_loss_maps, 'correspondence_changes', return_value={}))
        patches.enter_context(patch.object(torch.cuda, 'empty_cache', return_value=None))
        self.on_propose = lambda step: step <= 2
        self.recorder = app.Recorder(self.run / 'observability/events.jsonl')
        self.addCleanup(self.recorder.close)

    def bind(self, target):
        path = Path(target)
        if path == Path(self.app.__file__):
            return dict(record='runner.py', sha256='fixture')
        return dict(record=path.relative_to(self.root).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def propose(self, graph, history, reference, pairs, measured, state, eta, recorder):
        step = history[0] + 1
        self.events.append(('proposal', step))
        ready = self.on_propose(step)
        return dict(status='ready' if ready else 'no further direction', gradient_norm_squared=1.0,
            candidate_chunk_hashes={}, applied_length=1.0, gradient_diagnostics={},
            changed_values=1, continuous_moments=[], installed_moments=[]), {} if ready else None

    def install(self, state, parameter_model, graph, direction, length, hashes, next_identity):
        state.iteration = next_identity['generation']
        state.model_identity = next_identity
        self.events.append(('install', state.iteration))
        return dict(transition={'committed': {}})

    def acquire(self, run, number, fd, reference, loss_identity, case, cases_binding, engine,
                inputs, reading, model_identity, previous, recorder, budget):
        self.events.append(('acquire', number))
        step = run / 'loop' / str(number)
        step.mkdir(parents=True, exist_ok=True)
        measured = dict(objective=1.0, model_identity=model_identity)
        record = step / 'measurement.json'
        self.app.save(record, measured)
        handoff = self.bind(record)
        if self.training is not None:
            self.training.generation = number
            self.training.current = measured, None, handoff, True, None
            self.app.save(step / 'carried-ledger.json', {})
        return {}, (), (number,), measured, step, handoff, True, None

    def reclaim(self, records):
        self.events.append(('reclaim', tuple(records)))

    def execute(self, archive):
        self.app.archive_source.archive_previous = archive
        self.app.execute(self.run, self.declaration, self.recorder, SimpleNamespace(coverage=lambda _: None),
                         self.completion)

    def final(self):
        return json.loads((self.run / 'final-state.json').read_text())

    def test_worker_overlaps_proposal_but_finishes_before_the_next_capture(self):
        next_proposal = threading.Event()
        card_released = threading.Event()

        @contextmanager
        def card():
            try:
                yield
            finally:
                if next_proposal.is_set():
                    card_released.set()

        def propose(step):
            if step == 2:
                next_proposal.set()
            return step <= 2

        def archive(run, previous, current, declaration, *, stop_requested):
            self.assertNotEqual(threading.get_ident(), threading.main_thread().ident)
            if current == 1:
                self.assertTrue(next_proposal.wait(3), 'archive blocked the next proposal')
                self.assertTrue(card_released.wait(3), 'the archive wait kept the card locked')
                self.assertNotIn(('acquire', 2), self.events)
            self.events.append(('archive', current))
            return dict(archives=[])

        self.on_propose = propose
        with patch.object(self.app.legacy, 'card', card):
            self.execute(archive)
        self.assertLess(self.events.index(('archive', 1)), self.events.index(('acquire', 2)))
        self.assertLess(self.events.index(('archive', 2)), self.events.index(('checkpoint', 2)))
        starts = [row for row in map(json.loads, self.recorder.path.read_text().splitlines())
                  if row['event'] == 'span_start']
        steps = {row['attributes']['training_step']: row for row in starts if row['name'] == 'training.step'}
        archives = [row for row in starts if row['name'] == 'storage.archive_consumed']
        self.assertEqual([row['attributes']['training_step'] for row in archives], [1, 2])
        for row in archives:
            step = steps[row['attributes']['training_step']]
            self.assertEqual(row['parent_trace_id'], step['trace_id'])
            self.assertEqual(row['attributes']['parent_span_id'], step['span_id'])

    def test_reclaim_after_step_end_stays_in_a_complete_detached_trace(self):
        app = self.app
        spec = importlib.util.spec_from_file_location('runner_trace_capture', app.SELF / 'capture.py')
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        capture = source.Capture(self.recorder)
        next_step = threading.Event()

        def propose(step):
            if step == 2:
                next_step.set()
            return step == 1

        def archive(run, previous, current, declaration, *, stop_requested):
            self.assertTrue(next_step.wait(3), 'reclaim must happen after step 1 ended')
            (run / 'trace-archives' / str(previous)).mkdir(parents=True)
            return dict(archives=[dict(record='archive-one')])

        self.on_propose = propose
        with patch.object(app.legacy.reclaim, 'free', capture.wrap(self.reclaim, 'storage.release_handles')):
            with self.recorder.span('research.invocation', detached=True):
                self.execute(archive)
        self.recorder.close()

        # Execute the exporter’s real, pure validator without pulling MLflow
        # into the runner's CPU-only dependency set.
        source_file = baseline.ROOT / 'tools/box-image/bin/wp_trace_export.py'
        function = next(body for body in ast.parse(source_file.read_text()).body
                        if isinstance(body, ast.FunctionDef) and body.name == 'complete_tree')
        exporter = SimpleNamespace()
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_file), 'exec'), vars(exporter))
        traces = {}
        starts = {}
        for row in map(json.loads, self.recorder.path.read_text().splitlines()):
            if row['event'] not in ('span_start', 'span_end'):
                continue
            traces.setdefault(row['trace_id'], {}).setdefault(row['span_id'], {})[row['event']] = row
            if row['event'] == 'span_start' and row['name'].startswith('storage.'):
                starts[row['name']] = row
        for trace_id, spans in traces.items():
            self.assertIsNotNone(exporter.complete_tree(spans), trace_id)
        archive_start = starts['storage.archive_consumed']
        reclaim_start = starts['storage.release_handles']
        self.assertEqual(reclaim_start['trace_id'], archive_start['trace_id'])
        self.assertEqual(reclaim_start['parent_id'], archive_start['span_id'])

    def test_archive_failure_and_runner_failure_both_surface_after_final_drain(self):
        started = threading.Event()

        def propose(step):
            if step == 2:
                self.assertTrue(started.wait(3))
                raise ValueError('proposal failed')
            return True

        def archive(run, previous, current, declaration, *, stop_requested):
            started.set()
            # The simulated readback failure has already happened; exiting
            # the main loop must not replace it with a successful result.
            raise OSError('archive failed independently')

        self.on_propose = propose
        with self.assertRaisesRegex(OSError, 'archive failed independently') as caught:
            self.execute(archive)
        self.assertRegex(str(caught.exception.__context__), 'proposal failed')
        self.assertEqual(self.final()['reason'], 'ValueError: proposal failed')
        self.assertEqual(self.final()['iteration'], 1)
        self.assertEqual(self.completion['status'], 'FAILED')

    def test_archive_failure_leaves_the_last_measured_checkpoint_and_is_not_swallowed(self):
        def archive(*_, **__):
            raise OSError('readback failed')

        with self.assertRaisesRegex(OSError, 'readback failed'):
            self.execute(archive)
        self.assertEqual(self.completion['status'], 'FAILED')
        self.assertEqual(self.final()['iteration'], 1)
        self.assertNotIn(('acquire', 2), self.events)
        self.assertNotIn(('install', 2), self.events)

    def test_archive_failure_surfaces_when_the_next_proposal_has_no_direction(self):
        self.on_propose = lambda step: step == 1

        def archive(*_, **__):
            raise RuntimeError('upload failed')

        with self.assertRaisesRegex(RuntimeError, 'upload failed'):
            self.execute(archive)
        self.assertEqual(self.final()['reason'], 'RuntimeError: upload failed')
        self.assertEqual(self.completion['status'], 'FAILED')

    def test_sigusr1_drains_reclaim_before_checkpoint(self):
        def archive(run, previous, current, declaration, *, stop_requested):
            (run / 'trace-archives' / str(previous)).mkdir(parents=True)
            signal.raise_signal(signal.SIGUSR1)
            return dict(archives=[dict(record='archive-one')])

        self.execute(archive)
        self.assertEqual(self.final()['iteration'], 1)
        self.assertEqual(self.final()['stop_signals'], [signal.SIGUSR1])
        self.assertEqual(self.completion['status'], 'FINISHED')
        self.assertLess(self.events.index(('reclaim', ('archive-one',))), self.events.index(('checkpoint', 1)))

    def test_group_archive_hook_runs_to_its_stop_before_another_proposal(self):
        self.declaration['group_contrast'] = {'fixture': True}

        def archive(*_, **__):
            signal.raise_signal(signal.SIGUSR1)
            return dict(archives=[])

        self.execute(archive)
        self.assertEqual(self.final()['iteration'], 1)
        self.assertNotIn(('proposal', 2), self.events)

    def test_real_prechoice_evaluation_hook_stops_at_its_archived_measurement(self):
        boundary = dict(completed_updates=1, calibration={'record': 'fixture', 'sha256': 'calibration'})
        self.declaration['prechoice_evaluation_boundary'] = boundary
        self.training = prechoice_trace_driver.Training(self.app, self.run, {}, None, boundary)
        with self.training.evaluation(boundary):
            self.execute(lambda *_, **__: dict(archives=[]))
        result = json.loads((self.run / 'evaluation-boundary.json').read_text())
        self.assertEqual(result['measurement'], self.bind(self.run / 'loop/1/measurement.json'))
        self.assertEqual(self.final()['iteration'], 1)
        self.assertEqual(self.final()['stop_signals'], [signal.SIGUSR1])
        self.assertNotIn(('proposal', 2), self.events)


class TransferTests(unittest.TestCase):
    def setUp(self):
        app = baseline.controller(baseline.MEASURED)
        wrapper = app.load_module('runner_speedups_archive', app.SELF / 'archive.py')
        self.workflow = wrapper.legacy
        self.tool = self.workflow.archive
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        method = copy_method(self.root)
        self.run = self.root / method['runs_root'] / 'fixture'
        self.active = self.root / method['runs_root'] / 'other-active'
        self.workflow.save(self.active / 'declaration.json', {'inputs': []})
        registry = self.root / self.tool.archives.REGISTRY
        self.workflow.save(registry / self.tool.archives.EXCLUDED,
                           dict(sealed_name_prefixes=['reserved'], no_fit_answers=['outside-fixture']))
        self.declaration = {'consumed_trace_archive': dict(
            active_runs=[self.run.name, self.active.name], observer_state='fixture-observer',
            observer_interval_seconds=1, retained_steps=[])}
        self.workflow.save(self.run / 'declaration.json', self.declaration)
        self.paths = {}
        for number in (0, 1):
            step = self.run / 'loop' / str(number)
            identity = dict(kind='native-working-revision/1', run=self.run.relative_to(self.root).as_posix(),
                            generation=number, original_sha256='a'*64)
            capture = step / 'capture/capture.json'
            streams = {}
            for stream in self.workflow.STREAMS:
                path = step / 'capture/raw/member' / stream
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((stream + str(number)).encode())
                streams[stream] = self.binding(path)
                self.paths[number, stream] = path
            self.workflow.save(capture, dict(model_identity=identity, raw=streams))
            self.workflow.save(step / 'measurement.json', dict(step=number, generation=number, complete=True,
                ended=True, member='member', model_identity=identity, capture=self.binding(capture)))
        self.workflow.save(self.run / 'loop/1/proposal.json',
            {'source_observation': self.binding(self.run / 'loop/0/measurement.json')})
        self.remote = {}
        self.commands = []
        self.fail = self.new_input_during_verify = False

    def binding(self, path):
        return dict(record=path.relative_to(self.root).as_posix(), sha256=self.workflow.digest(path))

    def bucket(self, args, *, env, **_):
        _, service, verb, *paths = args
        self.assertEqual(service, 'traces')
        store = Path(env['TORAD_RESEARCH_TRACES'])
        ordered = [(file, (store / file).read_bytes()) for file in paths]
        self.commands.append((verb, [Path(path).name for path in paths]))
        if verb == 'upload':
            self.assertNotIn('TORAD_RESEARCH_CACHE_READ_ALLOWLIST', env)
            self.remote.update(ordered)
            return subprocess.CompletedProcess(args, 0, 'sent both files\n', '')
        self.assertEqual(verb, 'verify')
        allowed = self.workflow.read(env['TORAD_RESEARCH_CACHE_READ_ALLOWLIST'])
        self.assertEqual(set(allowed), {str(store / file) for file in paths})
        self.assertNotIn('TORAD_RESEARCH_RESTORED_ARCHIVE', env)
        if self.new_input_during_verify:
            self.workflow.save(self.active / 'declaration.json',
                {'inputs': [self.paths[0, 'stream.jsonl'].relative_to(self.root).as_posix()]})
        said = []
        for file, data in ordered:
            self.assertEqual(allowed[str(store / file)], self.workflow.cache.identity((store / file).stat()))
            if data != self.remote[file] or (self.fail and file.endswith('stream.jsonl')):
                said.append('FAILED  ' + file)
            else:
                said.append(f'verified  {file}  {len(data)} B')
        return subprocess.CompletedProcess(args, int(any(line.startswith('FAILED') for line in said)),
                                           '\n'.join(said), '')

    def archive(self):
        guard = self.tool.archives.guard()
        with patch.object(self.workflow, 'published', return_value={'published': 'synthetic'}), \
             patch.object(self.tool.subprocess, 'run', side_effect=self.bucket), \
             patch.object(guard, 'load_runs', wraps=guard.load_runs) as scan:
            receipt = self.workflow.archive_previous(self.run, 0, 1, self.declaration)
        self.assertEqual(scan.call_count, 2)  # one admission view, one fresh post-readback view
        return receipt

    def test_batches_both_streams_and_keeps_each_independent_verified_receipt(self):
        result = self.archive()
        self.assertEqual(self.commands, [('upload', list(self.workflow.STREAMS)), ('verify', list(self.workflow.STREAMS))])
        self.assertEqual(result['phase'], 'complete')
        for archive in result['archives']:
            name = archive['record']
            record, issues = self.tool.one(self.root, name)
            self.assertEqual(issues, [])
            self.assertIsNotNone(record['remote_bytes_verified'])
            path = self.root / record['input']
            self.assertFalse(path.exists())
            self.assertTrue(self.paths[1, path.name].exists())
        self.commands.clear()
        self.assertEqual([a['release']['already_gone'] for a in self.archive()['archives']], [1, 1])
        self.assertEqual(self.commands, [])

    def test_direct_operator_batches_without_touching_inherited_transfer_settings(self):
        self.workflow.archive = self.tool = shared_archive
        parent = {'TORAD_RESEARCH_CACHE_READ_ALLOWLIST': 'parent-allowlist',
                  'TORAD_RESEARCH_RESTORED_ARCHIVE': 'parent-archive.json'}
        bucket = self.bucket

        def observed(*args, **kwargs):
            self.assertEqual({name: os.environ[name] for name in parent}, parent)
            return bucket(*args, **kwargs)

        with patch.dict(os.environ, parent), patch.object(self, 'bucket', observed):
            receipt = self.archive()
            self.assertEqual({name: os.environ[name] for name in parent}, parent)
        self.assertEqual(len(receipt['archives']), 2)
        self.assertEqual(self.commands, [('upload', list(self.workflow.STREAMS)),
                                         ('verify', list(self.workflow.STREAMS))])

    def test_one_inventory_can_verify_with_a_local_restore_receipt(self):
        result = self.archive()
        name = result['archives'][0]['record']
        record, errors = self.tool.one(self.root, name)
        self.assertEqual(errors, [])
        target = self.root / record['input']
        target.write_bytes(self.remote[record['bucket']['location']])
        stamp = self.workflow.cache.identity(target.stat())
        self.tool.archives.stamp(self.root, record, {'.': stamp})
        allow = self.root / 'allow.json'
        self.workflow.save(allow, {str(target): stamp})

        def verify(args, *, env, **_):
            self.assertEqual(env.get('TORAD_RESEARCH_RESTORED_ARCHIVE'), name)
            self.assertEqual(env.get('TORAD_RESEARCH_CACHE_READ_ALLOWLIST'), str(allow))
            self.assertEqual(args[-1], record['bucket']['location'])
            return subprocess.CompletedProcess(args, 0, f'verified  {args[-1]}  {stamp["bytes"]} B', '')

        with patch.dict(os.environ, {'TORAD_RESEARCH_RESTORED_ARCHIVE': 'parent.json'}), \
             patch.object(self.tool.subprocess, 'run', side_effect=verify):
            self.assertEqual(self.tool.verify(self.root, name, cache_allowlist=allow, restored_archive=name), [])
            self.assertEqual(os.environ['TORAD_RESEARCH_RESTORED_ARCHIVE'], 'parent.json')

    def test_no_stream_leaves_if_either_readback_fails(self):
        self.fail = True
        with self.assertRaisesRegex(RuntimeError, 'readback failed'):
            self.archive()
        self.assertTrue(all(file.is_file() for file in self.paths.values()))

    def test_active_input_added_during_readback_prevents_both_releases(self):
        self.new_input_during_verify = True
        with self.assertRaisesRegex(ValueError, 'active declared input'):
            self.archive()
        self.assertTrue(all(file.is_file() for file in self.paths.values()))


class IndexTests(unittest.TestCase):
    def test_fresh_measurement_turns_are_reused_in_the_overlay(self):
        app = baseline.controller(baseline.MEASURED)
        before = torch.tensor([[2., 1.], [1., 2.], [1., 1.]])
        after = before + torch.tensor([[1., 0.], [0., 1.], [1., 2.]])
        native = {'incoming': [before]*3, 'merged': [after]*3}
        turns = app.turn_pair.turns(native, expected_merges=3)
        reference = app.vector_chance.Reference([turn * .8 for turn in turns],
            [torch.full((3,), 1e-10, dtype=torch.float64) for _ in turns], expected_merges=3)
        ident = app.full_loss_maps.LossIdentity('fixture', 'a'*64, 'b'*64, 'fixture')

        old_measure = app.held.turn_correction.measurement
        measured_turns = []

        def measure(reference, candidate, pairs):
            self.assertIs(candidate, native)
            self.assertIsNone(app.current_turns_for(dict(candidate)))
            measured_turns.append(app.current_turns_for(candidate))
            return old_measure(reference, candidate, pairs)

        def capture(fd, path, *args):
            raw = path / 'raw/member'
            raw.mkdir(parents=True)
            app.save(path / 'capture.json', {})
            app.save(raw / 'result.json', {})

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            run = root / 'fixture'
            run.mkdir()
            stack.enter_context(patch.object(app, 'ROOT', root))
            stack.enter_context(patch.object(app.factory, 'capture', side_effect=capture))
            stack.enter_context(patch.object(app.held, 'raw_forward', return_value=native))
            stack.enter_context(patch.object(app.held.turn_correction, 'measurement', side_effect=measure))
            stack.enter_context(patch.object(app.legacy.native_events, 'answer_of', return_value={
                'tokens': [3], 'steps': 1, 'ended_by_itself': True}))
            stack.enter_context(patch.object(app.full_loss_maps, 'render_loss_views'))
            overlay = stack.enter_context(patch.object(app.full_loss_maps, 'render_cell_overlay'))
            turn_reads = stack.enter_context(patch.object(app.turn_pair, 'turns', wraps=app.turn_pair.turns))
            recorder = app.Recorder(root / 'events.jsonl')
            stack.callback(recorder.close)
            acquired = app.acquire(run, 0, None, reference, ident, {'id': 'member', 'tokens': [0, 1, 2], 'max_tokens': 1},
                {'record': 'unused.cases'}, None, {'member': 'member'}, {'merges': [0, 1, 2]},
                {'revision': 0}, None, recorder, {'free_required_bytes': 0})
            self.assertEqual(len(acquired), 8)
            self.assertIs(acquired[-2], True)
            self.assertIs(acquired[0], native)
            self.assertIs(measured_turns[0], acquired.current_turns)
            self.assertIsNone(app.current_turns_for(native))
            for expected, actual in zip(turns, acquired.current_turns, strict=True):
                self.assertTrue(torch.equal(actual, expected))
            app.publish_maps(run, 0, acquired[-1], recorder, reference=reference, native=native,
                             inventory=[], current_turns=acquired.current_turns)
            self.assertIs(overlay.call_args.args[2], acquired.current_turns)
            self.assertEqual(turn_reads.call_count, 1)

    def test_one_json_decode_per_record_with_same_legacy_geometry_and_checks(self):
        app = baseline.controller(baseline.MEASURED)
        labels = ['inp_scaled'] + [f'{part}-{layer}' for layer in range(2)
            for part in ('attn_post_norm', 'ffn_post_norm', 'per_layer_embd_out')]
        rows = [dict(label=label, name=label, call=call, microbatch=0, positions=positions, native_type='f32',
                     microbatch_count=len(positions), shape=[4, len(positions), 1, 1], operation='MUL',
                     token_axis=1, strides=[4, 16, 16*len(positions), 16*len(positions)])
                for call, positions in enumerate(([0, 1], [2])) for label in labels]
        rows.insert(1, {'label': 'ignored-by-all-four-readers'})
        with tempfile.TemporaryDirectory() as folder:
            index = Path(folder) / 'stream.jsonl'
            index.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            geometry = dict(events=3, width=4, layers=2)
            expected = (app.full_parameters.shared_calls_from_index(index, events=3, width=4),
                app.legacy.precision.calls_from_index(index, **geometry),
                app.legacy.projection_geometry.calls_from_index(index, **geometry),
                app.legacy.projection_geometry.projection.calls_from_index(index, **geometry))
            with patch.object(app.json, 'loads', wraps=json.loads) as decode:
                actual = app.call_geometry(index, **geometry)
            self.assertEqual(actual, expected)
            self.assertEqual(decode.call_count, len(rows))
            rows[2]['strides'] = [4, 16, 16, 16]
            index.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'attention boundary metadata'):
                app.call_geometry(index, **geometry)


    def test_merged_geometry_hooks_preserve_defaults_and_scope_ordered_key_rows(self):
        app = baseline.controller(baseline.MEASURED)
        labels = ('inp_scaled', 'Kcur_pos-1', 'ffn_post_norm-0', 'Kcur_pos-0', 'attn_post_norm-0',
                  'per_layer_embd_out-0')
        records = [dict(label=name, name=name, call=0, microbatch=0, positions=[0], native_type='f32',
                        microbatch_count=1, shape=[2,1,1,1], operation='MUL', token_axis=1,
                        strides=[4,8,8,8]) for name in labels]

        def shared(path, *, events, width, stream_records=None):
            self.assertEqual(list(stream_records), [records[0]])
            return ((0,),)

        def ffn(path, default='positional default', *, events, layers, width, strict=True):
            self.assertEqual(default, 'positional default')
            self.assertIs(strict, True)
            with open(path) as source:
                self.assertEqual([json.loads(row) for row in source], [records[2]])
            return {0: []}

        def parameters(*args, pinned_prefetch=False, **kwargs):
            self.assertIs(pinned_prefetch, True)
            return SimpleNamespace()

        def graph(model, history, native):
            self.assertEqual(tuple(app.current_k_stream_records(raw)), (records[1], records[3]))
            self.assertIsNone(app.current_k_stream_records(raw / 'different'))
            return model

        with tempfile.TemporaryDirectory() as folder, ExitStack() as patches:
            raw = Path(folder)
            (raw / 'stream.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
            patches.enter_context(patch.object(app.full_parameters, 'shared_calls_from_index', shared))
            patches.enter_context(patch.object(app.legacy.precision, 'calls_from_index', ffn))
            patches.enter_context(patch.object(app.full_parameters, 'ParameterModel', parameters))
            patches.enter_context(patch.object(app.legacy.precision, 'Model', lambda source, *_, **__: source))
            patches.enter_context(patch.object(app.legacy.projection_adapter, 'Model', lambda source, *_: source))
            patches.enter_context(patch.object(app.full_graph, 'Graph', graph))
            patches.enter_context(patch.object(app, 'forward_functions', return_value={}))
            self.assertIsNone(app.current_k_stream_records(raw))
            app.graph_for(SimpleNamespace(width=2, layers=1), SimpleNamespace(required_rows=lambda *a: (0,)),
                          (0,), {}, raw, {'ffn_precision_policy': {'batch_single_column': False}})
            self.assertIsNone(app.current_k_stream_records(raw))
            malformed = {'label': None}
            with (raw / 'stream.jsonl').open('a') as index:
                index.write(json.dumps(malformed) + '\n')
            key_records = []
            app.call_geometry(raw / 'stream.jsonl', events=1, layers=1, width=2, key_records=key_records)
            self.assertEqual(key_records, [records[1], records[3], malformed])


class PreviewTests(unittest.TestCase):
    def test_retained_preview_is_installed_once_with_unchanged_sync_disabled(self):
        app = baseline.controller(baseline.MEASURED)
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile(dir=directory) as native, ExitStack() as stack:
            folder = Path(directory)
            native.write(np.array([1., 2.], dtype='<f4').tobytes())
            native.flush()
            spec = app.full_state.TensorSpec('weight', (2,), 'f32', 0)
            state = app.full_state.FullState(native.fileno(), [spec], model_identity={'step': 0},
                                             base_identity={'fixture': True}, chunk_elements=1)
            model = SimpleNamespace(weights={'weight': torch.tensor([1., 2.])})
            graph = SimpleNamespace(leaves=('weight',), w=model.weights, parameter_rows={}, forward=lambda: None)
            measured = {'objective': .25, 'outside': 1, 'pair_merge_cells': 1}
            gradient = app.full_graph.Gradient({'weight': torch.tensor([2., 4.])}, measured, 20., 0.,
                                               {'weight': {'gradient_was_none': False}})
            recorder = app.Recorder(folder / 'events.jsonl')
            stack.callback(recorder.close)
            retained = []
            lifecycle = []
            jvp_options = []

            @contextmanager
            def retain_preview(*, directory):
                self.assertEqual(directory, folder)
                lifecycle.append('opened')
                try:
                    yield retained
                finally:
                    lifecycle.append('closed')

            old_preview, old_begin = state.preview, state.begin

            def preview(name, direction, length, *, rows, retained):
                self.assertIsNotNone(retained)
                for chunk in old_preview(name, direction, length, rows=rows):
                    retained.append(chunk)
                    yield chunk

            def begin(selections, *, expected_identity, next_identity, sync, sync_unchanged=True):
                self.assertFalse(sync_unchanged)
                lifecycle.append('begun')
                old_begin(selections, expected_identity=expected_identity, next_identity=next_identity, sync=sync)

            def install_previewed(cached):
                self.assertIs(cached, retained)
                self.assertNotIn('closed', lifecycle)
                lifecycle.append('installed')
                for chunk in cached:
                    state.install(chunk)

            def response(graph, history, direction, residual, **measure_options):
                jvp_options.append(measure_options)
                return trace_response.Step(.25, -.5, .25, 1., 0., 'proposal')

            stack.enter_context(patch.object(state, 'retain_preview', retain_preview, create=True))
            stack.enter_context(patch.object(state, 'preview', preview))
            stack.enter_context(patch.object(state, 'begin', begin))
            stack.enter_context(patch.object(state, 'install_previewed', install_previewed, create=True))
            stack.enter_context(patch.object(app.full_graph, 'weight_gradient', return_value=gradient))
            stack.enter_context(patch.object(app.full_graph, 'directional_response', response))
            with app.proposal_options({}, scratch=folder):
                proposal, direction = app.propose(graph, (0,), SimpleNamespace(merges=1), (), measured, state, .5, recorder)
                self.assertEqual(lifecycle, ['opened'])
                with self.assertRaisesRegex(ValueError, 'differs from the source proposal'):
                    app.install(state, model, graph, direction, .5, {}, {'step': 1})
                receipt = app.install(state, model, graph, direction, .5, proposal['candidate_chunk_hashes'], {'step': 1})
            self.assertEqual(receipt['model_identity'], {'step': 1})
            self.assertEqual(os.pread(native.fileno(), 8, 0), np.array([2., 4.], dtype='<f4').tobytes())
            self.assertEqual(lifecycle, ['opened', 'begun', 'installed', 'closed'])
            self.assertEqual(jvp_options, [dict(verify_finite=False, skip_zero_tangents=True)] * 2)

    def test_dense_native_spill_and_source_tamper_cannot_change_the_candidate(self):
        app = baseline.controller(baseline.MEASURED)
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile(dir=folder) as native:
            baseline_bytes = np.array([1., 2., 3., 4.], dtype='<f4').tobytes()
            native.write(baseline_bytes)
            native.flush()
            spec = app.full_state.TensorSpec('weight', (4,), 'f32', 0)
            state = app.full_state.FullState(native.fileno(), [spec], model_identity={'step': 0},
                base_identity={'fixture': True}, chunk_elements=2)
            graph = SimpleNamespace(leaves=('weight',), w={'weight': torch.ones(4)}, parameter_rows={})
            parameter_model = SimpleNamespace(weights={'weight': torch.tensor([1., 2., 3., 4.])})
            direction = {'weight': torch.full((4,), 10.)}
            prepared = app.PreparedInstall(state, 1., folder)
            self.addCleanup(prepared.close)
            _, _, hashes = app.preview(state, graph, direction, 1., prepared=prepared)
            self.assertIsNotNone(prepared.spill)
            self.assertFalse(direction)  # its memory was exchanged for candidate remainders
            os.pwrite(native.fileno(), np.array([9.], dtype='<f4').tobytes(), 0)
            with self.assertRaisesRegex(ValueError, 'source span changed after preview'):
                app.install(state, parameter_model, graph, prepared, 1., hashes, {'step': 1})
            self.assertEqual(os.pread(native.fileno(), 12, 4), baseline_bytes[4:])

    def test_single_preview_matches_original_install_on_35_block_cpu_model(self):
        torch.set_num_threads(1)
        app = baseline.controller(baseline.MEASURED)
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            fixture = made(Path(temp))
            fixture.a['final_logit_softcapping'] = 30.0
            seed_file = Path(fixture.file)
            seed = seed_file.read_bytes()
            base = {'fixture_sha256': hashlib.sha256(seed).hexdigest()}
            _, specs = app.state_specs(fixture.tensors, fixture.a)
            recorder = app.Recorder(Path(temp) / 'events.jsonl')
            stack.callback(recorder.close)
            reference = None
            installed = []
            for single_pass in (False, True):
                fd = app.factory.memory_model(seed_file, base['fixture_sha256'])
                stack.callback(os.close, fd)
                fixture.file = Path(f'/proc/self/fd/{fd}')
                state = app.full_state.FullState(fd, specs, model_identity={'revision': 0},
                    base_identity=base, chunk_elements=max(s.size for s in specs if not s.sparse_rows))
                history, _, parameters, native = sample(app, fixture, state)
                if reference is None:
                    turns = app.turn_pair.turns(native, expected_merges=105)
                    reference = app.vector_chance.Reference([turn * .9 for turn in turns], [
                        torch.full((len(turn),), 1e-10, dtype=torch.float64) for turn in turns], expected_merges=105)
                pairs = app.held.turn_correction.correspondence(reference, native)
                before = app.held.turn_correction.measurement(reference, native, pairs)
                graph = app.full_graph.Graph(parameters, history, native)
                context = app.proposal_options({}) if single_pass else nullcontext()
                with patch.object(state, 'preview', wraps=state.preview) as rounds, context:
                    proposal, direction = app.propose(graph, history, reference, pairs, before, state, .2, recorder)
                    self.assertEqual(proposal['status'], 'ready')
                    self.assertGreater(proposal['changed_values'], 0)
                    self.assertEqual(proposal['local_gradient_diagnostic'], {'status': 'disabled_by_default'})
                    receipt = app.install(state, parameters, graph, direction, proposal['applied_length'],
                                          proposal['candidate_chunk_hashes'], {'revision': 1})
                self.assertEqual(rounds.call_count, len(specs) * (1 if single_pass else 2))
                checkpoint = Path(temp) / str(single_pass)
                state.checkpoint(checkpoint)
                manifest = json.loads((checkpoint / 'state.json').read_text())
                fresh = sample(app, fixture, state)[-1]
                fresh_loss = app.held.turn_correction.measurement(reference, fresh,
                    app.held.turn_correction.correspondence(reference, fresh))
                installed.append((fixture.file.read_bytes(), (checkpoint / manifest['remainder']['file']).read_bytes(),
                    signature(parameters.weights.values()), receipt, fresh_loss, proposal['candidate_chunk_hashes'],
                    proposal['continuous_moments'], proposal['installed_moments']))
            self.assertEqual(installed[0], installed[1])
            self.assertEqual(seed_file.read_bytes(), seed)

    def test_retained_preview_creates_no_scratch_files_and_matches_unretained_including_signed_zero(self):
        app = baseline.controller(baseline.MEASURED)
        specs = (
            app.full_state.TensorSpec('bf16_w', (4,), 'bf16', 0),
            app.full_state.TensorSpec('f32_w', (4,), 'f32', 8),
            app.full_state.TensorSpec('zero_w', (4,), 'bf16', 24),
        )
        original = (
            app.full_state._bf16_bytes(np.array([0., -0., 1., 2.], '<f4'))
            + np.array([0., -0., 1., 2.], '<f4').tobytes()
            + app.full_state._bf16_bytes(np.array([1., 2., 3., 4.], '<f4'))
        )
        # Include +0.0 -> -0.0 native flip (subnormal negative in bf16 flushes to -0.0 -> dx = -0.0)
        base_directions = {
            'bf16_w': np.array([-2**-149, 0., .25, 2**-20], '<f4'),
            'f32_w': np.array([-2**-149, 0., .25, 2**-30], '<f4'),
            'zero_w': np.zeros(4, '<f4'),
        }
        results = []
        with tempfile.TemporaryDirectory() as folder:
            for use_retained in (False, True):
                scratch = Path(folder) / f'scratch-{use_retained}'
                scratch.mkdir()
                with tempfile.TemporaryFile() as native:
                    native.write(original)
                    native.flush()
                    state = app.full_state.FullState(
                        native.fileno(), specs, model_identity={'step': 0},
                        base_identity={'fixture': True}, chunk_elements=4)
                    weights = {
                        'bf16_w': torch.from_numpy(app.full_state.decode(original[:8], 'bf16')),
                        'f32_w': torch.from_numpy(app.full_state.decode(original[8:24], 'f32')),
                        'zero_w': torch.from_numpy(app.full_state.decode(original[24:32], 'bf16')),
                    }
                    graph = SimpleNamespace(leaves=tuple(weights), w=weights, parameter_rows={})
                    model = SimpleNamespace(weights=weights, parameter_rows={})
                    direction = {k: torch.from_numpy(v.copy()) for k, v in base_directions.items()}
                    if use_retained:
                        with state.retain_preview(directory=scratch) as saved:
                            displacement, updates, hashes = app.preview(
                                state, graph, direction, 1., retained=saved)
                            self.assertEqual(direction, {})
                            self.assertEqual(list(scratch.iterdir()), [])
                            retained_install = app.RetainedInstall(
                                state, 1., saved, app.chunk_inventory_sha256(hashes))
                            receipt = app.install(
                                state, model, graph, retained_install, 1., hashes, {'step': 1})
                            self.assertEqual(saved.chunks, [])
                            self.assertEqual(list(scratch.iterdir()), [])
                    else:
                        displacement, updates, hashes = app.preview(state, graph, direction, 1.)
                        receipt = app.install(state, model, graph, direction, 1., hashes, {'step': 1})
                    results.append((
                        {k: v.numpy().tobytes() for k, v in displacement.items()},
                        updates,
                        hashes,
                        receipt,
                        os.pread(native.fileno(), len(original), 0),
                        {k: state.remainder(k).tobytes() for k in weights},
                        {k: v.numpy().tobytes() for k, v in weights.items()},
                    ))
            self.assertEqual(results[0], results[1])
            # Confirm the -0.0 displacement bit pattern was actually exercised and preserved
            self.assertEqual(results[1][0]['bf16_w'][:4], np.array([-0.], '<f4').tobytes())

    def test_only_explicit_opt_in_runs_the_local_gradient_diagnostic(self):
        app = baseline.controller(baseline.MEASURED)
        gradient = app.full_graph.Gradient({}, {'objective': 0., 'outside': 0, 'pair_merge_cells': 0}, 0., 0., {})
        graph = SimpleNamespace(forward=None, leaves=())
        with tempfile.TemporaryDirectory() as folder:
            recorder = app.Recorder(Path(folder) / 'events.jsonl')
            try:
                with patch.object(app.full_graph, 'weight_gradient', return_value=gradient), \
                     patch.object(app.local_diagnostic, 'attribute', return_value={'status': 'measured'}) as diagnostic:
                    default, _ = app.propose(graph, (), SimpleNamespace(merges=1), (), gradient.before,
                                             SimpleNamespace(specs={}), 1., recorder)
                    self.assertEqual(default['local_gradient_diagnostic'], {'status': 'disabled_by_default'})
                    diagnostic.assert_not_called()
                    with app.proposal_options({'enable_local_gradient_diagnostic': True}):
                        enabled, _ = app.propose(graph, (), SimpleNamespace(merges=1), (), gradient.before,
                                                 SimpleNamespace(specs={}), 1., recorder)
                    self.assertEqual(enabled['local_gradient_diagnostic'], {'status': 'measured'})
                    diagnostic.assert_called_once()
            finally:
                recorder.close()


class ObservabilityTests(unittest.TestCase):
    def test_detail_is_buffered_and_phase_metric_and_session_events_are_visible(self):
        app = baseline.controller(baseline.MEASURED)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.jsonl'
            recorder = app.Recorder(path)
            rows = lambda: [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row['event'] for row in rows()], ['session_start'])
            with recorder.span('model.parameter'):
                pass
            self.assertEqual(len(rows()), 1)
            recorder.metric('native.objective', .25)
            self.assertEqual([row['event'] for row in rows()], ['session_start', 'span_start', 'span_end', 'metric'])
            with recorder.span('solver.vjp'):
                self.assertEqual(rows()[-1]['attributes']['trace_level'], 'detail')
            self.assertEqual(rows()[-1]['event'], 'span_end')
            with recorder.span('storage.archive_consumed'):
                self.assertEqual(rows()[-1]['event'], 'span_start')
            self.assertEqual(rows()[-1]['event'], 'span_end')
            with recorder.span('model.parameter'):
                pass
            recorder.close()
            self.assertEqual(rows()[-1]['event'], 'session_end')
            self.assertIn('model.parameter', {row.get('name') for row in rows()})

    def test_capture_filters_only_micro_hooks_and_can_restore_full_detail(self):
        app = baseline.controller(baseline.MEASURED)
        source = app.load_module('runner_speedups_capture', app.SELF / 'capture.py')
        micro = {'model.parameter', 'model.normalize', 'model.activation', 'model.rotary', 'model.projection',
                 'model.shared_projection', 'weights.encode', 'weights.install_chunk', 'proposal.round_native'}
        with tempfile.TemporaryDirectory() as folder:
            recorder = app.Recorder(Path(folder) / 'events.jsonl')
            app.archive_source = app.load_module('runner_speedups_archive', app.SELF / 'archive.py')
            try:
                # Observe a real installed target, not only the hook inventory.
                for opt_in in (False, True):
                    capture = source.Capture(recorder, detail_hooks=opt_in) if opt_in else source.Capture(recorder)
                    preview = app.full_state.FullState.preview
                    install = app.full_state.FullState.install
                    weight_gradient = app.full_graph.weight_gradient
                    vjp = torch.autograd.grad
                    jvp = app.full_graph.directional_response
                    storage = app.archive_source.legacy.archive.verify
                    with capture.instrument(vars(app)):
                        self.assertEqual(set(capture.targets) & micro, micro if opt_in else set())
                        self.assertEqual(app.full_state.FullState.preview is preview, not opt_in)
                        self.assertEqual(app.full_state.FullState.install is install, not opt_in)
                        self.assertIsNot(app.full_graph.weight_gradient, weight_gradient)
                        self.assertIsNot(torch.autograd.grad, vjp)
                        self.assertIsNot(app.full_graph.directional_response, jvp)
                        self.assertIsNot(app.archive_source.legacy.archive.verify, storage)
                    self.assertEqual(capture.setup_errors, [])
                    self.assertIs(app.full_state.FullState.preview, preview)
                    self.assertIs(app.archive_source.legacy.archive.verify, storage)
            finally:
                recorder.close()


if __name__ == '__main__':
    unittest.main()
