"""Typed native observations bind tiny working revisions without whole-file scans."""
from contextlib import contextmanager
from concurrent.futures import Future
import builtins
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import torch

from pipeline.weight_edit import functional_capture, functional_reading, working_identity, working_model
from tests.test_gap_state import Made
from tests import test_functional_reading as reading_fixture

READERS = Path(__file__).resolve().parents[3] / 'records/development/2026-11-12-path-forward'
sys.path.insert(0, str(READERS))
import capture_bound
import native_events
import native_events_protocol
import states_reading_roles
import test_native_events as events_fixture


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def no_model_read(*models):
    """Any open of a whole model fails; metadata/stat/lock access remains real."""
    files = {Path(model).resolve() for model in models}
    original = Path.open

    def opened(path, *args, **kwargs):
        if path.resolve() in files:
            raise AssertionError('normal native identity verification opened a whole model')
        return original(path, *args, **kwargs)

    builtin = builtins.open

    def builtin_opened(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path).resolve() in files:
            raise AssertionError('normal native identity verification opened a whole model')
        return builtin(path, *args, **kwargs)

    with patch.object(Path, 'open', opened), patch.object(builtins, 'open', builtin_opened):
        yield


class WorkingCaptureTests(Made, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.declared = self.root / 'run'
        self.store = working_model.Working.create(self.declared / 'working', self.original,
            self.sha256, self.bindings, list(self.bindings), run='run')
        self.addCleanup(self.store.close)
        self.state_path = self.declared / 'working/state.json'
        self.state = self.store.current()
        tensors_sha = save(self.root / 'tensors.json', self.bindings)
        protocol_sha = save(self.root / 'protocol.json', dict(instruments={}, model_identity_formats=['file-sha256', working_identity.KIND]))
        self.declaration: dict[str, Any] = dict(method_step=5, working_model=dict(format=working_identity.FORMAT),
            original_model=dict(record=self.original.name, sha256=self.sha256),
            tensors=dict(record='tensors.json', sha256=tensors_sha),
            functional_loop=dict(cohort='cohort', history_before='recordings', matrices=list(self.bindings), acquisition='native-events-only',
                reader_protocol=dict(record='protocol.json', sha256=protocol_sha)))

    def admit(self, **over):
        args = dict(model=None, model_identity=self.state['model_identity'])
        args.update(over)
        return functional_capture.admitted(self.root, self.declared, self.declaration, self.root / 'cohort',
            None, 'recordings', self.declared / 'loop/1/capture/own', 1, **args)

    def test_canonical_typed_state_is_admitted_without_model_read(self):
        with no_model_read(self.original, self.store.file):
            result = self.admit(model=self.store.file)
        self.assertIsNone(result['starts_from']['model_sha256'])
        self.assertEqual(result['starts_from']['model_identity'], self.state['model_identity'])
        self.assertEqual(result['starts_from']['model_identity']['generation'], 0)
        self.assertNotIn('working_model_receipt', result)

    def test_revision_cannot_bind_another_observation_model_or_run(self):
        with self.assertRaisesRegex(ValueError, 'generation'):
            functional_capture.working_state(self.root, self.declared, self.declaration, 2)
        with self.assertRaisesRegex(ValueError, 'working file'):
            self.admit(model=self.original)
        for key, value in (('original_sha256', '0' * 64), ('run', 'another-run')):
            changed = copy.deepcopy(self.state)
            changed['model_identity'][key] = value
            save(self.state_path, changed)
            with self.assertRaisesRegex(ValueError, 'original'):
                self.admit()
        save(self.state_path, self.state)
        with self.assertRaisesRegex(ValueError, 'revision identity'):
            self.admit(model_identity=dict(self.state['model_identity'], generation=1))

    def test_pending_update_or_model_mutation_cannot_be_captured(self):
        save(self.state_path, dict(self.state, status='writing'))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.admit()
        save(self.state_path, self.state)
        with self.store.file.open('r+b') as file:
            file.write(b'!')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.admit()

    def test_both_native_entrypoints_emit_one_typed_observation_without_model_scans(self):
        from pipeline.acquisition import run_a_baseline
        from pipeline.native_records import run_declaration
        from pipeline import paths
        import cases
        import generation_engine

        class Pool:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def submit(self, fn, *args):
                result = Future()
                try:
                    result.set_result(fn(*args))
                except BaseException as error:
                    result.set_exception(error)
                return result

            def map(self, fn, args):
                return map(fn, args)

        selection = dict(role='fitting', of='a synthetic fitting member')
        chosen = [dict(id='case', tokens=[1, 2], question=1, correct=False)]
        capture = self.declared / 'loop/1/capture'
        raw = self.declared / 'loop/1/raw'
        recorder = self.root / 'recorder'
        recorder.write_text('synthetic engine marker')
        engine = SimpleNamespace(record=dict(sha256='a' * 64, engine_sha256='b' * 64),
                                 env={}, workers=3, described=lambda: {})
        save(self.declared / 'declaration.json', self.declaration)

        def acquire(out, chosen, limits, engine, call, keep_raw):
            mine = dict(id='case', tokens=[3, 4], steps=2, ended_by_itself=True, limit=2,
                        prompt_sha256=native_events.of_tokens([1, 2]))
            save(out / 'case/answer.json', mine)
            save(keep_raw / 'case/result.json', {})
            (keep_raw / 'case/stream.f32').write_bytes(b'\0' * 4)
            save(keep_raw / 'case/stream.jsonl', dict(shape=[4]))
            return dict(case=dict(steps=2, ended_by_itself=True, limit=2)), 0.0

        def keep(stream, out, text, prompt, question, *args):
            mine = dict(id='case', tokens=text, question=question, steps=len(text),
                first_step_not_its_own=None, steps_not_its_own=0, ended_with_an_end_token=True,
                prompt_sha256=native_events.of_tokens(prompt), text_sha256=native_events.of_tokens(text))
            save(out / 'answers/case/answer.json', mine)
            return dict(id='case')

        with patch.dict(os.environ, {
                'WP_WORKING_MODEL_OWNER_FD': str(self.store.owner),
                'PASS': '1', 'KEEP_RAW': str(raw), 'ROLLOUTS': str(raw), 'CASES': '',
                'CUDA_VISIBLE_DEVICES': '0', 'KEEP_ON': ''}), \
                patch.object(run_a_baseline, 'ROOT', self.root), patch.object(paths, 'ROUND_TWO_RUNS', self.root), \
                patch.object(run_declaration, 'check_native_run', return_value=self.declaration), \
                patch.object(generation_engine, 'RECORDER', recorder), \
                patch.object(generation_engine, 'Generation', return_value=engine), \
                patch.object(generation_engine, 'held'), \
                patch.object(cases, 'cohort', return_value=[]), \
                patch.object(cases, 'chosen', return_value=(chosen, selection)), \
                patch.object(cases, 'prompts', return_value=(chosen, {'case': 2})), \
                patch.object(cases, 'layers', return_value=1), \
                patch.object(native_events, 'acquire', side_effect=acquire), \
                patch.object(native_events.subprocess, 'run', return_value=SimpleNamespace(stdout='synthetic card/driver')), \
                patch.object(states_reading_roles, 'ProcessPoolExecutor', Pool), \
                patch.object(states_reading_roles, 'keep', side_effect=keep), \
                no_model_read(self.original, self.store.file):
            with patch.object(sys, 'argv', ['native_events.py', 'run', 'cohort', str(self.store.file), 'recordings', str(capture / 'own')]):
                native_events.main()
            with patch.object(sys, 'argv', ['states_reading_roles.py', 'run', 'cohort', str(self.store.file), str(capture)]):
                states_reading_roles.main()
        text = json.loads((capture / 'own/text.json').read_text())
        reading = json.loads((self.declared / 'loop/1/reading/reading.json').read_text())
        for record in (text, reading):
            self.assertIsNone(record['model_sha256'])
            self.assertEqual(record['model_identity'], self.state['model_identity'])
        self.assertNotIn('working_model_receipt', text)
        self.assertNotIn('working_model_receipt', reading)

    def test_recorder_inherits_ownership_after_python_parent_releases_it(self):
        child = None
        try:
            with patch.dict(os.environ, WP_WORKING_MODEL_OWNER_FD=str(self.store.owner)):
                inherited = capture_bound.lease_fds(self.state)
                child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.readline()'],
                    stdin=subprocess.PIPE, pass_fds=inherited)
            self.store.close()
            with (self.declared / 'working/owner.lock').open('rb') as lock:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                child.communicate(b'finish\n', timeout=10)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            if child is not None and child.poll() is None:
                child.kill()
                child.communicate()


class WorkingReadingTests(unittest.TestCase):
    def setUp(self):
        made = reading_fixture.FunctionalReadingTests()
        made.setUp()
        self.addCleanup(made.tearDown)
        self.made = made
        root = made.folder.parent
        run = root / 'run'
        self.store = working_model.Working.create(run / 'working', made.model.file,
            reading_fixture.digest(made.model.file), made.model.tensors,
            [name for name in made.model.tensors if name.endswith(('.attn_output.weight', '.ffn_down.weight'))], run='run')
        self.addCleanup(self.store.close)
        self.folder = run / 'loop/1/reading'
        self.folder.parent.mkdir(parents=True)
        made.folder.rename(self.folder)
        self.state = self.store.current()
        made.model.file = self.store.file
        self.record = dict(made.record, **working_identity.fields(self.state['model_identity']))
        self.sha = save(self.folder / 'reading.json', self.record)

    def open(self):
        return functional_reading.Reading(self.folder, self.made.model, {'case': self.made.prompt},
            expected_reading_sha256=self.sha, expected_model_identity=self.state['model_identity'])

    def test_native_states_open_without_hashing_model_and_keep_the_complete_path(self):
        # Model.rows legitimately reads embedding bytes; only identity construction
        # and merge-state reads run under the whole-model-open guard.
        with no_model_read(self.store.original, self.store.file):
            reading = self.open()
            for index, expected in enumerate(self.made.native['merged']):
                torch.testing.assert_close(reading.state('case', index), expected, atol=0, rtol=0)
        case = reading.read('case')
        self.assertEqual(case.history, tuple(self.made.history))
        self.assertEqual(len(case.native['merged']), 3 * self.made.model.layers)

    def test_each_merge_read_refuses_model_mutation_after_construction(self):
        reading = self.open()
        with self.store.file.open('r+b') as file:
            file.write(b'!')
        with self.assertRaisesRegex(ValueError, 'changed'):
            reading.state('case', 0)

    def test_unbound_or_other_revision_is_refused(self):
        for alter in (lambda r: r.pop('model_identity'),
                      lambda r: r['model_identity'].update(generation=1),
                      lambda r: r.update(model_sha256='0' * 64)):
            with self.subTest(alter=alter):
                record = copy.deepcopy(self.record)
                alter(record)
                self.sha = save(self.folder / 'reading.json', record)
                with self.assertRaises(ValueError):
                    self.open()


class WorkingProtocolTests(unittest.TestCase):
    def test_revision_survives_protocol_and_cannot_match_as_none(self):
        with tempfile.TemporaryDirectory() as folder:
            made, bound, reading, held_reading = events_fixture.HeldToItsProtocol().made(folder)
            protocol: dict[str, Any] = dict(bound)
            record: dict[str, Any] = dict(held_reading)
            text = json.loads((made.out / 'text.json').read_text())
            identity = dict(kind=working_identity.KIND, run='run', generation=0, original_sha256='a' * 64)
            text.update(**working_identity.fields(identity),
                        starts_from=working_identity.fields(identity))
            text_sha = save(made.out / 'text.json', text)
            record.update(**working_identity.fields(identity), pass_number=1,
                          kept_from_the_generation=dict(text_json_sha256=text_sha))
            save(reading / 'reading.json', record)
            protocol['model_identity_formats'] = ['file-sha256', working_identity.KIND]
            held = native_events_protocol.held(protocol, made.out.parent, reading)
            self.assertEqual(held['model_identity'], identity)
            self.assertIsNone(held['model_sha256'])
            for alter in (lambda r: r.pop('model_identity'),
                          lambda r: r['model_identity'].update(generation=1),
                          lambda r: r['model_identity'].update(original_sha256='0' * 64),
                          lambda r: r['model_identity'].update(run='other'),
                          lambda r: r.update(model_sha256='0' * 64)):
                with self.subTest(alter=alter):
                    changed = copy.deepcopy(record)
                    alter(changed)
                    save(reading / 'reading.json', changed)
                    with self.assertRaises(ValueError):
                        native_events_protocol.held(protocol, made.out.parent, reading)


if __name__ == '__main__':
    unittest.main()
