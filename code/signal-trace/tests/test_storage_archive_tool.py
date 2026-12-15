"""Form 3 through the operator's commands, the verifier and a native run's preflight: a storage-only backup and a model archive from make to restore. Made-up files and a stand-in for the bucket tool only."""
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.native_records import run_declaration
from pipeline.research_guard import archive_inputs as tool
from pipeline.research_guard import input_archives as archives
from pipeline.research_guard import storage_archives as storage
from pipeline.research_guard.verify_round2 import ROOT, verify
from tests.guard_fixture import copy_method
from tests.test_input_archives import BUCKET_TOOL, declaration, untouched

STUDY = 'studies/04-round-2-overlap'
RUNS = f'{STUDY}/runs'
POOL = f'{RUNS}/pool/rows'
INDEX = f'{POOL}/index.json'
MODEL = f'{RUNS}/edit/model/edited.gguf'
ORIGINAL = 'a' * 64


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ThroughTheTool(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve(); self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / STUDY / 'inputs').mkdir(parents=True)
        copy_method(self.tmp)
        (self.tmp / STUDY / 'inputs/in.json').write_text('{}')
        (self.tmp / STUDY / 'ROUND-2.md').write_text('overlap pool edit reader user')
        self.registry = self.tmp / archives.REGISTRY; self.registry.mkdir()
        (self.registry / archives.EXCLUDED).write_text(json.dumps(dict(sealed_name_prefixes=['reserved'], no_fit_answers=['nofit-01'])))
        (self.registry / storage.NAMED).write_text(json.dumps(dict(sources=[f'{RUNS}/pool'], decided_in='a made-up decision')))
        self.declare('overlap', declaration())
        self.declare('pool', declaration(outputs=[f'{RUNS}/pool/x']))
        self.put(INDEX, json.dumps(dict(answers=['fit-01', 'nofit-01'])).encode())
        self.put(f'{POOL}/x-0.f32', b'rows of both'); self.put(f'{POOL}/nofit-01/own.bin', b'one answer')
        self.put(f'{POOL}/loose.bin', b'whose'); self.put(f'{POOL}/reserved-40b/s.bin', b'sealed')
        self.members = dict(sources=[INDEX], answers=['fit-01', 'nofit-01'], pooled={'x-0.f32': ['fit-01', 'nofit-01']})
        self.weights = b'weights'
        self.declare('edit', declaration(method_step=5, inputs=[INDEX], target_source=INDEX, outputs=[f'{RUNS}/edit/x'], model_sha256=ORIGINAL))
        self.put(MODEL, self.weights)
        self.put(f'{RUNS}/edit/edit.json', json.dumps(dict(model_sha256=sha(self.weights))).encode())
        self.provenance = dict(sources=[f'{RUNS}/edit/declaration.json', f'{RUNS}/edit/edit.json'], produced_by=f'{RUNS}/edit/declaration.json',
                               written=f'{RUNS}/edit/edit.json', original=dict(sha256=ORIGINAL, stated_by=f'{RUNS}/edit/declaration.json'))
        bucket, calls, shelf = self.tmp / 'bucket', self.tmp / 'calls.txt', self.tmp / 'bin'
        shelf.mkdir(); (shelf / tool.TOOL).write_text(BUCKET_TOOL); (shelf / tool.TOOL).chmod(0o755)
        self.bucket = bucket
        held = patch.dict(os.environ, dict(PATH=f'{shelf}{os.pathsep}{os.environ["PATH"]}', STAND_IN_BUCKET=str(bucket), STAND_IN_CALLS=str(calls)))
        held.start(); self.addCleanup(held.stop)

    def put(self, rel, data):
        file = self.tmp / rel; file.parent.mkdir(parents=True, exist_ok=True); file.write_bytes(data)

    def declare(self, name, d):
        folder = self.tmp / RUNS / name; folder.mkdir(parents=True, exist_ok=True)
        (folder / 'declaration.json').write_text(json.dumps(d))

    def record(self, name):
        return json.loads((self.registry / name).read_text())

    def sent_and_read_back(self, name):
        record = dict(self.record(name), name=name)
        self.assertEqual(tool.bucket(self.tmp, 'upload', record, sorted(record['files']))[1], 0)
        self.assertEqual(tool.verify(self.tmp, name), [])

    def native(self, run):
        with patch.object(run_declaration, 'ROOT', self.tmp):
            return run_declaration.check_native_run(self.tmp / RUNS / run, self.tmp / RUNS / run / 'declaration.json')

    def here(self):
        return sorted(p.relative_to(self.tmp / POOL).as_posix() for p in (self.tmp / POOL).rglob('*') if p.is_file())

    def test_a_backup_from_make_to_restore(self):
        name, problems = tool.make(self.tmp, POOL, self.members)                # an ordinary archive still refuses the no-fit answer
        self.assertIsNone(name); self.assertTrue(any('no fit uses' in p for p in problems), problems)
        with untouched(self.tmp / POOL / 'reserved-40b'):
            name, problems = tool.make(self.tmp, POOL, self.members, backup=True)
        self.assertEqual(problems, [])
        record = self.record(name)
        self.assertEqual((record['form'], record['artifact'], record['storage_role'], record['membership']['cohort'], record['eligibility']),
                         (storage.FORM, 'answer-rows', 'storage-only', 'mixed', storage.NO_GRANT))
        self.assertEqual(sorted(record['files']), ['nofit-01/own.bin', 'x-0.f32'])
        self.assertEqual(record['left_on_this_disk'], {'a sealed or no-fit name': 1, 'a record that stays on this disk': 1, 'membership mixed or unresolved': 1})
        self.assertEqual(verify(self.tmp), [])
        whole = self.here()
        self.assertIn('no read-back', tool.release(self.tmp, name, [])[1][0])
        self.sent_and_read_back(name)
        place = self.bucket / '04-round-2-overlap/runs/pool/rows'
        self.assertEqual(sorted(p.relative_to(place).as_posix() for p in place.rglob('*') if p.is_file()), ['nofit-01/own.bin', 'x-0.f32'])
        done, problems = tool.release(self.tmp, name)                           # a copy is not a release: the active runs are named
        self.assertIsNone(done); self.assertIn('only with the runs active now named', problems[0]); self.assertEqual(self.here(), whole)
        done, problems = tool.release(self.tmp, name, ['no-such-run'])
        self.assertIsNone(done); self.assertIn('is not a declared run', problems[0]); self.assertEqual(self.here(), whole)
        self.declare('reader', declaration(method_step=5, inputs=[f'{POOL}/x-0.f32'], target_source=INDEX, outputs=[f'{RUNS}/reader/x']))
        done, problems = tool.release(self.tmp, name, ['reader'])               # the pooled file an active run reads stays whole
        self.assertEqual((problems, done['files_released'], done['kept_for_an_active_run'], done['active_runs']), ([], 1, 1, ['reader']))
        self.assertEqual(self.here(), ['index.json', 'loose.bin', 'reserved-40b/s.bin', 'x-0.f32'])
        self.assertEqual(self.native('reader')['method_step'], 5)
        done, problems = tool.release(self.tmp, name, [])
        self.assertEqual((problems, done['files_released'], done['already_gone'], done['kept_for_an_active_run']), ([], 1, 1, 0))
        self.assertEqual(self.here(), ['index.json', 'loose.bin', 'reserved-40b/s.bin'])
        self.assertEqual(verify(self.tmp), [])                                  # history: the record stands for the released bytes
        with self.assertRaisesRegex(ValueError, 'in the bucket, not on this disk'):
            self.native('reader')                                               # and admits nothing: a run needs its input back and held
        self.assertEqual(archives.restore(self.tmp, name, tool.download), [])
        self.assertEqual(self.here(), whole)
        self.assertEqual(self.native('reader')['method_step'], 5)

    def test_a_backup_outside_the_named_sources_is_refused_before_anything_is_read(self):
        (self.registry / storage.NAMED).write_text(json.dumps(dict(sources=[f'{RUNS}/another'])))
        with untouched(self.tmp / POOL):
            name, problems = tool.make(self.tmp, POOL, self.members, backup=True)
        self.assertIsNone(name); self.assertTrue(any('not at or below a source' in p and 'nothing was listed or read' in p for p in problems), problems)
        (self.registry / storage.NAMED).unlink()
        with untouched(self.tmp / POOL):
            name, problems = tool.make(self.tmp, POOL, self.members, backup=True)
        self.assertIsNone(name); self.assertTrue(any('cannot be read' in p for p in problems), problems)
        with untouched(self.tmp / POOL / 'reserved-40b'):
            name, problems = tool.make(self.tmp, f'{POOL}/reserved-40b', self.members, backup=True)
        self.assertIsNone(name); self.assertTrue(any('names sealed' in p for p in problems), problems)

    def test_a_model_from_make_to_restore(self):
        self.declare('user', declaration(method_step=5, inputs=[MODEL], target_source=INDEX, outputs=[f'{RUNS}/user/x']))
        name, problems = tool.make_model(self.tmp, MODEL, self.provenance)
        self.assertEqual(problems, [])
        record = self.record(name)
        self.assertEqual((record['form'], record['artifact'], record['storage_role'], record['kind'], list(record['files'])),
                         (storage.FORM, 'model', 'declared-input', 'file', ['.']))
        self.assertNotIn('membership', record)
        self.assertEqual(record['provenance']['answer_rows'], storage.NO_ROWS)
        self.assertEqual(verify(self.tmp), [])
        self.sent_and_read_back(name)
        done, problems = tool.release(self.tmp, name, ['user'])                 # a run that reads the model keeps it
        self.assertEqual((problems, done['files_released'], done['kept_for_an_active_run']), ([], 0, 1))
        self.assertTrue((self.tmp / MODEL).is_file())
        done, problems = tool.release(self.tmp, name)
        self.assertEqual((problems, done['files_released']), ([], 1))
        self.assertFalse((self.tmp / MODEL).exists())
        self.assertEqual(verify(self.tmp), [])
        with self.assertRaisesRegex(ValueError, 'in the bucket, not on this disk'):
            self.native('user')
        self.assertEqual(archives.restore(self.tmp, name, tool.download), [])
        self.assertEqual((self.tmp / MODEL).read_bytes(), self.weights)
        self.assertEqual(self.native('user')['method_step'], 5)
        self.put(f'{RUNS}/edit/edit.json', json.dumps(dict(model_sha256=sha(self.weights), later='note')).encode())
        self.assertTrue(any('not the file the record hashed' in p for p in verify(self.tmp)))    # a source changed since: the record stands for nothing

    def test_a_model_is_not_made_without_what_states_it(self):
        self.put(f'{RUNS}/edit/edit.json', json.dumps(dict(model_sha256='d' * 64)).encode())
        name, problems = tool.make_model(self.tmp, MODEL, self.provenance)
        self.assertIsNone(name); self.assertTrue(any('does not state the sha256 of the file inventoried' in p for p in problems), problems)
        with untouched(self.tmp / MODEL):
            name, problems = tool.make_model(self.tmp, MODEL, dict(self.provenance, sources=[f'{RUNS}/edit/declaration.json', f'{RUNS}/edit/gone.json']))
        self.assertIsNone(name); self.assertTrue(any('gone.json' in p for p in problems), problems)
        with untouched(self.tmp / MODEL):
            name, problems = tool.make_model(self.tmp, MODEL, {})
        self.assertIsNone(name); self.assertTrue(any('needs its provenance sources' in p for p in problems), problems)
        self.assertEqual(sorted(p.name for p in self.registry.glob('*.json')), [archives.EXCLUDED, storage.NAMED])

    def test_records_of_two_forms_over_one_path_are_refused(self):
        name, problems = tool.make(self.tmp, POOL, self.members, backup=True)
        self.assertEqual(problems, [])
        fit = dict(sources=[INDEX], answers=['fit-01'], pooled={'loose.bin': ['fit-01']})
        other, problems = tool.make(self.tmp, f'{POOL}/loose.bin', fit)
        self.assertIsNone(other); self.assertTrue(any('already holds' in p for p in problems), problems)
        again, problems = tool.make_model(self.tmp, f'{POOL}/x-0.f32', self.provenance)
        self.assertIsNone(again); self.assertTrue(any('already holds' in p for p in problems), problems)

    def test_the_registry_reads_its_two_lists_as_lists(self):
        self.assertEqual(archives.registry(self.tmp)[:2], ([], []))             # excluded.json and storage-only.json are no records
        self.assertEqual(archives.unrestored(self.tmp, declaration()), [])

    def test_the_new_checks_travel_with_the_preflight_and_name_nothing_private(self):
        spec = importlib.util.spec_from_file_location('solve_files', ROOT / 'records/development/2026-11-13-rented-solve/solve_files.py')
        sender = importlib.util.module_from_spec(spec); spec.loader.exec_module(sender)
        found, by_name = sender.closure(ROOT / 'code/signal-trace', ['pipeline.native_records.run_declaration'])
        self.assertIn('pipeline.research_guard.storage_archives', found)
        self.assertNotIn('pipeline.research_guard.archive_inputs', found)
        text = Path(storage.__file__).read_text()
        self.assertEqual([what for what, pattern in sender.PRIVATE if pattern.search(text)], [])


if __name__ == '__main__':
    unittest.main()
