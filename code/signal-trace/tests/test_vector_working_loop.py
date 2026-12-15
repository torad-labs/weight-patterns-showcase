"""Actual direct derivative, resident weights, one native handoff, fresh trace."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pipeline.weight_edit import pair_loop, trace_gradient, vector_gradient_loop, vector_working_loop, working_identity, working_model
from pipeline.weight_edit.functional_reading import digest
from tests import test_vector_loop
from tests.test_native_graph import fixture, rounded_trace


class VectorWorkingLoopTests(unittest.TestCase):
    def setUp(self):
        self.base = test_vector_loop.VectorLoopTests()
        self.base.setUp()
        self.addCleanup(self.base.doCleanups)
        d = self.base.declaration
        d['gradient_step'] = dict(format=vector_gradient_loop.FORMAT)
        d['working_model'] = dict(format=working_identity.FORMAT)
        for spec in (d['functional_loop'], d['post_closure']):
            path = self.base.source.root / spec['reader_protocol']['record']
            protocol = json.loads(path.read_text())
            protocol['model_identity_formats'] = ['file-sha256', working_identity.KIND]
            path.write_text(json.dumps(protocol))
            spec['reader_protocol'] = self.base.source.binding(path)
        self.perturb = True

    def acquire(self, number, path):
        # A synthetic recorder reloads the current BF16 file, exactly at the
        # file handoff used by the native subprocess; no response is judged.
        b = self.backend
        current = b.Model(path, b.tensors, b.architecture, 'cpu', cache='float16')
        self.base.source.native = rounded_trace(current, fixture.TEXT)
        if number == 1 and self.perturb:
            for value in self.base.source.native['merged']:
                value[:, 0] += .25
        old_digest = test_vector_loop.digest
        with patch.object(test_vector_loop, 'digest', side_effect=lambda p: None if Path(p) == Path(path) else old_digest(p)):
            folder = self.base.acquire(number, path)
        file = folder / 'reading.json'
        record = json.loads(file.read_text())
        record.update(**working_identity.fields(b.model_identity))
        file.write_text(json.dumps(record))
        return folder

    def make(self):
        self.backend = vector_working_loop.Backend(self.base.output, self.base.declaration,
            root=self.base.source.root, acquire=self.acquire)
        self.addCleanup(self.backend.close)
        return self.backend

    def test_actual_update_reuses_resident_tensors_and_one_file_before_fresh_measurement(self):
        b = self.make()
        original = b.original.read_bytes()
        inode = b.model_file.stat().st_ino
        full_digest = hashlib.file_digest
        def metadata_only(file, *args, **kwargs):
            self.assertNotIn(Path(file.name), (b.original, b.model_file))
            return full_digest(file, *args, **kwargs)
        with patch.object(hashlib, 'file_digest', side_effect=metadata_only), \
             patch.object(working_model.shutil, 'copyfileobj', side_effect=AssertionError('no per-step copy')):
            before = b.observe(1)
            model = b._model('cpu', editable=True)
            pointers = {n: model.w[n].data_ptr() for n in b.names}
            correction = b.correct(1, before)
            self.assertEqual(correction['status'], 'accepted')
            self.assertFalse(correction['closure'])
            self.assertIs(b._model('cpu', editable=True), model)
            self.assertEqual({n: model.w[n].data_ptr() for n in b.names}, pointers)
            fresh = b.Model(b.model_file, b.tensors, b.architecture, 'cpu', leaves=lambda n: n in b.names)
            for name in b.names:
                torch.testing.assert_close(model.w[name], fresh.w[name], rtol=0, atol=0)
            after = b.observe(2)
            self.assertGreater(after['outside'], 0)
            second = b.correct(2, after)
            self.assertEqual(second['status'], 'accepted')
            third = b.observe(3)
            self.assertEqual(third['model_identity']['generation'], 2)
            self.assertIs(b._model('cpu', editable=True), model)
            self.assertEqual({n: model.w[n].data_ptr() for n in b.names}, pointers)
        self.assertEqual(b.model_file.stat().st_ino, inode)
        self.assertEqual(self.base.calls, [(1, b.model_file), (2, b.model_file), (3, b.model_file)])
        self.assertEqual(after['model_identity']['generation'], 1)
        self.assertIsNone(after['model_sha256'])
        self.assertEqual(after['reference_sha256'], before['reference_sha256'])
        self.assertEqual(after['merges'], b.reference.merges)
        self.assertTrue(after['complete'])
        self.assertEqual(b.original.read_bytes(), original)
        self.assertEqual(len(list(self.base.output.rglob('*.gguf'))), 1)
        self.assertFalse((self.base.output / 'closure.json').exists())

    def test_partial_install_stops_before_fresh_acquisition_and_preserves_partial(self):
        b = self.make()
        before = b.observe(1)
        write = working_model.Working._write
        def fail(fd, offset, raw):
            write(fd, offset, raw[:2])
            raise OSError('interrupted native write')
        with patch.object(working_model.Working, '_write', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'interrupted native'):
                b.correct(1, before)
        self.assertFalse((self.base.output / 'loop/1/reached.json').exists())
        self.assertEqual(json.loads((self.base.output / 'loop/1/proposal.json').read_text())['status'], 'ready')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            b.observe(2)
        self.assertEqual(len(self.base.calls), 1)

    def test_initial_agreement_is_not_repair_or_checkpoint(self):
        self.perturb = False
        b = self.make()
        with patch.object(trace_gradient, 'propose', side_effect=AssertionError('no gradient inside tolerance')):
            result = pair_loop.iterate(b)
        self.assertEqual(result['status'], 'initially_inside_tolerance')
        self.assertFalse(result['closure'])
        self.assertEqual(len(list(self.base.output.rglob('*.gguf'))), 1)

    def test_refuses_legacy_protocol_before_creating_working_model(self):
        spec = self.base.declaration['functional_loop']
        path = self.base.source.root / spec['reader_protocol']['record']
        record = json.loads(path.read_text())
        del record['model_identity_formats']
        path.write_text(json.dumps(record))
        spec['reader_protocol'] = self.base.source.binding(path)
        with self.assertRaisesRegex(ValueError, 'revisions'):
            self.make()
        self.assertFalse((self.base.output / 'working').exists())

    def test_bound_retained_start_is_loaded_exactly_without_resetting_original_reference(self):
        root = self.base.source.root
        prior = root / 'prior'
        original = root / self.base.declaration['original_model']['record']
        tensors = json.loads((root / self.base.declaration['tensors']['record']).read_text())
        names = self.base.declaration['functional_loop']['matrices']
        source_model = fixture.tf.Model(original, tensors, fixture.ARCHITECTURE, 'cpu')
        previous = working_model.Working.create(prior, original, digest(original), tensors, names, run='prior')
        self.addCleanup(previous.close)
        weights = {n: (source_model.w[n].detach() + .25).to(torch.bfloat16).float().numpy() for n in names}
        previous.install(previous.current()['model_identity'], weights, 1)
        retained = previous.file.read_bytes()
        first = dict(file=str(previous.file.relative_to(root)), model_sha256=digest(previous.file))
        reached = prior / 'reached.json'
        reached.write_text(json.dumps(dict(format='functional-reached-state/1', step=3, **first)))
        self.base.declaration['working_model']['start'] = dict(**first, reached=self.base.source.binding(reached))
        self.base.declaration['functional_loop']['first_state'] = first
        reference = self.base.declaration['reference'].copy()
        b = self.make()
        self.assertEqual(b.model_file.read_bytes(), retained)
        self.assertEqual(previous.file.read_bytes(), retained)
        self.assertNotEqual(b.model_file.read_bytes(), original.read_bytes())
        self.assertEqual(b.declaration['reference'], reference)
        self.assertEqual(b.store.current()['starts_from']['model_sha256'], first['model_sha256'])
        self.assertEqual(b.store.current()['model_identity']['original_sha256'], digest(original))


if __name__ == '__main__':
    unittest.main()
