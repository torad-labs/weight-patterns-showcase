"""Actual derivative and BF16 publication are followed by a new bound reading."""
import copy
import json
import unittest
from unittest.mock import patch

import torch

from pipeline.weight_edit import functional_install, vector_gradient_loop
from pipeline.weight_edit.functional_reading import digest
from tests import test_vector_loop
from tests.test_native_graph import fixture, rounded_trace


class VectorGradientLoopTests(unittest.TestCase):
    def setUp(self):
        self.base = test_vector_loop.VectorLoopTests()
        self.base.setUp()
        self.addCleanup(self.base.doCleanups)
        self.base.declaration['gradient_step'] = dict(format=vector_gradient_loop.FORMAT)

    def acquire(self, number, model):
        # Synthetic recorder fixture: load the actual reached BF16 file. The
        # first acquisition supplies a differing complete computational path.
        backend = self.backend
        current = backend.Model(model, backend.tensors, backend.architecture, 'cpu', cache='float16')
        self.base.source.native = rounded_trace(current, fixture.TEXT)
        if number == 1:
            for value in self.base.source.native['merged']:
                value[:, 0] += .25
        return self.base.acquire(number, model)

    def make(self):
        self.backend = vector_gradient_loop.Backend(self.base.output, self.base.declaration,
            root=self.base.source.root, acquire=self.acquire)
        return self.backend

    def test_complete_actual_install_precedes_fresh_path_measurement(self):
        backend = self.make()
        original_sha = digest(backend.original)
        observation = backend.observe(1)
        self.assertGreater(observation['outside'], 0)
        correction = backend.correct(1, observation)
        self.assertEqual(correction['status'], 'accepted')
        self.assertFalse(correction['closure'])
        reached = self.base.output / 'loop/1/model.gguf'
        installed = functional_install.load(reached, correction['reached']['model_sha256'], backend.names)
        self.assertEqual(installed['written'], list(backend.names))
        self.assertNotEqual(digest(reached), original_sha)
        self.assertEqual(digest(backend.original), original_sha)
        self.assertFalse((self.base.output / 'closure.json').exists())
        measured = backend.observe(2)
        self.assertEqual(self.base.calls[1], (2, reached))
        self.assertEqual(measured['model_sha256'], digest(reached))
        self.assertEqual(measured['reference_sha256'], observation['reference_sha256'])
        self.assertTrue(measured['complete'])
        self.assertEqual(measured['merges'], backend.reference.merges)
        self.assertFalse((self.base.output / 'closure.json').exists())

    def test_install_failure_cannot_record_an_accepted_update(self):
        backend = self.make()
        observation = backend.observe(1)
        with patch.object(functional_install, 'install', side_effect=OSError('fixture install failure')):
            with self.assertRaisesRegex(OSError, 'fixture install failure'):
                backend.correct(1, observation)
        record = json.loads((self.base.output / 'loop/1/proposal.json').read_text())
        self.assertEqual(record['status'], 'ready')
        self.assertFalse(record['closure'])
        self.assertFalse((self.base.output / 'loop/1/reached.json').exists())

    def test_original_recovery_is_not_misrepresented_as_gradient_continuation(self):
        for key in ('recovery', 'continuation'):
            declaration = copy.deepcopy(self.base.declaration)
            declaration[key] = {}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'starts freshly'):
                vector_gradient_loop.Backend(self.base.output, declaration, root=self.base.source.root)


if __name__ == '__main__':
    unittest.main()
