"""Exercise the update/capture boundary, with a stand-in engine and proposal.

The actual native writer, reading loader, trace measurement and loop controller
run here. The stand-ins do not establish inverse convergence or a model repair.
"""
import json
from pathlib import Path
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pipeline.weight_edit import (
    bf16_direction, functional_install, gap_state, joint_inverse, pair_loop,
    trace_response, turn_correction, vector_loop,
)
from pipeline.weight_edit.functional_reading import digest
from tests import test_vector_loop as setup_fixture


class VectorLoopConnectionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = setup_fixture.VectorLoopTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.declaration: dict[str, Any] = self.fixture.declaration
        self.declaration['compact_states'] = True
        self.reference_hash = self.declaration['reference']['sha256']
        self.initial_hash = self.declaration['original_model']['sha256']
        self.proposals = 0
        self.post_calls = 0
        self.stale_second_reading = False

    def acquire(self, number, model):
        if number > 1:
            self.assertNotEqual(digest(model), self.initial_hash)
            # A fresh acquisition must receive a fully published changed model.
            joint = functional_install.load(
                Path(model), digest(model),
                self.declaration['functional_loop']['matrices'])
            self.assertEqual(joint['status'], 'complete')
            if self.stale_second_reading:
                self.fixture.calls.append((number, Path(model)))
                return self.fixture.output / 'loop/1/reading'
        folder = self.fixture.acquire(number, model)
        if number == 1:
            # Give the first acquired trace a concrete computational departure.
            # The stand-in engine returns the fixed reference on its next call.
            path = folder / 'reading.json'
            record = json.loads(path.read_text())
            merge = record['merges'][0]
            state_file = folder / merge['file']
            states = np.load(state_file)
            states[0] = np.roll(states[0], 1)
            np.save(state_file, states)
            merge['sha256'] = digest(state_file)
            path.write_text(json.dumps(record))
        return folder

    def proposal(self, graph, history, reference, **kwargs):
        self.proposals += 1
        self.assertEqual(self.proposals, 1)
        before = json.loads((self.fixture.output / 'loop/1/measurement.json').read_text())
        self.assertGreater(before['outside'], 0)
        # Exercise the real solver's callback contract through the backend.
        joint_inverse.solve(lambda value: value - 1., (torch.zeros(1),),
                            progress=kwargs.get('progress'))
        names = self.declaration['functional_loop']['matrices']
        weights = {name: graph.w[name].detach().cpu().numpy().copy() for name in names}
        first = weights[names[0]]
        index = np.unravel_index(np.abs(first).argmax(), first.shape)
        self.assertNotEqual(float(first[index]), 0.)
        first[index] *= 2  # Exact BF16 fixture change, not a research step rule.
        changes = tuple(torch.from_numpy(weights[name]) - graph.w[name].detach().cpu()
                        for name in names)
        objective = before['objective']
        inverse = joint_inverse.Proposal(changes, [objective, 0.], 1, 'zero_linear_residual')
        response = trace_response.Step(objective, -2 * objective, objective, 1., 0., 'proposal')
        rows = np.arange(reference.rows, dtype=np.int32)
        return turn_correction.Proposal(
            np.column_stack((rows, rows)), before, inverse, response,
            bf16_direction.Result('accepted', weights, bf16_direction.Value(0., 0., 0.), 1., []))

    def post_closure(self, backend):
        self.post_calls += 1
        self.assertEqual(len(self.fixture.calls), 2)
        measured = json.loads((self.fixture.output / 'loop/2/measurement.json').read_text())
        self.assertEqual(measured['outside'], 0)
        self.assertEqual(self.declaration['reference']['sha256'], self.reference_hash)
        return {'complete': True, 'fixture_only': True}

    def backend(self):
        return vector_loop.Backend(self.fixture.output, self.declaration,
                                   root=self.fixture.source.root, acquire=self.acquire)

    def test_accepted_update_is_installed_and_freshly_measured_before_post_closure(self):
        backend = self.backend()
        with patch.object(turn_correction, 'propose', side_effect=self.proposal), \
                patch.object(vector_loop.Backend, 'post_closure', autospec=True,
                             side_effect=self.post_closure):
            result = pair_loop.iterate(backend)
        self.assertEqual(result['updates'], 1)
        self.assertTrue(result['closure'])
        self.assertFalse(result['repair_claim'])
        self.assertEqual(self.proposals, 1)
        self.assertEqual(self.post_calls, 1)
        self.assertEqual([number for number, _ in self.fixture.calls], [1, 2])
        self.assertFalse((self.fixture.output / 'seed.gguf').exists())
        kept = self.fixture.output / 'loop/1/state-tensors/record.json'
        self.assertTrue(kept.is_file())
        self.assertEqual(digest(self.fixture.source.root / self.declaration['original_model']['record']),
                         self.initial_hash)
        first = json.loads((self.fixture.output / 'loop/1/measurement.json').read_text())
        second = json.loads((self.fixture.output / 'loop/2/measurement.json').read_text())
        self.assertGreater(first['outside'], 0)
        self.assertEqual(second['outside'], 0)
        self.assertNotEqual(first['model_sha256'], second['model_sha256'])
        self.assertEqual(first['reference_sha256'], self.reference_hash)
        self.assertEqual(second['reference_sha256'], self.reference_hash)
        progress = json.loads((self.fixture.output / 'loop/1/inverse-progress.json').read_text())
        self.assertEqual(progress['iteration'], 1)
        self.assertEqual(progress['linear_objective'], 0.)

    def test_reading_from_before_the_install_cannot_supply_closure(self):
        self.stale_second_reading = True
        backend = self.backend()
        with patch.object(turn_correction, 'propose', side_effect=self.proposal), \
                patch.object(vector_loop.Backend, 'post_closure', autospec=True) as post:
            with self.assertRaisesRegex(ValueError, 'model|state|sha256|reading'):
                pair_loop.iterate(backend)
        post.assert_not_called()
        self.assertFalse((self.fixture.output / 'closure.json').exists())

    def test_incomplete_matrix_update_is_refused_before_another_acquisition(self):
        def incomplete(*args, **kwargs):
            proposal = self.proposal(*args, **kwargs)
            assert proposal.native.weights is not None
            proposal.native.weights.pop(next(iter(proposal.native.weights)))
            return proposal
        backend = self.backend()
        with patch.object(turn_correction, 'propose', side_effect=incomplete), \
                patch.object(vector_loop.Backend, 'post_closure', autospec=True) as post:
            with self.assertRaisesRegex(ValueError, 'matrix|matrices|complete'):
                pair_loop.iterate(backend)
        post.assert_not_called()
        self.assertEqual(len(self.fixture.calls), 1)

    def test_incomplete_published_state_is_refused_before_fresh_capture(self):
        backend = self.backend()
        correct = backend.correct

        def interrupt_publication(number, observation):
            result = correct(number, observation)
            pointer = self.fixture.output / 'loop' / str(number) / 'reached.json'
            reached = json.loads(pointer.read_text())
            manifest = functional_install.manifest(self.fixture.source.root / reached['file'])
            joint = json.loads(manifest.read_text())
            joint['status'] = 'writing'
            manifest.write_text(json.dumps(joint))
            reached['joint_sha256'] = digest(manifest)
            pointer.write_text(json.dumps(reached))
            return result

        with patch.object(turn_correction, 'propose', side_effect=self.proposal), \
                patch.object(backend, 'correct', side_effect=interrupt_publication), \
                patch.object(vector_loop.Backend, 'post_closure', autospec=True) as post:
            with self.assertRaisesRegex(ValueError, 'complete|published'):
                pair_loop.iterate(backend)
        post.assert_not_called()
        self.assertEqual(len(self.fixture.calls), 1)

    def assert_corrupt_archive_preserves_full_state(self, corrupt):
        backend = self.backend()
        seed = gap_state.Working.make(self.fixture.output / 'seed.gguf', backend.original,
                                     self.initial_hash, backend.tensors)
        model = backend._model('cpu', editable=True)
        weights = {name: model.w[name].detach().numpy().copy() for name in backend.names}
        first_weight = weights[backend.names[0]]
        index = np.unravel_index(np.abs(first_weight).argmax(), first_weight.shape)
        first_weight[index] *= 2
        first = self.fixture.output / 'loop/1/model.gguf'
        installed = functional_install.install(seed, self.initial_hash, backend.names, weights, first)
        compact = vector_loop.compact_state(
            first, backend.original, backend.tensors, installed['kept'],
            seed.file, seed.kept(), root=self.fixture.source.root)
        (first.parent / 'compact.json').write_text(json.dumps(compact))
        previous = gap_state.Working.taken_up(first, backend.original, backend.tensors)
        first_weight[index] *= 2
        second = self.fixture.output / 'loop/2/model.gguf'
        reached = functional_install.install(previous, installed['model_sha256'],
                                             backend.names, weights, second)
        record_path = first.parent / 'state-tensors/record.json'
        record = json.loads(record_path.read_text())
        corrupt(record)
        record_path.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            vector_loop.compact_state(second, backend.original, backend.tensors, reached['kept'],
                                      first, installed['kept'], root=self.fixture.source.root)
        self.assertTrue(first.is_file())
        self.assertEqual(digest(first), installed['model_sha256'])

    def test_corrupt_compact_offsets_do_not_remove_the_recoverable_full_state(self):
        def corrupt(record):
            record['tensors'][next(iter(record['tensors']))]['at'] += 1
        self.assert_corrupt_archive_preserves_full_state(corrupt)

    def test_corrupt_compact_identity_does_not_remove_the_recoverable_full_state(self):
        def corrupt(record):
            record['original_sha256'] = '0' * 64
        self.assert_corrupt_archive_preserves_full_state(corrupt)


if __name__ == '__main__':
    unittest.main()
