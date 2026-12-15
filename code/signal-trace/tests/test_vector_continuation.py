"""A stopped outer boundary retains its real checkpoint and global update count.

The tiny model writer, compact state, loaders and controller are real. Native
acquisition and weight proposals are fixtures, not research observations.
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.weight_edit import bf16_direction, turn_correction, vector_continuation, vector_loop
from pipeline.weight_edit.functional_reading import digest
from . import test_vector_loop_connection as setup_fixture


class VectorContinuationTests(unittest.TestCase):
    def setUp(self):
        self.connection = setup_fixture.VectorLoopConnectionTests()
        self.connection.setUp()
        self.addCleanup(self.connection.doCleanups)
        self.fixture = self.connection.fixture
        self.root = self.fixture.source.root
        self.bound = self.fixture.source.binding
        self.source_run = self.fixture.output
        self.source_declaration = self.connection.declaration
        review = self.root / 'fixture-review.md'
        review.write_text('Fixture acceptance, not a research result.\n')
        self.source_declaration['whole_build_review'] = dict(accepted=True, source=self.bound(review))
        declaration_path = self.source_run / 'declaration.json'
        declaration_path.write_text(json.dumps(self.source_declaration))
        backend = self.connection.backend()
        observed = backend.observe(1)
        with patch.object(turn_correction, 'propose', side_effect=self.connection.proposal):
            self.assertEqual(backend.correct(1, observed)['status'], 'accepted')
        step = self.source_run / 'loop/1'
        reached = json.loads((step / 'reached.json').read_text())
        next_step = self.source_run / 'loop/2'
        next_step.mkdir()
        plan = vector_loop.capture_commands(self.source_run, self.source_declaration, 2,
                                           self.root / reached['file'], root=self.root)
        (next_step / 'capture-plan.json').write_text(json.dumps(plan))
        self.handoff = dict(format='vector-loop-handoff/1', declaration=self.bound(declaration_path),
            completed_updates=1, controller_stopped=True, reached=self.bound(step / 'reached.json'),
            compact=self.bound(step / 'compact.json'),
            capture_plan=self.bound(next_step / 'capture-plan.json'))
        self.handoff_path = self.source_run / 'handoff.json'
        self.handoff_path.write_text(json.dumps(self.handoff))
        self.declaration = copy.deepcopy(self.source_declaration)
        self.declaration['continuation'] = dict(declaration=self.bound(declaration_path),
                                               handoff=self.bound(self.handoff_path))
        self.continuation_run = self.root / 'continuation-run'
        self.continuation_run.mkdir()
        self.fixture.output = self.continuation_run
        self.source_hashes = self.hashes()

    def hashes(self):
        return {str(path.relative_to(self.source_run)): digest(path)
                for path in self.source_run.rglob('*') if path.is_file()}

    def rebind_handoff(self):
        self.handoff_path.write_text(json.dumps(self.handoff))
        self.declaration['continuation']['handoff'] = self.bound(self.handoff_path)

    def backend(self, *, acquire=None):
        return vector_continuation.Backend(self.continuation_run, self.declaration, root=self.root,
            acquire=acquire if acquire is not None else self.connection.acquire)

    def test_fresh_agreement_preserves_prior_update_count_and_can_close(self):
        backend = self.backend()
        result = vector_continuation.iterate_from(backend, backend.completed_updates)
        self.assertEqual(result['status'], 'closed')
        self.assertTrue(result['closure'])
        self.assertFalse(result['repair_claim'])
        self.assertEqual((result['updates'], result['continued_from_updates'], result['new_updates']), (1, 1, 0))
        self.assertEqual([number for number, _ in self.fixture.calls], [1, 2])
        model = self.continuation_run / 'loop/1/model.gguf'
        self.assertEqual(self.fixture.calls[-1][1], model)
        self.assertFalse(model.is_symlink())
        self.assertNotEqual(model.stat().st_ino, (self.source_run / 'loop/1/model.gguf').stat().st_ino)
        measured = json.loads((self.continuation_run / 'loop/2/measurement.json').read_text())
        self.assertEqual(measured['reference_sha256'], self.declaration['reference']['sha256'])
        self.assertEqual(measured['model_file'], str(model.relative_to(self.root)))
        self.assertFalse((self.continuation_run / 'loop/1/measurement.json').exists())
        self.assertEqual(self.hashes(), self.source_hashes)

    def test_next_update_compacts_only_its_own_seed_and_keeps_global_steps(self):
        def acquire(number, model):
            folder = self.connection.acquire(number, model)
            if number == 2:
                record_path = folder / 'reading.json'
                record = json.loads(record_path.read_text())
                merge = record['merges'][0]
                state = folder / merge['file']
                values = np.load(state)
                values[0] = np.roll(values[0], 1)
                np.save(state, values)
                merge['sha256'] = digest(state)
                record_path.write_text(json.dumps(record))
            return folder

        def propose(graph, history, reference, **kwargs):
            weights = {name: graph.w[name].detach().cpu().numpy().copy()
                       for name in self.declaration['functional_loop']['matrices']}
            first = next(iter(weights.values()))
            index = np.unravel_index(np.abs(first).argmax(), first.shape)
            first[index] *= 2  # Exactly representable fixture write.
            return SimpleNamespace(before=dict(fixture=True),
                native=bf16_direction.Result('accepted', weights,
                                            bf16_direction.Value(0., 0., 0.), 1., []))

        backend = self.backend(acquire=acquire)
        with patch.object(turn_correction, 'propose', side_effect=propose):
            result = vector_continuation.iterate_from(backend, 1)
        self.assertEqual((result['updates'], result['new_updates']), (2, 1))
        self.assertEqual([number for number, _ in self.fixture.calls], [1, 2, 3])
        self.assertFalse((self.continuation_run / 'loop/1/model.gguf').exists())
        self.assertTrue((self.continuation_run / 'loop/2/model.gguf').exists())
        self.assertTrue((self.continuation_run / 'loop/1/state-tensors/record.json').exists())
        self.assertEqual(self.hashes(), self.source_hashes)

    def test_incomplete_fresh_trace_cannot_close(self):
        backend = self.backend(acquire=lambda number, model: self.fixture.acquire(number, model, ended=False))
        result = vector_continuation.iterate_from(backend, 1)
        self.assertEqual(result['status'], 'incomplete_acquisition')
        self.assertFalse(result['closure'])
        self.assertEqual(result['updates'], 1)
        self.assertFalse((self.continuation_run / 'closure.json').exists())

    def test_rejects_method_changes_before_staging(self):
        self.declaration['reference']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'changes the original experiment: reference'):
            self.backend()
        self.assertFalse((self.continuation_run / 'loop').exists())

    def test_requires_stopped_source_controller(self):
        self.handoff['controller_stopped'] = False
        self.rebind_handoff()
        with self.assertRaisesRegex(ValueError, 'stopped controller'):
            self.backend()
        self.assertFalse((self.continuation_run / 'loop').exists())

    def test_rejects_next_observation_already_measured(self):
        (self.source_run / 'loop/2/measurement.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'advanced beyond'):
            self.backend()

    def test_rejects_source_completed_result(self):
        (self.source_run / 'result.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'completed source result'):
            self.backend()

    def test_rejects_count_inconsistent_with_bound_checkpoint(self):
        self.handoff['completed_updates'] = 2
        self.rebind_handoff()
        with self.assertRaisesRegex(ValueError, 'another run or step'):
            self.backend()

    def test_rejects_incomplete_joint_publication_even_after_rebinding(self):
        step = self.source_run / 'loop/1'
        manifest = step / 'model.gguf.joint.json'
        record = json.loads(manifest.read_text())
        record['status'] = 'writing'
        manifest.write_text(json.dumps(record))
        reached_path = step / 'reached.json'
        reached = json.loads(reached_path.read_text())
        reached['joint_sha256'] = digest(manifest)
        reached_path.write_text(json.dumps(reached))
        self.handoff['reached'] = self.bound(reached_path)
        self.rebind_handoff()
        with self.assertRaisesRegex(ValueError, 'complete declared joint'):
            self.backend()
        self.assertFalse((self.continuation_run / 'loop').exists())

    def test_corrupt_compact_bytes_are_refused_before_copy(self):
        path = self.source_run / 'loop/1/state-tensors/tensors.bin'
        path.write_bytes(path.read_bytes() + b'corrupt')
        with self.assertRaisesRegex(ValueError, 'source checkpoint'):
            self.backend()
        self.assertFalse((self.continuation_run / 'loop').exists())

    def test_symlinked_source_checkpoint_is_refused(self):
        path = self.source_run / 'loop/1/model.gguf'
        other = self.root / 'another.gguf'
        path.rename(other)
        path.symlink_to(other)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.backend()
        self.assertFalse((self.continuation_run / 'loop').exists())

    def test_foreign_capture_plan_is_refused(self):
        path = self.source_run / 'loop/2/capture-plan.json'
        plan = json.loads(path.read_text())
        plan['env']['PASS'] = '1'
        path.write_text(json.dumps(plan))
        self.handoff['capture_plan'] = self.bound(path)
        self.rebind_handoff()
        with self.assertRaisesRegex(ValueError, 'acquisition plan'):
            self.backend()

    def test_prior_device_run_requires_its_declared_physical_graph_provenance(self):
        visible = ['GPU-fixture-graph', 'GPU-fixture-vector']
        placement = dict(format='joint-inverse-device/1', device='cuda:1', card=1,
                         visible_devices=visible)
        self.source_declaration.update(device='cuda:0', card=0, vector_solver=placement)
        self.declaration.update(device='cuda:0', card=0, vector_solver=copy.deepcopy(placement))
        source = self.source_run / 'declaration.json'
        source.write_text(json.dumps(self.source_declaration))
        self.handoff['declaration'] = self.bound(source)
        self.declaration['continuation']['declaration'] = self.bound(source)
        plan_path = self.source_run / 'loop/2/capture-plan.json'
        plan = json.loads(plan_path.read_text())
        plan.update(physical_graph_uuid=visible[0], graph_card=0)
        plan_path.write_text(json.dumps(plan))
        self.handoff['capture_plan'] = self.bound(plan_path)
        self.rebind_handoff()
        found = vector_continuation._source(self.root, self.continuation_run, self.declaration)
        self.assertEqual(found[1]['completed_updates'], 1)
        plan['physical_graph_uuid'] = visible[1]
        plan_path.write_text(json.dumps(plan))
        self.handoff['capture_plan'] = self.bound(plan_path)
        self.rebind_handoff()
        with self.assertRaisesRegex(ValueError, 'acquisition plan'):
            vector_continuation._source(self.root, self.continuation_run, self.declaration)

    def test_continuation_directory_cannot_overlap_source(self):
        for path in (self.source_run, self.source_run / 'child', self.source_run.parent):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'overlap|staged once'):
                vector_continuation.Backend(path, self.declaration, root=self.root)

    def test_cannot_reset_count_or_overwrite_staged_state(self):
        backend = self.backend()
        with self.assertRaisesRegex(ValueError, 'positive completed'):
            vector_continuation.iterate_from(backend, 0)
        with self.assertRaisesRegex(ValueError, 'controller count'):
            vector_continuation.iterate_from(backend, 2)
        with self.assertRaisesRegex(ValueError, 'completed global'):
            backend.observe(1)
        with self.assertRaisesRegex(ValueError, 'staged once'):
            self.backend()


if __name__ == '__main__':
    unittest.main()
