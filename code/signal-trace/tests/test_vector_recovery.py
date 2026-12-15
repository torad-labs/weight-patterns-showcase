"""Recovery preserves its native input and uses the ordinary post-write capture.

The engine/proposal are fixture stand-ins; storage, loading, measurement,
controller and the solver callback use their actual implementations.
"""
import copy
import json
import unittest
from unittest.mock import patch

from pipeline.weight_edit import pair_loop, turn_correction, vector_loop, vector_recovery
from pipeline.weight_edit.functional_reading import digest
from tests import test_vector_loop_connection as connection_fixture


class VectorRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.connection = connection_fixture.VectorLoopConnectionTests()
        self.connection.setUp()
        self.addCleanup(self.connection.doCleanups)
        fixture = self.connection.fixture
        self.root = fixture.source.root
        self.source_run = fixture.output
        self.bound = fixture.source.binding
        declaration = self.connection.declaration
        review = self.root / 'fixture-review.md'
        review.write_text('Accepted fixture build; not a research verdict.\n')
        declaration['whole_build_review'] = dict(accepted=True, source=self.bound(review))
        source_declaration = self.source_run / 'declaration.json'
        source_declaration.write_text(json.dumps(declaration))

        def original_acquisition(number, model):
            folder = self.connection.acquire(number, model)
            path = folder / 'reading.json'
            reading = json.loads(path.read_text())
            reading.update(acquisition='native-events-only',
                           declaration_sha256=digest(source_declaration))
            path.write_text(json.dumps(reading))
            return folder

        original = vector_loop.Backend(self.source_run, declaration, root=self.root,
                                       acquire=original_acquisition)
        observation = original.observe(1)
        (self.source_run / 'loop/1/inverse-progress.json').write_text(
            json.dumps(dict(iteration=33, linear_objective=observation['objective'] / 2)))
        self.declaration = copy.deepcopy(declaration)
        self.declaration['recovery'] = dict(
            declaration=self.bound(source_declaration),
            measurement=self.bound(self.source_run / 'loop/1/measurement.json'),
            reading=observation['reading'], correspondence=observation['correspondence'])
        self.recovery_run = self.root / 'recovery-run'
        self.recovery_run.mkdir()
        # Later fixture acquisition/proposal records must belong to the new run.
        fixture.output = self.recovery_run
        self.connection.declaration = self.declaration

    def backend(self):
        return vector_recovery.Backend(self.recovery_run, self.declaration, root=self.root,
                                       acquire=self.connection.acquire)

    def test_reuses_original_observation_then_installs_and_freshly_acquires(self):
        originals = {path: digest(path) for path in self.source_run.rglob('*') if path.is_file()}
        with patch.object(turn_correction, 'propose', side_effect=self.connection.proposal), \
                patch.object(vector_loop.Backend, 'post_closure', autospec=True,
                             side_effect=self.connection.post_closure):
            result = pair_loop.iterate(self.backend())
        self.assertEqual(result['updates'], 1)
        self.assertTrue(result['closure'])
        self.assertFalse(result['repair_claim'])
        self.assertEqual([number for number, _ in self.connection.fixture.calls], [1, 2])
        measured = json.loads((self.recovery_run / 'loop/1/measurement.json').read_text())
        self.assertEqual(measured['recovered_from'], self.declaration['recovery']['measurement'])
        self.assertEqual(measured['reading'], self.declaration['recovery']['reading'])
        self.assertIn('no fresh acquisition', measured['measure'])
        self.assertFalse((self.recovery_run / 'loop/1/capture').exists())
        progress = json.loads((self.recovery_run / 'loop/1/inverse-progress.json').read_text())
        self.assertEqual(progress['iteration'], 1)  # The actual tiny inverse restarted at zero.
        self.assertEqual({path: digest(path) for path in self.source_run.rglob('*') if path.is_file()},
                         originals)

    def test_source_and_recovery_directories_cannot_overlap(self):
        for directory in (self.source_run, self.source_run / 'nested-recovery', self.source_run.parent):
            with self.subTest(directory=directory):
                self.recovery_run = directory
                with self.assertRaisesRegex(ValueError, 'must not overlap'):
                    self.backend()
        self.assertFalse((self.source_run / 'nested-recovery').exists())

    def test_main_validates_backend_before_writing_execution(self):
        run = self.root / 'studies/04-round-2-overlap/runs/recovery'
        with patch.object(vector_recovery, 'ROOT', self.root), \
                patch.object(vector_recovery, 'check_native_run', return_value=self.declaration), \
                patch.object(vector_recovery, 'Backend', side_effect=ValueError('must not overlap')), \
                patch.object(vector_recovery, 'save') as save, \
                patch('sys.argv', ['vector_recovery', str(run)]):
            with self.assertRaisesRegex(ValueError, 'must not overlap'):
                vector_recovery.main()
        save.assert_not_called()

    def test_refuses_changed_reading_even_when_the_current_bytes_are_available(self):
        reading = self.root / self.declaration['recovery']['reading']['record']
        reading.write_text(reading.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'sha256'):
            self.backend()
        self.assertFalse((self.recovery_run / 'loop').exists())

    def test_refuses_rebinding_correspondence_to_current_bytes(self):
        pairs = self.root / self.declaration['recovery']['correspondence']['record']
        pairs.write_bytes(pairs.read_bytes() + b'changed')
        self.declaration['recovery']['correspondence'] = self.bound(pairs)
        with self.assertRaisesRegex(ValueError, 'previously recorded correspondence'):
            self.backend()
        self.assertFalse((self.recovery_run / 'loop').exists())

    def test_refuses_changed_scientific_configuration(self):
        self.declaration['reference']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'changes the original experiment: reference'):
            self.backend()

    def test_refuses_to_reset_the_update_count_after_a_published_state(self):
        (self.source_run / 'loop/1/reached.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'without an update'):
            self.backend()

    def test_descendant_corruption_is_rejected_before_the_inverse(self):
        reading_file = self.root / self.declaration['recovery']['reading']['record']
        record = json.loads(reading_file.read_text())
        array = reading_file.parent / record['merges'][0]['file']
        array.write_bytes(array.read_bytes() + b'changed')
        with patch.object(turn_correction, 'propose') as propose:
            with self.assertRaisesRegex(ValueError, 'sha256'):
                pair_loop.iterate(self.backend())
        propose.assert_not_called()
        self.assertFalse((self.recovery_run / 'loop').exists())


if __name__ == '__main__':
    unittest.main()
