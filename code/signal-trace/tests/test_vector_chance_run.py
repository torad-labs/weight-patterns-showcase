"""The original vector-chance artifact binds its population, fields and loader."""
import json
import unittest

import numpy as np

from pipeline.weight_edit import turn_artifact, turn_correction, vector_chance_run
from tests import test_turn_reference_run as source_fixture


class VectorChanceRunTests(unittest.TestCase):
    def setUp(self):
        self.source = source_fixture.TurnReferenceRunTests()
        self.source.setUp()
        self.addCleanup(self.source.doCleanups)
        self.source.compile()
        self.output = self.source.root / 'vector'
        self.output.mkdir()
        self.declaration = dict(implementation=[],
            basis=self.source.binding(self.source.output_run / 'reference.json'))

    def test_complete_original_vector_fields_load_into_the_identical_runtime_boundary(self):
        result = vector_chance_run.compile_original(self.output, self.declaration, root=self.source.root)
        record = json.loads((self.output / 'reference.json').read_text())
        self.assertEqual(record['format'], 'single-original-vector-chance/1')
        self.assertEqual(result['weight_updates'], 0)
        self.assertEqual(result['wrong_trace_evaluations'], 0)
        for name in ('chance', 'within', 'between', 'offset'):
            array = np.load(self.source.root / record[name]['record'])
            self.assertEqual(array.shape, self.source.native['merged'][0].shape[:1]
                             + (len(self.source.native['merged']),))
            np.testing.assert_array_equal(array, 0.)
        reference = turn_artifact.load(self.source.root, self.source.binding(self.output / 'reference.json'),
            original_model_sha256=self.source.definition['sources']['model']['sha256'],
            expected_merges=len(self.source.native['merged']))
        pairs = turn_correction.correspondence(reference, self.source.native)
        reading = turn_correction.measurement(reference, self.source.native, pairs)
        self.assertEqual(reading['outside'], 0)
        self.assertEqual(reading['objective'], 0.)

    def test_missing_original_array_cannot_be_replaced_by_the_old_rms(self):
        (self.source.output_run / 'original-turns/second.npy').unlink()
        with self.assertRaises(FileNotFoundError):
            vector_chance_run.compile_original(self.output, self.declaration, root=self.source.root)
        self.assertFalse((self.output / 'chance.npy').exists())


if __name__ == '__main__':
    unittest.main()
