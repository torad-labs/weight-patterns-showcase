"""A compiled reference loads the exact original turns, not replacement states."""
import json
import unittest

import numpy as np

from pipeline.weight_edit import turn_artifact, turn_correction
from tests import test_turn_reference_run as source_fixture


class TurnArtifactTests(unittest.TestCase):
    def setUp(self):
        source = self.source = source_fixture.TurnReferenceRunTests()
        source.setUp()
        self.addCleanup(source.doCleanups)
        source.compile()
        self.path = source.output_run / 'reference.json'
        self.binding = source.binding(self.path)
        self.identity = source.definition['sources']['model']['sha256']

    def load(self, **changes):
        return turn_artifact.load(self.source.root, self.binding,
            original_model_sha256=changes.get('original_model_sha256', self.identity),
            expected_merges=changes.get('expected_merges', len(self.source.native['merged'])))

    def test_frozen_artifact_reproduces_the_native_reference_boundary(self):
        reference = self.load()
        pairs = turn_correction.correspondence(reference, self.source.native)
        reading = turn_correction.measurement(reference, self.source.native, pairs)
        self.assertEqual(reading['outside'], 0)
        self.assertEqual(reading['objective'], 0.)

    def test_another_model_or_incomplete_merge_inventory_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'original model'):
            self.load(original_model_sha256='other-model')
        with self.assertRaisesRegex(ValueError, 'merge'):
            self.load(expected_merges=len(self.source.native['merged']) - 1)

    def test_changed_array_is_refused_instead_of_recalibrating(self):
        record = json.loads(self.path.read_text())
        path = self.source.root / record['tolerance']['record']
        array = np.load(path)
        array[...] = 1.
        np.save(path, array)
        with self.assertRaisesRegex(ValueError, 'sha256'):
            self.load()


if __name__ == '__main__':
    unittest.main()
