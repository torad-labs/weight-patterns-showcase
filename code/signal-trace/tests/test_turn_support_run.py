"""Compile signed support from fixed original arrays without importing RMS."""
import json
import unittest

import numpy as np

from pipeline.weight_edit import turn_support_run
from tests import test_turn_reference_run as source_fixture


class TurnSupportRunTests(unittest.TestCase):
    def setUp(self):
        self.source = source_fixture.TurnReferenceRunTests()
        self.source.setUp()
        self.addCleanup(self.source.doCleanups)
        self.source.compile()
        self.output = self.source.root / 'support'
        self.output.mkdir()
        self.declaration = dict(implementation=[],
            basis=self.source.binding(self.source.output_run / 'reference.json'))

    def compile(self):
        return turn_support_run.compile_original(self.output, self.declaration, root=self.source.root)

    def test_fixed_original_paths_and_reference_are_kept_and_rms_is_not_read(self):
        old = self.source.output_run / 'tolerance.npy'
        np.save(old, np.full_like(np.load(old), np.nan))
        result = self.compile()
        record = json.loads((self.output / 'reference.json').read_text())
        self.assertEqual(record['reference'], 'first')
        self.assertFalse(record['closure_boundary_admitted'])
        self.assertEqual(result['wrong_trace_evaluations'], 0)
        self.assertFalse(result['prospective_weakening_condition_met'])
        for name in ('lower', 'upper'):
            np.testing.assert_array_equal(np.load(self.source.root / record[name]['record']), 0.)

    def test_changed_original_turn_is_refused_before_any_boundary_is_written(self):
        path = self.source.output_run / 'original-turns/second.npy'
        np.save(path, np.ones_like(np.load(path)))
        with self.assertRaisesRegex(ValueError, 'sha256'):
            self.compile()
        self.assertFalse((self.output / 'lower.npy').exists())


if __name__ == '__main__':
    unittest.main()
