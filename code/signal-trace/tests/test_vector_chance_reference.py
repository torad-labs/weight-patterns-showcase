"""Predictive vector variation keeps witness mass, within-event spread and offset."""
import unittest

import numpy as np

from pipeline.weight_edit import vector_chance_reference


class VectorChanceReferenceTests(unittest.TestCase):
    def data(self, repeat=1, copies=1):
        traces = {'reference': np.array([[[1., 0.]]])}
        paths = {}
        for copy in range(copies):
            first, second = f'first-{copy}', f'second-{copy}'
            traces[first] = np.tile(np.array([[[1., -1.]], [[1., 1.]]]), (repeat, 1, 1))
            traces[second] = np.array([[[1., 2.]]])
            paths[first] = np.array([[0, i] for i in range(len(traces[first]))])
            paths[second] = np.array([[0, 0]])
        return traces, paths

    def compile(self, **kwargs):
        traces, paths = self.data(**kwargs)
        return vector_chance_reference.compile('reference', tuple(traces), traces.__getitem__, paths)

    def test_predictive_chance_is_within_plus_between_plus_reference_offset(self):
        result = self.compile()
        np.testing.assert_array_equal(result.chance, [[2.5]])
        np.testing.assert_array_equal(result.within, [[.5]])
        np.testing.assert_array_equal(result.between, [[1.]])
        np.testing.assert_array_equal(result.offset, [[1.]])
        self.assertEqual(result.coverage['witnesses']['first-0']['frozen']['outside_current_events'], 0)
        self.assertEqual(result.coverage['witnesses']['second-0']['frozen']['outside_current_events'], 0)
        self.assertEqual(result.coverage['witnesses']['second-0']['leave_one_witness_out']['outside_current_events'], 1)

    def test_more_measurements_do_not_turn_execution_variation_into_a_standard_error(self):
        baseline = self.compile()
        for changed in (self.compile(repeat=3), self.compile(copies=2)):
            np.testing.assert_array_equal(changed.chance, baseline.chance)
            np.testing.assert_array_equal(changed.within, baseline.within)
            np.testing.assert_array_equal(changed.between, baseline.between)

    def test_one_scalar_chance_is_recorded_for_each_whole_merge_vector(self):
        result = self.compile()
        self.assertEqual(result.chance.shape, (1, 1))
        self.assertFalse(result.coverage['independent_validation'])
        self.assertNotIn('prospective_weakening_condition_met', result.coverage)


if __name__ == '__main__':
    unittest.main()
