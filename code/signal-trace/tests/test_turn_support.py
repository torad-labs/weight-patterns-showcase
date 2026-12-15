"""Observed signed support, not an RMS scale or a symmetric expansion."""
import unittest

import numpy as np

from pipeline.weight_edit import turn_support


class TurnSupportTests(unittest.TestCase):
    def build(self, repeat=1):
        traces = {'reference': np.array([[[1., .1]]]),
                  'first': np.array([[[1., 0.]]]),
                  'last': np.repeat(np.array([[[1., .4]]]), repeat, axis=0)}
        paths = {'first': np.array([[0, 0]]),
                 'last': np.array([[0, index] for index in range(repeat)])}
        return turn_support.compile('reference', tuple(traces), traces.__getitem__, paths)

    def test_signed_bounds_are_exact_observations_without_opposite_sign_expansion(self):
        result = self.build()
        np.testing.assert_array_equal(result.lower, [[[0., -.1]]])
        np.testing.assert_array_equal(result.upper, [[[0., .4 - .1]]])
        for witness in result.coverage['witnesses'].values():
            self.assertEqual(witness['frozen']['outside_current_events'], 0)
            self.assertEqual(witness['frozen']['objective'], 0.)
            self.assertEqual(witness['leave_one_witness_out']['outside_current_events'], 1)
        self.assertFalse(result.coverage['independent_validation'])

    def test_every_inserted_event_is_reported_with_fixed_original_mass(self):
        one, many = self.build(), self.build(3)
        np.testing.assert_array_equal(one.lower, many.lower)
        np.testing.assert_array_equal(one.upper, many.upper)
        first = one.coverage['witnesses']['last']['leave_one_witness_out']
        second = many.coverage['witnesses']['last']['leave_one_witness_out']
        self.assertEqual(second['outside_current_events'], 3)
        self.assertAlmostEqual(first['objective'], second['objective'])

    def test_missing_witness_correspondence_cannot_silently_shrink_support(self):
        with self.assertRaisesRegex(ValueError, 'complete'):
            turn_support.compile('reference', ('reference', 'a', 'b'),
                lambda _: np.array([[[1., 0.]]]), {'a': np.array([[0, 0]])})


if __name__ == '__main__':
    unittest.main()
