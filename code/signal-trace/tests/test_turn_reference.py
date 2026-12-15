"""Original-only reference choice and component variation, without labels or text."""
import unittest

import numpy as np

from pipeline.weight_edit import turn_reference


class TurnReferenceTests(unittest.TestCase):
    def test_reference_is_an_observed_trace_not_the_group_mean(self):
        traces = {name: np.array([[[.1, value]]], dtype=np.float64)
                  for name, value in (('first', 0.), ('middle', .1), ('last', .4))}
        result = turn_reference.select(tuple(traces), traces.__getitem__)
        self.assertEqual(result.reference, 'middle')
        np.testing.assert_allclose(result.tolerance, [[[0., np.sqrt(.05)]]])
        self.assertAlmostEqual(result.scores['middle'], .05)
        self.assertEqual(traces['middle'][0, 0, 1], .1)

    def test_each_witness_and_original_event_keep_their_mass(self):
        traces = {name: np.array([[[.1, value]]], dtype=np.float64)
                  for name, value in (('first', 0.), ('middle', .1), ('last', .4))}
        baseline = turn_reference.select(tuple(traces), traces.__getitem__)
        traces['last'] = np.repeat(traces['last'], 3, axis=0)
        expanded = turn_reference.select(tuple(traces), traces.__getitem__)
        self.assertEqual(expanded.reference, baseline.reference)
        np.testing.assert_allclose(expanded.tolerance, baseline.tolerance)
        for name in traces:
            self.assertAlmostEqual(expanded.scores[name], baseline.scores[name])

    def test_one_nonself_witness_is_enough_to_define_the_rms(self):
        traces = {'a': np.array([[[1., 0.]]]), 'b': np.array([[[1., .5]]])}
        result = turn_reference.select(tuple(traces), traces.__getitem__)
        self.assertEqual(result.reference, 'a')
        np.testing.assert_array_equal(result.tolerance, [[[0., .5]]])
        with self.assertRaisesRegex(ValueError, 'nonself'):
            turn_reference.select(('a',), traces.__getitem__)

    def test_only_the_explicit_original_inventory_is_read(self):
        opened = []
        def read(name):
            opened.append(name)
            return np.array([[[1., 0.]]])
        result = turn_reference.select(('a', 'b', 'c'), read)
        self.assertEqual(set(opened), {'a', 'b', 'c'})
        self.assertEqual(result.reference, 'a')
        np.testing.assert_array_equal(result.tolerance, 0.)

    def test_original_coverage_reports_joint_departure_without_changing_selection(self):
        traces = {name: np.array([[[1., value]]])
                  for name, value in (('first', 0.), ('middle', .1), ('last', .4))}
        selected = turn_reference.select(tuple(traces), traces.__getitem__)
        before = selected.tolerance.copy()
        report = turn_reference.coverage(selected, traces.__getitem__)
        self.assertEqual(report['zero_tolerance_components'], 1)
        first, last = report['witnesses']['first'], report['witnesses']['last']
        self.assertEqual(first['frozen']['outside_current_events'], 0)
        self.assertEqual(last['frozen']['outside_current_events'], 1)
        self.assertEqual(last['frozen']['outside_components'], 1)
        self.assertEqual(last['leave_one_witness_out']['outside_current_events'], 1)
        self.assertAlmostEqual(last['frozen']['objective'], (.3 - np.sqrt(.05)) ** 2)
        np.testing.assert_array_equal(selected.tolerance, before)
        self.assertEqual(selected.reference, 'middle')

    def test_coverage_counts_inserted_events_without_inflating_original_mass(self):
        traces = {name: np.array([[[1., value]]])
                  for name, value in (('first', 0.), ('middle', .1), ('last', .4))}
        baseline = turn_reference.coverage(
            turn_reference.select(tuple(traces), traces.__getitem__), traces.__getitem__)
        traces['last'] = np.repeat(traces['last'], 3, axis=0)
        expanded = turn_reference.coverage(
            turn_reference.select(tuple(traces), traces.__getitem__), traces.__getitem__)
        for kind in ('frozen', 'leave_one_witness_out'):
            self.assertEqual(expanded['witnesses']['last'][kind]['outside_current_events'], 3)
            self.assertAlmostEqual(expanded['witnesses']['last'][kind]['objective'],
                                   baseline['witnesses']['last'][kind]['objective'])

    def test_coverage_does_not_invent_a_leave_out_scale_without_another_witness(self):
        traces = {'a': np.array([[[1., 0.]]]), 'b': np.array([[[1., .5]]])}
        report = turn_reference.coverage(
            turn_reference.select(tuple(traces), traces.__getitem__), traces.__getitem__)
        self.assertIsNone(report['witnesses']['b']['leave_one_witness_out'])

    def test_incomplete_or_undefined_original_traces_are_not_silently_dropped(self):
        for bad in (np.empty((0, 1, 2)), np.array([[[np.nan, 1.]]]),
                    np.zeros((1, 1, 2))):
            with self.subTest(bad=bad):
                def read(name):
                    return bad if name == 'b' else np.array([[[1., 0.]]])
                with self.assertRaises(ValueError):
                    turn_reference.select(('a', 'b', 'c'), read)


if __name__ == '__main__':
    unittest.main()
