"""Original probe/witness coordinates retain raw events and fixed original mass."""
from fractions import Fraction
import unittest

import numpy as np

from pipeline.weight_edit.functional_layout import Plan


def fixture_plan():
    names = ['a', 'b', 'c', 'd']
    members = {name: dict(question=2, steps=2 + (name == 'b')) for name in names}
    paths = {}
    for axis in names:
        paths[axis] = {}
        for donor in names:
            if axis == donor:
                continue
            paths[axis][donor] = {}
            for domain, field in (('question', 'question'), ('answer', 'steps')):
                n, m = members[donor][field], members[axis][field]
                paths[axis][donor][domain] = [[i, 0] for i in range(n)] + [[n - 1, j] for j in range(1, m)]
    return Plan(members, names, paths, merges=12), paths


class FunctionalLayoutTests(unittest.TestCase):
    def test_each_original_witness_has_fixed_probe_mass_without_averaging_rows(self):
        plan, _ = fixture_plan()
        probes = plan.probes('a', 'answer', 0)
        for name in plan.axes:
            part = [probe for probe in probes if probe.case == name]
            self.assertEqual(sum((Fraction(1, probe.denominator) for probe in part), Fraction()),
                             Fraction(1, len(plan.axes)))
            self.assertEqual(len(part), len({probe.position for probe in part}))
        self.assertEqual([probe.position for probe in probes if probe.case == 'b'], [2, 3, 4])

    def test_reference_exclusion_is_by_original_identity_not_current_tokens(self):
        plan, _ = fixture_plan()
        self.assertEqual({point.case for point in plan.witnesses('a', 'answer', 0, recipient='b')}, {'c', 'd'})
        self.assertEqual({point.case for point in plan.witnesses('a', 'answer', 0, recipient='a')}, {'b', 'c', 'd'})
        self.assertEqual({point.case for point in plan.witnesses('a', 'answer', 0, recipient='new')}, {'b', 'c', 'd'})

    def test_duplicate_path_entries_do_not_create_probe_mass(self):
        plan, paths = fixture_plan()
        paths['a']['b']['answer'].insert(0, [0, 0])
        duplicate = Plan(plan.members, plan.axes, paths, merges=12)
        self.assertEqual(plan.probes('a', 'answer', 0), duplicate.probes('a', 'answer', 0))

    def test_incomplete_original_paths_cannot_define_a_reference(self):
        plan, paths = fixture_plan()
        paths['a']['b']['answer'] = [[0, 0]]
        with self.assertRaisesRegex(ValueError, 'complete'):
            Plan(plan.members, plan.axes, paths, merges=12)

    def test_all_events_and_merges_are_counted_from_source(self):
        plan, _ = fixture_plan()
        expected = sum(entry['question'] + entry['steps'] for entry in plan.members.values())
        stats = plan.statistics()
        self.assertEqual(stats['axis_events'], expected)
        self.assertEqual(stats['axis_merge_events'], expected * plan.merges)
        self.assertGreater(stats['probe_slots'], stats['axis_events'])
        for axis in plan.axes:
            for domain in ('question', 'answer'):
                for donor in plan.axes:
                    pairs = plan.path(axis, donor, domain)
                    field = 'question' if domain == 'question' else 'steps'
                    np.testing.assert_array_equal(np.unique(pairs[:, 0]), np.arange(plan.members[donor][field]))
                    np.testing.assert_array_equal(np.unique(pairs[:, 1]), np.arange(plan.members[axis][field]))


if __name__ == '__main__':
    unittest.main()
