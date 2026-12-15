"""Group observations keep complete vectors, actual branches and coverage."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests import test_compare_occurrences as fixtures
from pipeline.native_records.group_observation import GroupObservation


class GroupObservationTests(unittest.TestCase):
    setUp = fixtures.ConnectedComparisonTests.setUp
    tearDown = fixtures.ConnectedComparisonTests.tearDown
    fixture = fixtures.ConnectedComparisonTests.fixture
    mapping = fixtures.ConnectedComparisonTests.mapping

    def test_group_reserves_its_array_blocks_before_observation(self):
        a = self.fixture('a', [[1, 2], [2, 4], [3, 6], [5, 10]])
        g = GroupObservation.create(self.root/'group', a/'signal-events.jsonl',
                                    dict(gpu=0, role='fixture', reference='a'))
        for name in ['vector-sums.f32', 'addition-change-sums.f32', 'location-statistics.f64']:
            info = (g.path/name).stat()
            self.assertGreaterEqual(info.st_blocks*512, info.st_size)
        np.testing.assert_array_equal(g.sums, 0)
        self.assertEqual(g.state['members'], [])

    def test_group_mean_preserves_all_steps_and_member_values_remain_recoverable(self):
        a = self.fixture('a', [[1, 2], [2, 4], [3, 6], [5, 10]])
        b = self.fixture('b', [[2, 1], [4, 2], [6, 3], [10, 5]])
        g = GroupObservation.create(self.root/'group', a/'signal-events.jsonl',
                                    dict(gpu=0, role='fixture', reference='a'))
        g.add('a', a/'signal-events.jsonl', a/'signal-data.bin', self.mapping())
        g.add('b', b/'signal-events.jsonl', b/'signal-data.bin', self.mapping())
        report = g.finish()
        np.testing.assert_array_equal(g.mean(1, 0), [3, 3])
        np.testing.assert_array_equal(g.mean(1, 1), [4.5, 4.5])
        np.testing.assert_array_equal(g.mean(1, 2), [7.5, 7.5])
        np.testing.assert_array_equal(g.addition_change(1, 2), [4.5, 4.5])
        self.assertIsNone(g.addition_change(1, 0))
        self.assertEqual(report['members'], ['a', 'b'])
        self.assertEqual(report['location_count'], 3)
        self.assertEqual(g.schema(1)[2]['ports'],
                         [{'weight': None, 'producer': 0, 'cache': None, 'unresolved': None},
                          {'weight': None, 'producer': 1, 'cache': None, 'unresolved': None}])
        members=json.loads((self.root/'group/members/b.json').read_text())
        self.assertEqual(members['native_data'], str(b/'signal-data.bin'))
        self.assertEqual(members['correspondence']['frames'][0]['right_execution'], 1)
        # Mean squared distance from the mean for the two distinct branch outputs.
        self.assertAlmostEqual(g.dispersion(1,0), 2.0)
        self.assertAlmostEqual(g.dispersion(1,2), 12.5)

    def test_missing_correspondence_does_not_become_zero_or_duplicate_a_question(self):
        a = self.fixture('a', [[1, 2], [2, 4], [3, 6], [5, 10]])
        g = GroupObservation.create(self.root/'group', a/'signal-events.jsonl',
                                    dict(gpu=0, role='fixture', reference='a'))
        g.add('a', a/'signal-events.jsonl', a/'signal-data.bin', self.mapping())
        with self.assertRaisesRegex(ValueError, 'already contributed'):
            g.add('a', a/'signal-events.jsonl', a/'signal-data.bin', self.mapping())
        empty = dict(relation='fixture', frames=[], unmatched_right_predictions=[0])
        g.add('unmatched', a/'signal-events.jsonl', a/'signal-data.bin', empty)
        np.testing.assert_array_equal(g.mean(1,2), [5,10])
        self.assertEqual(g.count(1,2), 1)
        self.assertEqual(g.finish()['members'], ['a','unmatched'])

    def test_missing_actual_edge_is_not_invented_to_make_a_group(self):
        a = self.fixture('a', [[1, 2], [2, 4], [3, 6], [5, 10]])
        b = self.fixture('b', [[2, 1], [4, 2], [6, 3], [10, 5]], broken_source=True)
        g = GroupObservation.create(self.root/'group', a/'signal-events.jsonl',
                                    dict(gpu=0, role='fixture', reference='a'))
        with self.assertRaisesRegex(ValueError, 'source-port structure'):
            g.add('b', b/'signal-events.jsonl', b/'signal-data.bin', self.mapping())


if __name__=='__main__':
    unittest.main()
