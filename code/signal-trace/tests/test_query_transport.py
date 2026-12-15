import unittest

import numpy as np

from pipeline.observation.query_transport import query, source_ratio, solve_query


class QueryTransportTest(unittest.TestCase):
    def test_changes_source_balance_without_changing_raw_query_length(self):
        raw = np.array([1., .4, -.2, .3])
        gain = np.ones(4)
        rotation = (np.ones(2), np.zeros(2))
        keys = np.eye(4)[:2]
        descent = np.array([True, False])
        climb = ~descent
        changed, detail = solve_query(raw, gain, 0., rotation, keys, descent, climb, 1., 0.)
        self.assertAlmostEqual(np.linalg.norm(changed), np.linalg.norm(raw), places=12)
        self.assertAlmostEqual(source_ratio(query(changed, gain, 0., rotation), keys, descent, climb, 1.)[0], 0., places=8)
        self.assertGreater(detail['iterations'], 0)
        np.testing.assert_array_equal(raw, [1., .4, -.2, .3])

    def test_identical_source_keys_cannot_change_their_relative_probability(self):
        with self.assertRaisesRegex(ValueError, 'unreachable'):
            solve_query(np.ones(4), np.ones(4), 0., (np.ones(2), np.zeros(2)),
                        np.ones((2, 4)), np.array([True, False]), np.array([False, True]), 1., .2)


if __name__ == '__main__':
    unittest.main()
