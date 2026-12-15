import unittest
import numpy as np
from pipeline.overlap.envelopes import group_envelope, common_difference

class CommonEnvelopeTests(unittest.TestCase):
    def compare(self, failure, success):
        return common_difference(group_envelope(np.asarray(failure, dtype="f8")), group_envelope(np.asarray(success, dtype="f8")))

    def test_excludes_single_member_coordinate_without_erasing_shared_direction(self):
        result = self.compare([[.25, 0, 0]] * 3, [[.25, 1, 0], [.25, 1, 0], [.25, .6, .5]])
        np.testing.assert_allclose(result["gap"], [0, .6, 0])

    def test_preserves_shared_direction_with_different_strengths(self):
        result = self.compare([[0, 0]] * 3, [[.1, -.2], [1, -2], [1, -2]])
        np.testing.assert_allclose(result["gap"], [.1, -.2])

    def test_overlapping_groups_have_no_unanimous_coordinate_gap(self):
        result = self.compare([[0], [2]], [[1], [3]])
        np.testing.assert_array_equal(result["gap"], [0])
        self.assertGreater(float(result["raw_difference"][0]), 0)

    def test_known_native_coordinates_obey_every_cross_group_difference(self):
        rng = np.random.default_rng(0)
        f = rng.normal(size=(7, 4, 8))
        s = rng.normal(size=(9, 4, 8)) + np.arange(8)
        r = self.compare(f, s); g = r["gap"]
        for member_f in f:
            for member_s in s:
                actual = member_s - member_f
                self.assertTrue(np.all(actual[g > 0] >= g[g > 0]))
                self.assertTrue(np.all(actual[g < 0] <= g[g < 0]))
        self.assertTrue(np.all(np.abs(g) <= np.abs(r["raw_difference"]) + np.finfo(float).eps))
        swapped = self.compare(s, f)
        np.testing.assert_array_equal(swapped["gap"], -g)

    def test_singleton_is_explicitly_unqualified(self):
        result = self.compare([[0]], [[1], [2]])
        self.assertFalse(result["multi_member"])
        np.testing.assert_array_equal(result["gap"], [0])

if __name__ == "__main__": unittest.main()
