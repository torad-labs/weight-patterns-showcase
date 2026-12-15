"""Whole-history errors retain original frames, not only averaged prototypes."""
import unittest

import numpy as np

from pipeline.weight_edit.context_score import paired_loss, history_pairs, own_answer


class ContextScoreTests(unittest.TestCase):
    def loss(self, current, target, pairs, current_size=None, target_size=None, weight=None, status=None):
        current, target = np.asarray(current, float), np.asarray(target, float)
        n, m = len(current), len(target)
        return paired_loss(current, np.zeros(n) if current_size is None else current_size,
                           target, np.zeros(m) if target_size is None else target_size,
                           np.ones((m, 2))/m if weight is None else weight,
                           np.zeros((m, 2), dtype=int) if status is None else status,
                           np.asarray(pairs, dtype=int))

    def test_identity_history_retains_exact_declared_sum(self):
        result = self.loss([[1, 0], [0, 1]], [[1, 0], [0, 1]], [[0, 0], [1, 1]])
        self.assertTrue(result["complete"])
        self.assertEqual(result["direction"], 0)
        self.assertEqual(result["size"], 0)
        self.assertEqual(result["reference_rows"], 2)

    def test_many_reference_frames_do_not_lose_direction_dispersion(self):
        result = self.loss([[1, 1]], [[1, 0], [0, 1]], [[0, 0], [0, 1]])
        self.assertAlmostEqual(result["direction"], 2 - np.sqrt(2))
        self.assertGreater(result["direction"], 0)

    def test_many_reference_frames_do_not_lose_size_variance(self):
        result = self.loss([[1, 0]], [[1, 0], [1, 0]], [[0, 0], [0, 1]],
                           target_size=[-1, 1])
        self.assertEqual(result["size"], 1)

    def test_longer_history_preserves_original_frame_mass(self):
        result = self.loss([[-1, 0]]*3, [[1, 0]]*2, [[0, 0], [1, 0], [2, 1]],
                           current_size=[1, 1, 1], weight=[[.4, .4], [.6, .6]])
        self.assertAlmostEqual(result["direction"], 4)
        self.assertAlmostEqual(result["size"], 1)
        self.assertEqual(result["current_rows"], 3)
        self.assertEqual(result["known_reference_mass"], [1, 1])

    def test_missing_current_channel_is_not_an_improvement(self):
        result = self.loss([[0, 0], [1, 0]], [[1, 0]]*2, [[0, 0], [1, 1]],
                           current_size=[1, 1])
        self.assertFalse(result["complete"])
        self.assertIsNone(result["direction"])
        self.assertEqual(result["size"], 1)
        self.assertEqual(result["unresolved_current_mass"], [.5, 0])
        self.assertEqual(result["observed_direction"], 0)

    def test_unknown_target_is_not_a_zero_request_or_a_nan_product(self):
        result = self.loss([[1, 0]]*2, [[np.nan, np.nan], [1, 0]], [[0, 0], [1, 1]],
                           weight=[[0, .5], [.5, .5]], status=[[2, 0], [0, 0]])
        self.assertFalse(result["complete"])
        self.assertEqual(result["unknown_reference_rows"], [1, 0])
        self.assertEqual(result["observed_direction"], 0)
        self.assertIsNone(result["direction"])
        self.assertEqual(result["size"], 0)

    def test_a_zero_weight_without_unknown_status_is_refused(self):
        with self.assertRaises(ValueError):
            self.loss([[1, 0]], [[1, 0]], [[0, 0]], weight=[[0, 1]])

    def test_target_directions_are_not_renormalized(self):
        result = self.loss([[1, 0]], [[.999999999, 0]], [[0, 0]])
        self.assertGreater(result["direction"], 0)

    def test_registration_cannot_skip_either_complete_progression(self):
        with self.assertRaises(ValueError):
            self.loss([[1, 0]]*3, [[1, 0]]*2, [[0, 0], [2, 1]])
        with self.assertRaises(ValueError):
            self.loss([[1, 0]]*2, [[1, 0]]*2, [[0, 0], [0, 0], [1, 1]])

    def test_identical_tokens_force_identity_and_reject_a_nonidentity_mapping(self):
        np.testing.assert_array_equal(history_pairs([1, 2], [1, 2]), [[0, 0], [1, 1]])
        with self.assertRaises(ValueError):
            history_pairs([1, 2], [1, 2], [[0, 0], [0, 1], [1, 1]])

    def test_changed_tokens_need_a_complete_current_to_original_mapping(self):
        with self.assertRaises(ValueError):
            history_pairs([3], [1, 2])
        np.testing.assert_array_equal(history_pairs([3], [1, 2], [[0, 0], [0, 1]]),
                                      [[0, 0], [0, 1]])

    def test_own_history_requires_every_token_and_its_ending(self):
        good = dict(tokens=[1, 2], steps=2, first_step_not_its_own=None,
                    steps_not_its_own=0, ended_with_an_end_token=True)
        self.assertTrue(own_answer(good, 3))
        self.assertTrue(own_answer(dict(good, ended_with_an_end_token=False), 2))
        for change in [
            dict(ended_with_an_end_token=False), dict(first_step_not_its_own=1),
            dict(steps_not_its_own=1), dict(steps=3),
        ]:
            with self.assertRaises(ValueError):
                own_answer(dict(good, **change), 3)

    def test_missing_history_evidence_is_refused_not_inferred_from_silence(self):
        with self.assertRaises(ValueError):
            own_answer(dict(tokens=[1], steps=1), 1)


if __name__ == "__main__":
    unittest.main()
