import unittest

from pipeline.correspondence.cache_correspondence import history_pairs, written_pairs


class CacheCorrespondenceTests(unittest.TestCase):
    def test_divergent_history_uses_declared_token_roles_not_equal_slot_numbers(self):
        pairs = history_pairs([(0, 0), (1, 1), (2, 3)], [(0, 0), (1, 2), (3, 3)], 3, 4)
        self.assertEqual(pairs, [(0, 0), (1, 1), (2, 3), (3, 4), (4, 6), (6, 7)])
        # At these actual cache versions, the newly predicted tokens have not
        # been supplied yet. The missing left token 2 is not invented as a pair.
        self.assertEqual(written_pairs(pairs, range(6), range(7)),
                         [(0, 0), (1, 1), (2, 3), (3, 4), (4, 6)])

    def test_unwritten_cache_holes_remain_unmatched(self):
        pairs = history_pairs([(0, 0), (1, 1)], [(0, 0), (1, 1)], 2, 2)
        self.assertEqual(written_pairs(pairs, [0, 2, 3], [0, 1, 3]), [(0, 0), (3, 3)])

    def test_ambiguous_or_reordered_history_is_not_silently_paired(self):
        for prompt, generated in [([(0, 0), (0, 1)], []),
                                  ([(0, 0)], [(0, 1), (1, 0)]),
                                  ([(0, 0)], [(-1, 0)])]:
            with self.subTest(prompt=prompt, generated=generated):
                with self.assertRaises(ValueError):
                    history_pairs(prompt, generated, 2, 2)


if __name__ == '__main__':
    unittest.main()
