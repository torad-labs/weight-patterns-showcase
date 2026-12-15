"""Expected correspondence, not expected hidden model behavior."""
import unittest

from pipeline.correspondence.solution_correspondence import mandatory_matches, annotate, correspond


def result(text):
    # Explicit character tokens let the examples pin order and byte boundaries.
    pieces = list(text)
    return {'content': text, 'prompt_tokens': [900], 'steps': [
        {'step': i, 'input_position': i, 'selected': ord(c),
         'piece': c, 'piece_bytes_hex': c.encode().hex()}
        for i, c in enumerate(pieces)]}


class CorrespondenceTests(unittest.TestCase):
    def test_ambiguity_is_not_resolved_by_arbitrary_tie_break(self):
        self.assertEqual(mandatory_matches(['a', 'x', 'x', 'b'], ['a', 'x', 'b']),
                         [(0, 0), (3, 2)])
        self.assertEqual(mandatory_matches(['a', 'b'], ['a', 'b']), [(0, 0), (1, 1)])

    def test_every_automatic_pair_is_in_all_optimal_paths(self):
        from functools import lru_cache
        from itertools import product
        def all_paths(a, b):
            @lru_cache(None)
            def paths(i, j):
                if i == len(a) or j == len(b):
                    return frozenset([()])
                choices = set(paths(i + 1, j)) | set(paths(i, j + 1))
                if a[i] == b[j]:
                    choices.update(((i, j),) + p for p in paths(i + 1, j + 1))
                longest = max(map(len, choices))
                return frozenset(p for p in choices if len(p) == longest)
            return paths(0, 0)
        strings = [p for n in range(5) for p in product('ab', repeat=n)]
        for a in strings:
            for b in strings:
                expected = set.intersection(*(set(p) for p in all_paths(a, b)))
                self.assertEqual(set(mandatory_matches(a, b)), expected, (a, b))

    def test_numerals_keep_values_and_sections_keep_order(self):
        left = result('**Initial State:**\nK = 9\n**Final State:**\nH = 3\nAvailable energy = 9')
        right = result('**Initial State:**\nK = 7\n**Final State:**\nH = 1\nAvailable energy = 7')
        mapping = correspond(annotate(left, prompt_tokens=[900]), annotate(right, prompt_tokens=[900]))
        numeric = [p for p in mapping['predictions'] if p['numeric_pair']]
        self.assertEqual([(p['left_piece'], p['right_piece']) for p in numeric],
                         [('9', '7'), ('3', '1'), ('9', '7')])
        pairs = [(p['left_prediction'], p['right_prediction']) for p in mapping['predictions']]
        self.assertEqual(pairs, sorted(pairs))
        self.assertEqual(len(set(x for x, _ in pairs)), len(pairs))
        self.assertEqual(len(set(y for _, y in pairs)), len(pairs))
        reordered = result('**Final State:**\nH = 1\n**Initial State:**\nK = 7\nAvailable energy = 7')
        reordered_map = correspond(annotate(left, prompt_tokens=[900]), annotate(reordered, prompt_tokens=[900]))
        both = {p['section'] for p in reordered_map['predictions']}
        self.assertFalse({'initial', 'destination'}.issubset(both))

    def test_equal_prompt_length_does_not_mean_same_prompt(self):
        recorded = result('Same response')
        recorded['prompt_tokens'] = 2  # Native result field is a count, not IDs.
        mapping = correspond(annotate(recorded, prompt_tokens=[10, 11]),
                             annotate(recorded, prompt_tokens=[10, 12]))
        self.assertFalse(mapping['same_prompt'])

    def test_first_different_selection_still_has_the_same_incoming_history(self):
        mapping = correspond(annotate(result('abcX tail'), prompt_tokens=[10, 11]),
                             annotate(result('abcY tail'), prompt_tokens=[10, 11]))
        at_branch = next(p for p in mapping['predictions'] if p['left_prediction'] == 3)
        self.assertEqual(at_branch['right_prediction'], 3)
        self.assertTrue(at_branch['identical_incoming_history'])
        self.assertEqual((at_branch['left_piece'], at_branch['right_piece']), ('X', 'Y'))
        later = [p for p in mapping['predictions'] if p['left_prediction'] > 3]
        self.assertTrue(later)
        self.assertTrue(all(not p['identical_incoming_history'] for p in later))


if __name__ == '__main__':
    unittest.main()
