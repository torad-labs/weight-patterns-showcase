"""The signed recurrence diagnostic must compare held members without self energy."""
import hashlib
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pipeline.weight_edit.residual_contrast import (
    held_sets, axis_mass, field_statistics, residual_fields, complete_sum,
)


class SignedResidualTests(unittest.TestCase):
    def test_completed_result_contains_the_research_verifiers_required_envelope(self):
        from pipeline.weight_edit.compile_residual_contrast import completion_record
        values = dict(members=4, rows=9, merges=2, native={'one': {'unknown': 0}, 'two': {'unknown': 1}}, recurrence={'signed': -.25})
        made = completion_record(values)
        self.assertTrue({'prediction_vs_result', 'failures_only', 'what_this_changes'} <= made.keys())
        self.assertEqual(made['prediction_vs_result']['coverage'], {'members': 4, 'rows': 9, 'merges': 2})
        self.assertEqual(made['failures_only']['unknown_native_terms'], 1)
        self.assertEqual(made['recurrence']['signed'], -.25)

    def test_source_join_keeps_native_token_identity_for_row_mapping(self):
        from pipeline.weight_edit.compile_residual_contrast import joined_members
        from pipeline.weight_edit.context_targets import row_map
        registered = {'members': [dict(id='w', correct=False), dict(id='c', correct=True)]}
        native = {'answers': [dict(id='w', correct=False, steps=2, question_positions=1),
                              dict(id='c', correct=True, steps=1, question_positions=2)]}
        wide = {'w': dict(parameters={'x': 1}, tokens=[10, 11], recorded_tokens=[20, 21]),
                'c': dict(parameters={'x': 2}, tokens=[12, 13, 14], recorded_tokens=[22])}
        members = joined_members(registered, native, wide)
        self.assertEqual(members[0]['tokens'], [10, 11])
        self.assertEqual(members[1]['recorded'], [22])
        self.assertEqual(row_map(members, {})['rows'], 6)
        with self.assertRaises(ValueError):
            joined_members(registered, {'answers': native['answers'][:1]}, wide)

    def test_file_binding_refuses_changed_bytes_and_summary_keeps_unknown(self):
        from pipeline.weight_edit import compile_residual_contrast as compiler
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            path = root/'source.json'
            path.write_bytes(b'original')
            record = dict(record='source.json', sha256=hashlib.sha256(b'original').hexdigest())
            with patch.object(compiler, 'ROOT', root):
                self.assertEqual(compiler.checked(record), path)
                path.write_bytes(b'replaced')
                with self.assertRaises(ValueError):
                    compiler.checked(record)
        total = {}
        compiler.add_summary(total, dict(observed=2., complete=2., unknown=0, unknown_mass=0.))
        compiler.add_summary(total, dict(observed=1., complete=None, unknown=1, unknown_mass=.2))
        compiler.add_summary(total, dict(observed=3., complete=3., unknown=0, unknown_mass=0.))
        self.assertEqual(total['observed'], 6.)
        self.assertIsNone(total['complete'])

    def test_same_donors_for_both_groups_and_every_recipient_held_once(self):
        members = [dict(id=str(i), correct=i % 2 == 1) for i in range(6)]
        folds = [['0', '1'], ['2', '3'], ['4', '5']]
        got = held_sets(members, folds)
        self.assertEqual(got, [([0, 1], [3, 5]), ([2, 3], [1, 5]), ([4, 5], [1, 3])])
        for recipients, donors in got:
            self.assertFalse(set(recipients) & set(donors))

    def test_incomplete_or_repeated_folds_are_refused(self):
        members = [dict(id=str(i), correct=i % 2 == 1) for i in range(4)]
        for folds in [[['0', '1']], [['0', '1'], ['1', '2', '3']], [['0', '1'], ['2', 'x']]]:
            with self.assertRaises(ValueError):
                held_sets(members, folds)

    def test_native_mass_is_split_not_duplicated_at_axis_matches(self):
        pairs = np.array([[0, 0], [0, 1], [1, 1], [2, 2]])
        np.testing.assert_allclose(axis_mass(pairs, 3, 3, 5), [.1, .3, .2])
        self.assertAlmostEqual(axis_mass(pairs, 3, 3, 5).sum(), 3/5)

    def test_cross_member_statistic_equals_explicit_distinct_products(self):
        rng = np.random.default_rng(0)
        values = rng.normal(size=(7, 3, 2))
        correct = np.array([False]*3 + [True]*4)
        got = field_statistics(values, correct)
        wrong, right = values[~correct], values[correct]
        dot = lambda a, b: np.sum(a*b, axis=-1)
        expected = (np.mean([dot(a, b) for i, a in enumerate(wrong) for j, b in enumerate(wrong) if i != j], axis=0)
                    + np.mean([dot(a, b) for i, a in enumerate(right) for j, b in enumerate(right) if i != j], axis=0)
                    - 2*np.mean([dot(a, b) for a, b in itertools.product(wrong, right)], axis=0))
        np.testing.assert_allclose(got['cross_member'], expected, atol=np.finfo(float).eps*values.size)
        np.testing.assert_allclose(got['gap'], wrong.mean(0)-right.mean(0))

    def test_self_energy_is_not_recurring_signal(self):
        values = np.array([1., -1., 1., -1.]).reshape(4, 1, 1)
        got = field_statistics(values, [False, False, True, True])
        self.assertEqual(float(got['gap'][0, 0]), 0.)
        self.assertEqual(float(got['cross_member'][0]), -2.)

    def test_shared_signed_shift_survives_and_changes_sign_when_groups_swap(self):
        values = np.array([3., 3., 1., 1.]).reshape(4, 1, 1)
        first = field_statistics(values, [False, False, True, True])
        second = field_statistics(values, [True, True, False, False])
        self.assertEqual(float(first['cross_member'][0]), 4.)
        np.testing.assert_array_equal(first['gap'], -second['gap'])

    def test_insufficient_group_and_unknown_values_stay_unknown(self):
        with self.assertRaises(ValueError):
            field_statistics(np.zeros((3, 1, 1)), [False, True, True])
        values = np.ones((4, 2, 1))
        values[0, 1, 0] = np.nan
        result = field_statistics(values, [False, False, True, True])
        self.assertTrue(np.isnan(result['cross_member'][1]))
        self.assertIsNone(complete_sum(result['cross_member'], np.array([.5, .5]))['complete'])

    def test_round_trip_is_separate_signed_vector_not_scalar_floor(self):
        unit = np.array([[1., 0.], [0., 1.], [0., 1.]])
        size = np.array([0., 2., 4.])
        pairs = np.array([[0, 0], [1, 0], [2, 1]])
        predicted_unit = np.array([[1., 0.], [1., 0.]])
        predicted_size = np.array([0., 0.])
        result = residual_fields(unit, size, predicted_unit, predicted_size, pairs, 2)
        # At axis 0, size residual is mean(0,2)=1; the round trip's signed mean is zero.
        np.testing.assert_allclose(result['raw_size'], [1., 4.])
        np.testing.assert_allclose(result['registration_size'], [0., 0.])
        np.testing.assert_allclose(result['adjusted_direction'], result['raw_direction']-result['registration_direction'])
        self.assertGreater(result['native']['registration_size']['observed'], 0.)

    def test_direction_failure_does_not_hide_defined_size_channel(self):
        unit = np.array([[1., 0.], [1., 0.]])
        pairs = np.array([[0, 0], [1, 1]])
        result = residual_fields(unit, np.array([1., 2.]), np.zeros((2, 2)), np.array([0., 0.]), pairs, 2)
        self.assertTrue(np.isnan(result['raw_direction']).all())
        np.testing.assert_array_equal(result['raw_size'], [1., 2.])
        self.assertEqual(result['native']['raw_direction']['unknown'], 2)
        self.assertEqual(result['native']['raw_size']['unknown'], 0)

    def test_partial_sum_does_not_renormalize_known_mass(self):
        got = complete_sum(np.array([4., np.nan]), np.array([.25, .75]))
        self.assertEqual(got['observed'], 1.)
        self.assertEqual(got['unknown_mass'], .75)
        self.assertIsNone(got['complete'])


if __name__ == '__main__':
    unittest.main()
