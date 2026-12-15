import unittest
import numpy as np
from pipeline.overlap.member_scores import collect_members


class MemberScoresTest(unittest.TestCase):
    def test_members_keep_their_own_predictions_and_equal_position_weight(self):
        inventory = {'f': {'gpu': 0, 'role': 'failure'},
                     's': {'gpu': 0, 'role': 'natural_numerical_success'}}
        rows = [dict(position=0, role='destination', failure_members=[['f', 4]],
                     success_members=[['s', 7]], unmatched_available=True, strata=[]),
                dict(position=1, role='destination', failure_members=[['f', 5]],
                     success_members=[['s', 8]], unmatched_available=True, strata=[])]
        folds = {'p0_unmatched_margins': np.array([[1., 3.], [-2., -4.]]),
                 'p1_unmatched_margins': np.array([[6., np.nan], [2., 4.]])}
        result = collect_members({0: {'rows': rows}}, {0: folds}, inventory,
                                 {'f': {'v': 4}, 's': {'v': 8}})
        self.assertEqual(len(result), 8)  # both modes, both passages, both responses
        f = next(r for r in result if r['case']=='f' and r['mode']=='all_members' and r['passage']=='destination')
        s = next(r for r in result if r['case']=='s' and r['mode']=='all_members' and r['passage']=='destination')
        self.assertEqual(f['mean_signed_margin'], 4.)  # mean((1+3)/2, 6), not flattened 10/3
        self.assertEqual(f['predictions'], [4, 5])
        self.assertEqual(f['valid_merge_observations'], 3)
        self.assertEqual(s['mean_signed_margin'], 0.)
        self.assertEqual(s['mean_own_side_fraction'], .5)

    def test_speed_stratum_order_and_missing_members_are_explicit(self):
        inventory = {'f': {'gpu': 1, 'role': 'failure'},
                     's': {'gpu': 1, 'role': 'natural_numerical_success'},
                     'missing': {'gpu': 1, 'role': 'failure'}}
        row = dict(position=9, role='descent', failure_members=[['missing', 3], ['f', 5]],
                   success_members=[['s', 11]], unmatched_available=False,
                   strata=[dict(failure_members=[['f', 5]], success_members=[['s', 11]], margins_key='speed8')])
        result = collect_members({1: {'rows': [row]}}, {1: {'speed8': np.array([[2., 4.], [-4., -6.]])}},
                                 inventory, {c: {'v': 8 if c!='missing' else 4} for c in inventory})
        select = lambda c: next(r for r in result if r['case']==c and r['mode']=='within_speed' and r['passage']=='descent')
        self.assertEqual(select('f')['mean_signed_margin'], 3.)
        self.assertEqual(select('s')['mean_signed_margin'], -5.)
        self.assertIsNone(select('missing')['mean_signed_margin'])
        self.assertEqual(select('missing')['positions'], 0)
        self.assertEqual(select('missing')['available_aligned_positions'], 1)


if __name__ == '__main__':
    unittest.main()
