import unittest
import numpy as np
from pipeline.overlap.cross_validation import held_out_difference, matched_speed

class HeldOutDifferenceTests(unittest.TestCase):
    def test_omitted_member_never_contributes_to_its_training_direction(self):
        f=np.array([[[0.,1.]],[[.2,1.]],[[.1,1.]]]);s=f+np.array([[[2.,0.]]])
        before=held_out_difference(f,s)
        changed=f.copy();changed[0]+=np.array([[100.,100.]])
        after=held_out_difference(changed,s)
        np.testing.assert_array_equal(before['directions'][0],after['directions'][0])
        self.assertTrue(np.all(before['own_side']))

    def test_scores_and_stability_are_rotation_invariant(self):
        rng=np.random.default_rng(14);f=rng.normal(size=(6,3,5));s=rng.normal(size=(7,3,5))+1
        q=np.linalg.qr(rng.normal(size=(5,5)))[0]
        a=held_out_difference(f,s);b=held_out_difference(f@q,s@q)
        np.testing.assert_allclose(a['signed_margin'],b['signed_margin'],atol=1e-14)
        np.testing.assert_allclose(a['direction_pairwise_cosine'],b['direction_pairwise_cosine'],atol=1e-14)

    def test_singleton_coordinate_does_not_enter_own_held_out_direction(self):
        f=np.array([[[.25,0,0]]]*3);s=np.array([[[.25,1,0]],[[.25,1,0]],[[.25,.6,.5]]])
        a=held_out_difference(f,s)
        self.assertTrue(np.all(a['own_side']))
        self.assertEqual(a['directions'][-1,0,2],0)
        self.assertGreater(a['difference'][0,2],0) # held-out support is not a filter of the full-data vector

    def test_exact_speed_confound_disappears_inside_strata(self):
        f=np.array([[[0.,0.]]]*4+[[[2.,0.]]]*2)
        s=np.array([[[0.,0.]]]*2+[[[2.,0.]]]*4)
        r=matched_speed(f,s,[4]*4+[8]*2,[4]*2+[8]*4)
        self.assertGreater(np.linalg.norm(r['unadjusted_difference']),0)
        np.testing.assert_array_equal(r['standardized_difference'],0)
        self.assertEqual(len(r['strata']),2)

    def test_procedure_direction_survives_speed_standardization(self):
        f=np.array([[[0.,0.]]]*4+[[[2.,0.]]]*2)
        s=np.array([[[0.,1.]]]*2+[[[2.,1.]]]*4)
        r=matched_speed(f,s,[4]*4+[8]*2,[4]*2+[8]*4)
        np.testing.assert_allclose(r['standardized_difference'],[[0,1]])
        self.assertTrue(all(np.all(v['cv']['own_side']) for v in r['strata']))

    def test_missing_stratum_is_not_scored_as_a_failure(self):
        f=np.array([[[0.,0.]],[[0.,0.]]]);s=np.array([[[1.,0.]],[[1.,0.]]])
        r=matched_speed(f,s,[4,4],[8,8])
        self.assertFalse(r['eligible']);self.assertEqual(len(r['unavailable']),2)
        self.assertIsNone(r['standardized_difference'])

if __name__=='__main__':unittest.main()
