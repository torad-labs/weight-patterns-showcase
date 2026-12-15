import unittest
import numpy as np
from pipeline.overlap.statistics import group_statistics, contrast_statistics


class OverlapStatisticsTest(unittest.TestCase):
    def test_two_coherent_groups_have_their_known_difference(self):
        failure=np.array([[[1.,0.]],[[1.,0.]],[[1.,0.]]])
        success=np.array([[[1.,2.]],[[1.,2.]],[[1.,2.]]])
        f=group_statistics(failure);s=group_statistics(success)
        np.testing.assert_array_equal(f['mean'],[[1.,0.]])
        np.testing.assert_array_equal(f['dispersion'],[0.])
        np.testing.assert_allclose(f['loo_cosine'],1.)
        r=contrast_statistics(failure,success)
        np.testing.assert_array_equal(r['difference'],[[0.,2.]])
        np.testing.assert_array_equal(r['squared'],[4.])
        self.assertTrue(r['unanimous'][0])
        np.testing.assert_allclose(r['failure_margin'],2.)
        np.testing.assert_allclose(r['success_margin'],2.)

    def test_group_mean_alone_cannot_hide_a_disagreeing_member(self):
        f=np.array([[[1.,0.]],[[1.,0.]],[[1.,5.]]])
        s=np.array([[[1.,2.]],[[1.,2.]],[[1.,2.]]])
        r=contrast_statistics(f,s)
        self.assertGreater(r['squared'][0],0.)
        self.assertFalse(r['unanimous'][0])
        self.assertLess(r['failure_margin'][-1,0],0.)

    def test_single_member_has_no_recurrence_evidence(self):
        f=np.array([[[1.,0.]]]);s=np.array([[[1.,2.]],[[1.,2.]]])
        r=contrast_statistics(f,s)
        self.assertFalse(r['unanimous'][0])
        self.assertTrue(np.isnan(r['failure_loo_cosine']).all())

    def test_label_swap_reverses_direction_without_changing_support(self):
        rng=np.random.default_rng(1)
        f=rng.normal(size=(5,4,3));s=rng.normal(size=(6,4,3))+2
        a=contrast_statistics(f,s);b=contrast_statistics(s,f)
        np.testing.assert_allclose(a['difference'],-b['difference'])
        np.testing.assert_array_equal(a['unanimous'],b['unanimous'])
        np.testing.assert_allclose(a['failure_margin'],b['success_margin'])

    def test_each_merge_is_measured_in_its_own_coordinates(self):
        rng=np.random.default_rng(2);f=rng.normal(size=(5,4,3));s=rng.normal(size=(6,4,3))
        all_rows=contrast_statistics(f,s)
        for merge in range(4):
            one=contrast_statistics(f[:,merge:merge+1],s[:,merge:merge+1])
            np.testing.assert_allclose(one['difference'][0],all_rows['difference'][merge])
            np.testing.assert_allclose(one['failure_margin'][:,0],all_rows['failure_margin'][:,merge])


if __name__=='__main__':unittest.main()
