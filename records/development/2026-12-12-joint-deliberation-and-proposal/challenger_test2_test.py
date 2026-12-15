"""Tests of the archived-data diagnostic, not a solver."""
from pathlib import Path
import sys, unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from challenger_test2_turn import operator_for, contrasts, agreement
from challenger_test2_audit import pair_bounds, interaction

class Probe(unittest.TestCase):
    def test_quiet_does_not_mean_orthogonal(self):
        X=np.array([[2.,0.],[-2.,0.]])
        P=operator_for(X,1.)
        np.testing.assert_allclose(P,np.diag([1/3,1.]))
        # In the seen eigendirection, fitting the raw blended center once
        # leaves 2/3 of the distance to that center under the filtered metric.
        D=np.array([[3.,0.],[3.,0.]])
        z=agreement(D,np.eye(2),P)
        self.assertAlmostEqual(z['left_in_filtered_space'],2/3)
        self.assertAlmostEqual(z['one_cross'],3.)
        self.assertAlmostEqual(z['two_cross'],1.)
        self.assertAlmostEqual(z['cosine'],1.)

    def test_causal_predecessor_and_equal_members(self):
        # Two donors. First step of either member never borrows from the one before.
        T=np.array([[100.,0],[101.,0],[200.,0],[203.,0],[40.,0],[40.,0],[40.,0]])
        g=np.zeros(7);g[4:]=[1,1,3]
        d=np.zeros((7,2),int); d[4:]=[[1,3],[1,2],[1,3]]
        loc=dict(offsets=[(0,2),(2,4),(4,7)], gamma=g, donor_global_rows=d, c_m=[0,1],w_m=[2])
        cs,sp,counts=contrasts(T,loc)
        np.testing.assert_allclose(cs,[[1.75,0]])
        self.assertEqual(counts[0]['usable'],2)
        np.testing.assert_allclose((sp*sp).sum(),.75)

    def test_count_difference_is_not_a_list_of_repairs(self):
        self.assertEqual(pair_bounds(7,10,24),{'gained':[3,10],'lost':[0,7],'kept':[0,7]})
        self.assertEqual(interaction(9,8,10,14),5)
        self.assertEqual(interaction(7,7,7,11),4)
if __name__=='__main__': unittest.main()
