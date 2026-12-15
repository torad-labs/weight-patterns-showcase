"""Known additive and interacting effects and correct role/pair contrasts."""
import sys,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze5 import factorial,components,compass

class Analysis(unittest.TestCase):
    def test_products_and_insertion_removal(self):
        v=np.array([[11+(i&1)-3*bool(i&2)+5*((i&7)==7),-7+9*(i==63)] for i in range(64)])
        res=factorial(v)
        np.testing.assert_array_equal(res['terms']['7'],[5,0])
        np.testing.assert_array_equal(res['terms']['63'],[0,9])
        np.testing.assert_array_equal(res['families']['interaction'],[5,9])
        np.testing.assert_array_equal(res['marginals']['1']['insert'],[1,0])
        np.testing.assert_array_equal(res['marginals']['1']['remove'],[6,9])

    def test_equal_shift_can_improve_one_sign_without_role_change(self):
        q=components(np.array([3.,3.,-1.,1.]),[[0,1],[2,3]])
        self.assertEqual(q['contrast'],[0.,-2.])
        self.assertEqual(q['common'],[3.,0.])

    def test_absolute_level_and_pair_turnover(self):
        q=compass(np.array([2,1,2,2]),np.array([1,1,1,2]),np.array([1.,1.,2.,-3.]),
                  np.array([2,1,1,2]),np.array([[0,1],[2,3]]),['x','y'])
        self.assertEqual(q['lost'],['x'])
        self.assertEqual(q['gained'],['y'])
        self.assertEqual(q['slope'],[0.,-5.])
        self.assertEqual(q['center'],[1.,-.5])
if __name__=='__main__':unittest.main()
