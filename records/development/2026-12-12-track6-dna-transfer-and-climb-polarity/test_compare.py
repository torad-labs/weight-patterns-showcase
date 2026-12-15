import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contexts import differing
from transport import masks,active,routes,local_mask,torch

class Comparisons(unittest.TestCase):
    def test_only_the_common_prefix_before_a_different_digit(self):
        self.assertEqual(differing('119','199'),('1','1','9'))
        self.assertEqual(differing('10','9'),('','1','9'))
        self.assertIsNone(differing('1','10'))

    def test_all_windows_and_o24_in_isolation(self):
        self.assertEqual(len(masks()),66)
        for n in range(35):
            for t in ('O','F'):
                self.assertEqual(active(63,n,t),not(n==0 and t=='O'))
                self.assertFalse(active(0,n,t))
                self.assertEqual(active('add24',n,t),n==24 and t=='O')
                self.assertEqual(active('drop24',n,t),active(63,n,t) and not(n==24 and t=='O'))
                for b in range(6):
                    self.assertEqual(active(1<<b,n,t),active(63,n,t) and b==2*((n>=20)+(n>=27))+(t=='F'))
        self.assertEqual(len(routes()),12)

    def test_causal_not_symmetric_and_one_history_at_a_time(self):
        q=torch.tensor([0,1,2,3,4])
        self.assertEqual(local_mask(q,3).int().tolist(),[[1,0,0,0,0],[1,1,0,0,0],[1,1,1,0,0],
                                                       [0,1,1,1,0],[0,0,1,1,1]])
if __name__=='__main__':unittest.main()
