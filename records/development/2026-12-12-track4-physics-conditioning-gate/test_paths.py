import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths import fixed,window,torch

class TestPaths(unittest.TestCase):
    def test_holding_the_mid_window_does_not_freeze_late_attention(self):
        self.assertTrue(window('mid','f',24))
        self.assertFalse(window('mid','a',25))
        self.assertFalse(window('mid','f',27))
        self.assertTrue(window('reads','a',34))
        self.assertFalse(window('reads','a',24))
        self.assertTrue(window('terminal','f',33))
        self.assertFalse(window('terminal','f',34))
    def test_the_same_donor_is_not_the_same_displacement(self):
        x=torch.tensor([[1.,2.],[3.,4.],[0.,7.]])
        delta=fixed(x,0,1,'add')
        same=fixed(x,0,1,'donor')
        self.assertTrue(torch.equal(delta[0],x[1]))
        self.assertTrue(torch.equal(same[2],x[1]))
        self.assertTrue(torch.equal(delta[0]-x[0],delta[2]-x[2]))
        self.assertFalse(torch.equal(same[0]-x[0],same[2]-x[2]))
if __name__=='__main__':unittest.main()
