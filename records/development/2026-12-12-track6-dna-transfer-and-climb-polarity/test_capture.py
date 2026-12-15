import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fresh import torch,visibility,update

class CausalBanks(unittest.TestCase):
    def test_local_boundary_includes_self_and_excludes_exactly_window_ago(self):
        end=torch.tensor([1,3])
        self.assertEqual(visibility(end,4,3).tolist(),[[True,True,False,False],[False,True,True,True]])
        self.assertEqual(visibility(end,4,None).tolist(),[[True,True,False,False],[True,True,True,True]])

    def test_write_and_read_each_history_independently(self):
        a=torch.zeros(2,5,2)
        pos=torch.tensor([2,4]);v=torch.tensor([[2.25,3.],[5.,6.]])
        update(a,pos,v)
        self.assertTrue(torch.equal(a[torch.arange(2),pos],v))
        self.assertEqual(a[0,4].sum()+a[1,2].sum(),0)
if __name__=='__main__':unittest.main()
