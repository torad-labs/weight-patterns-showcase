import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from slots import torch,one_position,one_head

class TestIsolation(unittest.TestCase):
    def test_only_the_supplied_slot_moves(self):
        a=torch.arange(24).reshape(2,3,4)
        b=a+100
        c=one_position(a,b,1)
        self.assertTrue(torch.equal(c[:,1],b[:,1]))
        self.assertTrue(torch.equal(c[:,[0,2]],a[:,[0,2]]))
        self.assertTrue(torch.equal(a+100,b))
    def test_head_recombination(self):
        a=torch.arange(48).reshape(2,24)
        b=-a
        pieces=[one_head(a,b,h,3)-a for h in range(3)]
        self.assertTrue(torch.equal(sum(pieces)+a,b))
if __name__=='__main__':unittest.main()
