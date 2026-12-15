from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from physics import torch,slot_change,exchange
class TestGate(unittest.TestCase):
    def test_changing_values_preserves_untouched_slots(self):
        p=torch.tensor([[[.25,.5,.25],[.5,.125,.375]]])
        v=torch.tensor([[[1.,2.],[3.,5.],[7.,11.]]])
        y=v.clone();y[:,0]=v[:,1]
        torch.testing.assert_close(slot_change(p,y-v,0),p@y-p@v)
        torch.testing.assert_close(exchange(p,v,0,1),p@v[:,[1,0,2]]-p@v)

    def test_shared_effect_can_vanish_even_when_a_single_read_moves(self):
        p=torch.tensor([[[.5,.5]]]);v=torch.tensor([[[2.],[3.]]])
        self.assertEqual(float(exchange(p,v,0,1).abs().max()),0.)
if __name__=='__main__':unittest.main()
