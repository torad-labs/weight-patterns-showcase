import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from compass import action, crossed, swap_payload, torch

class TestSignals(unittest.TestCase):
    def test_binding_crossing_removes_a_name_only_preference(self):
        # Rows alternate requests; rebinding changes which name refers to right.
        index=np.array([[0,1],[3,2],[4,5],[7,6]])
        by_request=np.array([2,7,2,7,2,7,2,7])[:,None]
        c=action(by_request,index)
        np.testing.assert_array_equal(crossed(c,np.array([1,0,3,2])),0)
        by_request[index[:,1]]+=4
        np.testing.assert_array_equal(crossed(action(by_request,index),np.array([1,0,3,2])),4)

    def test_action_exchange_leaves_every_other_value_intact(self):
        p=torch.tensor([[[.125,.25,.625],[.5,.5,0.]]])
        v=torch.tensor([[[1.,-1.],[2.,7.],[10.,5.]]])
        a,b=torch.tensor([0]),torch.tensor([1])
        orig=(p@v).flatten(1)
        repl=swap_payload(orig,p,v,a,b)
        torch.testing.assert_close(repl,(p@v[:,[1,0,2]]).flatten(1),rtol=0,atol=0)

if __name__=='__main__':unittest.main()
