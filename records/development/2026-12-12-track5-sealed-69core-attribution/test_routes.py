"""Verify swap algebra and the difference between a replacement and an increment."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from routes5 import torch,changes,window

class Routes(unittest.TestCase):
    def test_exchange_keeps_probabilities_and_swaps_only_two_payloads(self):
        p=torch.tensor([[[.25,.625,.125],[.5,.25,.25]]])
        v=torch.tensor([[[1.,2.],[3.,-2.],[4.,3.]]])
        delta=(p@v[:,[1,0,2]])-(p@v)
        m=changes(delta,1)
        self.assertTrue(torch.equal(m['h1']+m['omit1'],m['all']))
        self.assertTrue(torch.equal(m['all']+(p@v),p@v[:,[1,0,2]]))
        self.assertTrue(torch.equal(m['h1'][0,0],torch.zeros(2)))
        self.assertTrue(torch.equal(m['h1'][0,1],delta[0,1]))

    def test_held_windows_are_writes_not_layers(self):
        actual=lambda k,b:[i for i in range(35) if window(k,b,i)]
        self.assertEqual(actual('mid','f'),list(range(20,27)))
        self.assertEqual(actual('terminal','f'),list(range(29,34)))
        self.assertEqual(actual('reads','a'),list(range(25,35)))
        self.assertFalse(actual('reads','f')+actual('mid','a')+actual('terminal','a'))
if __name__=='__main__':unittest.main()
