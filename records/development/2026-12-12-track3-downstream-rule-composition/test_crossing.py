"""A causal swap cannot alter the control or require a separate orientation input."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from interventions import designs, BLOCKS, BITS, torch, select

class Crossing(unittest.TestCase):
    def test_all_four_sources_are_independent_and_complete(self):
        arms=designs()
        self.assertEqual(len([k for k in arms if k.startswith('cube_')]),16)
        self.assertEqual(arms['cube_0000'],{})
        self.assertEqual(arms['cube_1111']['bank'],set(BLOCKS[1:]))
        self.assertEqual(arms['cube_1111']['x'],'other')
        self.assertEqual(arms['cube_1111']['a'],'other')

    def test_switch_heading_while_retaining_exact_factorial_context(self):
        x=torch.arange(2*len(BITS))
        self.assertTrue(torch.equal(select(x,'other')[:len(BITS)],x[len(BITS):]))
        self.assertTrue(torch.equal(select(select(x,'other'),'other'),x))
        self.assertTrue(torch.equal(select(x,'cue'),x^1))
if __name__=='__main__':unittest.main()
