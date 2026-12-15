import unittest,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from read6 import effects

class PairedEffect(unittest.TestCase):
    def test_average_toggle_differs_from_insertion_in_presence_of_synergy(self):
        y=np.array([float((m&1)>0)+4*((m&3)==3) for m in range(64)])
        q=effects(y)
        self.assertEqual(q['1']['insert'],1)
        self.assertEqual(q['1']['present'],5)
        self.assertEqual(q['1']['mean'],3)
        self.assertEqual(q['2']['mean'],2)
        self.assertEqual(q['32']['positive'],0)
        self.assertEqual(q['32']['negative'],0)
        self.assertEqual(q['3']['insert'],5)
if __name__=='__main__':unittest.main()
