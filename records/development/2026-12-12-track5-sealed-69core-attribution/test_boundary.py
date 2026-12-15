"""Both coherent corners must recover the full pass of each weight subset."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from boundary5 import cases,sources

class Crossing(unittest.TestCase):
    def test_incoming_objects_switch_independently_on_all_four_backgrounds(self):
        self.assertEqual(len(cases(False)),32)
        self.assertEqual(len(cases(True)),40)
        for b in (0,2,60,62):
            self.assertEqual(sources(b,0),(b,b,b))
            self.assertEqual(sources(b,7),(b+1,)*3)
            self.assertEqual(sources(b,1),(b+1,b,b))
            self.assertEqual(sources(b,6),(b,b+1,b+1))
            self.assertEqual(len({sources(b,k) for k in range(8)}),8)
if __name__=='__main__':unittest.main()
