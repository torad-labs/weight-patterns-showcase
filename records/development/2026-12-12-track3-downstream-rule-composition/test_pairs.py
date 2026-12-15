"""A change in relative preference is not an executed pair."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairs import pair_stats
import numpy as np

class TestRead(unittest.TestCase):
    def test_negative_slope_masked_by_common_west_preference(self):
        z=pair_stats(np.array([[-2.,-4.]]),np.array([['west','west']]))
        self.assertEqual(z['invert'],1)
        self.assertEqual(z['south_pairs'],0)
        self.assertEqual(z['center'],-3.)

    def test_two_winning_candidates_do_not_certify_an_out_of_pair_choice(self):
        z=pair_stats(np.array([[2.,-2.]]),np.array([['other','west']]))
        self.assertEqual(z['south_signs'],1)
        self.assertEqual(z['south_pairs'],0)
if __name__=='__main__':unittest.main()
