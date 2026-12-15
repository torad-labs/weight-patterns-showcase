import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from join6 import transitions,first_difference

class DataJoin(unittest.TestCase):
    def test_cutoff_not_a_numeric_error(self):
        row=lambda ended,ok:dict(ended=ended,exact=ok)
        z=transitions(['a','b','c'],dict(a=row(False,False),b=row(True,True),c=row(True,False)),
                      dict(a=row(True,True),b=row(False,False),c=row(True,True)))
        self.assertEqual(z['new'],['a','c']);self.assertEqual(z['new_from_completed'],['c'])
        self.assertEqual(z['lost_to_cutoff'],['b'])

    def test_fork_is_after_common_inputs_and_not_a_missing_field(self):
        self.assertEqual(first_difference([4,5,6],[4,3]),1)
        self.assertIsNone(first_difference([4,5],[4,5,6]))
if __name__=='__main__':unittest.main()
