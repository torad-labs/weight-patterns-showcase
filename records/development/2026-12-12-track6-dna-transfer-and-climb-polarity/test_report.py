import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contrasts6 import summarize,paired

class Levels(unittest.TestCase):
    def test_non_operator_is_not_a_plus(self):
        x=summarize([3,3,2],[2,4,3],[3,3,3],[2,2,2])
        self.assertEqual(x['gain'],[2])
        self.assertEqual(x['loss'],[0,1])
        self.assertEqual(x['other'],[1])
    def test_role_paired_by_id_not_position(self):
        z=paired({'c':{'b':2.,'a':1.},'d':{'a':1.,'b':4.},'f':{'a':-1.,'b':2.}})
        self.assertEqual(z['d-c'],{'a':0.,'b':2.})
        self.assertEqual(z['c-f'],{'a':2.,'b':0.})
if __name__=='__main__':unittest.main()
