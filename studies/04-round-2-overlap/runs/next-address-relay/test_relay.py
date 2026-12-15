"""Checks for the task construction and the factorized pressure, independent of real outcomes."""
import sys, unittest, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

class TestRelay(unittest.TestCase):
    def test_role_permutations(self):
        from puzzles import problems, FAMILIES
        for family in FAMILIES:
            rows=list(problems(family))
            self.assertEqual(len(rows),2**5)
            self.assertEqual(len({r['body'] for r in rows}),len(rows))
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(a['rules'],b['rules'])
                self.assertEqual(a['facts'],b['facts'])
                self.assertNotEqual(a['truth']['row'],b['truth']['row'])
                self.assertNotEqual(a['truth']['answer'],b['truth']['answer'])
                for r in (a,b):
                    i,u,o,v,j=map(int,r['bits'])
                    self.assertEqual(r['truth']['row'],j^u^o)
                    self.assertEqual(r['truth']['action'],j^u^v)
                    self.assertEqual(r['truth']['fact'],i^j)
            self.assertEqual(len(set(r['source_only'] for r in rows)),8)

    def test_isolated_routing(self):
        from pressure import pressure
        # Reading two values with identity output/query maps: the first
        # must prefer the first rule. Rebinding only the facts reverses it.
        m=np.eye(2)
        args=(m,m,m,m)
        self.assertGreater(pressure(np.array([[.8,.2]]),*args)[0,0],0.)
        self.assertLess(pressure(np.array([[.8,.2]]),m[::-1],m,m,m)[0,0],0.)
        self.assertEqual(pressure(np.array([[.4,.4]]),*args)[0,0],0.)

if __name__=='__main__': unittest.main()
