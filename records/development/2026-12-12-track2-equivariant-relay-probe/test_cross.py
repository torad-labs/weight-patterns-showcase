"""Tests of identifiable assignment signal, not of which task the model solves."""
from pathlib import Path
import sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from crossing import contrasts

class TestCross(unittest.TestCase):
    def test_reversing_both_assignments_preserves_effect_not_absolute_choices(self):
        i,u,o,v,j=np.indices((2,)*5)
        g=(-1.)**(u+o+j)+7+u+2*j-3*v
        z=contrasts(g)
        np.testing.assert_array_equal(z['binding'],np.ones((2,2,2)))
        self.assertFalse(z['four_margins'].any())

    def test_request_by_order_artifact_cannot_pass_as_binding(self):
        i,u,o,v,j=np.indices((2,)*5)
        z=contrasts((-1.)**(i+o+j))
        self.assertFalse(z['binding'].any())
        np.testing.assert_array_equal(z['order'],np.ones((2,2,2)))

if __name__=='__main__':unittest.main()
