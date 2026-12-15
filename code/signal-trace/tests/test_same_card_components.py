import unittest
import numpy as np
from pipeline.overlap.same_card_components import member_parts
from pipeline.overlap.cross_validation import held_out_difference


class HeldOutPartsTests(unittest.TestCase):
    def test_parts_sum_to_member_held_out_margin_in_any_basis(self):
        rng=np.random.default_rng(52)
        for _ in range(8):
            a=rng.normal(size=(7,5)); b=rng.normal(size=(3,5)); c=rng.normal(size=(7,3))
            t=a@b.T+c
            expected=held_out_difference(t[:3,None],t[3:,None])['signed_margin'][:,0]
            for i in range(7):
                fi=[j for j in range(3) if j!=i];si=[j for j in range(3,7) if j!=i]
                part,context=member_parts(a[i,None],c[i,None],
                    a[fi].mean(0)[None],a[si].mean(0)[None],
                    c[fi].mean(0)[None],c[si].mean(0)[None],
                    t[si].mean(0)[None]-t[fi].mean(0)[None],b,-1 if i<3 else 1)
                self.assertAlmostEqual(float(part.sum()+context.sum()),expected[i],places=12)


if __name__=='__main__':unittest.main()
