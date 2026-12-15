import itertools
import math
import unittest
import numpy as np
from pipeline.overlap.label_calibration import assignments, gram_margins
from pipeline.overlap.cross_validation import held_out_difference


class LabelCalibrationTest(unittest.TestCase):
    def test_exhaustive_label_counts_and_membership(self):
        for n in range(4, 9):
            for nf in range(2, n-1):
                labels=assignments(n,nf)
                self.assertEqual(labels.shape,(math.comb(n,nf),n))
                self.assertTrue(np.all(labels.sum(axis=1)==nf))
                self.assertEqual(len({tuple(x) for x in labels}),len(labels))
                self.assertTrue(np.all(labels.sum(axis=0)==math.comb(n-1,nf-1)))

    def test_every_partition_matches_direct_held_out_centroids(self):
        rng=np.random.default_rng(4)
        for n,nf in [(5,2),(7,4),(8,2)]:
            x=rng.normal(size=(n,3,9))
            labels=np.array([[i in choice for i in range(n)] for choice in itertools.combinations(range(n),nf)])
            actual=gram_margins(x,labels)
            for b,label in enumerate(labels):
                f,s=np.flatnonzero(label),np.flatnonzero(~label)
                direct=held_out_difference(x[f],x[s])['signed_margin']
                expected=np.empty((n,3));expected[f]=direct[:len(f)];expected[s]=direct[len(f):]
                np.testing.assert_allclose(actual[b],expected,rtol=1e-12,atol=1e-12)

    def test_translation_rotation_and_undefined_direction(self):
        x=np.array([[[1.,0.,2.]],[[2.,1.,0.]],[[4.,2.,1.]],[[5.,1.,2.]]])
        labels=np.array([[1,1,0,0]],dtype=bool)
        a=gram_margins(x,labels)
        q=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        np.testing.assert_allclose(a,gram_margins((x+50)@q,labels),rtol=1e-12,atol=1e-12)
        self.assertTrue(np.isnan(gram_margins(np.ones_like(x),labels)).all())


if __name__=='__main__':unittest.main()
