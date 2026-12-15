"""A small numerical residual is not an exact convex-membership certificate."""
import unittest

import numpy as np

from pipeline.weight_edit import convex_certificate as certificate


class ConvexCertificateTests(unittest.TestCase):
    def test_an_exact_shared_mixture_has_a_threshold_free_witness(self):
        points = np.array([[0., 0.], [2., 2.]])
        found = certificate.certify(np.array([1., 1.]), points, np.array([0.5, 0.5]))
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found['weights'], [['1', '2'], ['1', '2']])
        self.assertEqual(found['coordinates'], 2)

    def test_coordinate_box_agreement_is_not_joint_membership(self):
        points = np.array([[-1., -1.], [1., 1.]])
        self.assertIsNone(certificate.certify(np.array([1., -1.]), points, np.array([0.5, 0.5])))

    def test_one_representable_bit_of_departure_is_not_rounded_into_zero(self):
        points = np.array([[0., 0.], [2., 2.]])
        point = np.array([1., np.nextafter(1., 2.)])
        self.assertIsNone(certificate.certify(point, points, np.array([0.5, 0.5])))

    def test_normalizing_proposed_weights_is_verified_not_assumed(self):
        points = np.array([[0.], [3.]])
        found = certificate.certify(np.array([1.]), points, np.array([2., 1.]))
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found['weights'], [['2', '3'], ['1', '3']])
        self.assertIsNone(certificate.certify(np.array([1.]), points, np.array([1., 2.])))

    def test_negative_nonfinite_and_empty_weights_are_not_certificates(self):
        points = np.array([[0.], [1.]])
        for weights in (np.array([-1., 2.]), np.array([np.nan, 1.]), np.array([0., 0.])):
            with self.subTest(weights=weights):
                self.assertIsNone(certificate.certify(np.array([1.]), points, weights))

    def test_certificate_is_bound_to_the_represented_arrays(self):
        points = np.array([[0.], [2.]])
        a = certificate.certify(np.array([1.]), points, np.array([0.5, 0.5]))
        b = certificate.certify(np.array([2.]), points, np.array([0., 1.]))
        assert a is not None and b is not None
        self.assertEqual(a['vertices_sha256'], b['vertices_sha256'])
        self.assertNotEqual(a['point_sha256'], b['point_sha256'])


if __name__ == '__main__':
    unittest.main()
