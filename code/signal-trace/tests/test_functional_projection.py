"""Joint function projection shares one geometry across all recipient queries."""
import unittest

import torch

from pipeline.weight_edit import functional_projection as project, set_points


class SharedProjectionTests(unittest.TestCase):
    def test_shared_gram_matches_direct_joint_vectors_for_every_recipient_set(self):
        generator = torch.Generator().manual_seed(35)
        values = torch.randn(4, 9, 17, generator=generator, dtype=torch.float64)
        references = [[1, 2, 3, 4], [0, 2, 3], [0, 1, 3, 4]]
        standing = [0, 1, 2]
        made = project.geometry(values)
        for refs, at in zip(references, standing):
            actual = project.nearest(made, refs, at)
            expected = set_points.nearest(values[:, refs], values[:, at])
            torch.testing.assert_close(actual['squared'], expected['squared'])
            rebuilt = torch.einsum('bw,bwd->bd', actual['coefficients'], values[:, refs])
            torch.testing.assert_close(actual['squared'], ((values[:, at] - rebuilt) ** 2).sum(1))
            self.assertTrue(bool((actual['coefficients'] >= 0).all()))
            torch.testing.assert_close(actual['coefficients'].sum(1), torch.ones(4, dtype=torch.float64))

    def test_product_solver_uses_the_same_convex_problem_without_rebuilding_full_vectors(self):
        points = torch.tensor([[[0., 0.], [1., 0.], [0., 1.]]], dtype=torch.float64)
        own = torch.tensor([[2., 2.]], dtype=torch.float64)
        gram = points @ points.transpose(1, 2)
        cross = (points @ own[:, :, None]).squeeze(2)
        solved = set_points.from_products(gram, cross, torch.zeros(1, dtype=torch.float64))
        target = torch.einsum('bw,bwd->bd', solved['coefficients'], points)
        torch.testing.assert_close(target, torch.tensor([[.5, .5]], dtype=torch.float64))

    def test_collinear_functions_keep_feasible_requests_and_report_actual_full_coordinate_gap(self):
        x = torch.arange(32, dtype=torch.float64)[None, None, :]
        values = torch.cat((x, x + 1, x + 2, x + 3), 1)
        made = project.geometry(values)
        found = project.nearest(made, [0, 2, 3], 1)
        self.assertLess(float(found['squared'].max()), 1.e-20)
        torch.testing.assert_close(found['point'], values[:, 1])
        self.assertGreaterEqual(float(found['bound'].min()), 0)

    def test_functional_offset_is_retained_and_large_common_offset_does_not_define_distance(self):
        values = torch.tensor([[[0., 0.], [1., 0.], [0., 1.], [2., 2.]]], dtype=torch.float64)
        first = project.nearest(project.geometry(values), [0, 1, 2], 3)
        second = project.nearest(project.geometry(values + 2. ** 20), [0, 1, 2], 3)
        torch.testing.assert_close(first['squared'], second['squared'])
        self.assertAlmostEqual(float(first['squared'][0]), 4.5)


if __name__ == '__main__':
    unittest.main()
