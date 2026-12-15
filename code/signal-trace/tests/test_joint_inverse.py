"""The joint inverse realizes the trace request rather than copying its gradient."""
import unittest

import torch

from pipeline.weight_edit import joint_inverse


class JointInverseTests(unittest.TestCase):
    def test_unequal_responses_are_inverted_together(self):
        a = torch.tensor([[1., 0.], [0., 100.]])
        start = (torch.zeros(1), torch.zeros(1))
        def residual(left, right):
            return a @ torch.cat((left, right)) - torch.tensor([1., 1.])
        observed = []
        result = joint_inverse.solve(residual, start, progress=lambda number, value: observed.append((number, value)))
        self.assertEqual(observed, list(enumerate(result.objectives)))
        torch.testing.assert_close(torch.cat(result.changes), torch.tensor([1., .01]))
        self.assertLess(result.objectives[-1], result.objectives[0])
        self.assertGreater(result.iterations, 1)
        self.assertTrue(all(b < a for a, b in zip(result.objectives, result.objectives[1:])))
        self.assertTrue(all(bool((w == 0).all()) for w in start))

    def test_rank_deficiency_keeps_the_minimum_norm_joint_solution(self):
        def residual(left, right):
            shared = left + 2 * right
            return (shared - 3, 2 * shared - 6)
        result = joint_inverse.solve(residual, (torch.zeros(1), torch.zeros(1)))
        torch.testing.assert_close(torch.cat(result.changes), torch.tensor([.6, 1.2]))

    def test_nonzero_stationary_residual_is_not_reported_as_trace_closure(self):
        def residual(weight):
            return weight.expand(2) - torch.tensor([1., 3.])
        result = joint_inverse.solve(residual, (torch.zeros(1),))
        torch.testing.assert_close(result.changes[0], torch.tensor([2.]))
        self.assertEqual(result.objectives[-1], 2.)
        self.assertEqual(result.status, 'stationary')

    def test_zero_response_does_not_claim_that_a_nonzero_request_was_met(self):
        result = joint_inverse.solve(lambda weight: weight * 0 + 1, (torch.zeros(2),))
        self.assertEqual(result.status, 'stationary')
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.objectives, [2.])

    def test_unused_matrix_is_retained_without_moving_it(self):
        result = joint_inverse.solve(lambda left, right: left - 2,
                                     (torch.zeros(1), torch.ones(2)))
        torch.testing.assert_close(result.changes[0], torch.tensor([2.]))
        torch.testing.assert_close(result.changes[1], torch.zeros(2))

    def test_nonfinite_request_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'finite'):
            joint_inverse.solve(lambda weight: weight / 0, (torch.ones(1),))


if __name__ == '__main__':
    unittest.main()
