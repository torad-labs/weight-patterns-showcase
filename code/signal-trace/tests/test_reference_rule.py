"""One fixed interval supplies both the direct excess and its support."""
import unittest

import torch

from pipeline.weight_edit import reference_rule as rule


class ReferenceRuleTests(unittest.TestCase):
    def test_one_interval_defines_zero_request_and_the_outside_indicator(self):
        residual = torch.tensor([[.5, -1.], [2., -3.]], dtype=torch.float64, requires_grad=True)
        lower = torch.tensor([[-1., -1.], [-1., -1.]], dtype=torch.float64)
        upper = -lower
        mass = torch.tensor([.25, .75], dtype=torch.float64)
        measured = rule.outside(residual, lower, upper, mass)
        torch.testing.assert_close(measured.residual[0], torch.zeros(2, dtype=torch.float64))
        torch.testing.assert_close(measured.residual[1], torch.tensor([1., -2.], dtype=torch.float64) * mass[1].sqrt())
        self.assertEqual(measured.outside.tolist(), [False, True])
        gradient = torch.autograd.grad(measured.residual.square().sum(), residual)[0]
        torch.testing.assert_close(gradient[0], torch.zeros(2, dtype=torch.float64), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
