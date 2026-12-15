"""Local affine functions are compared on common probes, not at their own values."""
import unittest

import torch

from pipeline.weight_edit import local_affine
from pipeline.weight_edit import trace_response

F = torch.float64


class LocalAffineTests(unittest.TestCase):
    def test_one_affine_function_agrees_at_different_realized_inputs(self):
        matrix = torch.tensor([[2., -1.], [0.5, 3.]], dtype=F)
        bias = torch.tensor([1., -2.], dtype=F)
        probe = torch.tensor([0.2, 0.7], dtype=F)
        function = lambda x: matrix @ x + bias
        first = local_affine.action(function, (torch.tensor([1., 4.], dtype=F),), (probe,))
        second = local_affine.action(function, (torch.tensor([-3., 2.], dtype=F),), (probe,))
        torch.testing.assert_close(first, function(probe))
        torch.testing.assert_close(second, function(probe))

    def test_equal_jacobians_do_not_hide_different_affine_offsets(self):
        x = torch.tensor([2.], dtype=F)
        probe = torch.tensor([0.], dtype=F)
        first = local_affine.action(lambda x: 3 * x + 1, (x,), (probe,))
        second = local_affine.action(lambda x: 3 * x + 4, (x,), (probe,))
        self.assertEqual(float((second - first).detach()), 3)

    def test_nonlinear_regimes_give_their_first_order_functions(self):
        probe = torch.tensor([3.], dtype=F)
        for value in (1., 2., 4.):
            x = torch.tensor([value], dtype=F)
            actual = local_affine.action(lambda x: x.square(), (x,), (probe,))
            torch.testing.assert_close(actual, x.square() + 2 * x * (probe - x))

    def test_mixed_weight_and_input_derivatives_remain_connected(self):
        w = torch.tensor([2.], dtype=F, requires_grad=True)
        base = torch.tensor([1.5], dtype=F)
        probe = torch.tensor([4.], dtype=F)
        point = w * base
        actual = local_affine.action(lambda x: w * x.square(), (point,), (probe,))
        expected = w * (2 * point * probe - point.square())
        got = torch.autograd.grad(actual.sum(), w, retain_graph=True)[0]
        want = torch.autograd.grad(expected.sum(), w)[0]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(got, want)

    def test_joint_weight_response_includes_derivative_of_the_local_map(self):
        w = torch.tensor([2.], dtype=F)
        base, probe = torch.tensor([1.5], dtype=F), torch.tensor([4.], dtype=F)
        def residual(weight):
            return local_affine.action(lambda x: weight * x.square(),
                                       (weight * base,), (probe,)) - 20
        # r(w) = 2*b*p*w² - b²*w³ - 20; q = dr/dw for direction +1.
        r = 2 * base * probe * w.square() - base.square() * w**3 - 20
        q = 4 * base * probe * w - 3 * base.square() * w.square()
        step = trace_response.measure(residual, (w,), (torch.ones_like(w),))
        self.assertAlmostEqual(step.objective, float(r.square().sum()))
        self.assertAlmostEqual(step.slope, float(2 * (r * q).sum()))
        self.assertAlmostEqual(step.curvature, float(q.square().sum()))

    def test_attention_memory_is_an_input_not_a_fixed_current_position(self):
        x = torch.tensor([[0.3, 1.2]], dtype=F)
        keys = torch.tensor([[0.2, -0.3], [0.4, 0.7]], dtype=F)
        values = torch.tensor([[1., 2.], [-1., 3.]], dtype=F)
        probes = (x + 0.2, keys - 0.1, values + 0.3)
        function = lambda query, k, v: torch.softmax(query @ k.T, -1) @ v
        actual = local_affine.action(function, (x, keys, values), probes)
        at, change = torch.autograd.functional.jvp(
            function, (x, keys, values), tuple(p - c for p, c in zip(probes, (x, keys, values))))
        torch.testing.assert_close(actual, at + change)

    def test_constant_and_unused_inputs_keep_the_offset(self):
        x = torch.tensor([2.], dtype=F)
        probe = torch.tensor([0.], dtype=F)
        torch.testing.assert_close(local_affine.action(lambda x: torch.ones_like(x), (x,), (probe,)),
                                   torch.ones_like(x))
        actual = local_affine.action(lambda x, unused: 2 * x + 1, (x, x), (probe, probe))
        torch.testing.assert_close(actual, torch.ones_like(x))

    def test_input_flags_and_gradients_are_not_mutated(self):
        x = torch.tensor([2.], dtype=F)
        local_affine.action(lambda x: x.square(), (x,), (torch.zeros_like(x),))
        self.assertFalse(x.requires_grad)
        self.assertIsNone(x.grad)


if __name__ == '__main__':
    unittest.main()
