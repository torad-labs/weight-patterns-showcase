"""Projected requests remain feasible as exact mixtures, with bounded evaluation."""
from fractions import Fraction
import unittest

import torch

from pipeline.weight_edit import feasible_request

F = torch.float64


def exact_distance(point, vertices, coefficients):
    weights = [Fraction(float(value)) for value in coefficients]
    total = sum(weights, Fraction())
    weights = [value / total for value in weights]
    target = [sum((w * Fraction(float(v[k])) for w, v in zip(weights, vertices)), Fraction())
              for k in range(len(point))]
    return sum(((Fraction(float(z)) - p)**2 for z, p in zip(point, target)), Fraction())


class FeasibleRequestTests(unittest.TestCase):
    def test_nonrepresentable_exact_target_is_enclosed_not_called_a_float_vertex(self):
        vertices = torch.tensor([[[0.], [1.]]], dtype=F)
        weights = torch.tensor([[2., 1.]], dtype=F)
        request = feasible_request.freeze(vertices, weights)
        true = Fraction(1, 3)
        self.assertLessEqual(Fraction(float(request.lower[0, 0])), true)
        self.assertGreaterEqual(Fraction(float(request.upper[0, 0])), true)
        self.assertNotEqual(Fraction(float(request.approximation[0, 0])), true)
        torch.testing.assert_close(request.coefficients, weights)

    def test_distance_bounds_enclose_exact_rational_mixture_for_signed_coordinates(self):
        vertices = torch.tensor([[[-3., 0.25, 4.], [2., -0.5, 1.], [0.125, 8., -2.]]], dtype=F)
        weights = torch.tensor([[0.1, 0.2, 0.7]], dtype=F)
        request = feasible_request.freeze(vertices, weights)
        for point in ([0., 0., 0.], [1., 4., -1.], request.approximation[0].tolist()):
            point = torch.tensor([point], dtype=F)
            lower, upper = request.distance_bounds(point)
            actual = exact_distance(point[0], vertices[0], weights[0])
            self.assertLessEqual(Fraction(float(lower[0])), actual)
            self.assertGreaterEqual(Fraction(float(upper[0])), actual)

    def test_smallest_subnormal_departure_is_not_lost_from_the_upper_bound(self):
        zero = torch.zeros(1, 1, 1, dtype=F)
        request = feasible_request.freeze(zero, torch.ones(1, 1, dtype=F))
        point = torch.nextafter(torch.zeros(1, 1, dtype=F), torch.ones(1, 1, dtype=F))
        lower, upper = request.distance_bounds(point)
        actual = exact_distance(point[0], zero[0], [1.])
        self.assertLessEqual(Fraction(float(lower[0])), actual)
        self.assertGreaterEqual(Fraction(float(upper[0])), actual)

    def test_frozen_approximation_has_no_moving_projection_derivative(self):
        vertices = torch.tensor([[[0., 0.], [2., 0.]]], dtype=F)
        request = feasible_request.freeze(vertices, torch.tensor([[0.5, 0.5]], dtype=F))
        z = torch.tensor([[1., 2.]], dtype=F, requires_grad=True)
        request.residual(z).square().sum().backward()
        torch.testing.assert_close(z.grad, torch.tensor([[0., 4.]], dtype=F))
        self.assertFalse(request.approximation.requires_grad)
        self.assertFalse(request.coefficients.requires_grad)

    def test_bounds_can_establish_decrease_without_a_tuned_tolerance(self):
        vertices = torch.tensor([[[0.], [1.]]], dtype=F)
        request = feasible_request.freeze(vertices, torch.tensor([[2., 1.]], dtype=F))
        start_lower, _ = request.distance_bounds(torch.tensor([[2.]], dtype=F))
        _, trial_upper = request.distance_bounds(torch.tensor([[1.]], dtype=F))
        self.assertLess(float(trial_upper[0]), float(start_lower[0]))

    def test_negative_empty_and_nonfinite_mixtures_are_refused(self):
        vertices = torch.tensor([[[0.], [1.]]], dtype=F)
        for weights in ([0., 0.], [-1., 2.], [float('nan'), 1.]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                feasible_request.freeze(vertices, torch.tensor([weights], dtype=F))


if __name__ == '__main__':
    unittest.main()
