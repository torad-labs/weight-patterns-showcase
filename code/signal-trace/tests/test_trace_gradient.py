"""The computational loss reaches weights once, then one response sets its scale."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pipeline.weight_edit import bf16_direction, joint_inverse, trace_gradient, vector_chance


class Graph:
    def __init__(self, function, **weights):
        self.w = {name: torch.tensor([value], dtype=torch.float32) for name, value in weights.items()}
        self.leaves = tuple(self.w)
        self.function = function

    def forward(self, history):
        return self.function(self.w).reshape(1, -1)


class Reference:
    merges = 1

    def __init__(self, chance=0.):
        self.chance = torch.tensor([chance])

    def measure(self, forward, pairs):
        yield vector_chance.outside(forward, self.chance, torch.ones(1))


PAIRS = np.array([[0, 0]], dtype=np.int64)


class TraceGradientTests(unittest.TestCase):
    def test_complete_chain_rule_and_private_joint_gradient(self):
        graph = Graph(lambda w: w['a'] * w['b'] + w['a'].square() - 1, a=2., b=3.)
        mapping = graph.w
        for weight in graph.w.values():
            weight.grad = torch.full_like(weight, 7.)
        result = trace_gradient.weight_gradient(graph, [], Reference(), pairs=PAIRS)
        # r=9; dr/da=7 and dr/db=2. This differentiates the residual graph,
        # not an output value, local residual vector, or float report.
        torch.testing.assert_close(result.direction['a'], torch.tensor([-126.]))
        torch.testing.assert_close(result.direction['b'], torch.tensor([-36.]))
        self.assertEqual(result.norm_squared, 126**2 + 36**2)
        self.assertEqual(result.before, dict(objective=81., outside=1, pair_merge_cells=1))
        self.assertIs(graph.w, mapping)
        for weight in graph.w.values():
            torch.testing.assert_close(weight.grad, torch.tensor([7.]))
            self.assertFalse(weight.requires_grad)

    def test_boundary_agreement_has_zero_direct_weight_gradient(self):
        for weight, chance in ((0., 0.), (.5, .5), (1., .5)):
            with self.subTest(weight=weight, chance=chance):
                graph = Graph(lambda w: w['a'], a=weight)
                result = trace_gradient.propose(graph, [], Reference(chance), pairs=PAIRS)
                self.assertEqual(result.status, 'inside_tolerance')
                self.assertEqual(result.gradient_norm_squared, 0.)
                self.assertIsNone(result.weights)

    def test_one_backward_one_response_without_inverse_or_search(self):
        graph = Graph(lambda w: w['a'] - 1, a=0.)
        with patch.object(torch.autograd, 'grad', wraps=torch.autograd.grad) as backward, \
             patch.object(trace_gradient.model_trace_response, 'measure_model',
                          wraps=trace_gradient.model_trace_response.measure_model) as response, \
             patch.object(joint_inverse, 'solve', side_effect=AssertionError('no inverse')), \
             patch.object(bf16_direction, 'search', side_effect=AssertionError('no search')):
            result = trace_gradient.propose(graph, [], Reference(), pairs=PAIRS)
        self.assertEqual(backward.call_count, 1)
        self.assertEqual(response.call_count, 1)
        self.assertEqual(result.status, 'ready')
        self.assertEqual(result.response.length, .5)
        np.testing.assert_array_equal(result.weights['a'], [1.])
        torch.testing.assert_close(graph.w['a'], torch.tensor([0.]))

    def test_nonlinear_native_effect_is_not_claimed_from_linear_prediction(self):
        graph = Graph(lambda w: w['a'].square() - 1, a=.1)
        result = trace_gradient.propose(graph, [], Reference(), pairs=PAIRS)
        self.assertEqual(result.status, 'ready')
        self.assertLess(result.response.predicted_objective, 1e-12)
        installed = float(result.weights['a'][0])
        self.assertGreater((installed**2 - 1)**2, result.before['objective'])
        # No surrogate trial or convergence search is performed to hide this.
        self.assertEqual(result.changed_values, 1)

    def test_zero_derivative_is_nonclosure_despite_computational_discrepancy(self):
        graph = Graph(lambda w: w['a'].square() - 1, a=0.)
        result = trace_gradient.propose(graph, [], Reference(), pairs=PAIRS)
        self.assertEqual(result.status, 'zero_weight_gradient')
        self.assertEqual(result.before['outside'], 1)
        self.assertIsNone(result.weights)

    def test_bf16_noop_is_nonclosure_without_direction_enlargement(self):
        graph = Graph(lambda w: w['a'] - 1.001, a=1.)
        result = trace_gradient.propose(graph, [], Reference(), pairs=PAIRS)
        self.assertEqual(result.status, 'native_rounding_stall')
        self.assertEqual(result.before['outside'], 1)
        self.assertEqual(result.changed_values, 0)
        self.assertIsNone(result.weights)

    def test_unused_weight_remains_present_and_unchanged(self):
        graph = Graph(lambda w: w['a'] - 1, a=0., unused=3.)
        result = trace_gradient.propose(graph, [], Reference(), pairs=PAIRS)
        self.assertEqual(set(result.weights), {'a', 'unused'})
        np.testing.assert_array_equal(result.weights['unused'], [3.])

    def test_mapping_restored_when_reference_fails(self):
        graph = Graph(lambda w: w['a'], a=1.)
        original = graph.w
        with patch.object(Reference, 'measure', side_effect=ValueError('bad reference')):
            with self.assertRaisesRegex(ValueError, 'bad reference'):
                trace_gradient.weight_gradient(graph, [], Reference(), pairs=PAIRS)
        self.assertIs(graph.w, original)


if __name__ == '__main__':
    unittest.main()
