"""A full-turn request goes through the joint inverse and native rounding."""
import unittest

import numpy as np
import torch

from pipeline.weight_edit import turn_correction, turn_pair


class TwoMatrixGraph:
    def __init__(self):
        self.w = {'first': torch.tensor([[1.]]), 'second': torch.tensor([[1.]])}
        self.leaves = tuple(self.w)

    def forward(self, history):
        one = torch.ones(len(history), 1)
        zero = torch.zeros_like(one)
        before = torch.cat((one, zero), dim=1)
        after = torch.cat((one, one * (self.w['first'] + self.w['second'])), dim=1)
        return dict(incoming=[before], merged=[after])


class TurnCorrectionTests(unittest.TestCase):
    def reference(self, graph, history, *, target=None, tolerance=0.):
        weights = graph.w
        if target is not None:
            graph.w = {name: torch.full_like(weight, target) for name, weight in weights.items()}
        native = graph.forward(history)
        graph.w = weights
        return turn_pair.Reference(native, [torch.full_like(native['merged'][0], tolerance)],
                                   expected_merges=1)

    def test_joint_inverse_survives_native_rounding_without_writing_the_model(self):
        graph = TwoMatrixGraph()
        original = graph.w
        history = [7]
        reference = self.reference(graph, history, target=.5)
        result = turn_correction.propose(graph, history, reference, member='only')
        self.assertEqual(result.native.status, 'accepted')
        assert result.inverse is not None and result.native.weights is not None
        self.assertGreater(result.inverse.iterations, 0)
        self.assertFalse(result.native.closure)
        self.assertIs(graph.w, original)
        self.assertTrue(all(weight.grad is None for weight in graph.w.values()))
        self.assertEqual(set(result.native.weights), set(graph.leaves))
        for name, value in result.native.weights.items():
            self.assertFalse(np.array_equal(value, original[name].numpy()))
            self.assertTrue(np.array_equal(value, torch.tensor(value).bfloat16().float().numpy()))
        self.assertLess(result.native.value.estimate, result.before['objective'])

    def test_zero_request_uses_the_same_boundary_and_makes_no_native_trial(self):
        graph = TwoMatrixGraph()
        history = [7, 8]
        reference = self.reference(graph, history)
        result = turn_correction.propose(graph, history, reference, member='only')
        self.assertEqual(result.before['outside'], 0)
        self.assertEqual(result.native.status, 'inside_tolerance')
        self.assertIsNone(result.native.weights)
        self.assertIsNone(result.inverse)
        self.assertFalse(result.native.closure)

    def test_correspondence_covers_a_changed_complete_event_inventory(self):
        graph = TwoMatrixGraph()
        reference = self.reference(graph, [7, 8])
        result = turn_correction.propose(graph, [3, 4, 5], reference, member='only')
        np.testing.assert_array_equal(np.unique(result.pairs[:, 0]), [0, 1])
        np.testing.assert_array_equal(np.unique(result.pairs[:, 1]), [0, 1, 2])
        self.assertEqual(result.before['outside'], 0)


if __name__ == '__main__':
    unittest.main()
