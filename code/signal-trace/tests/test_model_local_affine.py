"""All three real merge functions expose their complete causal input tuples."""
import tempfile
import unittest

import torch

from pipeline.weight_edit import local_affine, model_local_affine, model_trace_response
from tests.test_model_trace_response import fixture


class ModelAffineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp')
        file, tensors = fixture.made(self.tmp.name)
        self.model = fixture.tf.Model(file, tensors, fixture.ARCHITECTURE, 'cpu')
        self.names = tuple(name for name, weight in self.model.w.items() if weight.requires_grad)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_merge_function_agrees_at_its_own_input(self):
        forward = self.model.forward(fixture.TEXT)
        merges = model_local_affine.merges(self.model, fixture.TEXT, forward)
        self.assertEqual(len(merges), 3 * self.model.layers)
        for merge, expected in zip(merges, forward['merged']):
            at = local_affine.action(merge.function, merge.inputs, merge.inputs)
            torch.testing.assert_close(at, expected)
        for layer in range(self.model.layers):
            self.assertEqual(len(merges[3 * layer].inputs), 3)  # residual, all keys, all values
            self.assertEqual(len(merges[3 * layer + 1].inputs), 1)
            self.assertEqual(len(merges[3 * layer + 2].inputs), 2)  # residual and per-layer input

    def test_streaming_one_merge_keeps_the_same_function_and_context(self):
        forward = self.model.forward(fixture.TEXT)
        whole = model_local_affine.conditional_merges(self.model, fixture.TEXT, forward)
        for expected in whole:
            streamed = model_local_affine.conditional_merges(self.model, fixture.TEXT, forward,
                                                             merge_indices=[expected.index])
            self.assertEqual(len(streamed), 1)
            actual = streamed[0]
            self.assertEqual(actual.index, expected.index)
            torch.testing.assert_close(actual.function(actual.query), expected.function(expected.query))

    def test_repeated_correspondence_queries_do_not_duplicate_attention_memory(self):
        forward = self.model.forward(fixture.TEXT)
        rows = torch.tensor([2, 2, 5])
        merges = model_local_affine.conditional_merges(self.model, fixture.TEXT, forward, rows)
        for merge in merges:
            result = local_affine.action(merge.function, (merge.query,), (merge.query,))
            torch.testing.assert_close(result, forward['merged'][merge.index][rows])
            torch.testing.assert_close(result[0], result[1])
            if merge.kind == 'attention':
                self.assertEqual(len(merge.condition[0]), len(fixture.TEXT))
                self.assertEqual(len(merge.condition[1]), len(fixture.TEXT))

    def test_conditioned_memory_still_participates_in_weight_response(self):
        baseline = self.model.forward(fixture.TEXT)
        first = model_local_affine.conditional_merges(self.model, fixture.TEXT, baseline)
        probes = [merge.query.detach() + 0.2 for merge in first]
        def residual(forward):
            return tuple(local_affine.action(merge.function, (merge.query,), (probe,))
                         for merge, probe in zip(model_local_affine.conditional_merges(self.model, fixture.TEXT, forward), probes))
        raw = residual(baseline)
        objective = torch.stack([r.double().square().sum() for r in raw]).sum()
        gradient = torch.autograd.grad(objective, tuple(self.model.w[name] for name in self.names))
        direction = dict(zip(self.names, (-g for g in gradient)))
        step = model_trace_response.measure_model(self.model, self.names, fixture.TEXT, direction, residual)
        expected = -sum(float(g.double().square().sum()) for g in gradient)
        torch.testing.assert_close(torch.tensor(step.slope), torch.tensor(expected))
        self.assertEqual(step.status, 'proposal')

    def test_functional_reading_preserves_joint_mixed_derivatives_in_the_real_graph(self):
        # Artificial common probes test the graph only, not a reference construction.
        baseline = self.model.forward(fixture.TEXT)
        initial = model_local_affine.merges(self.model, fixture.TEXT, baseline)
        probes = [tuple(x.detach() + 0.2 for x in merge.inputs) for merge in initial]
        def residual(forward):
            return tuple(local_affine.action(merge.function, merge.inputs, probe)
                         for merge, probe in zip(model_local_affine.merges(self.model, fixture.TEXT, forward), probes))
        raw = residual(baseline)
        objective = torch.stack([r.double().square().sum() for r in raw]).sum()
        gradient = torch.autograd.grad(objective, tuple(self.model.w[name] for name in self.names))
        direction = dict(zip(self.names, (-g for g in gradient)))
        expected = -sum(float(g.double().square().sum()) for g in gradient)
        step = model_trace_response.measure_model(self.model, self.names, fixture.TEXT, direction, residual)
        torch.testing.assert_close(torch.tensor(step.slope), torch.tensor(expected))
        torch.testing.assert_close(torch.tensor(step.objective), objective.detach().float())
        self.assertEqual(step.status, 'proposal')


if __name__ == '__main__':
    unittest.main()
