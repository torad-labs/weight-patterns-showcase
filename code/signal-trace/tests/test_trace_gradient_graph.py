"""Direct derivative on the actual tiny NativeGraph; no engine or research data."""
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pipeline.weight_edit import trace_gradient, turn_pair, vector_chance
from pipeline.weight_edit.a2 import from_bf16, to_bf16


ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / 'records/development/2026-11-16-direct-gradient-qualification/graph_fixture.py'
spec = importlib.util.spec_from_file_location('direct_gradient_graph_fixture', PATH)
assert spec is not None and spec.loader is not None
graph_fixture = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = graph_fixture
spec.loader.exec_module(graph_fixture)


class ActualNativeGraphGradientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='test-direct-gradient-graph-')
        self.addCleanup(self.temp.cleanup)
        self.case = graph_fixture.make_case(self.temp.name, device='cpu')

    def test_complete_proposal_runs_one_derivative_and_one_response_without_old_searches(self):
        record = graph_fixture.qualify_case(self.case)
        self.assertEqual(record['calls'], {'weight_derivative': 1, 'directional_response': 1,
            'graph_forward': 2, 'inverse_solve': 0, 'candidate_search': 0})
        self.assertEqual(record['merges'], 12)
        self.assertEqual(record['editable_matrices'], 8)
        self.assertEqual(record['before']['pair_merge_cells'], record['correspondence_pairs'] * 12)
        self.assertGreater(record['changed_values'], 0)
        self.assertTrue(record['native_bf16_mapping'])
        self.assertTrue(record['inputs_unchanged'])
        self.assertFalse(record['research_result'])
        self.assertEqual([x['phase'] for x in record['phases']], [
            'weight_derivative_started', 'weight_derivative_complete',
            'directional_response_complete', 'native_rounding_complete'])

    def test_actual_vector_chance_loss_reaches_every_editable_matrix_and_leaves_grad_buffers_unchanged(self):
        case = self.case
        names = tuple(case.graph.leaves)
        for index, name in enumerate(names):
            case.graph.w[name].grad = torch.full_like(case.graph.w[name], index + 1)
        saved = graph_fixture.snapshot(case)
        forward = case.graph.forward(case.history)
        terms = [item.residual.double().square().sum() for item in case.reference.measure(forward, case.pairs)]
        self.assertEqual(len(terms), case.reference.merges)
        expected = torch.autograd.grad(torch.stack(terms).sum(), tuple(case.graph.w[name] for name in names))
        with graph_fixture.refuse_old_searches():
            observed = trace_gradient.weight_gradient(case.graph, case.history, case.reference, pairs=case.pairs)
        self.assertEqual(set(observed.direction), set(names))
        for name, gradient in zip(names, expected):
            self.assertGreater(float(gradient.abs().sum()), 0, name)
            torch.testing.assert_close(observed.direction[name], -gradient, rtol=0, atol=0)
            self.assertEqual(observed.direction[name].device.type, 'cpu')
            self.assertFalse(observed.direction[name].requires_grad)
        self.assertEqual(observed.norm_squared, math.fsum(float(g.double().square().sum()) for g in expected))
        graph_fixture.assert_unchanged(case, saved)

    def test_every_returned_array_matches_the_native_bf16_mapping_for_the_measured_response(self):
        case = self.case
        saved = graph_fixture.snapshot(case)
        with graph_fixture.refuse_old_searches():
            derivative = trace_gradient.weight_gradient(case.graph, case.history, case.reference, pairs=case.pairs)
            proposal = trace_gradient.propose(case.graph, case.history, case.reference, pairs=case.pairs)
        self.assertEqual(proposal.status, 'ready')
        self.assertIsNotNone(proposal.response)
        self.assertIsNotNone(proposal.weights)
        assert proposal.response is not None and proposal.response.length is not None and proposal.weights is not None
        for name, value in proposal.weights.items():
            base = saved['values'][name].cpu().numpy()
            direction = derivative.direction[name].cpu().numpy()
            wanted = (base.astype(np.float64) + proposal.response.length * direction.astype(np.float64)).astype(np.float32)
            expected = from_bf16(to_bf16(wanted)).reshape(base.shape)
            np.testing.assert_array_equal(value, expected)
        graph_fixture.assert_unchanged(case, saved)

    def test_native_inside_case_has_zero_derivative_and_no_response_or_rounding(self):
        case = self.case
        original = turn_pair.turns(case.native, expected_merges=case.reference.merges)
        case.reference = vector_chance.Reference(original, [torch.zeros(len(case.history), dtype=torch.float64)
            for _ in original], expected_merges=len(original))
        case.pairs = np.column_stack([np.arange(len(case.history)), np.arange(len(case.history))]).astype(np.int32)
        saved = graph_fixture.snapshot(case)
        with graph_fixture.refuse_old_searches(), \
                patch.object(graph_fixture.model_trace_response, 'measure_model', side_effect=AssertionError('unexpected response')), \
                patch.object(graph_fixture.bf16_direction, 'rounded', side_effect=AssertionError('unexpected rounding')):
            proposal = trace_gradient.propose(case.graph, case.history, case.reference, pairs=case.pairs)
        self.assertEqual(proposal.status, 'inside_tolerance')
        self.assertEqual(proposal.before['objective'], 0)
        self.assertEqual(proposal.before['outside'], 0)
        self.assertEqual(proposal.gradient_norm_squared, 0)
        self.assertIsNone(proposal.weights)
        graph_fixture.assert_unchanged(case, saved)

    def test_failed_reverse_measurement_restores_mapping_and_every_input(self):
        case = self.case
        saved = graph_fixture.snapshot(case)
        original_measure = case.reference.measure
        def interrupted(forward, pairs):
            yield next(original_measure(forward, pairs))
            raise ValueError('fixture reverse observable interrupted')
        with graph_fixture.refuse_old_searches(), patch.object(case.reference, 'measure', side_effect=interrupted):
            with self.assertRaisesRegex(ValueError, 'reverse observable interrupted'):
                trace_gradient.weight_gradient(case.graph, case.history, case.reference, pairs=case.pairs)
        graph_fixture.assert_unchanged(case, saved)

    def test_failed_forward_response_restores_mapping_after_the_real_reverse_pass(self):
        case = self.case
        saved = graph_fixture.snapshot(case)
        original_measure = case.reference.measure
        calls = []
        def interrupted_response(forward, pairs):
            calls.append(True)
            if len(calls) == 1:
                yield from original_measure(forward, pairs)
            else:
                yield next(original_measure(forward, pairs))
                raise ValueError('fixture directional observable interrupted')
        with graph_fixture.refuse_old_searches(), patch.object(case.reference, 'measure', side_effect=interrupted_response):
            with self.assertRaisesRegex(ValueError, 'directional observable interrupted'):
                trace_gradient.propose(case.graph, case.history, case.reference, pairs=case.pairs)
        self.assertEqual(len(calls), 2)
        graph_fixture.assert_unchanged(case, saved)


if __name__ == '__main__':
    unittest.main()
