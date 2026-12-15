"""The declared histories share one inverse, without borrowing a legacy sweep."""
import unittest
import tempfile

import torch

from pipeline.weight_edit import joint_functional_step as joint, native_graph
from tests.test_native_graph import fixture, rounded_trace


class SmallModel:
    def __init__(self):
        self.w = {'first': torch.zeros(1), 'second': torch.zeros(1)}

    def forward(self, tokens):
        return {'value': self.w['first'] + tokens[0] * self.w['second']}


class JointFunctionalStepTests(unittest.TestCase):
    def setUp(self):
        self.model = SmallModel()
        self.names = tuple(self.model.w)
        self.traces = {
            'a': joint.Trace(self.model, [1], lambda forward: forward['value'] - 3),
            'b': joint.Trace(self.model, [2], lambda forward: forward['value'] - 5),
        }

    def test_histories_and_matrices_are_solved_jointly_not_by_independent_gradients(self):
        original = self.model.w
        changes, solved = joint.inverse(self.model, self.names, self.traces, expected_members=['a', 'b'])
        torch.testing.assert_close(changes['first'], torch.tensor([1.]))
        torch.testing.assert_close(changes['second'], torch.tensor([2.]))
        self.assertLess(solved.objectives[-1], solved.objectives[0])
        self.assertIs(self.model.w, original)
        response = joint.response(self.model, self.names, self.traces, changes, expected_members=['a', 'b'])
        self.assertEqual(response.status, 'proposal')
        assert response.length is not None
        self.assertAlmostEqual(response.length, 1., places=5)
        self.assertTrue(all(value.grad is None for value in self.model.w.values()))

    def test_checkpoint_recomputation_uses_the_same_joint_parameter_leaves(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as folder:
            file, tensors = fixture.made(folder)
            model = fixture.tf.Model(file, tensors, fixture.ARCHITECTURE, 'cpu')
            graph = native_graph.Graph(model, fixture.TEXT, rounded_trace(model, fixture.TEXT))
            names = tuple(model.leaves)
            native = graph.forward(fixture.TEXT)['exit'].sum().detach()
            def residual(forward):
                return (forward['exit'].sum() - native - 1).reshape(1)
            gradient = torch.autograd.grad(residual(graph.forward(fixture.TEXT)).sum(),
                                           tuple(model.w[name] for name in names))
            norm = sum(float(g.double().square().sum()) for g in gradient)
            changes, _ = joint.inverse(model, names, {'one': joint.Trace(graph, fixture.TEXT, residual)},
                                        expected_members=['one'])
            for name, g in zip(names, gradient):
                torch.testing.assert_close(changes[name], g / norm)

    def test_missing_population_does_not_normalize_the_surviving_histories(self):

        with self.assertRaisesRegex(ValueError, 'complete'):
            joint.inverse(self.model, self.names, {'a': self.traces['a']}, expected_members=['a', 'b'])

    def test_failure_restores_the_weight_mapping(self):
        weights = self.model.w
        def broken(forward):
            raise RuntimeError('unresolved functional request')
        self.traces['a'] = joint.Trace(self.model, [1], broken)
        with self.assertRaisesRegex(RuntimeError, 'unresolved'):
            joint.inverse(self.model, self.names, self.traces, expected_members=['a', 'b'])
        self.assertIs(self.model.w, weights)


if __name__ == '__main__':
    unittest.main()
