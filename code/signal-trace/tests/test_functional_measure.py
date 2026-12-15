"""The actual model's conditional functions are compared on common inputs."""
import tempfile
import unittest

import torch

from pipeline.weight_edit import functional_measure as measure, local_affine, model_local_affine
from pipeline.weight_edit.native_graph import Graph
from tests.test_native_graph import fixture, rounded_trace


class MemoryReading:
    def __init__(self, model):
        self.model = model
        self.members = {'a': fixture.TEXT, 'b': fixture.TEXT}
        self.history = tuple(fixture.TEXT)
        self.native = rounded_trace(model, self.history)

    def acquisition(self, name) -> tuple[tuple[int, ...], int, bool, bool]:
        return self.history, 2, True, True

    def incoming(self, name, merge):
        return self.native['incoming'][merge]

    def state(self, name, merge):
        return self.native['merged'][merge]


class FunctionMeasureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp')
        file, tensors = fixture.made(self.tmp.name)
        self.model = fixture.tf.Model(file, tensors, fixture.ARCHITECTURE, 'cpu', leaves=lambda name: False)
        self.reading = MemoryReading(self.model)

    def tearDown(self):
        self.tmp.cleanup()

    def test_native_origin_and_actual_context_match_the_complete_graph(self):
        source = measure.OriginalFunctions(self.reading)
        graph = Graph(self.model, self.reading.history, self.reading.native)
        with torch.no_grad():
            forward = graph.forward(self.reading.history, again=False)
        rows = torch.tensor([2, 2, 5])
        for index in range(3 * self.model.layers):
            source.prepare(index)
            probe = self.reading.native['incoming'][index][rows] + 0.2
            got = source.evaluate('a', rows, probe)
            local = model_local_affine.conditional_merges(graph, self.reading.history, forward,
                                                        rows, merge_indices=[index])[0]
            expected = local_affine.action(local.function, (local.query,), (probe,))
            torch.testing.assert_close(got, expected)
            at = source.evaluate('a', rows, self.reading.native['incoming'][index][rows])
            torch.testing.assert_close(at, self.reading.native['merged'][index][rows], rtol=0, atol=0)

    def test_different_chunks_evaluate_the_same_function(self):
        source = measure.OriginalFunctions(self.reading)
        rows = torch.tensor([1, 2, 4, 5])
        for index in range(3 * self.model.layers):
            source.prepare(index)
            probes = source.query('a')[rows] + 0.1
            whole = source.evaluate('a', rows, probes)
            separate = torch.cat([source.evaluate('a', rows[i:i+1], probes[i:i+1]) for i in range(len(rows))])
            torch.testing.assert_close(whole, separate)

    def test_own_recording_at_its_acquisition_limit_keeps_its_whole_recorded_scope(self):
        self.reading.acquisition = lambda name: (self.reading.history, 2, True, False)
        source = measure.OriginalFunctions(self.reading)
        self.assertEqual(source.acquisition_limits, ['a', 'b'])
        source.prepare(0)
        rows = torch.tensor([0, 1])
        result = source.evaluate('a', rows, source.query('a')[rows])
        torch.testing.assert_close(result, self.reading.native['merged'][0][rows], atol=0, rtol=0)

    def test_incomplete_acquisition_cannot_become_partial_loss_support(self):
        self.reading.acquisition = lambda name: (self.reading.history, 2, False, True)
        with self.assertRaisesRegex(ValueError, 'complete'):
            measure.OriginalFunctions(self.reading)


if __name__ == '__main__':
    unittest.main()
