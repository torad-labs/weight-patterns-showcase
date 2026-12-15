"""Complete original-mass integration of function distance, not state distance."""
from types import SimpleNamespace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from pipeline.weight_edit.functional_layout import Plan
from pipeline.weight_edit import functional_baseline as baseline
from tests.test_functional_layout import fixture_plan


class AffineSource:
    def __init__(self, members):
        self.model = SimpleNamespace(device=torch.device('cpu'))
        self.points = {name: torch.arange(sum(item.values()) * 2, dtype=torch.float32).reshape(-1, 2)
                       for name, item in members.items()}

    def prepare(self, merge):
        pass

    def query(self, name):
        return self.points[name]

    def evaluate(self, name, rows, probes):
        return 2 * probes + (1 if name == 'd' else 0)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        original, self.paths = fixture_plan()
        self.members = original.members
        self.plan = Plan({name: original.members[name] for name in ('a', 'b', 'c')},
                         ['a', 'b', 'c'], self.paths, merges=12)
        self.source = AffineSource(self.members)

    def test_identical_affine_computation_is_zero_despite_different_states_and_lengths(self):
        result = self.score()
        for name in self.plan.axes:
            self.assertAlmostEqual(result[name], 0)
        # All two output coordinates differ by one at every common query.
        self.assertAlmostEqual(result['d'], 2)
        self.assertAlmostEqual(sum(result.values()) / len(result), 0.5)

    def score(self):
        total = {name: 0. for name in self.members}
        for axis in self.plan.axes:
            for domain in ('question', 'answer'):
                values = baseline.measure_domain(self.source, self.plan, self.members, self.paths, axis, domain)
                for name, value in values['members'].items():
                    total[name] += value['distance'] * self.plan.merges
        return total

    def test_whole_scan_records_every_merge_and_retains_all_local_contributions(self):
        from pipeline.weight_edit.functional_original_run import scan
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            made = scan(self.source, self.plan, self.members, self.paths, Path(tmp))
            self.assertAlmostEqual(made['members']['d']['distance'], 2)
            self.assertAlmostEqual(made['mean_distance'], .5)
            expected = self.plan.merges * len(self.plan.axes) * 2
            self.assertEqual(len(made['blocks']), expected)
            self.assertEqual(len(list(Path(tmp).glob('numerical/*/*.npz'))), expected)
            self.assertEqual(json.loads((Path(tmp) / 'progress.json').read_text())['blocks_complete'], expected)

    def test_missing_current_event_is_an_unavailable_objective_not_a_smaller_one(self):
        self.paths['d']['a']['answer'] = [[0, 0]]
        with self.assertRaisesRegex(ValueError, 'complete'):
            self.score()

    def test_every_recipient_and_original_axis_event_is_accounted(self):
        result = baseline.measure_domain(self.source, self.plan, self.members, self.paths, 'a', 'answer')
        self.assertEqual(set(result['members']), set(self.members))
        self.assertEqual(result['cells']['distance'].shape, (len(self.members), self.members['a']['steps']))
        for value in result['members'].values():
            self.assertEqual(value['axis_events'], self.members['a']['steps'])
            self.assertGreaterEqual(value['pairs'], value['axis_events'])


if __name__ == '__main__':
    unittest.main()
