"""The map accounts for whole recorded responses before selecting an edit."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pipeline.observation.map_a_response_divergence import map_population


class ResponseMapTest(unittest.TestCase):
    def test_full_merges_gain_order_coverage_and_equal_question_influence(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            correspondence = root / 'correspondence'
            original = root / 'original'

            def write(path, data):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data))

            cases = {}
            for cid, n, value, role, gpu in [
                ('f1', 4, 0., 'failure', 0), ('f2', 1, -1., 'failure', 0),
                ('unpaired', 2, 0., 'failure', 1),
                ('s1', 4, 2., 'natural_numerical_success', 0),
                ('s2', 4, 4., 'natural_numerical_success', 0),
            ]:
                cases[cid] = dict(role=role, gpu=gpu)
                turns = np.zeros((n, 105, 3), dtype='f4')
                turns[:, 7, 0] = value  # L2 FF, not a chosen sample layer.
                norms = np.ones((n, 105, 2), dtype='f4')
                if cid == 's1':
                    norms[:, 99, 1] = np.e  # Gain-only difference at L33 attention.
                if cid == 's2':
                    norms[0, 100, 0] = 0.  # Undefined, never a fabricated zero gain.
                local = original / cid
                local.mkdir(parents=True)
                np.save(local / 'turns.npy', turns)
                np.save(local / 'norms.npy', norms)
                connections = [dict(layer=i // 3, kind=['attention', 'feedforward', 'per_layer'][i % 3],
                                    incoming=i * 3, merged=i * 3 + 2) for i in range(105)]
                write(local / 'index.json', dict(case=cid, gpu=gpu, role=role, predictions=n,
                      shape=list(turns.shape), connections=connections, vector_sha256='fixture'))
                write(correspondence / f'cases/{cid}.json', dict(
                    sections=[dict(index=0, role='descent')],
                    tokens=[dict(prediction=i, section=0) for i in range(n)]))
            cases['wrong_error'] = dict(role='other_failure', gpu=1)
            pairs = []
            for i, (left, right, count, relation, same) in enumerate([
                ('f1', 's1', 3, 'natural_failure_success', True),
                ('f1', 's2', 3, 'natural_failure_success', True),
                ('f2', 's1', 1, 'natural_failure_success', True),
                ('unpaired', 's1', 2, 'natural_failure_success', False),
                ('s1', 's1', 4, 'natural_numerical_success_overlay', True),
            ]):
                rows = [dict(left_prediction=j, right_prediction=j, section='descent',
                             left_section=0, right_section=0, left_piece='x', right_piece='x',
                             reason='declared correspondence', identical_incoming_history=False)
                        for j in range(count)]
                name = f'pairs/{i}.json'
                write(correspondence / name, dict(predictions=rows,
                      unmatched_left=list(range(count, original_count(left))),
                      unmatched_right=list(range(count, original_count(right)))))
                pairs.append(dict(left=left, right=right, relation=relation, same_hardware=same,
                                  left_gpu=cases[left]['gpu'], right_gpu=cases[right]['gpu'], file=name))
            write(correspondence / 'index.json', dict(cases=cases, pairs=pairs))
            write(original / 'index.json', dict(complete=True))
            result = map_population(correspondence / 'index.json', original, root / 'map')
            self.assertEqual(result['population']['eligible_cases'], 5)
            self.assertEqual(result['population']['predictions'], 15)
            self.assertEqual(result['population']['merge_observations'], 15 * 105)
            self.assertEqual(result['population']['excluded_cases'], ['wrong_error'])
            self.assertEqual(result['coverage']['failures_without_same_card_success'], ['unpaired'])
            self.assertEqual(result['coverage']['failure_positions_with_success'], 4)
            self.assertEqual(result['coverage']['failure_positions_without_success'], 3)
            self.assertEqual(len(result['excluded_pairs']), 1)
            self.assertEqual(result['self_comparisons'], 1)
            stage = next(x for x in result['grouped']
                         if x['relation'] == 'natural_failure_success' and x['role'] == 'descent')
            # f1 = mean(4,16)=10; f2=9; one vote each, regardless of length/mates.
            self.assertAlmostEqual(stage['direction_squared_by_merge'][7], 9.5)
            self.assertEqual(stage['direction_squared_by_merge'][8], 0.)
            self.assertEqual(stage['questions'], 2)
            self.assertEqual(len(stage['direction_squared_by_merge']), 105)
            record = json.loads(Path(result['pairs'][0]['record']).read_text())
            values = np.load(Path(record['metrics_file']))
            self.assertEqual(values.shape, (3, 105, len(result['metric_names'])))
            self.assertEqual(record['rows'][2]['left_prediction'], 2)
            self.assertEqual(record['unmatched_left'], [3])
            self.assertEqual(values[0, 99, 0], 0.)
            self.assertAlmostEqual(values[0, 99, 1], 1., places=6)
            # Source vector references preserve coordinates, not only these scalar summaries.
            self.assertTrue(Path(record['left_source']['vectors']).exists())
            invalid = json.loads(Path(result['pairs'][1]['record']).read_text())
            self.assertEqual(invalid['invalid_gain_entries'], 1)
            self.assertTrue(np.isnan(np.load(invalid['metrics_file'])[0, 100, 1]))
            with self.assertRaisesRegex(ValueError, 'exists'):
                map_population(correspondence / 'index.json', original, root / 'map')


def original_count(cid):
    return {'f1': 4, 'f2': 1, 'unpaired': 2, 's1': 4, 's2': 4}[cid]


if __name__ == '__main__':
    unittest.main()
