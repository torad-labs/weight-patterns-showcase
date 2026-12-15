"""Separate whole-response overlays preserve members and connected coordinates."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pipeline.observation.map_a_response_groups import build_groups


class ResponseGroupsTest(unittest.TestCase):
    def test_group_means_and_dispersion_do_not_hide_missing_members(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            original = root / 'original'
            correspondence = root / 'correspondence'
            source = dict(cases={}, pairs=[])
            for cid, value, role in [('f0', 2., 'failure'), ('f1', 4., 'failure'),
                                      ('s0', 6., 'natural_numerical_success'),
                                      ('s1', 8., 'natural_numerical_success')]:
                local = original / cid
                local.mkdir(parents=True)
                (correspondence / 'pairs').mkdir(parents=True, exist_ok=True)
                data = np.zeros((2, 105, 3), dtype='f4')
                data[:, 37, 0] = value
                np.save(local / 'turns.npy', data)
                np.save(local / 'norms.npy', np.ones((2, 105, 2)))
                (local / 'index.json').write_text(json.dumps(dict(case=cid, predictions=2, gpu=0,
                    connections=[dict(layer=i//3, kind=['attention','feedforward','per_layer'][i%3]) for i in range(105)])))
                source['cases'][cid] = dict(role=role, gpu=0)
                reference = 'f0' if cid.startswith('f') else 's0'
                count = 1 if cid == 'f1' else 2
                file = f'pairs/{cid}.json'
                (correspondence / file).write_text(json.dumps(dict(predictions=[
                    dict(left_prediction=p, right_prediction=p, section='descent') for p in range(count)],
                    unmatched_left=list(range(count,2)), unmatched_right=list(range(count,2)))))
                source['pairs'].append(dict(left=reference, right=cid, same_hardware=True,
                    relation='failure_overlay' if cid.startswith('f') else 'natural_numerical_success_overlay', file=file))
            (correspondence/'index.json').write_text(json.dumps(source))
            comparisons = root / 'references'
            (comparisons/'gpu0-failure-success').mkdir(parents=True)
            (comparisons/'gpu0-failure-success/comparison.json').write_text(json.dumps(dict(correspondence=dict(
                left='f0', right='s0', same_hardware=True, frames=[
                    dict(left_decision=i,right_decision=i,role='descent',reason='given') for i in range(2)]))))
            result = build_groups(correspondence/'index.json', original, comparisons, root/'output')
            f = next(x for x in result['groups'] if x['role']=='failure')
            index=json.loads(Path(f['record']).read_text())
            mean=np.load(index['mean_vectors'])
            self.assertEqual(mean.shape,(2,105,3))
            self.assertEqual(mean[0,37,0],3.)
            self.assertEqual(mean[1,37,0],2.)
            self.assertEqual(index['rows'][0]['members'],[['f0',0],['f1',0]])
            self.assertEqual(index['rows'][1]['members'],[['f0',1]])
            variance=np.load(index['dispersion'])
            self.assertEqual(variance[0,37],1.)
            self.assertTrue(np.isnan(variance[1,37]))  # One sample is not zero dispersion evidence.
            c=json.loads(Path(result['comparisons'][0]['record']).read_text())
            delta=np.load(c['contrast_vectors'])
            self.assertEqual(delta[0,37,0],4.)
            self.assertEqual(delta[1,37,0],5.)
            self.assertEqual(c['rows'][1]['failure_count'],1)
            self.assertEqual(c['summaries'][0]['positions_with_multiple_members_in_both_groups'],1)
            self.assertEqual(result['members'],4)


if __name__=='__main__':
    unittest.main()
