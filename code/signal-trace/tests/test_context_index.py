import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from pipeline.native_records.context_index import index_context


def snapshot(values):
    data = struct.pack('<' + 'i' * len(values), *values)
    return {'type': 'i32', 'shape': [len(values), 1, 1, 1],
            'strides': [4, len(data), len(data), len(data)], 'bytes': len(data),
            'chunks': [{'offset': 0, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}]}


class ContextTests(unittest.TestCase):
    def record(self, folder, last_token=50):
        rows = [(1, 'prefill', None, [0, 1], [10, 20]),
                (2, 'prefill', 0, [2, 3], [30, 40]),
                (3, 'decode', 1, [4], [last_token])]
        audit = {'frames': []}
        with (folder/'signal-events.jsonl').open('w') as out:
            for execution, phase, prediction, positions, tokens in rows:
                a = {'event': 2*execution, 'graph_execution': execution,
                     'phase': phase, 'operation': 'GET_ROWS', 'name': 'embd',
                     'inputs': [None, {'layout': {'name': 'inp_tokens'}, 'snapshot': snapshot(tokens)}]}
                b = {'event': 2*execution+1, 'graph_execution': execution,
                     'phase': phase, 'operation': 'ROPE', 'name': 'Qcur_pos-0',
                     'inputs': [None, {'layout': {'name': 'GPU-position-buffer'}, 'snapshot': snapshot(positions)}]}
                out.write(json.dumps(a)+'\n'+json.dumps(b)+'\n')
                # One prefill call's last position does NOT identify each microbatch's rows.
                audit['frames'].append({'execution': execution, 'phase': phase,
                                        'input_position': 3 if phase == 'prefill' else 4,
                                        'prediction': prediction, 'event_count': 2})
        return audit

    def test_rows_are_verified_against_native_token_and_position_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); audit = self.record(folder)
            result = index_context(folder/'signal-events.jsonl', audit, [10,20,30,40], [50,60])
            self.assertEqual([f['input_positions'] for f in result['frames']], [[0,1],[2,3],[4]])
            self.assertEqual(result['prediction_executions'], {'0': 2, '1': 3})
            self.assertEqual(result['frames'][-1]['tokens'], [50])

    def test_different_recorded_token_is_not_filled_from_expected_history(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); audit = self.record(folder, last_token=55)
            with self.assertRaisesRegex(ValueError, 'native.*hash'):
                index_context(folder/'signal-events.jsonl', audit, [10,20,30,40], [50,60])


if __name__ == '__main__':
    unittest.main()
