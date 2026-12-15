"""The export must preserve the connected native path, not just its endpoints."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pipeline.acquisition.export_stream_traces import export_case


def fixture(root, missing=None, bad_edge=False):
    source = root / 'native'
    source.mkdir()
    incoming = np.array([[1., 0.], [0., 2.]], dtype='<f4')
    attention = np.array([[0., 1.], [1., 0.]], dtype='<f4')
    attn_out = incoming + attention
    feedforward = np.array([[-1., 0.], [0., -1.]], dtype='<f4')
    pe_in = attn_out + feedforward
    embedding = np.array([[1., 0.], [-1., 0.]], dtype='<f4')
    pe_out = pe_in + embedding
    rows = [
        ('inp_scaled', incoming, 'SCALE', []),
        ('attn_post_norm-0', attention, 'MUL', []),
        ('attn_out-0', attn_out, 'ADD', ['attn_post_norm-0', 'wrong' if bad_edge else 'inp_scaled']),
        ('ffn_post_norm-0', feedforward, 'MUL', []),
        ('pe_in-0', pe_in, 'ADD', ['ffn_post_norm-0', 'attn_out-0']),
        ('per_layer_embd_out-0', embedding, 'MUL', []),
        ('pe_out-0', pe_out, 'ADD', ['pe_in-0', 'per_layer_embd_out-0']),
        ('l_out-0', 2*pe_out, 'MUL', []),
        ('ffn_geglu-0', np.array([[3., 4., 5.], [6., 7., 8.]], dtype='<f4'), 'GLU', []),
    ]
    records = []
    with (source / 'stream.f32').open('wb') as binary:
        for label, values, operation, parents in rows:
            if label == missing:
                continue
            records.append(dict(label=label, name=label, operation=operation,
                native_type='f32', shape=[values.shape[1], 2, 1, 1], token_axis=1,
                positions=[0, 1], values=values.size, offset_bytes=binary.tell(), source_names=parents))
            binary.write(values.tobytes())
    (source / 'stream.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (source / 'result.json').write_text(json.dumps(dict(id='example', prompt_tokens=1,
        tokens=[10, 11], steps=[dict(step=i, input_position=i, selected=10+i) for i in range(2)])))
    return source, [(incoming, attn_out), (attn_out, pe_in), (pe_in, pe_out)]


class ExportStreamTest(unittest.TestCase):
    def test_prefill_without_requested_logits_has_no_result_norm_row(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = fixture(root)
            empty = dict(label='result_norm', name='result_norm', operation='GET_ROWS',
                native_type='f32', shape=[2, 0, 1, 1], token_axis=1, positions=[],
                values=0, offset_bytes=0, source_names=[])
            with (source/'stream.jsonl').open('a') as records:
                records.write(json.dumps(empty)+'\n')
            result = export_case(source, root/'export')
            self.assertEqual(result['verified_add_rows'], 6)

    def test_all_connected_merges_and_decisions_keep_direction_and_size(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, paths = fixture(root)
            result = export_case(source, root/'export')
            self.assertEqual(result['shape'], [2, 3, 2])
            self.assertEqual(result['verified_add_rows'], 6)
            self.assertEqual(result['input_positions'], [0, 1])
            turns = np.load(root/'export/turns.npy')
            norms = np.load(root/'export/norms.npy')
            for merge, (x, y) in enumerate(paths):
                nx, ny = np.linalg.norm(x.astype('f8'), axis=1), np.linalg.norm(y.astype('f8'), axis=1)
                expected = (y/ny[:, None] - x/nx[:, None]).astype('f4')
                np.testing.assert_array_equal(turns[:, merge], expected)
                np.testing.assert_array_equal(norms[:, merge], np.stack([nx, ny], axis=-1))
            self.assertEqual(result['native_inputs']['ffn_geglu-0']['width'], 3)

    def test_missing_merge_cannot_silently_shorten_the_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = fixture(root, missing='pe_in-0')
            with self.assertRaisesRegex(ValueError, 'Missing.*pe_in-0'):
                export_case(source, root/'export')

    def test_disconnected_source_names_cannot_be_treated_as_a_trace(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = fixture(root, bad_edge=True)
            with self.assertRaisesRegex(ValueError, 'source.*attn_out-0'):
                export_case(source, root/'export')


if __name__ == '__main__':
    unittest.main()
