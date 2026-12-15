import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pipeline.native_records import stream_inputs


class StreamInputsTest(unittest.TestCase):
    def test_prefix_rows_keep_native_token_axes_and_reject_missing_positions(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            records = []
            with (directory / 'stream.f32').open('wb') as binary:
                for label, axis, shape, positions, values in [
                    ('input', 1, [2, 2, 1, 1], [0, 1], [1., 2., 3., 4.]),
                    ('key', 2, [2, 1, 2, 1], [0, 1], [5., 6., 7., 8.]),
                    ('input', 1, [2, 1, 1, 1], [2], [9., 10.]),
                    ('key', 2, [2, 1, 1, 1], [2], [11., 12.]),
                ]:
                    records.append(dict(label=label, token_axis=axis, shape=shape,
                        positions=positions, offset_bytes=binary.tell(), values=len(values)))
                    binary.write(np.asarray(values, dtype='<f4').tobytes())
            (directory / 'stream.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            rows = stream_inputs.prefix_rows(directory, ['input', 'key'], 2)
            np.testing.assert_array_equal(rows['input'], [[1, 2], [3, 4], [9, 10]])
            np.testing.assert_array_equal(rows['key'], [[5, 6], [7, 8], [11, 12]])
            with self.assertRaisesRegex(ValueError, 'Missing.*position'):
                stream_inputs.prefix_rows(directory, ['input', 'key'], 3)


if __name__ == '__main__':
    unittest.main()
