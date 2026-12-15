"""An excerpt must recover original bytes, and missing intervals must remain missing."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pipeline.native_records.native_excerpts import ExcerptReader


class NativeExcerptTests(unittest.TestCase):
    def test_original_offsets_padding_and_missing_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            # Two padded rows from a larger original capture, packed after an unrelated interval.
            raw = np.array([1., 2., 99., 3., 4., 99.], dtype='<f4').tobytes()
            (p/'chunks.bin').write_bytes(b'abcd'+raw)
            (p/'excerpt.json').write_text(json.dumps(dict(complete_source=False,
                source=dict(bytes=1000), packed_bytes=28,
                segments=[dict(source_offset=40, bytes=4, packed_offset=0),
                          dict(source_offset=800, bytes=24, packed_offset=4)])))
            reader = ExcerptReader(p)
            snapshot = dict(type='f32', shape=[2,2,1,1], strides=[4,12,24,24], bytes=24,
                chunks=[dict(offset=800, bytes=24, sha256=hashlib.sha256(raw).hexdigest())])
            try:
                np.testing.assert_array_equal(reader.values(snapshot), [1,2,3,4])
                absent = dict(snapshot, chunks=[dict(offset=500, bytes=24, sha256=hashlib.sha256(raw).hexdigest())])
                with self.assertRaisesRegex(ValueError, 'not present'):
                    reader.values(absent)
                corrupt = dict(snapshot, chunks=[dict(offset=800, bytes=24, sha256='f'*64)])
                with self.assertRaisesRegex(ValueError, 'differs'):
                    reader.values(corrupt)
            finally:
                reader.close()


if __name__ == '__main__':
    unittest.main()
