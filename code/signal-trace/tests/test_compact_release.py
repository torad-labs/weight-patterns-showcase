import json
from pathlib import Path
import tempfile
import unittest

from pipeline.acquisition.compact_release import release_stream


class CompactReleaseTests(unittest.TestCase):
    def test_requires_both_score_identity_and_complete_retained_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw=root/'stream.f32';raw.write_bytes(b'working')
            kept=root/'kept';kept.mkdir()
            (kept/'index.json').write_text(json.dumps(dict(predictions=2,bytes=4)))
            (kept/'qualification.json').write_text(json.dumps(dict(
                tokens_equal=True,all_score_hashes_equal=False,predictions=2)))
            with self.assertRaises(ValueError):release_stream(raw,kept)
            self.assertEqual(raw.read_bytes(),b'working')
            (kept/'qualification.json').write_text(json.dumps(dict(
                tokens_equal=True,all_score_hashes_equal=True,predictions=2)))
            with self.assertRaises(ValueError):release_stream(raw,kept)
            self.assertTrue(raw.exists())

    def test_preserves_retained_data_and_recovery_record_while_releasing_working_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw=root/'stream.f32';raw.write_bytes(b'working')
            kept=root/'kept';kept.mkdir()
            (kept/'turns.npy').write_bytes(b'abc');(kept/'norms.npy').write_bytes(b'd')
            (kept/'index.json').write_text(json.dumps(dict(predictions=2,bytes=4,
                source=str(root),checkpoint='/retained/model.gguf')))
            (kept/'qualification.json').write_text(json.dumps(dict(
                tokens_equal=True,all_score_hashes_equal=True,predictions=2)))
            report=release_stream(raw,kept)
            self.assertEqual(report['released_bytes'],7)
            self.assertFalse(raw.exists())
            self.assertEqual((kept/'turns.npy').read_bytes(),b'abc')
            self.assertEqual((kept/'norms.npy').read_bytes(),b'd')
            self.assertTrue((kept/'stream-compaction.json').exists())


if __name__=='__main__':unittest.main()
