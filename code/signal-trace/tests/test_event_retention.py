"""Retain source events until their archive and context index are complete."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from pipeline.acquisition.compress_a_event_records import release_verified_events


class EventRetention(unittest.TestCase):
    def test_only_releases_exact_archived_events_after_context_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'events.jsonl'
            source.write_bytes(b'{"event": 1}\n')
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            record = dict(source='events.jsonl', source_sha256=sha,
                          source_bytes=source.stat().st_size)
            archive = dict(verify_exit_code=0, files=[dict(
                path='events.jsonl', sha256=sha, bytes=source.stat().st_size)])
            self.assertIsNone(release_verified_events(root, record, None, archive))
            self.assertTrue(source.exists())
            self.assertIsNone(release_verified_events(root, record, {'events_sha256': sha}, None))
            self.assertTrue(source.exists())
            released = release_verified_events(root, record, {'events_sha256': sha}, archive)
            self.assertEqual(released, 'events.jsonl')
            self.assertFalse(source.exists())

    def test_changed_local_events_are_kept(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'events.jsonl'
            old = b'{"event": 1}\n'
            source.write_bytes(b'{"event": 2}\n')
            sha = hashlib.sha256(old).hexdigest()
            record = dict(source='events.jsonl', source_sha256=sha, source_bytes=len(old))
            archive = dict(verify_exit_code=0, files=[dict(path='events.jsonl', sha256=sha, bytes=len(old))])
            with self.assertRaises(ValueError):
                release_verified_events(root, record, {'events_sha256': sha}, archive)
            self.assertTrue(source.exists())


if __name__ == '__main__':
    unittest.main()
