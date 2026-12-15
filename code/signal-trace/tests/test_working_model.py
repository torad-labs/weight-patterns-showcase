"""One file, sequential complete BF16 writes, no per-step checkpoint IO."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.weight_edit import gap_state, working_identity, working_model


class WorkingModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.original = self.root / 'original.gguf'
        self.names = ('blk.0.attn_output.weight', 'blk.0.ffn_down.weight')
        self.bindings = {n: dict(name=n, native_type='bf16', shape=[2, 2], bytes=8,
                                offset_bytes=32768 + i * 65536) for i, n in enumerate(self.names)}
        self.base = {n: np.eye(2, dtype=np.float32) for n in self.names}
        raw = bytearray(b'Q' * 131072)
        for name, b in self.bindings.items():
            raw[b['offset_bytes']:b['offset_bytes'] + b['bytes']] = gap_state.encoded(self.base[name].T, b)
        self.original.write_bytes(raw)
        self.original_bytes = bytes(raw)
        self.sha = hashlib.sha256(raw).hexdigest()
        self.folder = self.root / 'working'
        self.store = working_model.Working.create(self.folder, self.original, self.sha,
                                                  self.bindings, self.names, run='fixture')
        self.addCleanup(self.store.close)

    def weights(self, amount=1.):
        return {n: v + np.float32(amount) for n, v in self.base.items()}

    def test_repeated_updates_same_file_no_model_scans_journals_or_checkpoint(self):
        inode = self.store.file.stat().st_ino
        with patch.object(hashlib, 'file_digest', side_effect=AssertionError('no full-file digest')), \
             patch.object(working_model.shutil, 'copyfileobj', side_effect=AssertionError('no copy')):
            for step in range(1, 5):
                state = self.store.install(self.store.current()['model_identity'], self.weights(step), step)
                self.assertEqual(state['generation'], step)
                self.assertEqual(self.store.file.stat().st_ino, inode)
                self.assertEqual(set(p.name for p in self.folder.iterdir()), {'model.gguf', 'state.json', 'owner.lock'})
                for name, b in self.bindings.items():
                    self.assertEqual(gap_state._span(self.store.file, b), gap_state.encoded(self.weights(step)[name].T, b))
        self.assertEqual(self.original.read_bytes(), self.original_bytes)

    def test_partial_write_is_unusable_not_accepted_or_automatically_recovered(self):
        write = working_model.Working._write
        def fail(fd, offset, raw):
            write(fd, offset, raw[:2])
            raise InterruptedError('partial matrix')
        with patch.object(working_model.Working, '_write', side_effect=fail):
            with self.assertRaises(InterruptedError):
                self.store.install(self.store.current()['model_identity'], self.weights(), 1)
        state = json.loads((self.folder / 'state.json').read_text())
        self.assertEqual((state['status'], state['generation']), ('writing', 0))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.store.current()
        self.store.close()
        before = self.store.file.read_bytes()
        with self.assertRaisesRegex(ValueError, 'preserved'):
            working_model.Working.create(self.folder, self.original, self.sha, self.bindings, self.names, run='fixture')
        self.assertEqual(self.store.file.read_bytes(), before)
        self.assertEqual(self.original.read_bytes(), self.original_bytes)

    def test_revision_is_explicit_and_old_revision_cannot_be_read_as_current(self):
        first = self.store.current()['model_identity']
        second = self.store.install(first, self.weights(), 1)['model_identity']
        self.assertNotIn('sha256', second)
        self.assertEqual(second['run'], 'fixture')
        self.assertEqual(working_identity.fields(second)['model_sha256'], None)
        with self.assertRaises(ValueError):
            working_identity.load_state(self.folder / 'state.json', expected_identity=first)
        with self.assertRaises(ValueError):
            working_identity.from_record(dict(model_sha256=None))

    def test_original_hardlink_replacement_cannot_redirect_owned_descriptor(self):
        self.store.file.unlink()
        os.link(self.original, self.store.file)
        with self.assertRaises(ValueError):
            self.store.install(self.store.state['model_identity'], self.weights(), 1)
        self.assertEqual(self.original.read_bytes(), self.original_bytes)

    def test_another_controller_cannot_take_ownership(self):
        with self.assertRaises(BlockingIOError):
            working_model.Working.create(self.folder, self.original, self.sha, self.bindings, self.names, run='fixture')

    def test_incomplete_or_nonfinite_matrix_inventory_never_starts_write(self):
        for weights in ({}, {n: np.full((2, 2), np.nan, dtype=np.float32) for n in self.names}):
            with self.subTest(weights=len(weights)), self.assertRaises(ValueError):
                self.store.install(self.store.current()['model_identity'], weights, 1)
        self.assertEqual(self.store.current()['generation'], 0)
        self.assertEqual(self.store.file.read_bytes(), self.original_bytes)


if __name__ == '__main__':
    unittest.main()
