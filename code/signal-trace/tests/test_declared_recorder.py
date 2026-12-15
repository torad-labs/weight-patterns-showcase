"""tube.declared's check of the recorder a run's passes are read with: the declared file byte for byte, or the declared program in every byte
outside the name of its library folder (tube.same_program, over pipeline/acquisition/recorder_identity.py). Made-up files; no model, no card."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from pipeline.acquisition import recorder_identity
from pipeline.weight_edit import tube

sha = lambda data: hashlib.sha256(data).hexdigest()


class TheRecorderAPassIsReadWith(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.installed = Path(self.folder.name)/'observe-stream'
        self.declared, self.moved = b'the program, built here', b'the program, moved   '
        self.installed.write_bytes(self.moved)
        self.masked = {self.moved: 'one', self.declared: 'one', b'another program': 'two'}
        patch = mock.patch.object(recorder_identity, 'without_library_folder', lambda path: self.masked[Path(path).read_bytes()])
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.folder.cleanup)

    def record(self, **told):
        Path(str(self.installed) + '.identity.json').write_text(json.dumps(dict(dict(sha256=sha(self.declared), sha256_without_library_folder='one'), **told)))

    def test_a_copy_that_differs_only_in_its_library_folder_is_the_declared_program(self):
        self.record()
        self.assertTrue(tube.same_program(self.installed, sha(self.declared)))

    def test_another_program_is_not(self):
        self.record()
        self.installed.write_bytes(b'another program')
        self.assertFalse(tube.same_program(self.installed, sha(self.declared)))

    def test_a_record_of_another_binary_than_the_declared_one_is_no_identity(self):
        self.record(sha256=sha(b'some other build'))
        self.assertFalse(tube.same_program(self.installed, sha(self.declared)))

    def test_no_record_a_broken_record_or_a_file_that_cannot_be_read_exactly_is_no_identity(self):
        self.assertFalse(tube.same_program(self.installed, sha(self.declared)))   # no record beside the recorder
        Path(str(self.installed) + '.identity.json').write_text('{')
        self.assertFalse(tube.same_program(self.installed, sha(self.declared)))
        self.record()
        with mock.patch.object(recorder_identity, 'without_library_folder', side_effect=recorder_identity.NotRead('no DT_RUNPATH')):
            self.assertFalse(tube.same_program(self.installed, sha(self.declared)))

    def test_the_recorder_here_is_still_the_declared_one_byte_for_byte(self):
        installed = tube.ROOT/'code/signal-trace/recorder/observe-stream'
        told = json.loads(Path(str(installed) + '.identity.json').read_text())
        self.assertEqual(tube.digest(installed), told['sha256'])


if __name__ == '__main__':
    unittest.main()
