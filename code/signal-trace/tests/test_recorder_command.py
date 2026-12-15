"""The recorder a pass runs, by its retention: no model, no card, no pass."""
import unittest
from pathlib import Path

from pipeline.acquisition.run_a_observation import RECORDERS, command_of


class TheRecorderAPassRuns(unittest.TestCase):
    def test_every_retention_takes_the_recorder_it_always_took(self):
        model, inputs, output = Path('/m.gguf'), Path('/cases.json'), Path('/out')
        self.assertEqual(command_of(model, inputs, output, 'capture', 'selected')[0], RECORDERS/'observe-selected')
        self.assertEqual(command_of(model, inputs, output, 'plain', 'none')[0], RECORDERS/'observe-stream')
        observer, command = command_of(model, inputs, output, 'capture', 'projection')
        self.assertEqual(observer, RECORDERS/'observe-stream')
        self.assertEqual(command[0], str(RECORDERS/'observe-stream'))
        self.assertEqual(command[-3:], ['capture', 'projection', 'stream'])

    def test_a_stream_is_a_capture_and_no_retention_is_plain_inference(self):
        model, inputs, output = Path('/m.gguf'), Path('/cases.json'), Path('/out')
        with self.assertRaisesRegex(ValueError, 'explicit capture mode'):
            command_of(model, inputs, output, 'plain', 'projection')
        with self.assertRaisesRegex(ValueError, 'plain inference'):
            command_of(model, inputs, output, 'capture', 'none')

    def test_another_installed_stream_recorder_is_taken_by_name(self):
        # Until 8:03 PM CT November 15, 2026 this test held that no other recorder could be named: the late-start recorder had left the
        # tree at 5:42 PM CT. It is back as commit 69b7d13f holds it, and so is the name a caller gives (test_late_start.py holds the rest).
        observer, _ = command_of(Path('/m.gguf'), Path('/cases.json'), Path('/out'), 'capture', 'projection', 'observe-stream-late')
        self.assertEqual(observer, RECORDERS/'observe-stream-late')
        with self.assertRaisesRegex(ValueError, 'stream retention only'):
            command_of(Path('/m.gguf'), Path('/cases.json'), Path('/out'), 'capture', 'projection', 'observe')


if __name__ == '__main__':
    unittest.main()
