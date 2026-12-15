import tempfile
import unittest

from pathlib import Path

from pipeline.acquisition.run_a_observation import beside, execution_record, read_through


class ObservationRecordTests(unittest.TestCase):
    def test_actual_execution_fields_can_also_exist_in_declaration(self):
        declaration = {'hypothesis': 'recurring trace', 'retention': 'projection',
                       'status': 'declared', 'parameters': {'original_count': 45}}
        record = execution_record(declaration, status='complete', retention='projection',
                                  gpu=0, cases=['block-base'])
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(record['retention'], 'projection')
        self.assertEqual(record['parameters'], {'original_count': 45})
        self.assertEqual(record['hypothesis'], 'recurring trace')
        self.assertEqual(declaration['status'], 'declared')

    def test_two_passes_named_after_a_tensor_get_their_own_files(self):
        ordinary = Path('raw/sweep-blk.0.attn_output.weight-ordinary')
        late = Path('raw/sweep-blk.0.attn_output.weight-late')
        self.assertNotEqual(beside(ordinary, '.stdout.jsonl'), beside(late, '.stdout.jsonl'))
        self.assertEqual(beside(ordinary, '.stderr.log'), Path('raw/sweep-blk.0.attn_output.weight-ordinary.stderr.log'))

    def test_a_name_without_a_dot_keeps_the_file_it_always_had(self):
        output = Path('runs/a-run/own/raw')
        self.assertEqual(beside(output, '.stdout.jsonl'), output.with_suffix('.stdout.jsonl'))
        self.assertEqual(beside(output, '.stderr.log'), output.with_suffix('.stderr.log'))

    def test_a_file_is_read_through_whole_at_any_block_and_changes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / 'model.gguf'
            model.write_bytes(b'w' * 1000)
            was = (model.stat().st_ino, model.stat().st_size, model.stat().st_mtime_ns)
            told = {}
            self.assertEqual(read_through(model, told, block=64), 1000)       # 15 whole blocks and a part of one
            self.assertEqual(read_through(model, block=4096), 1000)           # one block larger than the file
            self.assertEqual(told['bytes'], 1000)
            self.assertGreaterEqual(told['seconds'], 0)
            self.assertEqual((model.stat().st_ino, model.stat().st_size, model.stat().st_mtime_ns), was)   # the identity a pass holds its model to
            self.assertEqual(model.read_bytes(), b'w' * 1000)

    def test_a_file_that_is_not_there_is_left_to_the_recorder_to_report(self):
        told = {}
        self.assertEqual(read_through(Path('/no/such/model.gguf'), told), 0)
        self.assertEqual(told['bytes'], 0)


if __name__ == '__main__':
    unittest.main()
