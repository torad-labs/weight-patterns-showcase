import json
import tempfile
import unittest
from pathlib import Path

from pipeline.acquisition import late_start
from pipeline.acquisition.run_a_observation import RECORDERS, command_of


def answer(folder, name, values=b'\x00\x01\x02\x03', records='{"label":"kqv_out-3"}\n', late=None, steps=(1, 2)):
    """One answer of a pass as the recorder leaves it: the two stream files and the result."""
    (folder/name).mkdir(parents=True)
    (folder/name/'stream.f32').write_bytes(values)
    (folder/name/'stream.jsonl').write_text(records)
    result = dict(id=name, steps=list(steps))
    if late is not None:
        result['late_start'] = dict(started_late=late, seeds=[dict(label='attn_out-2', used=True, compared_in_the_whole_compute=1, written=late)])
    (folder/name/'result.json').write_text(json.dumps(result))


class KindsOfStep(unittest.TestCase):
    def test_the_two_neighbours_of_the_path_order(self):
        self.assertEqual(late_start.kinds('blk.3.attn_output.weight', 'blk.3.ffn_down.weight'), [late_start.KINDS[0]])
        self.assertEqual(late_start.kinds('blk.3.ffn_down.weight', 'blk.4.attn_output.weight'), [late_start.KINDS[1]])

    def test_from_the_first_layer_that_shares_a_cache_the_handed_on_states_are_a_kind_too(self):
        self.assertEqual(late_start.kinds('blk.14.attn_output.weight', 'blk.14.ffn_down.weight'), [late_start.KINDS[0]])
        self.assertEqual(late_start.kinds('blk.14.ffn_down.weight', 'blk.15.attn_output.weight'), [late_start.KINDS[1], late_start.KINDS[2]])
        self.assertEqual(late_start.kinds('blk.15.attn_output.weight', 'blk.15.ffn_down.weight'), [late_start.KINDS[0], late_start.KINDS[2]])

    def test_a_pair_that_is_no_step_of_the_path_order_is_refused(self):
        for written, requested in (('blk.3.attn_output.weight', 'blk.4.attn_output.weight'), ('blk.3.ffn_down.weight', 'blk.3.attn_output.weight'),
                                   ('blk.3.ffn_down.weight', 'blk.5.attn_output.weight'), ('blk.3.attn_output.weight', 'blk.3.attn_output.weight'),
                                   ('blk.3.attn_output.weight', 'blk.4.ffn_down.weight')):
            with self.assertRaises(ValueError):
                late_start.kinds(written, requested)
        with self.assertRaises(ValueError):
            late_start.kinds('blk.3.attn_q.weight', 'blk.3.ffn_down.weight')


class TheComparison(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_the_same_bytes_and_a_result_apart_only_by_the_late_record_hold(self):
        for name in ('a', 'b'):
            answer(self.root/'ordinary', name)
            answer(self.root/'late', name, late=5)
        compared = late_start.same(self.root/'ordinary', self.root/'late', ['a', 'b'])
        self.assertTrue(late_start.held_by(compared))
        self.assertEqual([each['seeds'][0]['label'] for each in compared], ['attn_out-2', 'attn_out-2'])

    def test_one_byte_apart_in_one_answer_does_not_hold_and_says_where(self):
        answer(self.root/'ordinary', 'a')
        answer(self.root/'late', 'a', late=5)
        answer(self.root/'ordinary', 'b')
        answer(self.root/'late', 'b', values=b'\x00\x01\x02\x04', late=5)
        compared = late_start.same(self.root/'ordinary', self.root/'late', ['a', 'b'])
        self.assertFalse(late_start.held_by(compared))
        self.assertEqual([(each['id'], each['stream_f32']) for each in compared], [('a', True), ('b', False)])

    def test_another_record_or_another_result_does_not_hold(self):
        answer(self.root/'ordinary', 'a')
        answer(self.root/'late', 'a', records='{"label":"kqv_out-4"}\n', late=5)
        answer(self.root/'ordinary', 'b')
        answer(self.root/'late', 'b', late=5, steps=(1, 3))
        compared = late_start.same(self.root/'ordinary', self.root/'late', ['a', 'b'])
        self.assertEqual([(each['stream_jsonl'], each['result']) for each in compared], [(False, True), (True, False)])
        self.assertFalse(late_start.held_by(compared))

    def test_a_pass_that_never_started_late_shows_nothing(self):
        answer(self.root/'ordinary', 'a')
        answer(self.root/'late', 'a')            # the same bytes, and no late record at all: the ordinary pass twice
        answer(self.root/'ordinary', 'b')
        answer(self.root/'late', 'b', late=0)   # a late case whose every compute ran whole
        self.assertFalse(late_start.held_by(late_start.same(self.root/'ordinary', self.root/'late', ['a'])))
        self.assertFalse(late_start.held_by(late_start.same(self.root/'ordinary', self.root/'late', ['b'])))
        self.assertFalse(late_start.held_by([]))


class TheSweepsRecord(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name)/'late-start'/'held.json'
        self.scope = dict(ordinary='0b4e', late='13cc', card='RTX 5080', libraries='06ff')
        self.good = [dict(id='a', stream_f32=True, stream_jsonl=True, result=True, started_late=True, bytes=4, seeds=[])]
        self.bad = [dict(id='a', stream_f32=False, stream_jsonl=True, result=True, started_late=True, bytes=4, seeds=[])]

    def tearDown(self):
        self.folder.cleanup()

    def test_a_kind_not_compared_takes_the_ordinary_pass(self):
        held = late_start.Held(self.path, self.scope)
        step = late_start.kinds('blk.3.attn_output.weight', 'blk.3.ffn_down.weight')
        self.assertFalse(held.may(step))
        self.assertEqual(held.open(step), step)

    def test_a_kind_that_held_lets_the_late_pass_supply_its_steps_and_is_read_back_from_the_file(self):
        held = late_start.Held(self.path, self.scope)
        step = late_start.kinds('blk.0.attn_output.weight', 'blk.0.ffn_down.weight')
        self.assertTrue(held.note(step, 'blk.0.attn_output.weight', 'blk.0.ffn_down.weight', self.good, state_after='s1'))
        again = late_start.Held(self.path, self.scope)
        self.assertTrue(again.may(late_start.kinds('blk.7.attn_output.weight', 'blk.7.ffn_down.weight')))
        self.assertFalse(again.may(late_start.kinds('blk.7.ffn_down.weight', 'blk.8.attn_output.weight')))
        self.assertEqual(again.record['kinds'][late_start.KINDS[0]]['state_after'], 's1')

    def test_a_step_of_two_kinds_is_noted_under_the_one_not_compared_before(self):
        held = late_start.Held(self.path, self.scope)
        held.note([late_start.KINDS[1]], 'blk.0.ffn_down.weight', 'blk.1.attn_output.weight', self.good)
        step = late_start.kinds('blk.14.ffn_down.weight', 'blk.15.attn_output.weight')
        self.assertFalse(held.may(step))
        self.assertEqual(held.open(step), [late_start.KINDS[2]])
        held.note(step, 'blk.14.ffn_down.weight', 'blk.15.attn_output.weight', self.good)
        self.assertTrue(held.may(step))
        self.assertEqual(held.record['kinds'][late_start.KINDS[1]]['requested'], 'blk.1.attn_output.weight')
        self.assertEqual(held.record['kinds'][late_start.KINDS[2]]['requested'], 'blk.15.attn_output.weight')

    def test_a_kind_that_did_not_hold_stays_as_found_and_is_not_compared_again(self):
        held = late_start.Held(self.path, self.scope)
        step = late_start.kinds('blk.0.attn_output.weight', 'blk.0.ffn_down.weight')
        self.assertFalse(held.note(step, 'blk.0.attn_output.weight', 'blk.0.ffn_down.weight', self.bad))
        again = late_start.Held(self.path, self.scope)
        self.assertFalse(again.may(step))
        self.assertEqual(again.open(step), [])
        with self.assertRaises(ValueError):
            again.note(step, 'blk.1.attn_output.weight', 'blk.1.ffn_down.weight', self.good)
        self.assertFalse(again.record['kinds'][late_start.KINDS[0]]['answers'][0]['stream_f32'])

    def test_a_record_made_under_another_scope_is_refused(self):
        late_start.Held(self.path, self.scope).note([late_start.KINDS[0]], 'blk.0.attn_output.weight', 'blk.0.ffn_down.weight', self.good)
        with self.assertRaises(ValueError):
            late_start.Held(self.path, dict(self.scope, card='RTX 5070 Ti'))


class TheRecorderAPassRuns(unittest.TestCase):
    def test_without_a_named_program_every_retention_takes_the_one_it_always_took(self):
        model, inputs, output = Path('/m.gguf'), Path('/cases.json'), Path('/out')
        self.assertEqual(command_of(model, inputs, output, 'capture', 'selected')[0], RECORDERS/'observe-selected')
        self.assertEqual(command_of(model, inputs, output, 'plain', 'none')[0], RECORDERS/'observe-stream')
        observer, command = command_of(model, inputs, output, 'capture', 'projection')
        self.assertEqual(observer, RECORDERS/'observe-stream')
        self.assertEqual(command[0], str(RECORDERS/'observe-stream'))
        self.assertEqual(command[-3:], ['capture', 'projection', 'stream'])

    def test_the_late_recorder_is_taken_only_by_name_and_only_for_a_stream(self):
        model, inputs, output = Path('/m.gguf'), Path('/cases.json'), Path('/out')
        observer, command = command_of(model, inputs, output, 'capture', 'projection', 'observe-stream-late')
        self.assertEqual(observer, RECORDERS/'observe-stream-late')
        self.assertEqual(command[0], str(RECORDERS/'observe-stream-late'))
        for retention, mode in (('selected', 'capture'), ('none', 'plain')):
            with self.assertRaises(ValueError):
                command_of(model, inputs, output, mode, retention, 'observe-stream-late')
        with self.assertRaises(ValueError):
            command_of(model, inputs, output, 'capture', 'projection', 'observe')


if __name__ == '__main__':
    unittest.main()
