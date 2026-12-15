"""A state kept as its changed tensors and made whole again, on a made-up file: three BF16 tensors among other bytes. No model, no card."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.weight_edit import gap_state, state_tensors
from pipeline.weight_edit.a2 import to_bf16

SHAPES = {'blk.0.attn_output.weight': (6, 4), 'blk.0.ffn_down.weight': (10, 4), 'blk.1.ffn_down.weight': (10, 4)}


def held_by_bf16(values):
    return (to_bf16(np.ascontiguousarray(values, dtype='<f4').ravel()).astype('<u4') << 16).view('<f4').reshape(values.shape)


class AStateKeptAsItsTensors(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        made = np.random.default_rng(3)
        parts, self.bindings, at = [made.bytes(37)], {}, 37
        for name, shape in SHAPES.items():
            raw = to_bf16(held_by_bf16(made.standard_normal(shape).astype('f4')).ravel(order='F')).tobytes()
            self.bindings[name] = dict(name=name, native_type='bf16', shape=[*shape, 1, 1], offset_bytes=at, bytes=len(raw))
            parts += [raw, made.bytes(11)]
            at += len(raw) + 11
        self.original = self.root/'original.bin'
        self.original.write_bytes(b''.join(parts))
        self.sha256 = hashlib.sha256(self.original.read_bytes()).hexdigest()
        self.other = lambda name, seed: held_by_bf16(np.random.default_rng(seed).standard_normal(SHAPES[name]).astype('f4'))

    def tearDown(self):
        self.folder.cleanup()

    def state(self, name, writes, start=None):
        working = gap_state.Working.make(self.root/name, self.original, self.sha256, self.bindings, start=start)
        for tensor, seed in writes.items():
            working.put(tensor, self.other(tensor, seed))
        return working

    def test_a_kept_state_is_made_again_byte_for_byte(self):
        working = self.state('one.bin', {'blk.0.ffn_down.weight': 5, 'blk.1.ffn_down.weight': 6})
        record = state_tensors.keep(working.file, self.original, self.bindings, self.root/'kept')
        self.assertEqual(record['bytes'], sum(self.bindings[name]['bytes'] for name in record['tensors']))
        self.assertEqual(sorted(record['tensors']), ['blk.0.ffn_down.weight', 'blk.1.ffn_down.weight'])
        whole = working.file.read_bytes()
        working.file.unlink()
        gap_state.Working.beside(working.file).unlink()
        kept = state_tensors.restore(self.root/'kept', self.original, self.bindings, self.root/'again.bin')
        self.assertEqual((self.root/'again.bin').read_bytes(), whole)
        self.assertEqual(kept['model_sha256'], record['model_sha256'])
        self.assertEqual(kept['identity'], record['identity'])
        taken = gap_state.Working.taken_up(self.root/'again.bin', self.original, self.bindings)
        self.assertTrue(np.array_equal(taken.held('blk.0.ffn_down.weight'), self.other('blk.0.ffn_down.weight', 5)))

    def test_the_makers_own_record_is_taken_and_gives_the_same_kept_state(self):
        working = self.state('one.bin', {'blk.0.attn_output.weight': 4})
        read_here = state_tensors.keep(working.file, self.original, self.bindings, self.root/'read-here')
        given = state_tensors.keep(working.file, self.original, self.bindings, self.root/'given', kept=working.kept())
        self.assertEqual(read_here, given)
        self.assertEqual((self.root/'read-here/tensors.bin').read_bytes(), (self.root/'given/tensors.bin').read_bytes())

    def test_a_state_made_from_another_state_is_whole_without_its_starts_file(self):
        first = self.state('one.bin', {'blk.0.ffn_down.weight': 5})
        second = self.state('two.bin', {'blk.1.ffn_down.weight': 6}, start=dict(file=str(first.file), kept=first.kept()))
        whole = second.file.read_bytes()
        record = state_tensors.keep(second.file, self.original, self.bindings, self.root/'kept')
        self.assertEqual(sorted(record['tensors']), ['blk.0.ffn_down.weight', 'blk.1.ffn_down.weight'])
        for working in (first, second):
            working.file.unlink()
            gap_state.Working.beside(working.file).unlink()
        state_tensors.restore(self.root/'kept', self.original, self.bindings, self.root/'again.bin')
        self.assertEqual((self.root/'again.bin').read_bytes(), whole)

    def test_the_originals_own_state_keeps_no_bytes_and_is_the_original_again(self):
        working = self.state('one.bin', {})
        record = state_tensors.keep(working.file, self.original, self.bindings, self.root/'kept')
        self.assertEqual((record['bytes'], record['tensors'], record['model_sha256']), (0, {}, self.sha256))
        state_tensors.restore(self.root/'kept', self.original, self.bindings, self.root/'again.bin')
        self.assertEqual((self.root/'again.bin').read_bytes(), self.original.read_bytes())

    def test_a_folder_is_written_once_and_a_file_is_made_once(self):
        working = self.state('one.bin', {'blk.0.ffn_down.weight': 5})
        state_tensors.keep(working.file, self.original, self.bindings, self.root/'kept')
        with self.assertRaises(FileExistsError):
            state_tensors.keep(working.file, self.original, self.bindings, self.root/'kept')
        with self.assertRaisesRegex(ValueError, 'made once'):
            state_tensors.restore(self.root/'kept', self.original, self.bindings, working.file)

    def test_a_record_of_another_state_is_refused_and_leaves_no_folder(self):
        one = self.state('one.bin', {'blk.0.ffn_down.weight': 5})
        two = self.state('two.bin', {'blk.0.ffn_down.weight': 9})
        with self.assertRaisesRegex(ValueError, 'does not hold'):
            state_tensors.keep(one.file, self.original, self.bindings, self.root/'kept', kept=two.kept())
        self.assertFalse((self.root/'kept').exists())
        unbound = dict(one.kept(), every_other_byte_is_the_originals=False)
        with self.assertRaisesRegex(ValueError, 'does not bind'):
            state_tensors.keep(one.file, self.original, self.bindings, self.root/'kept', kept=unbound)
        self.assertFalse((self.root/'kept').exists())

    def test_keeping_holds_the_file_as_it_would_be_made_again_to_the_states_sha256(self):
        working = self.state('one.bin', {'blk.0.ffn_down.weight': 5, 'blk.0.attn_output.weight': 4})
        record = state_tensors.keep(working.file, self.original, self.bindings, self.root/'kept')
        self.assertEqual(state_tensors.made_again(self.root/'kept', record, self.original, self.bindings),
                         hashlib.sha256(working.file.read_bytes()).hexdigest())
        other = self.root/'other.bin'                                        # the same tensors, one other byte elsewhere
        raw = bytearray(self.original.read_bytes())
        raw[5] ^= 1
        other.write_bytes(bytes(raw))
        with self.assertRaisesRegex(ValueError, 'would not be the state'):
            state_tensors.keep(working.file, other, self.bindings, self.root/'from-another', kept=working.kept())
        self.assertFalse((self.root/'from-another').exists())

    def test_kept_bytes_that_changed_are_refused_and_no_file_is_left(self):
        working = self.state('one.bin', {'blk.0.ffn_down.weight': 5})
        state_tensors.keep(working.file, self.original, self.bindings, self.root/'kept')
        raw = bytearray((self.root/'kept/tensors.bin').read_bytes())
        raw[3] ^= 1
        (self.root/'kept/tensors.bin').write_bytes(bytes(raw))
        with self.assertRaisesRegex(ValueError, 'not the ones their record binds'):
            state_tensors.restore(self.root/'kept', self.original, self.bindings, self.root/'again.bin')
        self.assertFalse((self.root/'again.bin').exists())
        record = json.loads((self.root/'kept/record.json').read_text())
        record['tensors_sha256'] = hashlib.sha256(bytes(raw)).hexdigest()   # the record made to agree with the changed bytes
        (self.root/'kept/record.json').write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            state_tensors.restore(self.root/'kept', self.original, self.bindings, self.root/'again.bin')
        self.assertFalse((self.root/'again.bin').exists())
        self.assertFalse(gap_state.Working.beside(self.root/'again.bin').exists())

    def test_another_original_is_refused(self):
        working = self.state('one.bin', {'blk.0.ffn_down.weight': 5})
        state_tensors.keep(working.file, self.original, self.bindings, self.root/'kept')
        other = self.root/'other.bin'
        other.write_bytes(self.original.read_bytes()[:-1] + b'\x00')
        with self.assertRaisesRegex(ValueError, 'not the file the state was made from'):
            state_tensors.restore(self.root/'kept', other, self.bindings, self.root/'again.bin')


if __name__ == '__main__':
    unittest.main()
