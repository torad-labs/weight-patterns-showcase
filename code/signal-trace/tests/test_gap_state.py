"""A sweep's model state on a made-up file: three BF16 tensors among other bytes. No model, no card."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.weight_edit import gap_state
from pipeline.weight_edit.a2 import to_bf16

SHAPES = {'blk.0.attn_output.weight': (6, 4), 'blk.0.ffn_down.weight': (10, 4), 'blk.1.ffn_down.weight': (10, 4)}


def held_by_bf16(values):
    """Float32 values the BF16 holds: each rounded as the file would round it."""
    return (to_bf16(np.ascontiguousarray(values, dtype='<f4').ravel()).astype('<u4') << 16).view('<f4').reshape(values.shape)


class Made:
    """A made-up original and its tensors' places, for the cases below."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        made = np.random.default_rng(3)
        self.matrices = {name: held_by_bf16(made.standard_normal(shape).astype('f4')) for name, shape in SHAPES.items()}
        parts, self.bindings, at = [made.bytes(37)], {}, 37
        for name, matrix in self.matrices.items():
            raw = to_bf16(matrix.ravel(order='F')).tobytes()
            self.bindings[name] = dict(name=name, native_type='bf16', shape=[*matrix.shape, 1, 1], offset_bytes=at, bytes=len(raw))
            parts += [raw, made.bytes(11)]
            at += len(raw) + 11
        self.original = self.root/'original.bin'
        self.original.write_bytes(b''.join(parts))
        self.sha256 = hashlib.sha256(self.original.read_bytes()).hexdigest()
        self.other = lambda name, seed: held_by_bf16(np.random.default_rng(seed).standard_normal(SHAPES[name]).astype('f4'))

    def tearDown(self):
        self.folder.cleanup()

    def working(self, name='working.bin', start=None):
        return gap_state.Working.make(self.root/name, self.original, self.sha256, self.bindings, start=start)


class AStateNamedByWhatItHolds(Made, unittest.TestCase):
    def test_a_copy_of_the_original_has_the_originals_name_and_reads_its_matrices(self):
        working = self.working()
        self.assertEqual(working.identity(), gap_state.identity(self.sha256, {}))
        for name, matrix in self.matrices.items():
            self.assertTrue(np.array_equal(working.held(name), matrix))
        kept = working.kept()
        self.assertEqual(kept['model_sha256'], self.sha256)
        self.assertNotEqual(kept['identity']['sha256'], self.sha256)   # a state's name is never a file's sha256

    def test_two_orders_of_the_same_writes_are_one_state_and_one_file(self):
        first, second = self.working('one.bin'), self.working('two.bin')
        a, b = self.other('blk.0.ffn_down.weight', 5), self.other('blk.1.ffn_down.weight', 6)
        first.put('blk.0.ffn_down.weight', a)
        after = first.put('blk.1.ffn_down.weight', b)
        second.put('blk.1.ffn_down.weight', self.other('blk.1.ffn_down.weight', 7))   # a write that a later one replaces
        second.put('blk.1.ffn_down.weight', b)
        self.assertEqual(second.put('blk.0.ffn_down.weight', a), after)
        self.assertEqual(after['tensors'], ['blk.0.ffn_down.weight', 'blk.1.ffn_down.weight'])
        self.assertEqual(first.kept()['model_sha256'], second.kept()['model_sha256'])
        self.assertTrue(np.array_equal(first.held('blk.0.ffn_down.weight'), a))
        self.assertTrue(np.array_equal(first.held('blk.0.attn_output.weight'), self.matrices['blk.0.attn_output.weight']))

    def test_a_tensor_written_back_to_the_originals_bytes_leaves_the_name(self):
        working = self.working()
        name = 'blk.0.attn_output.weight'
        changed = working.put(name, self.other(name, 8))
        self.assertEqual(changed['tensors'], [name])
        self.assertEqual(working.put(name, self.matrices[name]), gap_state.identity(self.sha256, {}))
        self.assertEqual(working.kept()['model_sha256'], self.sha256)

    def test_different_bytes_are_different_states(self):
        one, two = self.working('one.bin'), self.working('two.bin')
        name = 'blk.0.ffn_down.weight'
        self.assertNotEqual(one.put(name, self.other(name, 9))['sha256'], two.put(name, self.other(name, 10))['sha256'])

    def test_a_matrix_the_file_cannot_hold_or_of_another_shape_is_refused_and_nothing_moves(self):
        working = self.working()
        name = 'blk.0.ffn_down.weight'
        finer = self.matrices[name].copy()
        finer[0, 0] = np.float32(1.0) + np.finfo('f4').eps   # a float32 the BF16 does not hold
        for given in (finer, self.matrices['blk.0.attn_output.weight']):
            with self.assertRaises(ValueError):
                working.put(name, given)
        self.assertEqual(working.kept()['model_sha256'], self.sha256)

    def test_taken_up_it_is_held_to_its_manifest(self):
        working = self.working()
        name = 'blk.1.ffn_down.weight'
        after = working.put(name, self.other(name, 11))
        again = gap_state.Working.taken_up(working.file, self.original, self.bindings)
        self.assertEqual(again.identity(), after)
        raw = bytearray(working.file.read_bytes())
        for at, why in ((self.bindings[name]['offset_bytes'] + 3, 'a changed tensor'), (5, 'a byte outside every tensor'),
                        (self.bindings['blk.0.attn_output.weight']['offset_bytes'], 'a tensor the manifest does not name')):
            spoiled = bytearray(raw)
            spoiled[at] ^= 0x40
            working.file.write_bytes(spoiled)
            with self.assertRaises(ValueError, msg=why):
                gap_state.Working.taken_up(working.file, self.original, self.bindings)
        working.file.write_bytes(raw)
        gap_state.Working.taken_up(working.file, self.original, self.bindings)

    def test_a_write_that_was_cut_is_refused(self):
        working = self.working()
        beside = gap_state.Working.beside(working.file)
        manifest = json.loads(beside.read_text())
        manifest['writing'] = 'blk.0.ffn_down.weight'   # what the manifest says from before the first byte moves until the read-back
        beside.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            gap_state.Working.taken_up(working.file, self.original, self.bindings)

    def test_the_original_is_only_read(self):
        with self.assertRaises(ValueError):
            gap_state.Working.make(self.original, self.original, self.sha256, self.bindings)
        with self.assertRaises(ValueError):
            gap_state.Working.make(self.root/'other.bin', self.original, 'f' * 64, self.bindings)
        self.working()
        with self.assertRaises(ValueError):
            self.working()
        self.assertEqual(hashlib.sha256(self.original.read_bytes()).hexdigest(), self.sha256)

    def test_a_whole_copy_stopped_before_its_manifest_is_taken_and_any_other_file_of_that_name_refused(self):
        file = self.root/'working.bin'
        file.write_bytes(self.original.read_bytes())   # the copy had taken the file's name, and the process ended there
        working = gap_state.Working.make(file, self.original, self.sha256, self.bindings)
        self.assertEqual(working.identity(), gap_state.identity(self.sha256, {}))
        other, raw = self.root/'other.bin', bytearray(self.original.read_bytes())
        raw[-1] ^= 1
        other.write_bytes(raw)
        with self.assertRaises(ValueError):
            gap_state.Working.make(other, self.original, self.sha256, self.bindings)
        self.assertFalse(gap_state.Working.beside(other).exists())
        self.assertEqual(other.read_bytes(), bytes(raw))   # refused, and left as it was found

    def test_a_copy_that_was_cut_never_had_the_working_files_name(self):
        file = self.root/'working.bin'
        Path(str(file) + '.copying').write_bytes(b'half a copy')
        working = gap_state.Working.make(file, self.original, self.sha256, self.bindings)
        self.assertEqual(working.kept()['model_sha256'], self.sha256)
        self.assertFalse(Path(str(file) + '.copying').exists())

    def test_a_cut_write_is_undone_with_the_originals_bytes(self):
        working = self.working()
        stays, cut = 'blk.1.ffn_down.weight', 'blk.0.ffn_down.weight'
        before = working.put(stays, self.other(stays, 12))
        beside = gap_state.Working.beside(working.file)
        manifest = json.loads(beside.read_text())
        manifest['writing'] = cut
        beside.write_text(json.dumps(manifest))
        raw, at = bytearray(working.file.read_bytes()), self.bindings[cut]['offset_bytes']
        raw[at:at + 8] = bytes(each ^ 0x55 for each in raw[at:at + 8])   # half a write
        working.file.write_bytes(raw)
        mended = gap_state.Working.mended(working.file, self.original, self.bindings)
        self.assertEqual(mended.identity(), before)
        self.assertTrue(np.array_equal(mended.held(cut), self.matrices[cut]))
        self.assertTrue(np.array_equal(mended.first(stays), self.matrices[stays]))
        self.assertTrue(np.array_equal(mended.held(stays), self.other(stays, 12)))
        self.assertEqual(gap_state.Working.mended(working.file, self.original, self.bindings).identity(), before)   # nothing cut: taken up as it is


class AStateBegunFromAStateReached(Made, unittest.TestCase):
    """A second pass of a correction: its working file is a copy of the state the first pass reached, not of the original."""
    MOVED, LEFT = ('blk.0.ffn_down.weight', 'blk.1.ffn_down.weight'), 'blk.0.attn_output.weight'

    def reached(self):
        first = self.working('first.bin')
        for seed, name in enumerate(self.MOVED, 20):
            first.put(name, self.other(name, seed))
        return first, dict(file=first.file, kept=json.loads(json.dumps(first.kept())))   # the record as another process reads it from a file

    def cut(self, working, name):
        """What a stopped write leaves: the manifest names the tensor, and the tensor holds half of something."""
        beside = gap_state.Working.beside(working.file)
        manifest = json.loads(beside.read_text())
        manifest['writing'] = name
        beside.write_text(json.dumps(manifest))
        raw, at = bytearray(working.file.read_bytes()), self.bindings[name]['offset_bytes']
        raw[at:at + 8] = bytes(each ^ 0x55 for each in raw[at:at + 8])
        working.file.write_bytes(raw)

    def test_it_begins_as_the_state_reached_and_is_still_named_from_the_original(self):
        first, start = self.reached()
        second = self.working('second.bin', start)
        self.assertEqual(second.identity(), first.identity())
        self.assertEqual(second.started(), first.identity())
        self.assertEqual(first.started(), gap_state.identity(self.sha256, {}))
        self.assertEqual(second.kept(), first.kept())
        for seed, name in enumerate(self.MOVED, 20):
            self.assertTrue(np.array_equal(second.held(name), self.other(name, seed)))
            self.assertTrue(np.array_equal(second.begun(name), self.other(name, seed)))
            self.assertTrue(np.array_equal(second.first(name), self.matrices[name]))
        self.assertTrue(np.array_equal(second.begun(self.LEFT), self.matrices[self.LEFT]))
        self.assertTrue(np.array_equal(first.begun(self.MOVED[0]), self.matrices[self.MOVED[0]]))   # made from the original: it began as the original

    def test_its_writes_are_named_with_the_starts_and_the_start_is_not_touched(self):
        first, start = self.reached()
        before = first.file.read_bytes()
        second = self.working('second.bin', start)
        after = second.put(self.LEFT, self.other(self.LEFT, 30))
        self.assertEqual(after['tensors'], sorted([self.LEFT, *self.MOVED]))
        again = second.put(self.MOVED[0], self.other(self.MOVED[0], 31))
        self.assertEqual(again['tensors'], after['tensors'])
        self.assertNotEqual(again['sha256'], after['sha256'])
        back = second.put(self.MOVED[1], self.matrices[self.MOVED[1]])   # a tensor the start had moved, written back to the original's bytes
        self.assertEqual(back['tensors'], sorted([self.LEFT, self.MOVED[0]]))
        self.assertEqual(first.file.read_bytes(), before)
        self.assertEqual(second.started(), first.identity())
        taken = gap_state.Working.taken_up(second.file, self.original, self.bindings)
        self.assertEqual((taken.identity(), taken.started()), (back, first.identity()))
        self.assertTrue(np.array_equal(taken.begun(self.MOVED[1]), self.other(self.MOVED[1], 21)))
        self.assertEqual([taken.moved(name) for name in (self.LEFT, *self.MOVED)], [True, True, True])
        untouched = self.working('third.bin', start)
        self.assertEqual([untouched.moved(name) for name in (self.LEFT, *self.MOVED)], [False, False, False])   # the start's own changes are not this file's moves

    def test_a_cut_write_is_undone_with_the_bytes_the_pass_began_with(self):
        first, start = self.reached()
        for name, began in ((self.MOVED[0], self.other(self.MOVED[0], 20)), (self.LEFT, self.matrices[self.LEFT])):
            second = self.working(f'second-{name}.bin', start)
            other = self.MOVED[1]
            before = second.put(other, self.other(other, 32))   # a write that was whole, before the one that was cut
            self.cut(second, name)
            with self.assertRaises(ValueError):
                gap_state.Working.taken_up(second.file, self.original, self.bindings)
            mended = gap_state.Working.mended(second.file, self.original, self.bindings)
            self.assertEqual(mended.identity(), before, name)
            self.assertTrue(np.array_equal(mended.held(name), began), name)
            self.assertTrue(np.array_equal(mended.held(other), self.other(other, 32)))
            self.assertEqual(mended.started(), first.identity())

    def test_a_tensor_written_whole_and_then_cut_goes_back_to_the_start_not_to_the_original(self):
        first, start = self.reached()
        second, name = self.working('second.bin', start), self.MOVED[0]
        second.put(name, self.other(name, 33))
        self.cut(second, name)
        mended = gap_state.Working.mended(second.file, self.original, self.bindings)
        self.assertEqual(mended.identity(), first.identity())
        self.assertTrue(np.array_equal(mended.held(name), self.other(name, 20)))

    def test_a_start_that_is_not_what_its_record_binds_is_refused(self):
        first, start = self.reached()
        frozen = self.root/'frozen.bin'   # the state as a file with no manifest beside it, as a kept model lies
        frozen.write_bytes(first.file.read_bytes())
        with self.assertRaises(ValueError):   # the start is only read
            gap_state.Working.make(frozen, self.original, self.sha256, self.bindings, start=dict(start, file=frozen))
        self.assertEqual(frozen.read_bytes(), first.file.read_bytes())
        self.assertEqual(self.working('from-frozen.bin', dict(start, file=frozen)).identity(), first.identity())
        other = dict(start, kept=dict(start['kept'], identity=gap_state.identity('e' * 64, start['kept']['changed'])))
        unbound = dict(start, kept={key: value for key, value in start['kept'].items() if key != 'every_other_byte_is_the_originals'})
        renamed = dict(start, kept=dict(start['kept'], changed={'blk.9.ffn_down.weight': start['kept']['changed'][self.MOVED[0]]}))
        renamed['kept']['identity'] = gap_state.identity(self.sha256, renamed['kept']['changed'])
        reshaped = json.loads(json.dumps(dict(start, file=str(first.file))))
        reshaped['kept']['changed'][self.MOVED[0]]['bytes'] += 2
        reshaped['kept']['identity'] = gap_state.identity(self.sha256, reshaped['kept']['changed'])
        for n, given in enumerate((other, unbound, renamed, reshaped)):
            with self.assertRaises(ValueError, msg=n):
                self.working(f'refused-{n}.bin', given)
            self.assertFalse((self.root/f'refused-{n}.bin').exists())
        raw = bytearray(first.file.read_bytes())
        raw[self.bindings[self.MOVED[1]]['offset_bytes']] ^= 0x40
        first.file.write_bytes(raw)
        with self.assertRaises(ValueError):   # the file is no longer what the record binds
            self.working('refused-file.bin', start)
        self.assertFalse((self.root/'refused-file.bin').exists())

    def test_a_start_changed_since_does_not_undo_a_cut_write(self):
        first, start = self.reached()
        second, name = self.working('second.bin', start), self.MOVED[0]
        raw = bytearray(first.file.read_bytes())
        raw[self.bindings[name]['offset_bytes'] + 2] ^= 0x40
        first.file.write_bytes(raw)
        with self.assertRaises(ValueError):
            second.begun(name)
        self.cut(second, name)
        held = second.file.read_bytes()
        with self.assertRaises(ValueError):
            gap_state.Working.mended(second.file, self.original, self.bindings)
        self.assertEqual(second.file.read_bytes(), held)   # refused before a byte moved


if __name__ == '__main__':
    unittest.main()
