"""A sweep's passes started late, on a made-up file and a made-up recorder: what the driver binds, when it takes which pass, and what
it writes down. The made-up recorder gives, for an output, bytes that depend on every matrix before it in the file and on nothing
else; started late it gives the same bytes only when every seed it is handed is what the file itself would compute. No model, no card."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.acquisition import late_start
from pipeline.weight_edit import gap_late, gap_rows, gap_state, ladder, tube
from pipeline.weight_edit.a2 import to_bf16

LAYERS = 17
NAMES = [f'blk.{layer}.{part}.weight' for layer in range(LAYERS) for part in ('attn_output', 'ffn_down')]
PROGRAM = 'observe-stream-late'
ATTENTION, FEEDFORWARD, SHARED = late_start.KINDS


def held_by_bf16(values):
    return (to_bf16(np.ascontiguousarray(values, dtype='<f4').ravel()).astype('<u4') << 16).view('<f4').reshape(values.shape)


def flipped(file):
    """One bit of a file's last byte changed where it lies, the file's size and its times kept as they were."""
    file = Path(file)
    was = file.stat()
    with file.open('r+b') as out:
        out.seek(was.st_size - 1)
        last = out.read(1)
        out.seek(was.st_size - 1)
        out.write(bytes([last[0] ^ 1]))
    os.utime(file, ns=(was.st_atime_ns, was.st_mtime_ns))
    now = file.stat()
    if (now.st_size, now.st_mtime_ns) != (was.st_size, was.st_mtime_ns):
        raise AssertionError('the file\'s size or time moved: the test would not show what it is for')


class Recorder:
    """What tube.passed is to gap_late.Late, without an engine."""

    def __init__(self, bindings):
        self.bindings, self.calls = bindings, []
        self.step = ()   # the kinds of the step the next pass is, as the test names them
        self.wrong_for, self.refuses = None, False   # a kind of step the late pass computes wrongly at, and whether the late recorder throws
        self.alters = False   # whether a seed's later bytes change while a late pass runs, its size and times kept

    def labels(self):
        return {label: gap_late.place(name) for name in NAMES for label in ladder.labels_of(*gap_rows.of_name(name))}

    def own(self, model, label, member):
        """An output as the file computes it: from the bytes of every matrix before its place."""
        at, raw = self.labels()[label], Path(model).read_bytes()
        before = b''.join(raw[b['offset_bytes']:b['offset_bytes'] + b['bytes']] for name, b in self.bindings.items() if gap_late.place(name) < at)
        seed = int.from_bytes(hashlib.sha256(before + f'{label} {member["id"]}'.encode()).digest()[:8], 'little')
        return np.random.default_rng(seed).standard_normal((member['question'] + member['steps'], 3 + at % 2)).astype('<f4')

    def __call__(self, model, run, name, wanted, members, started=None, each=None, keep=False):
        raw = Path(run)/'passes'/name
        if raw.exists():
            raise ValueError('Existing observation must be inspected, not overwritten')
        self.calls.append(dict(name=name, wanted=list(wanted), program=started[0] if started else None,
                               seeds=[seed['label'] for seed in started[1][members[0]['id']]] if started else None))
        if started and self.refuses:
            raise subprocess.CalledProcessError(1, [started[0]])
        answer, question = {label: [] for label in wanted}, {label: [] for label in wanted}
        for m in members:
            belong = True
            for seed in (started[1][m['id']] if started else []):
                given = np.fromfile(seed['vectors'], dtype='<f4').reshape(-1, seed['width'])[seed['first_row']:seed['first_row'] + m['question'] + m['steps']]
                belong = belong and np.array_equal(given, self.own(model, seed['label'], m))
            (raw/m['id']).mkdir(parents=True)
            stream = []
            for label in wanted:
                rows = self.own(model, label, m)
                if started and (not belong or self.wrong_for in self.step):   # seeds that are not the file's own, or a step this recorder gets wrong
                    rows = rows + 1
                stream.append(rows)
                if each is not None:
                    each(m, label, rows)
                question[label].append(rows[:m['question']])
                answer[label].append(rows[m['question']:])
            (raw/m['id']/'stream.f32').write_bytes(b''.join(rows.tobytes() for rows in stream))
            (raw/m['id']/'stream.jsonl').write_text(''.join(json.dumps(dict(label=label, rows=len(rows))) + '\n' for label, rows in zip(wanted, stream)))
            result = dict(id=m['id'], labels=list(wanted))
            if started:
                result['late_start'] = dict(started_late=m['steps'], seeds=[dict(label=seed['label'], used=True, compared_in_the_whole_compute=True, written=m['steps'])
                                                                           for seed in started[1][m['id']]])
            (raw/m['id']/'result.json').write_text(json.dumps(result))
            if not keep:
                shutil.rmtree(raw/m['id'])
        if started and self.alters:
            flipped(started[1][members[0]['id']][0]['vectors'])
        return [np.concatenate(answer[label] + question[label]) for label in wanted]


class PassesStartedLate(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        made = np.random.default_rng(5)
        parts, self.bindings, at = [made.bytes(19)], {}, 19
        for name in NAMES:
            raw = to_bf16(held_by_bf16(made.standard_normal((3, 2)).astype('f4')).ravel(order='F')).tobytes()
            self.bindings[name] = dict(name=name, native_type='bf16', shape=[3, 2, 1, 1], offset_bytes=at, bytes=len(raw))
            parts += [raw, made.bytes(5)]
            at += len(raw) + 5
        self.original = self.root/'original.bin'
        self.original.write_bytes(b''.join(parts))
        self.sha256 = hashlib.sha256(self.original.read_bytes()).hexdigest()
        self.working = gap_state.Working.make(self.root/'working.bin', self.original, self.sha256, self.bindings)
        self.chosen = [dict(id=f'answer-{n}', question=2 + n, steps=3 + n, tokens=list(range(3 + n)), recorded=list(range(9, 12 + n))) for n in range(3)]   # as the cohort's: a question is its tokens less the last
        self.under = self.root/'run'
        self.recorder = Recorder(self.bindings)
        self.was = (tube.READING, tube.STOPS)
        tube.READING, tube.STOPS = 'as generated', True
        self.wrote = 0
        self.late = self.made()

    def tearDown(self):
        tube.READING, tube.STOPS = self.was
        self.folder.cleanup()

    def made(self, scope=None, kept_under=None):
        return gap_late.Late(self.under, self.chosen, PROGRAM, dict(a='scope') if scope is None else scope, passed=self.recorder, kept_under=kept_under)

    def write(self, name):
        self.wrote += 1
        self.working.put(name, held_by_bf16(np.random.default_rng(100 + self.wrote).standard_normal((3, 2)).astype('f4')))

    def read(self, name):
        self.recorder.step = late_start.kinds(self.late.last, name) if self.late.last and gap_late.place(name) == gap_late.place(self.late.last) + 1 else ()
        before = len(self.recorder.calls)
        arrays, how = self.late.read(name, self.working)
        return arrays, how, self.recorder.calls[before:]

    def own(self, name):
        """The matrix's two outputs as the file computes them now, as tube.passed lays them out."""
        return [np.concatenate([self.recorder.own(self.working.file, label, m)[m['question']:] for m in self.chosen] + [self.recorder.own(self.working.file, label, m)[:m['question']] for m in self.chosen])
                for label in ladder.labels_of(*gap_rows.of_name(name))]

    def kinds(self):
        path = self.under/'late-start'/'held.json'
        return json.loads(path.read_text())['kinds'] if path.exists() else {}

    def same(self, arrays, name):
        return all(np.array_equal(a, b) for a, b in zip(arrays, self.own(name)))

    def test_the_first_pass_is_the_ordinary_one_and_its_outputs_become_seeds_bound_to_the_state_it_read(self):
        arrays, how, calls = self.read(NAMES[0])
        self.assertEqual((how['recorder'], [call['program'] for call in calls]), ('observe-stream', [None]))
        self.assertIn('no pass of this process before this one', how['why'])
        self.assertTrue(self.same(arrays, NAMES[0]))
        labels = list(ladder.labels_of(0, 'attention'))
        self.assertEqual(sorted(self.late.seeds), sorted(labels))
        for label in labels:
            seed = self.late.seeds[label]
            self.assertEqual(seed['sha256'], hashlib.sha256(seed['file'].read_bytes()).hexdigest())
            self.assertEqual((seed['place'], seed['state'], seed['changed'], seed['rows']), (0, self.working.identity()['sha256'], {}, sum(m['question'] + m['steps'] for m in self.chosen)))
            rows = np.fromfile(seed['file'], dtype='<f4').reshape(-1, seed['width'])   # every answer's rows in position order, one answer after another
            self.assertTrue(np.array_equal(rows, np.concatenate([self.recorder.own(self.working.file, label, m) for m in self.chosen])))

    def test_across_the_first_write_both_passes_are_made_and_compared_whole_and_the_ordinary_one_supplies_the_rows(self):
        self.read(NAMES[0])
        self.write(NAMES[0])
        arrays, how, calls = self.read(NAMES[1])
        self.assertEqual([call['program'] for call in calls], [None, PROGRAM])
        self.assertEqual(calls[1]['seeds'], list(ladder.labels_of(0, 'attention')))
        self.assertEqual(calls[0]['wanted'], calls[1]['wanted'])   # the two passes ask the same outputs: nothing else is in either stream
        self.assertEqual((how['recorder'], how['step'], how['compared']['held']), ('observe-stream', [ATTENTION], True))
        self.assertTrue(self.same(arrays, NAMES[1]))
        noted = self.kinds()
        self.assertEqual(list(noted), [ATTENTION])
        self.assertEqual((noted[ATTENTION]['held'], noted[ATTENTION]['written'], noted[ATTENTION]['requested'], len(noted[ATTENTION]['answers'])), (True, NAMES[0], NAMES[1], 3))
        self.assertEqual(noted[ATTENTION]['state_read'], self.working.identity()['sha256'])
        self.assertEqual([seed['recorded_in_state'] for seed in noted[ATTENTION]['seeds']], [gap_state.identity(self.sha256, {})['sha256']] * 2)
        for call in calls:   # two streams that are the same are not kept
            self.assertEqual([each.name for each in (self.under/'passes'/call['name']).iterdir()], [])

    def test_a_kind_that_has_held_lets_the_late_pass_alone_supply_its_steps(self):
        for name in NAMES[:3]:
            self.read(name)
            self.write(name)
        self.assertEqual(sorted(self.kinds()), sorted([ATTENTION, FEEDFORWARD]))
        arrays, how, calls = self.read(NAMES[3])   # an attention output written, its feed-forward read: compared at layer 0, and held
        self.assertEqual([call['program'] for call in calls], [PROGRAM])
        self.assertEqual((how['recorder'], how['step']), (PROGRAM, [ATTENTION]))
        self.assertTrue(self.same(arrays, NAMES[3]))
        seeds = {seed['label']: seed for seed in how['seeds']}
        self.assertEqual(sorted(seeds), sorted(ladder.labels_of(1, 'attention')))
        for seed in seeds.values():
            self.assertEqual((seed['recorded_by']['read'], len(seed['sha256'])), (NAMES[2], 64))
        self.write(NAMES[3])
        arrays, how, calls = self.read(NAMES[4])   # and the late pass's own outputs seed the next
        self.assertEqual(([call['program'] for call in calls], how['seeds'][0]['recorded_by']['recorder']), ([PROGRAM], PROGRAM))
        self.assertTrue(self.same(arrays, NAMES[4]))
        self.assertEqual(sorted(each.name for each in (self.under/'passes'/'seeds').iterdir()), sorted(f'{label}.f32' for label in ladder.labels_of(2, 'attention')))

    def test_a_pass_of_a_repeated_correction_keeps_its_comparisons_in_a_place_and_under_a_scope_of_its_own(self):
        self.read(NAMES[0])
        self.write(NAMES[0])
        self.read(NAMES[1])
        first = (self.under/'late-start'/'held.json').read_bytes()
        self.assertEqual(list(self.kinds()), [ATTENTION])
        reached = dict(file=self.working.file, kept=self.working.kept())
        self.working = gap_state.Working.make(self.root/'second.bin', self.original, self.sha256, self.bindings, start=reached)   # the next pass's file, begun from that state
        other = dict(a='scope', starts_from=reached['kept']['model_sha256'])
        with self.assertRaises(ValueError):   # in the first pass's place, the next pass's scope is another sweep's
            self.made(other)
        place = self.under/'loop'/'2'/'late-start'
        self.late = self.made(other, place)
        self.assertFalse((place/'held.json').exists())
        arrays, how, calls = self.read(NAMES[2])
        self.assertEqual(([call['program'] for call in calls], how['recorder']), ([None], 'observe-stream'))   # a process's first pass: no seeds
        self.write(NAMES[2])
        arrays, how, calls = self.read(NAMES[3])   # compared anew on this pass's own write, whatever the pass before it held
        self.assertEqual(([call['program'] for call in calls], how['compared']['held']), ([None, PROGRAM], True))
        self.assertTrue(self.same(arrays, NAMES[3]))
        self.assertEqual([seed['recorded_in_state'] for seed in how['compared']['seeds']], [reached['kept']['identity']['sha256']] * 2)   # the seeds are of the state the pass began from
        self.assertEqual(json.loads((place/'held.json').read_text())['scope'], other)
        self.assertEqual((self.under/'late-start'/'held.json').read_bytes(), first)
        self.write(NAMES[3])
        self.read(NAMES[4])
        self.write(NAMES[4])
        arrays, how, calls = self.read(NAMES[5])   # both kinds held in this pass: the late pass alone, on a file whose start had already changed a matrix
        self.assertEqual(([call['program'] for call in calls], how['recorder']), ([PROGRAM], PROGRAM))
        self.assertTrue(self.same(arrays, NAMES[5]))

    def test_a_matrix_left_as_it_stood_is_nothing_to_compare_across(self):
        self.read(NAMES[0])
        arrays, how, calls = self.read(NAMES[1])   # nothing was written between the two passes
        self.assertEqual(([call['program'] for call in calls], self.kinds()), ([None], {}))
        self.assertIn('was not written', how['why'])
        self.assertTrue(self.same(arrays, NAMES[1]))
        for name in NAMES[1:3]:
            self.write(name)
            self.read(NAMES[NAMES.index(name) + 1])
        self.write(NAMES[3])
        self.read(NAMES[4])
        self.assertEqual(sorted(self.kinds()), sorted([ATTENTION, FEEDFORWARD]))
        arrays, how, calls = self.read(NAMES[5])   # once its kind has held, a step across no write is a late pass too
        self.assertEqual([call['program'] for call in calls], [PROGRAM])
        self.assertTrue(self.same(arrays, NAMES[5]))

    def test_a_kind_that_does_not_hold_stays_failed_keeps_its_streams_and_its_steps_keep_the_ordinary_pass(self):
        self.recorder.wrong_for = ATTENTION
        self.read(NAMES[0])
        self.write(NAMES[0])
        arrays, how, calls = self.read(NAMES[1])
        self.assertEqual(([call['program'] for call in calls], how['recorder'], how['compared']['held']), ([None, PROGRAM], 'observe-stream', False))
        self.assertTrue(self.same(arrays, NAMES[1]))   # the rows are the ordinary pass's
        self.assertFalse(self.kinds()[ATTENTION]['held'])
        self.assertFalse(any(each['stream_f32'] for each in self.kinds()[ATTENTION]['answers']))
        for call in calls:
            self.assertEqual(sorted(each.name for each in (self.under/'passes'/call['name']).iterdir()), [m['id'] for m in self.chosen])
        self.write(NAMES[1])
        self.read(NAMES[2])
        self.write(NAMES[2])
        self.recorder.wrong_for = None
        arrays, how, calls = self.read(NAMES[3])   # the same kind of step again: never compared a second time
        self.assertEqual([call['program'] for call in calls], [None])
        self.assertIn('did not hold', how['why'])
        self.assertFalse(self.kinds()[ATTENTION]['held'])

    def test_a_late_recorder_that_refuses_its_seeds_fails_the_kind_and_the_rows_are_the_ordinary_passs(self):
        self.recorder.refuses = True
        self.read(NAMES[0])
        self.write(NAMES[0])
        arrays, how, calls = self.read(NAMES[1])
        self.assertEqual(([call['program'] for call in calls], how['compared']['held']), ([None, PROGRAM], False))
        self.assertTrue(self.same(arrays, NAMES[1]))
        self.assertIn('late_pass_refused', self.kinds()[ATTENTION])

    def test_a_seed_does_not_belong_once_a_matrix_before_it_holds_other_bytes(self):
        for name in NAMES[:4]:
            self.read(name)
            self.write(name)
        self.assertEqual(self.read(NAMES[4])[2][0]['program'], PROGRAM)
        self.write(NAMES[4])
        self.write(NAMES[1])   # a matrix before the seeds is written again
        arrays, how, calls = self.read(NAMES[5])
        self.assertEqual([call['program'] for call in calls], [None])
        self.assertIn('a matrix before it holds other bytes', how['why'])
        self.assertTrue(self.same(arrays, NAMES[5]))

    def test_a_matrix_that_is_not_the_next_in_the_path_order_takes_the_ordinary_pass(self):
        self.read(NAMES[0])
        self.write(NAMES[0])
        arrays, how, calls = self.read(NAMES[2])
        self.assertEqual([call['program'] for call in calls], [None])
        self.assertIn('is not the matrix after', how['why'])
        self.assertEqual(self.kinds(), {})

    def test_a_seed_whose_file_is_not_as_it_was_written_does_not_belong(self):
        for name in NAMES[:3]:
            self.read(name)
            self.write(name)
        seed = self.late.seeds[ladder.labels_of(1, 'attention')[0]]
        with seed['file'].open('ab') as out:
            out.write(b'\x00\x00\x00\x00')
        arrays, how, calls = self.read(NAMES[3])
        self.assertEqual([call['program'] for call in calls], [None])
        self.assertIn('its file is not as it was written', how['why'])
        self.assertTrue(self.same(arrays, NAMES[3]))

    def test_a_seed_whose_later_bytes_changed_with_its_size_and_times_kept_does_not_belong(self):
        for name in NAMES[:3]:
            self.read(name)
            self.write(name)
        flipped(self.late.seeds[ladder.labels_of(1, 'attention')[0]]['file'])   # the last answer's last row: no first position shows it
        arrays, how, calls = self.read(NAMES[3])
        self.assertEqual([call['program'] for call in calls], [None])
        self.assertIn('it holds other bytes', how['why'])
        self.assertTrue(self.same(arrays, NAMES[3]))

    def test_a_late_pass_whose_seed_changed_while_it_ran_is_not_taken_and_the_ordinary_pass_supplies_the_rows(self):
        for name in NAMES[:4]:
            self.read(name)
            self.write(name)
        self.recorder.alters = True
        arrays, how, calls = self.read(NAMES[4])   # feed-forward written, the next attention read: a kind that held, so the late pass alone
        self.assertEqual([call['program'] for call in calls], [PROGRAM, None])
        self.assertEqual(how['recorder'], 'observe-stream')
        self.assertIn('no longer the bytes recorded for it', how['why'])
        self.assertTrue(self.same(arrays, NAMES[4]))
        self.assertTrue(self.kinds()[FEEDFORWARD]['held'])   # the recorder was not shown wrong: the kind stays as it was
        self.assertEqual(sorted(each.name for each in (self.under/'passes'/'seeds').iterdir()), sorted(f'{label}.f32' for label in ladder.labels_of(2, 'attention')))

    def test_a_comparison_whose_seed_changed_while_the_late_pass_ran_says_nothing_of_the_kind(self):
        self.read(NAMES[0])
        self.write(NAMES[0])
        self.recorder.alters = True
        arrays, how, calls = self.read(NAMES[1])
        self.assertEqual([call['program'] for call in calls], [None, PROGRAM])
        self.assertEqual(how['recorder'], 'observe-stream')
        self.assertIn('no longer the bytes recorded for it', how['not_compared']['why'])
        self.assertNotIn('compared', how)
        self.assertEqual(self.kinds(), {})
        self.assertTrue(self.same(arrays, NAMES[1]))
        self.recorder.alters = False
        self.write(NAMES[1])
        self.read(NAMES[2])   # the next step is another kind; the first is compared the next time a step of it crosses a write
        self.write(NAMES[2])
        arrays, how, calls = self.read(NAMES[3])
        self.assertEqual(([call['program'] for call in calls], how['compared']['held']), ([None, PROGRAM], True))

    def test_a_process_that_begins_past_the_anchors_asks_its_first_pass_for_them_and_hands_them_on_from_layer_fifteen(self):
        first = NAMES.index('blk.14.ffn_down.weight')
        arrays, how, calls = self.read(NAMES[first])
        self.assertEqual(calls[0]['wanted'], list(ladder.labels_of(14, 'feedforward')) + list(gap_late.ANCHORS))
        self.assertTrue(self.same(arrays, NAMES[first]))   # the matrix's own two outputs come back, and only those
        self.assertEqual({label: self.late.seeds[label]['place'] for label in gap_late.ANCHORS}, gap_late.ANCHORS)
        self.write(NAMES[first])
        arrays, how, calls = self.read(NAMES[first + 1])   # layer 15's attention: the shared caches' two states are a kind of this step
        self.assertEqual(how['step'], [FEEDFORWARD, SHARED])
        self.assertEqual(calls[1]['seeds'], list(ladder.labels_of(14, 'feedforward')) + list(gap_late.ANCHORS))
        self.assertEqual(calls[0]['wanted'], calls[1]['wanted'])
        self.assertEqual(sorted(self.kinds()), sorted([FEEDFORWARD, SHARED]))
        self.write(NAMES[first + 1])
        self.read(NAMES[first + 2])   # attention written, its feed-forward read: compared here for the first time
        self.write(NAMES[first + 2])
        arrays, how, calls = self.read(NAMES[first + 3])
        self.assertEqual(([call['program'] for call in calls], calls[0]['seeds']), ([PROGRAM], list(ladder.labels_of(15, 'feedforward')) + list(gap_late.ANCHORS)))
        self.assertTrue(self.same(arrays, NAMES[first + 3]))
        self.assertTrue(all((self.under/'passes'/'seeds'/f'{label}.f32').exists() for label in gap_late.ANCHORS))   # kept for every pass after

    def test_a_new_process_holds_no_seed_of_the_one_before_it_and_keeps_the_kinds_that_held(self):
        for name in NAMES[:3]:
            self.read(name)
            self.write(name)
        self.late = self.made()   # the sweep taken up
        self.assertEqual(list((self.under/'passes'/'seeds').iterdir()), [])
        arrays, how, calls = self.read(NAMES[3])
        self.assertEqual([call['program'] for call in calls], [None])
        self.write(NAMES[3])
        arrays, how, calls = self.read(NAMES[4])   # feed-forward written, the next attention read: held by the process before
        self.assertEqual([call['program'] for call in calls], [PROGRAM])
        self.assertTrue(self.same(arrays, NAMES[4]))
        self.late.close()   # a process that ends takes its seeds with it
        self.assertFalse((self.under/'passes'/'seeds').exists())

    def test_passes_read_another_way_are_never_started_late(self):
        tube.READING, tube.STOPS = 'given text', False
        self.read(NAMES[0])
        self.write(NAMES[0])
        arrays, how, calls = self.read(NAMES[1])
        self.assertEqual([call['program'] for call in calls], [None])
        self.assertIn('not read as generated', how['why'])


if __name__ == '__main__':
    unittest.main()
