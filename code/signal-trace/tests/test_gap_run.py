"""A sweep made as a run's command, on the sweep tests' made-up model: its records, its taking up after each kind of stop, and what it
refuses. No model, no card."""
import json
import unittest

from pipeline.weight_edit import field, gap_run, gap_state, gap_sweep, gap_targets
from tests.test_gap_sweep import NAMES, Swept, artifact, sha256

RULE = 'least held'


class ASweepMadeAsARunsCommand(Swept):
    def setUp(self):
        super().setUp()
        self.sweep = self.root/'run'/'sweep'
        self.file = self.sweep/'working.gguf'
        self.sha256 = sha256(self.original.read_bytes())

    def run_it(self, until=None, names=NAMES, rule=RULE, targets=None):
        return gap_run.run(self.sweep, self.original, self.sha256, self.bindings, self.targets if targets is None else targets, names, self.rows_of,
                           self.fitting, self.groups, rule, until)

    def in_one_call(self):
        """The same sweep made by gap_sweep.sweep alone, in a file of its own: what every run here has to end in."""
        working = self.working('plain.bin')
        return working, gap_sweep.sweep(working, self.targets, NAMES, self.rows_of, self.fitting, self.groups, gap_sweep.least_held)

    def records(self):
        return sorted(each.name for each in (self.sweep/'matrices').glob('*.json'))

    def ends_as(self, plain, told):
        """The run's file, records and last state are the one-call sweep's."""
        self.assertEqual(self.file.read_bytes(), plain.file.read_bytes())
        self.assertEqual(self.records(), [f'{position:02d}-{name}.json' for position, name in enumerate(NAMES)])
        state = gap_state.identity(self.sha256, {})
        for position, (name, entry) in enumerate(zip(NAMES, told)):
            record = json.loads(gap_run.record_of(self.sweep, position, name).read_text())
            self.assertEqual((record['position'], record['of'], record['matrix'], record['power']), (position, len(NAMES), name, entry['power']))
            self.assertEqual(record['state_before'], state)
            self.assertEqual(record['state_after'], entry['state_after'])
            self.assertIn('field_sha256', record['made_with'])
            state = record['state_after']
        swept = json.loads((self.sweep/'swept.json').read_text())
        self.assertEqual(swept['last_state']['identity'], state)
        self.assertEqual(swept['last_state']['model_sha256'], sha256(self.file.read_bytes()))
        self.assertEqual([each['power'] for each in swept['matrices']], [entry['power'] for entry in told])

    def test_a_run_writes_one_record_a_matrix_and_binds_the_last_state_to_its_file(self):
        plain, told = self.in_one_call()
        self.assertTrue(any(entry['power'] is not None for entry in told))   # the fixture's sweep writes: there is something to keep
        working, done = self.run_it()
        self.assertEqual(len(done), len(NAMES))
        self.assertEqual(working.identity(), plain.identity())
        self.ends_as(plain, told)
        _, same = self.run_it()   # a sweep that is done is taken up and left as it is
        self.assertEqual([each['state_after'] for each in same], [each['state_after'] for each in done])
        self.ends_as(plain, told)

    def test_a_sweep_from_the_original_on_the_targets_own_rows_is_described_and_recorded_as_it_always_was(self):
        _, done = self.run_it()
        described = json.loads((self.sweep/'sweep.json').read_text())
        self.assertEqual(sorted(described), ['fitting', 'groups', 'kind', 'matrices', 'original_sha256', 'rule', 'target_sha256'])   # no start and no laying to name
        self.assertTrue(all('laid' not in record for record in done))
        self.assertEqual(gap_state.Working.taken_up(self.file, self.original, self.bindings).started(), gap_state.identity(self.sha256, {}))

    def test_a_sweep_in_single_precision_is_described_as_one_and_is_not_taken_up_as_another(self):
        single = lambda until=None: gap_run.run(self.sweep, self.original, self.sha256, self.bindings, self.targets, NAMES, self.rows_of, self.fitting, self.groups, RULE,
                                                until, single=True)
        _, done = single(until=1)
        self.assertEqual(json.loads((self.sweep/'sweep.json').read_text())['arithmetic'], 'single')
        self.assertEqual(done[0]['arithmetic'], 'single')
        with self.assertRaisesRegex(gap_targets.Refused, 'another sweep'):
            self.run_it()
        _, done = single()
        self.assertEqual(len(done), len(NAMES))
        self.assertTrue(all(record['arithmetic'] == 'single' for record in done))
        self.assertEqual(gap_run.ARITHMETICS, ('double', 'single'))

    def test_stopped_between_matrices_it_is_taken_up_where_it_stood(self):
        plain, told = self.in_one_call()
        _, done = self.run_it(until=1)
        self.assertEqual((len(done), self.records()), (1, [f'00-{NAMES[0]}.json']))
        self.assertFalse((self.sweep/'swept.json').exists())
        _, done = self.run_it(until=2)
        self.assertEqual(len(done), 3)
        self.run_it()
        self.ends_as(plain, told)

    def test_a_matrix_written_and_stopped_before_its_record_is_solved_again(self):
        plain, told = self.in_one_call()
        self.assertIsNotNone(told[1]['power'])   # the second matrix is written in this sweep: the stop below is a real one
        self.run_it(until=1)
        working = gap_state.Working.taken_up(self.file, self.original, self.bindings)
        gap_sweep.sweep(working, self.targets, [NAMES[1]], self.rows_of, self.fitting, self.groups, gap_sweep.least_held)   # written, and no record
        self.assertEqual(self.records(), [f'00-{NAMES[0]}.json'])
        self.run_it()
        self.ends_as(plain, told)

    def test_a_write_that_was_cut_is_undone_and_the_matrix_solved_again(self):
        plain, told = self.in_one_call()
        self.run_it(until=1)
        beside = gap_state.Working.beside(self.file)
        manifest = json.loads(beside.read_text())
        manifest['writing'] = NAMES[1]
        beside.write_text(json.dumps(manifest))
        raw = bytearray(self.file.read_bytes())
        at = self.bindings[NAMES[1]]['offset_bytes']
        raw[at:at + 6] = b'\x7f' * 6   # half a write
        self.file.write_bytes(raw)
        self.run_it()
        self.ends_as(plain, told)

    def test_a_folder_that_holds_another_sweep_is_refused_and_left_as_it_is(self):
        self.run_it(until=1)
        before = (self.file.read_bytes(), self.records(), (self.sweep/'sweep.json').read_bytes())
        other = self.root/'other'
        other.mkdir()
        others = artifact(other, self.toy.through(self.toy.first)[1])
        for why, asked in (('another order', dict(names=NAMES[::-1])), ('fewer matrices', dict(names=NAMES[:2])), ('another rule', dict(rule='another')),
                           ('another target', dict(targets=others))):
            with self.assertRaises(gap_targets.Refused, msg=why):
                self.run_it(**asked)
            self.assertEqual((self.file.read_bytes(), self.records(), (self.sweep/'sweep.json').read_bytes()), before, why)

    def test_records_that_do_not_follow_one_another_are_refused(self):
        self.run_it(until=2)
        first, second = (gap_run.record_of(self.sweep, position, NAMES[position]) for position in (0, 1))
        held = first.read_text()
        first.unlink()   # the second record with no first
        with self.assertRaises(gap_targets.Refused):
            self.run_it()
        first.write_text(held)
        record = json.loads(second.read_text())
        record['state_before'] = gap_state.identity(self.sha256, {})   # a record that starts from another state than the one before it ended in
        second.write_text(json.dumps(record))
        with self.assertRaises(gap_targets.Refused):
            self.run_it()

    def test_a_file_in_a_state_no_record_leads_to_is_refused(self):
        self.run_it(until=1)
        working = gap_state.Working.taken_up(self.file, self.original, self.bindings)
        working.put(NAMES[3], self.toy.aimed[NAMES[3]].numpy())   # a matrix that is not the next in the order, written by something else
        with self.assertRaises(gap_targets.Refused):
            self.run_it()
        self.assertEqual(self.records(), [f'00-{NAMES[0]}.json'])

    def test_records_or_a_file_with_no_description_of_their_sweep_are_refused(self):
        (self.sweep/'matrices').mkdir(parents=True)
        (self.sweep/'matrices'/f'00-{NAMES[0]}.json').write_text('{}')
        with self.assertRaises(gap_targets.Refused):
            self.run_it()

    def test_the_path_order_is_the_models_own_whatever_order_the_names_come_in(self):
        tensors = {f'blk.{layer}.{part}.weight': {} for layer in (10, 2, 0) for part in ('ffn_down', 'attn_output', 'attn_q')}
        tensors['output_norm.weight'] = {}
        self.assertEqual(gap_run.path_order(tensors), [f'blk.{layer}.{part}.weight' for layer in (0, 2, 10) for part in ('attn_output', 'ffn_down')])

    def test_the_solvers_block_of_rows_is_held_to_the_narrowest_input_of_the_sweeps_matrices(self):
        wide = lambda *widths: {f'blk.{n}.ffn_down.weight': dict(shape=[width, 8, 1, 1]) for n, width in enumerate(widths)}
        self.assertEqual(gap_run.block_held(wide(6 * field.BLOCK, field.BLOCK, 2 * field.BLOCK)), field.BLOCK)
        for why, others in (('every matrix wider', wide(2 * field.BLOCK, 6 * field.BLOCK)), ('one matrix narrower', wide(field.BLOCK, field.BLOCK // 2))):
            with self.assertRaises(gap_targets.Refused, msg=why):
                gap_run.block_held(others)


if __name__ == '__main__':
    unittest.main()
