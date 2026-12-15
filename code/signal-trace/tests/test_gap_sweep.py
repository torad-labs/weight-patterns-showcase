"""A sweep over four made-up matrices of two layers, on a made-up model file and a made-up target artifact. No model, no card.

The toy computes as the solver reads a model: each matrix's input is a fixed function of the state before its merge, each merge adds the
matrix's output through the block's norm and learned scale, and each layer ends in a last merge (field.Final). The target is the same toy
with other matrices, so every merge's target is one the matrices can reach. The fixture exercises the loop; it is no target of anything."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.weight_edit import field, gap_state, gap_sweep, gap_targets, tube
from pipeline.weight_edit.a2 import to_bf16

F8 = torch.float64
WIDTH, SMALL, WIDE = 6, 3, {'attn_output': 7, 'ffn_down': 9}
SPACE = 'residual state'
NAMES = [f'blk.{layer}.{kind}.weight' for layer in (0, 1) for kind in ('attn_output', 'ffn_down')]
ANSWERS = [dict(id=f'answer-{number}', steps=10 + number, question=3 + number % 2) for number in range(6)]
ROWS = sum(each['steps'] + each['question'] for each in ANSWERS)
sha256 = lambda raw: hashlib.sha256(raw).hexdigest()


def laid():
    """The answers as a row source records them, and their tokens."""
    out, tokens, answer_from, question_from = [], {}, 0, sum(each['steps'] for each in ANSWERS)
    for number, each in enumerate(ANSWERS):
        out.append(dict(id=each['id'], steps=each['steps'], question=each['question'], answer_rows_from=answer_from, question_rows_from=question_from))
        tokens[each['id']] = ([number + 1] * each['question'], list(range(each['steps'])))
        answer_from, question_from = answer_from + each['steps'], question_from + each['question']
    return out, tokens


class Toy:
    """The made-up model: what its file's matrices make of fixed rows."""

    def __init__(self, seed=21):
        made = torch.Generator().manual_seed(seed)
        self.start = torch.randn(ROWS, WIDTH, generator=made, dtype=F8) * 2
        self.mix = {name: torch.randn(WIDTH, WIDE[name.split('.')[2]], generator=made, dtype=F8) for name in NAMES}
        self.gain = {name: (torch.rand(WIDTH, generator=made) + 0.5).to(F8) for name in NAMES}
        together = torch.zeros(ROWS, dtype=torch.bool)
        together[::4] = True
        self.last = [dict(gate=torch.randn(WIDTH, SMALL, generator=made) * 0.3, proj=torch.randn(SMALL, WIDTH, generator=made) * 0.5,
                          scale=(0.25 * (torch.rand(WIDTH, generator=made) + 0.5)).to(F8), t=torch.randn(ROWS, SMALL, generator=made), together=together) for _ in (0, 1)]
        self.first = {name: tube.bf16(torch.randn(self.mix[name].shape[1], WIDTH, generator=made) * 0.5) for name in NAMES}
        self.aimed = {name: tube.bf16(w + 0.15 * torch.randn(w.shape, generator=made)) for name, w in self.first.items()}
        self.every = torch.arange(ROWS)

    def through(self, matrices):
        """Every matrix's rows and every merge's state, with these matrices."""
        state, rows, states = self.start, {}, {}
        nothing = torch.zeros(len(self.start), dtype=F8)
        for layer in (0, 1):
            for part, kind in enumerate(('attn_output', 'ffn_down')):
                name = f'blk.{layer}.{kind}.weight'
                x = torch.tanh(state @ self.mix[name]).to(torch.float32)
                rows[name] = dict(x=x, incoming=state)
                out = (x @ matrices[name]).to(F8)
                state = state + self.gain[name] * out / torch.sqrt((out * out).mean(1, keepdim=True) + field.NORM_EPSILON)
                states[3 * layer + part] = state
            to, size = field.Final(**self.last[layer], direction=torch.zeros_like(state), size=nothing, weight=nothing).left(state, self.every)
            state = to * size[:, None]
            states[3 * layer + 2] = state
        return rows, states


def artifact(root, states):
    """A target artifact of the toy's six merges: where each merge's state should stand, every row resolved and weighed alike."""
    folder = root/'targets'
    folder.mkdir()
    schema = [dict(merge=3 * layer + part, connection=f'made-up:{layer}:{kind}', layer=layer, kind=kind, width=WIDTH, space=SPACE)
              for layer in (0, 1) for part, kind in enumerate(('attention', 'feedforward', 'layer'))]
    records = {}
    for what, held in (('objective', dict(made_up='objective')), ('factory', dict(made_up='factory')), ('observation_schema', dict(merges=schema))):
        (root/f'{what}.json').write_text(json.dumps(held))
        records[what] = dict(record=f'{what}.json', sha256=sha256((root/f'{what}.json').read_bytes()))
    answers, tokens = laid()
    for each in answers:
        each.update(prompt_sha256=gap_targets.of_tokens(tokens[each['id']][0]), text_sha256=gap_targets.of_tokens(tokens[each['id']][1]), source='made up')
    row_map = json.dumps(dict(order='all_answers_then_all_questions', rows=ROWS, answers=answers)).encode()
    (folder/'row-map.json').write_bytes(row_map)
    described = []
    for merge in schema:
        state = states[merge['merge']]
        size = state.norm(dim=1)
        arrays = {'unit.npy': (state / size[:, None]).numpy().astype('<f8'), 'log_size.npy': torch.log(size).numpy().astype('<f8'),
                  'loss_weight.npy': np.ones((ROWS, 2), dtype='<f8'), 'status.npy': np.zeros((ROWS, 2), dtype='<i4')}
        (folder/'nodes'/str(merge['merge'])).mkdir(parents=True)
        files = {}
        for file, values in arrays.items():
            path = folder/'nodes'/str(merge['merge'])/file
            np.save(path, values)
            files[file] = dict(file=f"nodes/{merge['merge']}/{file}", sha256=sha256(path.read_bytes()), shape=list(values.shape), dtype=values.dtype.str)
        described.append(dict(merge, files=files))
    manifest = dict(format='whole-gap-targets/1', purpose='fixture', **records, row_map=dict(file='row-map.json', sha256=sha256(row_map)), rows=ROWS,
                    status_reasons={'1': dict(reason='none of this fixture\'s rows', source='made up')}, nodes=described,
                    matrix_nodes={'blk.0.attn_output.weight': dict(own=0), 'blk.0.ffn_down.weight': dict(own=1, layer_final=2),
                                  'blk.1.attn_output.weight': dict(own=3), 'blk.1.ffn_down.weight': dict(own=4, layer_final=5)})
    (folder/'target.json').write_text(json.dumps(manifest))
    return gap_targets.read(folder, root)


least = gap_sweep.least_held


class Swept(unittest.TestCase):
    """The made-up model's file, its target artifact and its rows: what every test here sweeps."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.toy = Toy()
        parts, self.bindings, at = [b'made-up head'], {}, 12
        for name in NAMES:
            raw = to_bf16(self.toy.first[name].numpy().ravel(order='F')).tobytes()
            self.bindings[name] = dict(name=name, native_type='bf16', shape=[*self.toy.first[name].shape, 1, 1], offset_bytes=at, bytes=len(raw))
            parts += [raw, b'between']
            at += len(raw) + 7
        self.original = self.root/'original.bin'
        self.original.write_bytes(b''.join(parts))
        self.targets = artifact(self.root, self.toy.through(self.toy.aimed)[1])
        self.answers, self.tokens = laid()
        self.fitting = [each['id'] for each in ANSWERS]
        self.groups = [[0, 3], [1, 4], [2, 5]]

    def tearDown(self):
        self.folder.cleanup()

    def working(self, name='working.bin'):
        return gap_state.Working.make(self.root/name, self.original, sha256(self.original.read_bytes()), self.bindings)

    def held(self, working):
        return {name: torch.from_numpy(working.held(name)) for name in NAMES}

    def rows_of(self, name, working, state=None, tokens=None):
        rows = self.toy.through(self.held(working))[0][name]
        layer = int(name.split('.')[1])
        return dict(rows, gain=self.toy.gain[name], space=SPACE, state=working.identity() if state is None else state, answers=self.answers,
                    tokens=self.tokens if tokens is None else tokens, last=self.toy.last[layer] if name.endswith('ffn_down.weight') else None)

    def left(self, working, rows=None):
        """What the file leaves of the artifact's targets, as the format sums it over every merge and over every row, or the rows marked."""
        states = self.toy.through(self.held(working))[1]
        total = 0.0
        for merge, state in states.items():
            wanted = self.targets.nodes[merge].asked(SPACE)
            size = state.norm(dim=1)
            each = ((state / size[:, None] - wanted['unit']) ** 2).sum(1) + (torch.log(size) - wanted['log_size']) ** 2
            total += float(each.sum() if rows is None else each[rows].sum())
        return total


class ASweepOverTheMatricesInTurn(Swept):
    def test_an_entry_says_how_its_rows_were_read_where_their_source_says_it(self):
        how = lambda name: dict(recorder='a recorder', passed=f'the pass of {name}')
        told = gap_sweep.sweep(self.working(), self.targets, NAMES[:2], lambda name, working: dict(self.rows_of(name, working), passed=how(name)), self.fitting, self.groups, least)
        self.assertEqual([entry['passed'] for entry in told], [how(name) for name in NAMES[:2]])
        self.assertNotIn('passed', gap_sweep.sweep(self.working('plain.bin'), self.targets, NAMES[:1], self.rows_of, self.fitting, self.groups, least)[0])

    def test_a_sweep_leaves_less_of_the_targets_and_every_entry_names_the_state_before_and_after(self):
        working = self.working()
        stood = self.left(working)
        told = gap_sweep.sweep(working, self.targets, NAMES, self.rows_of, self.fitting, self.groups, least)
        self.assertEqual([entry['matrix'] for entry in told], NAMES)
        self.assertLess(self.left(working), stood)
        self.assertTrue(any(entry['power'] is not None for entry in told))
        before = gap_state.identity(sha256(self.original.read_bytes()), {})
        for entry in told:
            self.assertEqual(entry['state_before'], before)
            self.assertEqual(entry['written'] is None, entry['power'] is None)
            if entry['power'] is None:
                self.assertEqual(entry['state_after'], before)
            before = entry['state_after']
        self.assertEqual(working.identity(), before)
        self.assertEqual(working.kept()['identity'], before)

    def test_a_sweep_in_single_precision_takes_the_double_ones_ridges_and_every_entry_says_so(self):
        plain, single = self.working('plain.bin'), self.working('single.bin')
        told = gap_sweep.sweep(plain, self.targets, NAMES, self.rows_of, self.fitting, self.groups, least)
        made = gap_sweep.sweep(single, self.targets, NAMES, self.rows_of, self.fitting, self.groups, least, single=True)
        self.assertTrue(all(entry['arithmetic'] == 'single' for entry in made) and all('arithmetic' not in entry for entry in told))
        self.assertEqual(made[0]['power'], told[0]['power'])   # the first matrix's rows are the same either way; a later one's are what its own file left
        for entry in made:
            if entry['written'] is not None:
                self.assertEqual(entry['written']['arithmetic'], 'single')
                self.assertLess(entry['written']['unsolved'], 1e-4)
        before, after = self.left(self.working('untouched.bin')), self.left(single)
        self.assertLess(after, before)

    def test_a_single_path_least_at_its_own_end_is_read_again_in_double_precision(self):
        asked = []

        def at_the_end_first(name, read):
            """The least-held rule, but for a path in single precision the lower end of what every group read: a reading that had not turned."""
            asked.append(read)
            if 'arithmetic' in read[0]:
                return max(group['stages'][-1]['power'] for group in read)
            return least(name, read)

        plain, single = self.working('plain.bin'), self.working('single.bin')
        told, = gap_sweep.sweep(plain, self.targets, NAMES[:1], self.rows_of, self.fitting, self.groups, least)
        made, = gap_sweep.sweep(single, self.targets, NAMES[:1], self.rows_of, self.fitting, self.groups, at_the_end_first, single=True)
        self.assertEqual(len(asked), 2)   # asked once of the single reading and once of the double one
        self.assertEqual((made['arithmetic'], made['power'], made['state_after']), ('double', told['power'], told['state_after']))
        self.assertEqual(made['power_in_single'], max(group['stages'][-1]['power'] for group in made['read_in_single']))
        self.assertEqual(made['read'], told['read'])
        self.assertNotIn('unsolved', made['written'])
        self.assertEqual(plain.held(NAMES[0]).tobytes(), single.held(NAMES[0]).tobytes())

    def test_a_rule_that_takes_no_ridge_leaves_the_file_the_originals(self):
        working = self.working()
        told = gap_sweep.sweep(working, self.targets, NAMES, self.rows_of, self.fitting, self.groups, lambda name, read: None)
        self.assertTrue(all(entry['written'] is None for entry in told))
        self.assertEqual(working.kept()['model_sha256'], sha256(self.original.read_bytes()))

    def test_a_matrix_is_asked_what_the_ones_before_it_left(self):
        swept = gap_sweep.sweep(self.working('one.bin'), self.targets, NAMES, self.rows_of, self.fitting, self.groups, least)
        stood = gap_sweep.sweep(self.working('two.bin'), self.targets, NAMES, self.rows_of, self.fitting, self.groups, lambda name, read: None)
        self.assertIsNotNone(swept[0]['power'])
        self.assertEqual(swept[0]['read'][0]['as_it_stands'], stood[0]['read'][0]['as_it_stands'])   # the first matrix stands on the original either way
        self.assertNotEqual(swept[1]['read'][0]['as_it_stands']['all'], stood[1]['read'][0]['as_it_stands']['all'])

    def test_rows_of_another_state_or_of_other_tokens_are_refused_and_nothing_is_written(self):
        working = self.working()
        other = gap_state.identity('0' * 64, {})
        with self.assertRaises(gap_targets.Refused):
            gap_sweep.sweep(working, self.targets, NAMES, lambda name, file: self.rows_of(name, file, state=other), self.fitting, self.groups, least)
        tokens = dict(self.tokens, **{'answer-2': (self.tokens['answer-2'][0], self.tokens['answer-2'][1][::-1])})   # the same lengths, another text
        with self.assertRaises(gap_targets.Refused):
            gap_sweep.sweep(working, self.targets, NAMES, lambda name, file: self.rows_of(name, file, tokens=tokens), self.fitting, self.groups, least)
        with self.assertRaises(gap_targets.Refused):
            gap_sweep.sweep(working, self.targets, NAMES, self.rows_of, self.fitting[::-1], self.groups, least)
        self.assertEqual(working.kept()['model_sha256'], sha256(self.original.read_bytes()))

    def test_rows_left_unmarked_are_in_no_sum_and_no_reading(self):
        marked = self.targets.answer_of_rows() != 5   # the last answer kept out of the whole sweep
        told = gap_sweep.sweep(self.working(), self.targets, NAMES[:2], self.rows_of, self.fitting, [[0, 3], [1, 4], [2]], least, solved_on=marked)
        for entry in told:
            self.assertEqual(entry['rows'], int(marked.sum()))
            self.assertEqual(sum(group['rows'] for group in entry['read']), int(marked.sum()))
            self.assertTrue(all(5 not in group['answers'] for group in entry['read']))


class ASweepCrossedOverTheGroups(Swept):
    def files(self, tag=''):
        return [self.working(f'without-{number}{tag}.bin') for number in range(len(self.groups))]

    def rows_in(self, group):
        return torch.isin(self.targets.answer_of_rows(), torch.tensor(group))

    def test_every_file_is_read_on_its_own_group_and_writes_the_matrix_its_stage_read(self):
        workings = self.files()
        told = gap_sweep.crossed(workings, self.targets, NAMES, self.rows_of, self.fitting, self.groups, least)
        self.assertEqual([entry['matrix'] for entry in told], NAMES)
        self.assertTrue(any(entry['power'] is not None for entry in told))
        for number, working in enumerate(workings):
            before = gap_state.identity(sha256(self.original.read_bytes()), {})
            for entry in told:
                fold = entry['folds'][number]
                self.assertEqual(fold['without'], sorted(self.groups[number]))
                self.assertEqual(fold['read']['rows'], int(self.rows_in(self.groups[number]).sum()))
                self.assertEqual(fold['state_before'], before)
                if entry['power'] is None:
                    self.assertIsNone(fold['written'])
                    self.assertEqual(fold['state_after'], before)
                else:
                    stage = next(stage for stage in fold['read']['stages'] if stage['power'] == entry['power'])
                    self.assertEqual((fold['written']['weights_moved'], fold['written']['change_over_matrix']), (stage['weights_moved'], stage['change_over_matrix']))
                before = fold['state_after']
            self.assertEqual(working.identity(), before)
            self.assertEqual(working.kept()['identity'], before)
        self.assertEqual(len({working.identity()['sha256'] for working in workings}), len(workings))   # each was solved on other answers

    def test_a_file_leaves_less_of_the_targets_of_the_answers_it_was_never_solved_on(self):
        workings = self.files()
        stood = [self.left(working, self.rows_in(group)) for working, group in zip(workings, self.groups)]
        gap_sweep.crossed(workings, self.targets, NAMES, self.rows_of, self.fitting, self.groups, least)
        for working, group, before in zip(workings, self.groups, stood):
            self.assertLess(self.left(working, self.rows_in(group)), before)

    def test_what_a_group_asks_never_reaches_the_file_solved_without_it(self):
        fixed = lambda name, read: read[0]['stages'][len(read[0]['stages']) // 2]['power']   # a ridge that no group's request decides
        first = self.files('-as-asked')
        gap_sweep.crossed(first, self.targets, NAMES, self.rows_of, self.fitting, self.groups, fixed)
        asked, stands, mine = self.toy.through(self.toy.aimed)[1], self.toy.through(self.toy.first)[1], self.rows_in(self.groups[0])
        (self.root/'other').mkdir()
        other = artifact(self.root/'other', {merge: torch.where(mine[:, None], stands[merge], asked[merge]) for merge in asked})   # the first group asks to stay
        second = self.files('-asked-otherwise')
        gap_sweep.crossed(second, other, NAMES, self.rows_of, self.fitting, self.groups, fixed)
        self.assertNotEqual(first[0].kept()['model_sha256'], sha256(self.original.read_bytes()))
        self.assertEqual(first[0].file.read_bytes(), second[0].file.read_bytes())
        self.assertNotEqual(first[1].file.read_bytes(), second[1].file.read_bytes())
        self.assertNotEqual(first[2].file.read_bytes(), second[2].file.read_bytes())

    def test_the_file_solved_on_every_answer_is_swept_at_the_ridges_a_crossed_sweep_took(self):
        told = gap_sweep.crossed(self.files(), self.targets, NAMES, self.rows_of, self.fitting, self.groups, least)
        powers = {entry['matrix']: entry['power'] for entry in told}
        working = self.working()
        stood = self.left(working)
        swept = gap_sweep.sweep(working, self.targets, NAMES, self.rows_of, self.fitting, None, lambda name, read: powers[name])
        self.assertTrue(all(entry['read'] is None for entry in swept))
        self.assertEqual([entry['power'] for entry in swept], [powers[name] for name in NAMES])
        self.assertEqual([entry['written'] is None for entry in swept], [powers[name] is None for name in NAMES])
        self.assertLess(self.left(working), stood)

    def test_one_files_rows_of_another_state_are_refused_before_any_file_is_written(self):
        workings = self.files()
        other = gap_state.identity('0' * 64, {})
        with self.assertRaises(gap_targets.Refused):
            gap_sweep.crossed(workings, self.targets, NAMES, lambda name, file: self.rows_of(name, file, state=other if file is workings[2] else None),
                              self.fitting, self.groups, least)
        for working in workings:
            self.assertEqual(working.kept()['model_sha256'], sha256(self.original.read_bytes()))
        with self.assertRaises(ValueError):
            gap_sweep.crossed(workings[:2], self.targets, NAMES, self.rows_of, self.fitting, self.groups, least)
        with self.assertRaises(ValueError):
            gap_sweep.crossed([workings[0], workings[0], workings[1]], self.targets, NAMES, self.rows_of, self.fitting, self.groups, least)


class TheRuleThatTakesTheLeastHeldReading(unittest.TestCase):
    def group(self, stands, stages):
        return dict(as_it_stands=dict(all=stands), stages=[dict(power=power, all=left) for power, left in stages])

    def test_the_least_summed_reading_is_taken_among_the_powers_every_group_read(self):
        read = [self.group(10.0, [(3, 10.0), (2, 7.0), (1, 6.0), (0, 9.0)]), self.group(8.0, [(2, 6.0), (1, 6.5), (0, 1.0), (-1, 0.5)])]
        self.assertEqual(gap_sweep.least_held('a matrix', read), 0)   # 2: 13.0, 1: 12.5, 0: 10.0; 3 and -1 were not read by both

    def test_the_larger_ridge_is_taken_where_two_read_the_same(self):
        read = [self.group(10.0, [(2, 4.0), (1, 4.0), (0, 5.0)]), self.group(10.0, [(2, 4.0), (1, 4.0), (0, 5.0)])]
        self.assertEqual(gap_sweep.least_held('a matrix', read), 2)

    def test_no_ridge_is_taken_where_none_reads_under_the_matrix_as_it_stands(self):
        read = [self.group(5.0, [(1, 5.0), (0, 6.0)]), self.group(5.0, [(1, 5.0), (0, 4.5)])]
        self.assertIsNone(gap_sweep.least_held('a matrix', read))   # 1: 10.0, as it stands; 0: 10.5
        self.assertIsNone(gap_sweep.least_held('a matrix', [self.group(5.0, [(1, 4.0)]), self.group(5.0, [(0, 4.0)])]))   # no power read by both


if __name__ == '__main__':
    unittest.main()
