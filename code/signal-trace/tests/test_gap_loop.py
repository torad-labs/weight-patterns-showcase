"""Two passes of a correction on the sweep tests' made-up model. Each pass is solved on the rows of answers the model wrote itself: other
lengths than the reference's, laid on it by pairs, as a capture and the record of its pairs hold them. The second pass starts from the
state the first reached. No model, no card. Nothing here reads what an answer says: an answer's tokens are named by their sha256 alone,
to hold a reading's rows to the capture the requests were laid on."""
import json
import unittest

import numpy as np
import torch

from pipeline.weight_edit import context_score, gap_requests, gap_rows, gap_run, gap_state, gap_sweep, gap_targets
from tests.test_gap_requests import path
from tests.test_gap_sweep import ANSWERS, NAMES, SPACE, WIDTH, Swept, Toy, artifact, laid as reference_rows, sha256

F8 = torch.float64
RULE = 'least held'
FIRST, SECOND = {1: 14, 2: 8, 5: 11}, {0: 13, 1: 9, 2: 12, 4: 17}   # the own steps of the answers that changed, before each pass: the reference's are 10 + the answer's number


def written(seed, lengths):
    """Answers a model wrote itself: `lengths` gives the own steps of the answers that changed, by number; every other answer is written
    as the reference wrote it. Each answer's own tokens, and its pairs on the reference's steps."""
    _, tokens = reference_rows()
    own, pairs = {}, {}
    for number, each in enumerate(ANSWERS):
        if number in lengths:
            own[each['id']] = [1000 * (seed + 1) + 50 * number + step for step in range(lengths[number])]
            pairs[each['id']] = path(10 * seed + number, lengths[number], each['steps'])
        else:
            own[each['id']] = list(tokens[each['id']][1])
            pairs[each['id']] = np.column_stack([np.arange(each['steps'])] * 2)
    return own, pairs


def captured(folder, targets, own, pairs, model_sha256):
    """A capture of a model's own answers and the record of its pairs against a target, in the form the readers write them."""
    capture, files, changed, unchanged = folder/'capture', {}, {}, []
    for each in targets.answers:
        name = each['id']
        (capture/'own'/name).mkdir(parents=True)
        (capture/'own'/name/'answer.json').write_text(json.dumps(dict(tokens=own[name])))
        np.save(capture/'own'/name/'pairs-original.npy', pairs[name])
        files[name] = {file: sha256((capture/'own'/name/file).read_bytes()) for file in ('answer.json', 'pairs-original.npy')}
        if gap_targets.of_tokens(own[name]) == each['text_sha256']:
            unchanged.append(name)
        else:
            changed[name] = dict(current_text_sha256=gap_targets.of_tokens(own[name]), original_text_sha256=each['text_sha256'], steps=len(own[name]), original_steps=each['steps'],
                                 pairs=pairs[name].tolist(), pairs_sha256=files[name]['pairs-original.npy'], answer_json_sha256=files[name]['answer.json'],
                                 original_computation=dict(sha256='made up'))
    text = json.dumps(dict(model_sha256=model_sha256, files=files)).encode()
    (capture/'own'/'text.json').write_bytes(text)
    (folder/'correspondence.json').write_text(json.dumps(dict(
        format=gap_requests.FORM, basis=gap_requests.BASIS, reading_sha256='made up', target_manifest_sha256=targets.sha256, protocol=dict(sha256='made up'),
        model_sha256=model_sha256, capture=dict(text_json_sha256=sha256(text)), answers=changed, unchanged=unchanged)))
    return folder/'correspondence.json', capture


class Own(Toy):
    """The made-up model on answers of its own. A row begins where the reference's rows it is laid on begin (their mean, and a little of
    its own), and the model's parts are the reference toy's: the same matrices, scales and last merges."""

    def __init__(self, toy, laid, seed):
        made = torch.Generator().manual_seed(seed)
        own, there = torch.as_tensor(laid.pairs).T
        lays = torch.bincount(own, minlength=laid.rows)
        mean = lambda values: torch.zeros(laid.rows, values.shape[1], dtype=values.dtype).index_add_(0, own, values[there]) / lays[:, None].to(values.dtype)
        self.start = mean(toy.start) + 0.05 * torch.randn(laid.rows, WIDTH, generator=made, dtype=F8)
        self.mix, self.gain, self.first, self.aimed = toy.mix, toy.gain, toy.first, toy.aimed
        together = torch.zeros(laid.rows, dtype=torch.bool)
        together[::4] = True
        self.last = [dict(each, t=mean(each['t']), together=together) for each in toy.last]
        self.every = torch.arange(laid.rows)


class Repeated(Swept):
    """The sweep tests' model and target, with what a pass on the model's own answers is given."""

    def setUp(self):
        super().setUp()
        self.sha256 = sha256(self.original.read_bytes())
        self.members = [dict(id=each['id'], steps=each['steps'], question=each['question'], tokens=self.tokens[each['id']][0], recorded=self.tokens[each['id']][1]) for each in ANSWERS]
        self.histories = {}

    def laid_on(self, number, lengths, model_sha256, seed=None, run='run'):
        """The capture a pass is given of the model it starts from, where gap_run looks for it, and the target laid on it."""
        at = gap_run.of_pass(self.root/run, number)
        own, pairs = written(number if seed is None else seed, lengths)
        record, capture = captured(at['sweep'].parent, self.targets, own, pairs, model_sha256)
        self.assertEqual((record, capture), (at['correspondence'], at['capture']))
        laid = gap_requests.Laid.read(self.targets, record, capture)
        self.histories[id(laid)] = pairs
        return laid

    def rows_on(self, toy, laid):
        """A source of rows on the model's own answers: the toy's rows, with the inventory a pass on those answers records."""
        answers, tokens = gap_rows.lying(gap_rows.on_own(self.members, laid.tokens))

        def rows_of(name, working):
            rows = toy.through(self.held(working))[0][name]
            return dict(rows, gain=toy.gain[name], space=SPACE, state=working.identity(), answers=answers, tokens=tokens,
                        last=toy.last[int(name.split('.')[1])] if name.endswith('ffn_down.weight') else None)
        return rows_of

    def scored(self, toy, laid, working):
        """What the file leaves of the target on the model's own answers, merge by merge, as the comparison sums it: each answer's steps by
        its pairs and its question's positions one on one (whole_context_score.score), each through context_score.paired_loss."""
        told = {}
        for merge, state in toy.through(self.held(working))[1].items():
            arrays = self.targets.nodes[merge].arrays()
            size = state.norm(dim=1)
            unit, log_size, total = (state / size[:, None]).numpy(), torch.log(size).numpy(), 0.0
            for now, original in zip(laid.answers, self.targets.answers):
                for first, count, pairs in (('answer_rows_from', 'steps', self.histories[id(laid)][now['id']]), ('question_rows_from', 'question', np.column_stack([np.arange(now['question'])] * 2))):
                    mine, theirs = slice(now[first], now[first] + now[count]), slice(original[first], original[first] + original[count])
                    term = context_score.paired_loss(unit[mine], log_size[mine], arrays['unit'][theirs], arrays['log_size'][theirs], arrays['loss_weight'][theirs], arrays['status'][theirs], pairs)
                    self.assertTrue(term['complete'])
                    total += term['direction'] + term['size']
            told[merge] = total
        return told


class APassOnTheModelsOwnAnswers(Repeated):
    def test_answers_written_as_the_reference_wrote_them_are_swept_as_the_target_itself(self):
        laid = self.laid_on(1, {}, self.sha256)
        self.assertEqual((laid.bound['changed'], laid.bound['unchanged'], laid.rows), ([], sorted(self.fitting), self.targets.rows))
        self.assertTrue(np.array_equal(laid.pairs[np.argsort(laid.pairs[:, 0])], np.column_stack([np.arange(laid.rows)] * 2)))
        one, two = self.working('laid.bin'), self.working('plain.bin')
        on_own = gap_sweep.sweep(one, laid, NAMES, self.rows_of, self.fitting, self.groups, gap_sweep.least_held)
        plain = gap_sweep.sweep(two, self.targets, NAMES, self.rows_of, self.fitting, self.groups, gap_sweep.least_held)
        self.assertTrue(any(entry['power'] is not None for entry in plain))
        self.assertEqual([entry['power'] for entry in on_own], [entry['power'] for entry in plain])
        self.assertEqual(one.file.read_bytes(), two.file.read_bytes())
        for name in NAMES:
            for told in laid.carried_at(name).values():
                self.assertLess(told['dispersion']['direction'] + told['dispersion']['size'], 1e-24)   # each row lies on one row: the rows differ by nothing among themselves

    def test_the_rows_are_the_own_answers_rows_and_every_row_of_both_histories_is_laid(self):
        laid = self.laid_on(1, FIRST, self.sha256)
        steps = [FIRST.get(number, each['steps']) for number, each in enumerate(ANSWERS)]
        self.assertEqual([each['steps'] for each in laid.answers], steps)
        self.assertEqual(laid.rows, sum(steps) + sum(each['question'] for each in ANSWERS))
        self.assertNotEqual(laid.rows, self.targets.rows)
        self.assertEqual(sorted(set(laid.pairs[:, 0].tolist())), list(range(laid.rows)))
        self.assertEqual(sorted(set(laid.pairs[:, 1].tolist())), list(range(self.targets.rows)))
        self.assertEqual((laid.bound['changed'], laid.bound['model_sha256']), (sorted(ANSWERS[number]['id'] for number in FIRST), self.sha256))
        answer = laid.answer_of_rows()
        for number, each in enumerate(laid.answers):
            self.assertEqual(int((answer == number).sum()), each['steps'] + each['question'])
            own, there = laid.pairs[np.isin(laid.pairs[:, 0], torch.nonzero(answer == number).ravel().numpy())].T
            self.assertTrue(bool((self.targets.answer_of_rows()[there] == number).all()))   # no row is laid on another answer's
        self.assertEqual(laid.sha256, self.targets.sha256)

    def test_rows_are_held_to_the_capture_and_never_to_the_references_text(self):
        laid = self.laid_on(1, FIRST, self.sha256)
        answers, tokens = gap_rows.lying(gap_rows.on_own(self.members, laid.tokens))
        laid.held_to(answers, tokens, self.fitting)
        with self.assertRaises(gap_targets.Refused):   # the same rows are not the reference's: the target itself refuses them
            self.targets.held_to(answers, tokens, self.fitting)
        with self.assertRaises(gap_targets.Refused):   # and the reference's rows are not the capture's
            laid.held_to(self.answers, self.tokens, self.fitting)
        changed = ANSWERS[1]['id']
        for why, others in (('the same length, another text', dict(tokens, **{changed: (tokens[changed][0], tokens[changed][1][::-1])})),
                            ('another question', dict(tokens, **{changed: (tokens[changed][0][::-1] + [7], tokens[changed][1])}))):
            with self.assertRaises(gap_targets.Refused, msg=why):
                laid.held_to(answers, others, self.fitting)
        with self.assertRaises(gap_targets.Refused):
            laid.held_to(answers, tokens, self.fitting[::-1])
        working = self.working()
        with self.assertRaises(gap_targets.Refused):   # a sweep given the reference's rows for requests laid on the own ones writes nothing
            gap_sweep.sweep(working, laid, NAMES, self.rows_of, self.fitting, self.groups, gap_sweep.least_held)
        self.assertEqual(working.kept()['model_sha256'], self.sha256)

    def test_what_a_matrix_reads_of_its_rows_is_the_comparisons_sum_at_its_merges(self):
        laid = self.laid_on(1, FIRST, self.sha256)
        toy, working = Own(self.toy, laid, 5), self.working()
        scored, rows_of = self.scored(toy, laid, working), self.rows_on(toy, laid)
        for name in NAMES:
            given = rows_of(name, working)
            matrix = gap_targets.matrix(laid, name, given['x'], given['incoming'], torch.from_numpy(working.held(name)), given['gain'], SPACE, given['last'])
            read, carried = matrix.read(matrix.w), laid.carried_at(name)
            self.assertEqual(matrix.x.shape[0], laid.rows)
            for which, mine in (('own', read.get('own_merge', read['all'])), ('layer_final', read.get('last_merge'))):
                if which not in carried:
                    self.assertIsNone(mine)
                    continue
                told = carried[which]
                self.assertGreater(told['dispersion']['direction'], 0.0)   # some own row lies on several reference rows that differ among themselves
                self.assertAlmostEqual((mine + told['dispersion']['direction'] + told['dispersion']['size']) / scored[told['merge']], 1.0, places=9, msg=f'{name} {which}')
                self.assertAlmostEqual(told['mass']['laid'] / told['mass']['reference'], 1.0, places=12)
                self.assertAlmostEqual(told['mass']['reference'] / self.targets.rows, 1.0, places=12)   # the fixture weighs every reference row alike, at one
                self.assertEqual((told['asking'], told['pairs']), (laid.rows, len(laid.pairs)))

    def test_a_sweep_on_the_own_answers_leaves_less_of_the_comparison(self):
        laid = self.laid_on(1, FIRST, self.sha256)
        toy, working = Own(self.toy, laid, 5), self.working()
        stood = sum(self.scored(toy, laid, working).values())
        told = gap_sweep.sweep(working, laid, NAMES, self.rows_on(toy, laid), self.fitting, self.groups, gap_sweep.least_held)
        self.assertTrue(any(entry['power'] is not None for entry in told))
        self.assertTrue(all(entry['rows'] == laid.rows for entry in told))
        self.assertLess(sum(self.scored(toy, laid, working).values()), stood)

    def test_a_pass_takes_only_a_capture_held_to_the_declared_reader_protocol(self):
        self.laid_on(1, FIRST, self.sha256)
        at = gap_run.of_pass(self.root/'run', 1)
        laid = gap_run.laid_for(self.targets, at, dict(capture_protocol_sha256='made up'))   # the protocol the fixture's record names
        self.assertEqual((laid.bound['protocol_sha256'], laid.rows), ('made up', gap_requests.Laid.read(self.targets, at['correspondence'], at['capture']).rows))
        for asked in (dict(capture_protocol_sha256='another'), dict()):
            with self.assertRaises(gap_targets.Refused):
                gap_run.laid_for(self.targets, at, asked)

    def test_a_record_or_a_capture_that_is_not_what_it_says_is_refused(self):
        self.laid_on(1, FIRST, self.sha256)
        at = gap_run.of_pass(self.root/'run', 1)
        record, own = json.loads(at['correspondence'].read_text()), at['capture']/'own'
        changed, same = ANSWERS[1]['id'], ANSWERS[0]['id']
        other = self.root/'elsewhere'
        other.mkdir()
        others = artifact(other, self.toy.through(self.toy.first)[1])

        def refused(why, told=None, targets=None):
            path = self.root/'told.json'
            path.write_text(json.dumps(record if told is None else told))
            with self.assertRaises(gap_targets.Refused, msg=why):
                gap_requests.Laid.read(self.targets if targets is None else targets, path, at['capture'])

        refused('another target', targets=others)
        refused('another form', dict(record, format='whole-gap-correspondence/1'))
        refused('another basis', dict(record, basis='position'))
        refused('another capture', dict(record, capture=dict(text_json_sha256='0' * 64)))
        refused('another model', dict(record, model_sha256='0' * 64))
        refused('an answer left out', dict(record, unchanged=record['unchanged'][1:]))
        refused('an answer named twice', dict(record, unchanged=[*record['unchanged'], changed]))
        refused('a changed answer named unchanged', dict(record, answers={name: held for name, held in record['answers'].items() if name != changed}, unchanged=[*record['unchanged'], changed]))
        for key, value in (('pairs', record['answers'][changed]['pairs'][::-1]), ('pairs_sha256', '0' * 64), ('steps', 3), ('original_steps', 3), ('current_text_sha256', '0' * 64),
                           ('original_text_sha256', '0' * 64), ('answer_json_sha256', '0' * 64)):
            refused(key, dict(record, answers=dict(record['answers'], **{changed: dict(record['answers'][changed], **{key: value})})))
        for name, file in ((changed, 'answer.json'), (same, 'answer.json'), (changed, 'pairs-original.npy')):
            held = (own/name/file).read_bytes()
            (own/name/file).write_bytes(held + b' ')
            refused(f'{name} {file} changed since the capture closed')
            (own/name/file).write_bytes(held)
        gap_requests.Laid.read(self.targets, at['correspondence'], at['capture'])   # as it was written, it is taken

    def test_pairs_that_are_no_whole_path_of_an_answer_are_refused(self):
        own, pairs = written(1, FIRST)
        changed = ANSWERS[1]['id']
        whole = pairs[changed]
        for why, wrong in (('a step lost', whole[whole[:, 0] != 3]), ('begun late', whole[1:]), ('backwards', whole[::-1]), ('of another length', path(3, FIRST[1] + 1, ANSWERS[1]['steps']))):
            with self.assertRaises(gap_targets.Refused, msg=why):
                gap_requests.Laid(self.targets, own, dict(pairs, **{changed: wrong}))
        with self.assertRaises(gap_targets.Refused):
            gap_requests.Laid(self.targets, {name: tokens for name, tokens in own.items() if name != changed}, pairs)
        gap_requests.Laid(self.targets, own, pairs)


class ASecondPassFromTheStateTheFirstReached(Repeated):
    def first_pass(self, run='run'):
        laid = self.laid_on(1, FIRST, self.sha256, run=run)
        toy = Own(self.toy, laid, 5)
        sweep = gap_run.of_pass(self.root/run, 1)['sweep']
        working, done = gap_run.run(sweep, self.original, self.sha256, self.bindings, laid, NAMES, self.rows_on(toy, laid), self.fitting, self.groups, RULE)
        return working, done, gap_run.begins(self.root/run, dict(start='original'), 2, self.root)

    def second(self, start, run='run', seed=None):
        laid = self.laid_on(2, SECOND, start['kept']['model_sha256'], seed=seed, run=run)
        toy = Own(self.toy, laid, 6)
        return laid, self.rows_on(toy, laid), gap_run.of_pass(self.root/run, 2)['sweep']

    def run_second(self, start, laid, rows_of, sweep, until=None):
        return gap_run.run(sweep, self.original, self.sha256, self.bindings, laid, NAMES, rows_of, self.fitting, self.groups, RULE, until, start=start)

    def test_the_second_pass_starts_where_the_first_ended_on_the_answers_that_state_wrote(self):
        first, done, start = self.first_pass()
        self.assertTrue(any(record['power'] is not None for record in done))
        self.assertEqual(start['kept'], json.loads(json.dumps(first.kept())))
        self.assertEqual(done[0]['state_before'], gap_state.identity(self.sha256, {}))
        held = first.file.read_bytes()
        laid, rows_of, sweep = self.second(start)
        stood = sum(self.scored(Own(self.toy, laid, 6), laid, first).values())
        working, records = self.run_second(start, laid, rows_of, sweep)
        self.assertEqual(first.file.read_bytes(), held)   # the state a pass starts from is only read
        self.assertEqual(records[0]['state_before'], first.identity())
        self.assertEqual(working.started(), first.identity())
        self.assertTrue(any(record['power'] is not None for record in records))
        self.assertLess(sum(self.scored(Own(self.toy, laid, 6), laid, working).values()), stood)
        described = json.loads((sweep/'sweep.json').read_text())
        self.assertEqual(described['start'], dict(identity=first.identity(), model_sha256=sha256(held)))
        self.assertEqual((described['laid']['bound']['model_sha256'], described['laid']['rows']), (sha256(held), laid.rows))
        self.assertEqual(described['original_sha256'], self.sha256)
        swept = json.loads((sweep/'swept.json').read_text())
        self.assertEqual(swept['last_state']['identity']['original_sha256'], self.sha256)   # every state is named from the original, whatever it started from
        self.assertEqual(swept['last_state']['model_sha256'], sha256(working.file.read_bytes()))
        for record in records:
            self.assertEqual(sorted(record['laid']), ['layer_final', 'own'] if record['matrix'].endswith('ffn_down.weight') else ['own'])
            self.assertEqual(record['rows'], laid.rows)
        third = gap_run.begins(self.root/'run', dict(start='original'), 3, self.root)
        self.assertEqual((third['file'], third['kept']), (working.file, swept['last_state']))

    def test_a_second_pass_that_was_stopped_ends_as_one_made_whole(self):
        _, _, start = self.first_pass()
        laid, rows_of, sweep = self.second(start)
        whole, told = self.run_second(start, laid, rows_of, self.root/'whole'/'sweep')
        self.assertIn(NAMES[1], start['kept']['changed'])   # the matrix stopped at below is one the first pass had written
        self.assertIsNotNone(told[1]['power'])
        ends = lambda: self.assertEqual(((sweep/'working.gguf').read_bytes(), json.loads((sweep/'swept.json').read_text())['last_state']),
                                        (whole.file.read_bytes(), json.loads((self.root/'whole'/'sweep'/'swept.json').read_text())['last_state']))
        self.run_second(start, laid, rows_of, sweep, until=1)   # stopped between two matrices
        self.assertFalse((sweep/'swept.json').exists())
        working = gap_state.Working.taken_up(sweep/'working.gguf', self.original, self.bindings)
        gap_sweep.sweep(working, laid, [NAMES[1]], rows_of, self.fitting, self.groups, gap_sweep.least_held)   # written, and stopped before its record
        self.assertEqual(sorted(each.name for each in (sweep/'matrices').glob('*.json')), [f'00-{NAMES[0]}.json'])
        _, done = self.run_second(start, laid, rows_of, sweep, until=1)
        self.assertEqual(done[1]['state_after'], told[1]['state_after'])
        beside = gap_state.Working.beside(sweep/'working.gguf')
        manifest = json.loads(beside.read_text())
        manifest['writing'] = NAMES[2]
        beside.write_text(json.dumps(manifest))
        raw, at = bytearray((sweep/'working.gguf').read_bytes()), self.bindings[NAMES[2]]['offset_bytes']
        raw[at:at + 6] = b'\x7f' * 6   # half a write
        (sweep/'working.gguf').write_bytes(raw)
        self.run_second(start, laid, rows_of, sweep)
        ends()
        _, again = self.run_second(start, laid, rows_of, sweep)   # done: taken up and left as it is
        self.assertEqual([record['state_after'] for record in again], [record['state_after'] for record in told])
        ends()

    def test_a_pass_on_a_capture_of_another_model_or_taken_up_as_another_pass_is_refused(self):
        first, _, start = self.first_pass()
        on_the_original = self.laid_on(2, SECOND, self.sha256, run='elsewhere')
        with self.assertRaises(gap_targets.Refused):   # requests laid on a capture of the original, for a pass that starts from another state
            self.run_second(start, on_the_original, self.rows_on(Own(self.toy, on_the_original, 6), on_the_original), self.root/'refused'/'sweep')
        self.assertFalse((self.root/'refused').exists())
        laid, rows_of, sweep = self.second(start)
        with self.assertRaises(gap_targets.Refused):   # and requests laid on that state's capture, for a sweep from the original
            gap_run.run(self.root/'refused'/'sweep', self.original, self.sha256, self.bindings, laid, NAMES, rows_of, self.fitting, self.groups, RULE)
        self.run_second(start, laid, rows_of, sweep, until=1)
        before = ((sweep/'working.gguf').read_bytes(), (sweep/'sweep.json').read_bytes(), sorted(each.name for each in (sweep/'matrices').glob('*.json')))
        other, other_rows, _ = self.second(start, run='other', seed=9)   # the same state captured with other pairs
        with self.assertRaises(gap_targets.Refused):
            self.run_second(start, other, other_rows, sweep)
        moved = self.working('moved.bin')
        moved.put(NAMES[3], self.toy.aimed[NAMES[3]].numpy())
        elsewhere = dict(file=moved.file, kept=moved.kept())
        there, there_rows, _ = self.second(elsewhere, run='there')
        with self.assertRaises(gap_targets.Refused):   # another start, with its own capture: another sweep than the folder holds
            self.run_second(elsewhere, there, there_rows, sweep)
        self.assertEqual(((sweep/'working.gguf').read_bytes(), (sweep/'sweep.json').read_bytes(), sorted(each.name for each in (sweep/'matrices').glob('*.json'))), before)
        self.run_second(start, laid, rows_of, sweep)

    def test_where_a_pass_lies_and_what_it_starts_from(self):
        run = self.root/'run'
        self.assertEqual(gap_run.of_pass(run, 3), dict(capture=run/'loop'/'3'/'capture', correspondence=run/'loop'/'3'/'correspondence.json', sweep=run/'loop'/'3'/'sweep'))
        for wrong in (0, -1, '2', 1.0, None):
            with self.assertRaises(gap_targets.Refused):
                gap_run.of_pass(run, wrong)
        self.assertIsNone(gap_run.begins(run, dict(start='original'), 1, self.root))
        kept = dict(identity=gap_state.identity(self.sha256, {}), model_sha256=self.sha256, changed={}, every_other_byte_is_the_originals=True)
        self.assertEqual(gap_run.begins(run, dict(start=dict(file='kept/model.gguf', kept=kept)), 1, self.root), dict(file=self.root/'kept'/'model.gguf', kept=kept))
        for wrong in ('the original', None, dict(file='kept/model.gguf'), dict(file='kept/model.gguf', kept=kept, more=1)):
            with self.assertRaises(gap_targets.Refused):
                gap_run.begins(run, dict(start=wrong), 1, self.root)
        with self.assertRaises(gap_targets.Refused):   # a declaration that names no start
            gap_run.begins(run, {}, 1, self.root)
        with self.assertRaises(gap_targets.Refused):   # no first pass swept to its last matrix: nothing for a second to start from
            gap_run.begins(run, dict(start='original'), 2, self.root)
        laid = self.laid_on(1, FIRST, self.sha256)
        rows_of = self.rows_on(Own(self.toy, laid, 5), laid)
        sweep = gap_run.of_pass(run, 1)['sweep']
        gap_run.run(sweep, self.original, self.sha256, self.bindings, laid, NAMES, rows_of, self.fitting, self.groups, RULE, 2)
        with self.assertRaises(gap_targets.Refused):   # half swept is not a state to start from
            gap_run.begins(run, dict(start='original'), 2, self.root)
        working, _ = gap_run.run(sweep, self.original, self.sha256, self.bindings, laid, NAMES, rows_of, self.fitting, self.groups, RULE)
        start = gap_run.begins(run, dict(start='original'), 2, self.root)
        self.assertEqual((start['file'], start['kept']['identity']), (working.file, working.identity()))


if __name__ == '__main__':
    unittest.main()
