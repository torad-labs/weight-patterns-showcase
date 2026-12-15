"""A whole-gap target artifact as a fixture: two answers of unequal lengths, six merges of two layers, made-up values. No model, no card.
The fixture exercises the interface (records/development/2026-11-14-whole-gap-targets/FORMAT.md); it is no target of anything."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.weight_edit import field, gap_targets, tube

F8 = torch.float64
WIDTH, SMALL, WIDE = 6, 3, 9
ANSWERS = (dict(id='first', steps=3, question=2, prompt=[5, 9], text=[7, 1, 4]), dict(id='second', steps=5, question=4, prompt=[5, 9, 2, 8], text=[3, 3, 6, 1, 0]))
ROWS = sum(each['steps'] + each['question'] for each in ANSWERS)
RESIDUAL, TERMINAL = 'residual state', 'terminal state as output normalization passes it on'
SCHEMA = [dict(merge=3 * layer + part, connection=f'made-up:{layer}:{kind}', layer=layer, kind=kind, width=WIDTH, space=RESIDUAL)
          for layer in (0, 1) for part, kind in enumerate(('attention', 'feedforward', 'layer'))]
SCHEMA[-1]['space'] = TERMINAL
REASONS = {'1': dict(reason='no correct answer has a row at this place', source='made up'), '3': dict(reason='the reference has no size here', source='made up')}
sha256 = lambda raw: hashlib.sha256(raw).hexdigest()


def answers_laid():
    out, answer_from, question_from = [], 0, sum(each['steps'] for each in ANSWERS)
    for each in ANSWERS:
        out.append(dict(id=each['id'], steps=each['steps'], question=each['question'], answer_rows_from=answer_from, question_rows_from=question_from,
                        prompt_sha256=gap_targets.of_tokens(each['prompt']), text_sha256=gap_targets.of_tokens(each['text']), source='made up'))
        answer_from, question_from = answer_from + each['steps'], question_from + each['question']
    return out


def node_arrays(seed, unknown=(), direction_alone=(), size_alone=(), unequal=()):
    """One merge's four arrays: every row resolved with one coefficient for both channels, but the rows named."""
    made = np.random.default_rng(seed)
    unit = made.standard_normal((ROWS, WIDTH))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    log_size, weight, status = made.standard_normal(ROWS), np.repeat(made.uniform(0.5, 2.0, (ROWS, 1)), 2, 1), np.zeros((ROWS, 2), dtype='<i4')
    for rows, columns, code in ((unknown, (0, 1), 1), (direction_alone, (1,), 3), (size_alone, (0,), 1)):
        for column in columns:
            status[list(rows), column] = code
    weight[list(unequal), 1] *= 2
    weight[status > 0] = 0
    unit[status[:, 0] > 0], log_size[status[:, 1] > 0] = np.nan, np.nan
    return {'unit.npy': unit.astype('<f8'), 'log_size.npy': log_size.astype('<f8'), 'loss_weight.npy': weight.astype('<f8'), 'status.npy': status}


def fixture_arrays():
    every = range(ROWS)
    return {0: node_arrays(0), 1: node_arrays(1, unknown=(0, 4, 9)), 2: node_arrays(2, unknown=(1, 9, 13)), 3: node_arrays(3, direction_alone=(2, 3), size_alone=(6,)),
            4: node_arrays(4, unequal=(5, 7)), 5: node_arrays(5, unknown=every)}


def write(root, arrays, name='targets', schema=SCHEMA, answers=None, change=lambda manifest: None, nodes=None):
    """A target artifact under root/name, with the records it is bound to beside it. `change` edits the manifest before it is written."""
    folder = root/name
    folder.mkdir()
    records = {}
    for what, held in (('objective', dict(made_up='objective')), ('factory', dict(made_up='factory')), ('observation_schema', dict(merges=schema))):
        (root/f'{name}-{what}.json').write_text(json.dumps(held))
        records[what] = dict(record=f'{name}-{what}.json', sha256=sha256((root/f'{name}-{what}.json').read_bytes()))
    row_map = json.dumps(dict(order='all_answers_then_all_questions', rows=ROWS, answers=answers_laid() if answers is None else answers)).encode()
    (folder/'row-map.json').write_bytes(row_map)
    described = []
    for merge in (schema if nodes is None else nodes):
        (folder/'nodes'/str(merge['merge'])).mkdir(parents=True, exist_ok=True)
        files = {}
        for file, values in arrays[merge['merge']].items():
            path = folder/'nodes'/str(merge['merge'])/file
            np.save(path, values)
            files[file] = dict(file=f"nodes/{merge['merge']}/{file}", sha256=sha256(path.read_bytes()), shape=list(values.shape), dtype=values.dtype.str)
        described.append(dict(merge, files=files))
    manifest = dict(format='whole-gap-targets/1', purpose='fixture', **records, row_map=dict(file='row-map.json', sha256=sha256(row_map)), rows=ROWS,
                    status_reasons=dict(REASONS), nodes=described,
                    matrix_nodes={'blk.0.attn_output.weight': dict(own=0), 'blk.0.ffn_down.weight': dict(own=1, layer_final=2),
                                  'blk.1.attn_output.weight': dict(own=3), 'blk.1.ffn_down.weight': dict(own=4, layer_final=5)})
    change(manifest)
    (folder/'target.json').write_text(json.dumps(manifest))
    return folder


class ATargetArtifactHeldToItsFormat(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.tokens = {each['id']: (each['prompt'], each['text']) for each in ANSWERS}
        self.rows_record = [{key: each[key] for key in ('id', 'steps', 'question', 'answer_rows_from', 'question_rows_from')} for each in answers_laid()]

    def tearDown(self):
        self.temporary.cleanup()

    def refused(self, name, **how):
        with self.assertRaises(gap_targets.Refused, msg=name):
            targets = gap_targets.read(write(self.root, how.pop('arrays', fixture_arrays()), name=name, **how), self.root)
            for node in targets.nodes.values():
                node.arrays()

    def test_the_fixture_reads_with_every_merge_and_its_coverage(self):
        targets = gap_targets.read(write(self.root, fixture_arrays()), self.root)
        self.assertEqual(list(targets.nodes), [0, 1, 2, 3, 4, 5])
        self.assertEqual(targets.nodes[1].coverage(), dict(rows=ROWS, direction=dict(resolved=ROWS - 3, unknown={'1': 3}), size=dict(resolved=ROWS - 3, unknown={'1': 3})))
        self.assertEqual(targets.nodes[3].coverage()['direction'], dict(resolved=ROWS - 1, unknown={'1': 1}))
        self.assertEqual(targets.nodes[3].coverage()['size'], dict(resolved=ROWS - 2, unknown={'3': 2}))
        self.assertEqual(targets.nodes[5].coverage()['direction']['resolved'], 0)   # a merge with nothing known is still a merge of the artifact
        self.assertEqual(targets.answer_of_rows().tolist(), [0] * 3 + [1] * 5 + [0] * 2 + [1] * 4)
        own, final = targets.of_matrix('blk.0.ffn_down.weight')
        self.assertEqual((own.merge, final.merge), (1, 2))
        self.assertIsNone(targets.of_matrix('blk.0.attn_output.weight')[1])

    def test_the_rows_must_be_the_artifacts_rows(self):
        targets = gap_targets.read(write(self.root, fixture_arrays()), self.root)
        fitting = [each['id'] for each in ANSWERS]
        targets.held_to(self.rows_record, self.tokens, fitting)
        other_text = dict(self.tokens, second=(self.tokens['second'][0], [3, 3, 6, 1, 9]))   # other tokens, the same lengths
        other_prompt = dict(self.tokens, first=([5, 8], self.tokens['first'][1]))
        moved = [dict(self.rows_record[0], question_rows_from=9), self.rows_record[1]]
        for answers, tokens, declared in ((self.rows_record, other_text, fitting), (self.rows_record, other_prompt, fitting), (self.rows_record[::-1], self.tokens, fitting),
                                          (self.rows_record, self.tokens, fitting[::-1]), (self.rows_record, self.tokens, fitting + ['third']),
                                          (self.rows_record, self.tokens, fitting[:1]), (self.rows_record[:1], self.tokens, fitting), (moved, self.tokens, fitting)):
            with self.assertRaises(gap_targets.Refused):
                targets.held_to(answers, tokens, declared)

    def test_a_manifest_that_is_not_the_formats_is_refused(self):
        self.refused('another-format', change=lambda manifest: manifest.update(format='whole-gap-targets/2'))
        self.refused('no-purpose', change=lambda manifest: manifest.update(purpose='run'))
        self.refused('a-field-missing', change=lambda manifest: manifest.pop('matrix_nodes'))
        self.refused('a-merge-missing', nodes=SCHEMA[:-1])
        self.refused('a-merge-twice', nodes=SCHEMA[:2] + SCHEMA[1:])
        self.refused('merges-out-of-order', nodes=SCHEMA[:1] + [SCHEMA[2], SCHEMA[1]] + SCHEMA[3:])
        self.refused('another-width', change=lambda manifest: manifest['nodes'][1].update(width=WIDTH + 1))
        self.refused('a-reason-missing', change=lambda manifest: manifest['status_reasons'].pop('3'))
        self.refused('a-matrix-on-no-merge', change=lambda manifest: manifest['matrix_nodes'].update({'blk.0.attn_output.weight': dict(own=17)}))
        self.refused('rows-miscounted', change=lambda manifest: manifest.update(rows=ROWS + 1))
        laid = answers_laid()
        laid[1]['answer_rows_from'] += 1   # a hole after the first answer's steps
        self.refused('rows-with-a-hole', answers=laid)
        self.refused('an-answer-twice', answers=[answers_laid()[0], dict(answers_laid()[1], id='first')])

    def test_a_record_or_an_array_that_changed_after_it_was_bound_is_refused(self):
        folder = write(self.root, fixture_arrays(), name='bound')
        gap_targets.read(folder, self.root).nodes[0].arrays()
        (self.root/'bound-factory.json').write_text(json.dumps(dict(made_up='another factory')))
        with self.assertRaises(gap_targets.Refused):
            gap_targets.read(folder, self.root)
        folder = write(self.root, fixture_arrays(), name='array')
        values = np.load(folder/'nodes/0/log_size.npy')
        values[0] += 1
        np.save(folder/'nodes/0/log_size.npy', values)
        with self.assertRaises(gap_targets.Refused):
            gap_targets.read(folder, self.root).nodes[0].arrays()

    def test_arrays_of_another_shape_or_type_and_statuses_that_contradict_their_values_are_refused(self):
        def changed(merge, file, how):
            arrays = fixture_arrays()
            arrays[merge][file] = how(arrays[merge][file])
            return arrays

        def at(row, column, value):
            def how(values):
                values = values.copy()
                values[row, column] = value
                return values
            return how

        self.refused('unit-narrower', arrays=changed(0, 'unit.npy', lambda values: values[:, :-1]))
        self.refused('a-row-short', arrays=changed(0, 'log_size.npy', lambda values: values[:-1]))
        self.refused('weights-in-single', arrays=changed(0, 'loss_weight.npy', lambda values: values.astype('<f4')))
        self.refused('statuses-wider', arrays=changed(0, 'status.npy', lambda values: values.astype('<i8')))
        self.refused('resolved-with-no-coefficient', arrays=changed(0, 'loss_weight.npy', at(2, 0, 0.0)))
        self.refused('resolved-with-no-target', arrays=changed(0, 'unit.npy', at(2, 1, np.nan)))
        self.refused('unknown-with-a-coefficient', arrays=changed(1, 'loss_weight.npy', at(4, 1, 0.5)))
        self.refused('unknown-with-a-target', arrays=changed(1, 'log_size.npy', lambda values: np.where(np.isnan(values), 0.0, values)))
        self.refused('unknown-direction-partly-there', arrays=changed(1, 'unit.npy', at(4, 0, 0.25)))
        self.refused('a-negative-status', arrays=changed(0, 'status.npy', at(2, 0, -1)))
        self.refused('a-status-nobody-named', arrays=changed(1, 'status.npy', lambda values: np.where(values == 1, 2, values).astype('<i4')))

    def test_what_the_solver_is_given_is_finite_and_holds_nothing_for_an_unknown_row(self):
        arrays = fixture_arrays()
        targets = gap_targets.read(write(self.root, arrays), self.root)
        asked = targets.nodes[1].asked(RESIDUAL)
        unknown = torch.tensor([row in (0, 4, 9) for row in range(ROWS)])
        self.assertTrue(all(bool(torch.isfinite(asked[name]).all()) for name in ('unit', 'log_size', 'weight')))
        self.assertEqual(asked['known'].tolist(), (~unknown).tolist())
        self.assertEqual(float(asked['unit'][unknown].abs().sum() + asked['log_size'][unknown].abs().sum() + asked['weight'][unknown].abs().sum()), 0.0)
        self.assertTrue(torch.equal(asked['weight'][~unknown] ** 2, torch.from_numpy(arrays[1]['loss_weight.npy'][:, 0])[~unknown]) or
                        torch.allclose(asked['weight'][~unknown] ** 2, torch.from_numpy(arrays[1]['loss_weight.npy'][:, 0])[~unknown], rtol=1e-15))
        self.assertTrue(torch.equal(asked['unit'][~unknown], torch.from_numpy(arrays[1]['unit.npy'])[~unknown]))
        with self.assertRaises(gap_targets.Refused):   # targets of one observable are not another's
            targets.nodes[1].asked(TERMINAL)
        self.assertEqual(int(targets.nodes[5].asked(TERMINAL)['known'].sum()), 0)

    def test_channels_that_differ_in_status_or_coefficient_are_reported_not_averaged(self):
        targets = gap_targets.read(write(self.root, fixture_arrays()), self.root)
        with self.assertRaisesRegex(gap_targets.Unsupported, '2 rows know the direction alone, 1 the size alone, and 0 weigh'):
            targets.nodes[3].asked(RESIDUAL)
        with self.assertRaisesRegex(gap_targets.Unsupported, 'and 2 weigh the two channels unequally'):
            targets.nodes[4].asked(RESIDUAL)


class AMatrixAskedFromAnArtifact(unittest.TestCase):
    """Made-up rows of one feed-forward and its layer's last merge, their targets written as an artifact and read back."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        made = torch.Generator().manual_seed(21)
        self.x = torch.randn(ROWS, WIDE, generator=made)
        self.incoming = torch.randn(ROWS, WIDTH, generator=made)
        self.w = tube.bf16(torch.randn(WIDE, WIDTH, generator=made) * 0.3)
        self.gain = torch.rand(WIDTH, generator=made) + 0.5
        together = torch.zeros(ROWS, dtype=torch.bool)
        together[::4] = True
        self.last = dict(gate=torch.randn(WIDTH, SMALL, generator=made) * 0.3, proj=torch.randn(SMALL, WIDTH, generator=made) * 0.5,
                         scale=torch.rand(WIDTH, generator=made) + 0.5, t=torch.randn(ROWS, SMALL, generator=made), together=together)
        raw = (self.x @ self.w).to(F8)
        self.own_now = field.left(self.incoming.to(F8), raw, self.gain.to(F8))
        state = self.incoming.to(F8) + self.gain.to(F8) * raw / torch.sqrt((raw * raw).mean(1, keepdim=True) + field.NORM_EPSILON)
        nothing = torch.zeros(ROWS, dtype=F8)
        self.last_now = field.Final(**self.last, direction=torch.zeros(ROWS, WIDTH, dtype=F8), size=nothing, weight=nothing).left(state, torch.arange(ROWS))
        self.made = made

    def tearDown(self):
        self.temporary.cleanup()

    def targets_from(self, now, seed, unknown, still):
        """A merge's arrays from where its rows stand: moved a little, but the rows in `still` (asked to stay) and `unknown`."""
        arrays = node_arrays(seed, unknown=unknown)
        unit = now[0] + 0.1 * torch.randn(now[0].shape, generator=self.made, dtype=F8)
        unit, log_size = unit / unit.norm(dim=1, keepdim=True), torch.log(now[1]) + 0.05 * torch.randn(ROWS, generator=self.made, dtype=F8)
        unit[list(still)], log_size[list(still)] = now[0][list(still)], torch.log(now[1])[list(still)]
        known = arrays['status.npy'][:, 0] == 0
        arrays['unit.npy'][known], arrays['log_size.npy'][known] = unit.numpy()[known], log_size.numpy()[known]
        return arrays

    def test_the_matrix_reads_the_formats_own_loss_at_both_merges_and_leaves_unknown_rows_out(self):
        arrays = fixture_arrays()
        arrays[1] = self.targets_from(self.own_now, 31, unknown=(0, 4, 9), still=(1, 2))
        arrays[2] = self.targets_from(self.last_now, 32, unknown=(1, 9, 13), still=(2, 5))
        targets = gap_targets.read(write(self.root, arrays), self.root)
        matrix = gap_targets.matrix(targets, 'blk.0.ffn_down.weight', self.x, self.incoming, self.w, self.gain, RESIDUAL, self.last)
        self.assertEqual(matrix.unknown, dict(own=3, final=3))
        stands = matrix.read(matrix.w)

        def loss(node, now):   # the format's own sum: each resolved channel's coefficient times its squared distance from the target
            held = arrays[node]
            known = torch.from_numpy(held['status.npy'][:, 0] == 0)
            coefficient = torch.from_numpy(held['loss_weight.npy'])[known]
            turned = ((now[0][known] - torch.from_numpy(held['unit.npy'])[known]) ** 2).sum(1)
            grown = (torch.log(now[1][known]) - torch.from_numpy(held['log_size.npy'])[known]) ** 2
            return float((coefficient[:, 0] * turned + coefficient[:, 1] * grown).sum())

        self.assertAlmostEqual(stands['own_merge'], loss(1, self.own_now), places=12)
        self.assertAlmostEqual(stands['last_merge'], loss(2, self.last_now), places=12)
        asking, own, last = matrix.asking.tolist(), matrix.weight.tolist(), matrix.final.weight.tolist()
        for row, asks, in_own_sum, in_last_sum, why in ((2, False, True, True, 'asked to stay at both merges: in both sums, asking nothing'),
                                                       (9, False, False, False, 'unknown at both merges: in no sum'),
                                                       (1, False, True, False, 'asked to stay at its own merge and unknown at the last'),
                                                       (5, True, True, True, 'asked to move at its own merge and to stay at the last'),
                                                       (13, True, True, False, 'asked to move at its own merge and unknown at the last')):
            self.assertEqual((asking[row], own[row] > 0, last[row] > 0), (asks, in_own_sum, in_last_sum), why)

    def test_an_attention_matrix_has_its_own_merge_alone_and_a_feed_forward_needs_its_last_merge(self):
        arrays = fixture_arrays()
        arrays[0] = self.targets_from(self.own_now, 33, unknown=(), still=())
        targets = gap_targets.read(write(self.root, arrays), self.root)
        matrix = gap_targets.matrix(targets, 'blk.0.attn_output.weight', self.x, self.incoming, self.w, self.gain, RESIDUAL)
        self.assertIsNone(matrix.final)
        self.assertEqual(matrix.unknown, 0)
        with self.assertRaises(gap_targets.Refused):
            gap_targets.matrix(targets, 'blk.0.ffn_down.weight', self.x, self.incoming, self.w, self.gain, RESIDUAL)
        with self.assertRaises(gap_targets.Refused):   # layer 1's last merge is the terminal observable: not the space these rows are read in
            arrays[4] = node_arrays(4)
            other = gap_targets.read(write(self.root, arrays, name='terminal'), self.root)
            gap_targets.matrix(other, 'blk.1.ffn_down.weight', self.x, self.incoming, self.w, self.gain, RESIDUAL, self.last)

    def test_the_models_last_merge_is_asked_as_the_output_norm_passes_it_on(self):
        norm = dict(weight=torch.rand(WIDTH, generator=self.made, dtype=F8) * 3 + 0.05, scale=0.7, eps=field.NORM_EPSILON)
        raw = (self.x @ self.w).to(F8)
        state = self.incoming.to(F8) + self.gain.to(F8) * raw / torch.sqrt((raw * raw).mean(1, keepdim=True) + field.NORM_EPSILON)
        to, size = self.last_now
        out = norm['scale'] * to * size[:, None]   # the layer's output, then the output norm as it is defined
        on = norm['weight'] * out / torch.sqrt((out * out).mean(1, keepdim=True) + norm['eps'])
        passed_now = (on / on.norm(dim=1, keepdim=True), on.norm(dim=1))
        arrays = fixture_arrays()
        arrays[4] = self.targets_from(self.own_now, 41, unknown=(3,), still=(1,))
        arrays[5] = self.targets_from(passed_now, 42, unknown=(1, 13), still=(2, 5))
        targets = gap_targets.read(write(self.root, arrays), self.root)
        passed = dict(self.last, passes_on=norm, space=TERMINAL)
        matrix = gap_targets.matrix(targets, 'blk.1.ffn_down.weight', self.x, self.incoming, self.w, self.gain, RESIDUAL, passed)
        self.assertIsInstance(matrix.final, field.Terminal)
        self.assertEqual(matrix.unknown, dict(own=1, final=2))
        held = arrays[5]
        known = torch.from_numpy(held['status.npy'][:, 0] == 0)
        coefficient = torch.from_numpy(held['loss_weight.npy'])[known]
        loss = float((coefficient[:, 0] * ((passed_now[0][known] - torch.from_numpy(held['unit.npy'])[known]) ** 2).sum(1)
                      + coefficient[:, 1] * (torch.log(passed_now[1][known]) - torch.from_numpy(held['log_size.npy'])[known]) ** 2).sum())
        self.assertAlmostEqual(matrix.read(matrix.w)['last_merge'], loss, places=11)
        with self.assertRaises(gap_targets.Refused):   # a layer's own last merge is not held as the norm passes it on
            gap_targets.matrix(targets, 'blk.0.ffn_down.weight', self.x, self.incoming, self.w, self.gain, RESIDUAL, passed)
        with self.assertRaises(gap_targets.Refused):   # the norm's parts without the name of the space they read in
            gap_targets.matrix(targets, 'blk.1.ffn_down.weight', self.x, self.incoming, self.w, self.gain, RESIDUAL, dict(self.last, passes_on=norm))


if __name__ == '__main__':
    unittest.main()
