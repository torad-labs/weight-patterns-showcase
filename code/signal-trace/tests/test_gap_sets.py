"""A correction toward a reference that is a set at every row, on the sweep tests' made-up model: what each row is asked for is the point
of its set nearest where the row stands, a pair at a time. The solver's sum is held to the set's own sum written out pair by pair here.
No model, no card, and no token anywhere: an answer's tokens are named by their sha256 alone."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from pipeline.weight_edit import field, gap_requests, gap_run, gap_sets, gap_sweep, gap_targets, set_points
from tests.test_gap_loop import FIRST, RULE, Own, Repeated, captured, written
from tests.test_gap_requests import path
from tests.test_gap_sweep import ANSWERS, NAMES, ROWS, SPACE, WIDTH, laid as reference_rows, sha256

F8 = torch.float64
DONORS = (3, 4, 5)   # the answers whose own points the sets are drawn from, by number
MERGES = 6


def reference(toy, missing=None):
    """A set reference of the toy's six merges, under the names success_sets.Reference has. A row's set holds, of each donor answer,
    the rows a path lays on it (a donor's own rows lie on themselves, and a path may lay several of a donor's rows on one row: each
    is a point of its own). A row's point at a merge is where the toy's aimed matrices leave the row. `missing` names, by merge, rows
    that have no point there."""
    answers, tokens = reference_rows()
    for number, each in enumerate(answers):
        each.update(prompt_sha256=gap_targets.of_tokens(tokens[each['id']][0]), text_sha256=gap_targets.of_tokens(tokens[each['id']][1]), correct=number in DONORS)
    schema = [dict(merge=3 * layer + part, connection=f'made-up:{layer}:{kind}', layer=layer, kind=kind, width=WIDTH, space=SPACE)
              for layer in (0, 1) for part, kind in enumerate(('attention', 'feedforward', 'layer'))]
    sets = [[] for _ in range(ROWS)]
    for number, mine in enumerate(answers):
        for donor in DONORS:
            theirs = answers[donor]
            for first, count in (('answer_rows_from', 'steps'), ('question_rows_from', 'question')):
                pairs = np.column_stack([np.arange(mine[count])] * 2) if donor == number else path(1000 + 10 * number + donor + 100 * (count == 'question'), theirs[count], mine[count])
                for there, here in pairs:
                    sets[mine[first] + here].append(theirs[first] + there)
    weights = np.empty(ROWS)
    for number, each in enumerate(answers):
        value = 1 / (2 * 3 * (each['steps'] + each['question']) * MERGES)   # two groups of three answers, the answer's rows, the merges
        weights[each['answer_rows_from']:each['answer_rows_from'] + each['steps']] = value
        weights[each['question_rows_from']:each['question_rows_from'] + each['question']] = value
    states = toy.through(toy.aimed)[1]

    def points(entry):
        state = states[entry['merge']]
        size = state.norm(dim=1)
        table, valid = torch.cat([state / size[:, None], torch.log(size)[:, None]], 1).numpy().copy(), np.ones(ROWS, dtype=bool)
        valid[list((missing or {}).get(entry['merge'], ()))] = False
        table[~valid] = np.nan
        return table, valid, None

    return SimpleNamespace(sha256=sha256(b'a made-up set reference'), answers=answers, rows=ROWS, schema=schema, offsets=np.cumsum([0] + [len(each) for each in sets]),
                           donor_rows=np.concatenate(sets), weights=weights, points=points)


class OnSets(Repeated):
    """The sweep tests' model, with a set reference in its target's place and answers of the model's own."""

    def setUp(self):
        super().setUp()
        self.reference = reference(self.toy)
        self.sets = gap_sets.Sets(self.reference)

    def laid_sets(self, lengths=FIRST, sets=None, number=1, run='sets'):
        sets = self.sets if sets is None else sets
        at = gap_run.of_pass(self.root/run, number)
        own, pairs = written(number, lengths)
        return gap_requests.Laid.read(sets, *captured(at['sweep'].parent, sets, own, pairs, self.sha256))

    def stands(self, laid, state, merge, reference=None):
        """The set's own sum at one merge for rows that stand at `state`, written out: for every pair of an own row and the reference row
        it is laid on, the reference row's coefficient over the number of own rows laid on that row, times the squared distance from
        the own row's point to the nearest point of what the reference row's points span. A pair at a time."""
        reference = self.reference if reference is None else reference
        table, valid, _ = reference.points(reference.schema[merge])
        size = state.norm(dim=1)
        point = torch.cat([state / size[:, None], torch.log(size)[:, None]], 1)
        lays = np.bincount(laid.pairs[:, 1], minlength=ROWS)
        total = 0.0
        for own, there in laid.pairs:
            rows = reference.donor_rows[reference.offsets[there]:reference.offsets[there + 1]]
            if valid[rows].all():   # a set is whole or it is not there
                found = set_points.nearest(torch.from_numpy(table[rows])[None], point[own][None])
                total += reference.weights[there] / lays[there] * float(found['squared'][0])
        return total

    def matrix_of(self, laid, toy, working, name, rows=None):
        given = self.rows_on(toy, laid)(name, working)
        return gap_targets.matrix(laid, name, given['x'], given['incoming'], torch.from_numpy(working.held(name)), given['gain'], SPACE, given['last'], rows)


class ARowsRequestIsItsSetsNearestPoint(OnSets):
    def test_what_a_matrix_reads_of_its_rows_is_the_sets_own_sum_at_its_merges(self):
        laid = self.laid_sets()
        toy, working = Own(self.toy, laid, 5), self.working()
        states = toy.through(self.held(working))[1]
        for name in NAMES:
            matrix = self.matrix_of(laid, toy, working, name)
            read, carried = matrix.read(matrix.w), laid.carried_at(name)
            self.assertEqual(matrix.x.shape[0], laid.rows)
            for which, mine in (('own', read.get('own_merge', read['all'])), ('layer_final', read.get('last_merge'))):
                if which not in carried:
                    self.assertIsNone(mine)
                    continue
                told = carried[which]
                written_out = self.stands(laid, states[told['merge']], told['merge'])
                self.assertGreater(written_out, 0.0)
                self.assertAlmostEqual((mine + told['dispersion']['direction'] + told['dispersion']['size']) / written_out, 1.0, places=9, msg=f'{name} {which}')
                self.assertAlmostEqual((told['stands']['direction'] + told['stands']['size']) / written_out, 1.0, places=12, msg=f'{name} {which}')
                self.assertAlmostEqual(told['mass']['laid'] / told['mass']['reference'], 1.0, places=12)
                self.assertAlmostEqual(told['mass']['reference'] * MERGES, 1.0, places=12)   # every merge holds a sixth of the whole sum's coefficients
                self.assertEqual((told['asking'], told['pairs'], told['unknown'], told['nearest']['pairs']), (laid.rows, len(laid.pairs), dict(rows=0, mass=0.0), len(laid.pairs)))
                self.assertEqual(told['nearest']['over_its_bound'], 0)
                self.assertLess(told['nearest']['sum_within'], 1e-12 * written_out)
                self.assertGreaterEqual(told['nearest']['points_carrying']['most'], 2)   # some row's nearest point is a mixture, no single donor's point

    def test_two_rows_laid_on_one_reference_row_are_each_asked_their_own_point(self):
        laid = self.laid_sets()
        toy, working = Own(self.toy, laid, 5), self.working()
        state = toy.through(self.held(working))[1][0]
        lays = np.bincount(laid.pairs[:, 1], minlength=ROWS)
        shared = [there for there in np.flatnonzero(lays > 1) if there < sum(each['steps'] for each in ANSWERS)]
        self.assertTrue(shared)
        table, _, _ = self.reference.points(self.reference.schema[0])
        size = state.norm(dim=1)
        point = torch.cat([state / size[:, None], torch.log(size)[:, None]], 1)
        apart = 0.0
        for there in shared:
            rows = self.reference.donor_rows[self.reference.offsets[there]:self.reference.offsets[there + 1]]
            own = laid.pairs[laid.pairs[:, 1] == there, 0]
            found = set_points.nearest(torch.from_numpy(table[rows])[None].expand(len(own), -1, -1), point[own])
            apart = max(apart, float((found['point'][0] - found['point'][1]).norm()))
            one = set_points.nearest(torch.from_numpy(table[rows])[None], point[own].mean(0)[None])   # a point found once, from the rows' mean: not what is asked
            self.assertGreater(float(((point[own] - one['point']) ** 2).sum()), float(found['squared'].sum()) - 1e-15)
        self.assertGreater(apart, 1e-3)

    def test_the_held_points_bound_the_sets_sum_at_every_other_matrix_and_meet_it_where_the_matrix_stands(self):
        laid = self.laid_sets()
        toy, working = Own(self.toy, laid, 5), self.working()
        name = NAMES[0]
        matrix = self.matrix_of(laid, toy, working, name)
        dispersion = sum(laid.carried_at(name)['own']['dispersion'].values())
        moved = 0
        for group in field.path(matrix, self.groups):
            for stage in group['stages']:
                moved += 1
        self.assertGreater(moved, 0)
        powers = sorted({stage['power'] for group in field.path(matrix, self.groups) for stage in group['stages']})
        for power in powers[:: max(1, len(powers) // 4)]:
            other, _ = field.written_at(matrix, power)
            held = dict(self.held(working), **{name: other.cpu()})
            exact = self.stands(laid, toy.through(held)[1][0], 0)
            self.assertLessEqual(exact, matrix.read(other)['all'] + dispersion + 1e-12, msg=f'power {power}')
        self.assertAlmostEqual((matrix.read(matrix.w)['all'] + dispersion) / self.stands(laid, toy.through(self.held(working))[1][0], 0), 1.0, places=9)

    def test_rows_left_out_of_a_solve_change_no_other_rows_request(self):
        laid = self.laid_sets()
        toy, working = Own(self.toy, laid, 5), self.working()
        take = ~torch.isin(laid.answer_of_rows(), torch.tensor(self.groups[1]))
        for name in NAMES[:2]:
            whole = self.matrix_of(laid, toy, working, name)
            carried = laid.carried_at(name)['own']
            some = self.matrix_of(laid, toy, working, name, take)
            self.assertEqual(some.x.shape[0], int(take.sum()))
            np.testing.assert_array_equal(some.weight.numpy(), whole.weight[take].numpy())
            for each in ('direction', 'size'):   # the rows' own products are single precision, and a block of other rows rounds them otherwise
                np.testing.assert_allclose(getattr(some, each).numpy(), getattr(whole, each)[take].numpy(), rtol=0, atol=1e-6, err_msg=f'{name} {each}')
            left = laid.carried_at(name)['own']
            self.assertLess(left['mass']['laid'], carried['mass']['laid'])
            self.assertEqual(left['mass']['reference'], carried['mass']['reference'])   # a reference row's coefficient is shared among all the own rows laid on it, given or not

    def test_a_reference_row_whose_set_is_not_whole_at_a_merge_asks_nothing_there_and_is_counted(self):
        there = 3
        gone = self.reference.donor_rows[self.reference.offsets[there]:self.reference.offsets[there + 1]].tolist()[:1]   # one point of one row's set
        lacking = reference(self.toy, missing={0: gone})
        sets = gap_sets.Sets(lacking)
        laid = self.laid_sets(sets=sets, run='lacking')
        toy, working = Own(self.toy, laid, 5), self.working()
        matrix = self.matrix_of(laid, toy, working, NAMES[0])
        told = laid.carried_at(NAMES[0])['own']
        table, valid, _ = lacking.points(lacking.schema[0])
        empty = [row for row in range(ROWS) if not valid[lacking.donor_rows[lacking.offsets[row]:lacking.offsets[row + 1]]].all()]
        self.assertIn(there, empty)
        self.assertLess(len(empty), ROWS // 2)
        self.assertEqual(told['unknown']['rows'], len(empty))
        self.assertAlmostEqual(told['unknown']['mass'], float(lacking.weights[empty].sum()), places=15)
        self.assertAlmostEqual(told['mass']['reference'], float(np.delete(lacking.weights, empty).sum()), places=15)
        self.assertAlmostEqual(told['mass']['laid'] / told['mass']['reference'], 1.0, places=12)
        only = [own for own in range(laid.rows) if set(laid.pairs[laid.pairs[:, 0] == own, 1].tolist()) <= set(empty)]
        self.assertEqual(told['asking'], laid.rows - len(only))
        for own in only:
            self.assertEqual((float(matrix.weight[own]), float(matrix.direction[own].abs().sum()), float(matrix.size[own])), (0.0, 0.0, 0.0))
        written_out = self.stands(laid, toy.through(self.held(working))[1][0], 0, lacking)
        self.assertAlmostEqual((matrix.read(matrix.w)['all'] + sum(told['dispersion'].values())) / written_out, 1.0, places=9)
        self.matrix_of(laid, toy, working, NAMES[1])
        self.assertEqual(laid.carried_at(NAMES[1])['own']['unknown'], dict(rows=0, mass=0.0))   # the next merge has every point

    def test_rows_read_in_another_observable_than_the_points_are_refused(self):
        laid = self.laid_sets()
        toy, working = Own(self.toy, laid, 5), self.working()
        given = self.rows_on(toy, laid)(NAMES[0], working)
        with self.assertRaises(gap_targets.Refused):
            gap_targets.matrix(laid, NAMES[0], given['x'], given['incoming'], torch.from_numpy(working.held(NAMES[0])), given['gain'], 'another space', given['last'])


class APassTowardTheSets(OnSets):
    def whole(self, laid, toy, working):
        states = toy.through(self.held(working))[1]
        return sum(self.stands(laid, states[merge], merge) for merge in range(MERGES))

    def test_a_sweep_on_the_own_answers_leaves_less_of_the_sets_sum(self):
        laid = self.laid_sets()
        toy, working = Own(self.toy, laid, 5), self.working()
        stood = self.whole(laid, toy, working)
        told = gap_sweep.sweep(working, laid, NAMES, self.rows_on(toy, laid), self.fitting, self.groups, gap_sweep.least_held)
        self.assertTrue(any(entry['power'] is not None for entry in told))
        self.assertLess(self.whole(laid, toy, working), stood)

    def test_a_pass_records_what_its_rows_stood_at_and_how_their_points_were_found(self):
        laid = self.laid_sets()
        toy = Own(self.toy, laid, 5)
        sweep = gap_run.of_pass(self.root/'sets', 1)['sweep']
        before = self.whole(laid, toy, self.working('before.bin'))
        working, done = gap_run.run(sweep, self.original, self.sha256, self.bindings, laid, NAMES, self.rows_on(toy, laid), self.fitting, self.groups, RULE)
        self.assertEqual([record['matrix'] for record in done], NAMES)
        for record in done:
            for told in record['laid'].values():
                self.assertEqual(sorted(told), ['asking', 'dispersion', 'mass', 'merge', 'nearest', 'pairs', 'stands', 'unknown'])
                self.assertEqual(told['nearest']['over_its_bound'], 0)
        self.assertAlmostEqual(sum(done[0]['laid']['own']['stands'].values()) / self.stands(laid, toy.through(self.held(self.working('again.bin')))[1][0], 0), 1.0, places=12)
        self.assertLess(self.whole(laid, toy, working), before)
        described = gap_run.described(self.sha256, laid, NAMES, self.fitting, self.groups, RULE)
        self.assertEqual((described['target_sha256'], described['laid']['bound']['model_sha256']), (self.reference.sha256, self.sha256))
        again, taken = gap_run.run(sweep, self.original, self.sha256, self.bindings, laid, NAMES, self.rows_on(toy, laid), self.fitting, self.groups, RULE)
        self.assertEqual((again.identity(), len(taken)), (working.identity(), len(NAMES)))   # a finished pass is taken up as it lies


class AReferenceThatIsNoSetAtEveryRow(OnSets):
    def refused(self, why, **changed):
        held = dict(vars(self.reference), **changed)
        with self.assertRaises(gap_targets.Refused, msg=why):
            gap_sets.Sets(SimpleNamespace(**held))

    def test_it_is_refused(self):
        told = self.reference
        self.refused('a run of points short', offsets=told.offsets[:-1])
        self.refused('runs out of order', offsets=np.concatenate([told.offsets[:1], told.offsets[2:3], told.offsets[1:2], told.offsets[3:]]))
        self.refused('a point that is no row', donor_rows=np.where(np.arange(len(told.donor_rows)) == 5, ROWS, told.donor_rows))
        self.refused('a coefficient of nothing', weights=np.where(np.arange(ROWS) == 2, 0.0, told.weights))
        self.refused('a merge named twice', schema=[*told.schema, told.schema[0]])
        self.refused('a kind no matrix writes', schema=[dict(told.schema[0], kind='embedding'), *told.schema[1:]])
        self.refused('a feed-forward with no last merge', schema=told.schema[:2] + told.schema[3:])
        self.refused('rows that lie elsewhere', answers=[dict(told.answers[0], answer_rows_from=1), *told.answers[1:]])
        self.refused('another count of rows', rows=ROWS + 1)
        self.refused('an answer with no text named', answers=[{key: value for key, value in told.answers[0].items() if key != 'text_sha256'}, *told.answers[1:]])
        gap_sets.Sets(told)

    def test_a_matrix_the_reference_has_no_merge_for_is_refused(self):
        with self.assertRaises(gap_targets.Refused):
            self.sets.of_matrix('blk.7.attn_output.weight')
        self.assertEqual(self.sets.matrix_nodes, self.targets.matrix_nodes)   # the same merges for the same matrices as an artifact of this model names


if __name__ == '__main__':
    unittest.main()
