"""The correction objective's cells, what the original fixes for them, what the output norm passes on from the last merge, which written state a
cross-validation takes, how the groups' means are counted on a text the original never read, each correct member's own error in the correct
group's place, and a member's own target at a place (the row-level request).

Loads the production definitions by name from pipeline/weight_edit/correction.py and runs them on the CPU with small made-up members; no model, no
card, no file of a run.
"""
import ast
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import types
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np
import torch

WANTED = ('Cells', 'resolved', 'passed_on', 'cells_of', 'least', 'settings_of', 'means', 'member_means', 'grouped', 'seen',
          'without_correct', 'without_groups', 'quiet_of', 'REQUESTS', 'charged', 'asked_of', 'requested', 'dressed', 'rested', 'asked_sum', 'asked_members', 'quiet_sum', 'nothing_left', 'read',
          'held_score', 'stalled_after', 'by_group', 'by_member', 'rested_change', 'weighed_change', 'multiplied_where_read', 'with_a_term', 'case_folds', 'linked', 'Passed', 'standing',
          'basis_of', 'placed', 'declared_as', 'returned', 'path_end', 'second_ridge', 'HELD', 'stood_of')


def production():
    source = Path(__file__).resolve().parents[1] / 'pipeline/weight_edit/correction.py'
    named = lambda node: node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None
    definitions: list[ast.stmt] = [node for node in ast.parse(source.read_text()).body if named(node) in WANTED]
    assert len(definitions) == len(WANTED)
    scope: dict[str, Any] = dict(json=json, math=math, np=np, torch=torch, types=types, hashlib=hashlib, DEVICE='cpu', TINY=float(torch.finfo(torch.float32).tiny),
                                 RESOLVED=float(torch.finfo(torch.float32).eps) ** 0.5)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), scope)
    return scope


digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()   # tube.digest


def of_tube(*names):
    """tube.py's own functions by name, on the CPU, as `production` takes correction.py's."""
    source = Path(__file__).resolve().parents[1] / 'pipeline/weight_edit/tube.py'
    definitions: list[ast.stmt] = [node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(definitions) == len(names)
    scope: dict[str, Any] = dict(np=np, torch=torch, DEVICE='cpu')
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


class ACellAndItsRadius(unittest.TestCase):
    def setUp(self):
        self.Cells = production()['Cells']
        target = torch.zeros(2, 3, 4)
        target[0, :, 0] = 1.0   # the wrong group's mean is asked to move one along the first axis; the correct group's not at all
        self.cells = self.Cells(target, torch.full((2, 3), 0.25), torch.full((2, 3), 2.0), torch.zeros(2, 3), torch.full((2, 3), 0.1), torch.full((2, 3), 3.0))

    def test_a_cell_inside_its_radius_adds_nothing_and_is_aimed_at_itself(self):
        mean = self.cells.target.clone()
        mean[0, 0, 1] = 0.2   # inside the ball of radius 0.25
        size = torch.full((2, 3), 0.05)
        turned, grown = self.cells.errors(mean, size)
        self.assertEqual(float(turned.abs().max()), 0.0)
        self.assertEqual(float(grown.abs().max()), 0.0)
        aim, aim_size = self.cells.aims(mean, size)
        self.assertTrue(torch.equal(aim, mean))
        self.assertTrue(torch.equal(aim_size, size))
        self.assertEqual(self.cells.read(mean, size)['loss'], 0.0)

    def test_a_cell_outside_is_charged_its_distance_beyond_the_radius_and_aimed_at_the_nearest_point_of_its_ball(self):
        mean = self.cells.target.clone()
        mean[1, 2, 3] = 1.0   # the correct group's mean has moved one, where none is asked
        size = torch.zeros(2, 3)
        size[0, 1] = -0.5
        turned, grown = self.cells.errors(mean, size)
        self.assertAlmostEqual(float(turned[1, 2]), 0.75, places=6)
        self.assertAlmostEqual(float(grown[0, 1]), 0.4, places=6)
        aim, aim_size = self.cells.aims(mean, size)
        self.assertAlmostEqual(float((aim[1, 2] - self.cells.target[1, 2]).norm()), 0.25, places=6)
        self.assertAlmostEqual(float((mean[1, 2] - aim[1, 2]).norm()), 0.75, places=6)
        self.assertAlmostEqual(float(aim_size[0, 1]), -0.1, places=6)
        told = self.cells.read(mean, size)
        self.assertAlmostEqual(told['loss'], 2.0 * 0.75 ** 2 + 3.0 * 0.4 ** 2, places=5)
        self.assertEqual(told['cells_outside'], dict(direction=[0, 1], size=[1, 0]))
        self.assertAlmostEqual(told['direction'][1], 2.0 * 0.75 ** 2, places=5)   # the correct group's own part: one error like any other

    def test_the_error_is_never_more_than_the_distance_to_any_point_of_the_ball(self):
        generator = torch.Generator().manual_seed(7)
        mean, other = (self.cells.target + torch.randn(2, 3, 4, generator=generator) for _ in range(2))
        size, other_size = (torch.randn(2, 3, generator=generator) for _ in range(2))
        turned, grown = self.cells.errors(mean, size)
        aim, aim_size = self.cells.aims(other, other_size)   # points of the balls, found from somewhere else
        self.assertTrue(bool((turned <= (mean - aim).norm(dim=-1) + 1e-6).all()))
        self.assertTrue(bool((grown <= (size - aim_size).abs() + 1e-6).all()))


class WhatTheOriginalFixes(unittest.TestCase):
    def setUp(self):
        self.resolved = production()['resolved']
        generator = torch.Generator().manual_seed(11)
        self.z = torch.randn(8, 5, 6, generator=generator, dtype=torch.float64)
        self.sizes = torch.randn(8, 5, generator=generator, dtype=torch.float64)
        wrong = torch.tensor([True, False] * 4)
        self.groups = [wrong, ~wrong]

    def test_nu_is_how_far_the_contrast_of_balanced_halves_lies_from_the_full_contrast(self):
        found = self.resolved(self.z, self.sizes, self.z, self.sizes, self.groups)
        members = [mask.nonzero().flatten().tolist() for mask in self.groups]
        full = self.z[members[1]].mean(0) - self.z[members[0]].mean(0)
        full_size = self.sizes[members[1]].mean(0) - self.sizes[members[0]].mean(0)
        apart, apart_size, count = 0, 0, 0
        for half_wrong in combinations(members[0], 2):
            for half_correct in combinations(members[1], 2):
                apart = apart + ((self.z[list(half_correct)].mean(0) - self.z[list(half_wrong)].mean(0) - full) ** 2).sum(-1)
                apart_size = apart_size + (self.sizes[list(half_correct)].mean(0) - self.sizes[list(half_wrong)].mean(0) - full_size) ** 2
                count += 1
        self.assertTrue(torch.allclose(found['nu'], apart / count))
        self.assertTrue(torch.allclose(found['nu_size'], apart_size / count))
        self.assertTrue(torch.allclose(found['gap'], full))
        self.assertTrue(torch.equal(found['radius'], found['nu'].sqrt()))   # the pass read what was recorded: nothing but the members' spread sets the radius

    def test_a_drift_common_to_both_groups_raises_no_radius_and_one_that_parts_them_does(self):
        common = torch.zeros(6, dtype=torch.float64)
        common[0] = 3.0
        together = self.resolved(self.z, self.sizes, self.z + common, self.sizes + 2.0, self.groups)
        self.assertLess(float(together['q'].max()), 1e-20)
        self.assertLess(float(together['q_size'].max()), 1e-20)
        signs = torch.where(self.groups[1], 1.0, -1.0).double()
        parted = self.resolved(self.z, self.sizes, self.z + signs[:, None, None] * common, self.sizes + signs[:, None] * 2.0, self.groups)
        self.assertTrue(torch.allclose(parted['q'], torch.full((5,), 36.0, dtype=torch.float64)))   # the two groups' changes are subtracted before squaring
        self.assertTrue(torch.allclose(parted['q_size'], torch.full((5,), 16.0, dtype=torch.float64)))
        self.assertTrue(torch.allclose(parted['radius'], torch.full((5,), 6.0, dtype=torch.float64)))
        self.assertTrue(torch.allclose(parted['radius_size'], torch.full((5,), 4.0, dtype=torch.float64)))


class WhatTheOutputNormPassesOn(unittest.TestCase):
    def setUp(self):
        self.passed_on = production()['passed_on']
        generator = torch.Generator().manual_seed(5)
        self.state = torch.randn(7, 12, generator=generator, dtype=torch.float64) * 40   # the last merge's state, row by row
        self.weight = torch.rand(12, generator=generator, dtype=torch.float64) * 20 - 0.5   # a learned scale, one of them negative or near nothing
        self.size = self.state.norm(dim=-1, keepdim=True)
        self.scale, self.eps = 0.17, 1e-6

    def test_it_is_the_engines_own_arithmetic(self):
        out = self.state * self.scale   # l_out
        engine = out / ((out ** 2).mean(-1, keepdim=True) + self.eps).sqrt() * self.weight   # ggml_rms_norm, then the product with the learned scale
        to, log = self.passed_on(self.state / self.size, self.size.log(), self.weight, self.scale, self.eps)
        self.assertTrue(torch.allclose(to * log.exp(), engine, rtol=1e-12, atol=1e-12))
        self.assertTrue(torch.allclose(to.norm(dim=-1), torch.ones(7, dtype=torch.float64)))

    def test_the_raw_size_enters_through_eps_alone(self):
        unit = self.state / self.size
        to, log = self.passed_on(unit, self.size.log(), self.weight, self.scale, self.eps)
        grown, grown_log = self.passed_on(unit, self.size.log() + 3.0, self.weight, self.scale, self.eps)   # the same direction, twenty times the size
        self.assertTrue(torch.equal(to, grown))
        self.assertGreater(float((grown_log - log).min()), 0.0)   # eps takes a little less from the larger state
        self.assertLess(float((grown_log - log).max()), 1e-5)
        _, bare = self.passed_on(unit, self.size.log(), self.weight, self.scale, 0.0)
        _, bare_grown = self.passed_on(unit, self.size.log() + 3.0, self.weight, self.scale, 0.0)
        self.assertTrue(torch.equal(bare, bare_grown))   # with no eps the raw size is divided out whole


class CellsFromAReference(unittest.TestCase):
    def test_both_groups_answer_to_the_correct_pattern_in_one_scale(self):
        scope = production()
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            gap = np.zeros((3, 4), dtype='f4')
            gap[:, 0] = [0.5, 1.0, 2.0]
            arrays: dict[str, Any] = dict(gap=gap, gap_size=np.array([0.3, -0.2, 0.0]), radius=np.array([1.0, 0.5, 0.0]), radius_size=np.array([0.1, 0.1, 0.0]))
            with open(folder / 'attention-0.npz', 'wb') as file:
                np.savez(file, **arrays)
            (folder / 'index.json').write_text(json.dumps(dict(scale=dict(direction=8.0, size=2.0), group_share=dict(wrong=0.75, correct=0.25))))
            cells = scope['cells_of'](folder, 'attention', 0)
        self.assertTrue(torch.equal(cells.target[0], torch.from_numpy(gap)))
        self.assertEqual(float(cells.target[1].abs().max()), 0.0)
        self.assertTrue(torch.equal(cells.radius[0], cells.radius[1]))
        self.assertTrue(torch.allclose(cells.weight, torch.tensor([[0.75 / 8.0] * 3, [0.25 / 8.0] * 3])))
        self.assertTrue(torch.allclose(cells.size_weight, torch.tensor([[0.75 / 2.0] * 3, [0.25 / 2.0] * 3])))
        # where nothing has moved, the objective is the wrong group's distance to the correct pattern beyond what the original resolves of it
        told = cells.read(torch.zeros(2, 3, 4), torch.zeros(2, 3))
        self.assertAlmostEqual(told['loss'], 0.75 / 8.0 * (0.5 ** 2 + 2.0 ** 2) + 0.75 / 2.0 * (0.2 ** 2 + 0.1 ** 2), places=6)
        self.assertEqual(told['cells_outside'], dict(direction=[2, 0], size=[2, 0]))


class WhichWrittenStateIsTaken(unittest.TestCase):
    def setUp(self):
        scope = production()
        self.least, self.settings_of = scope['least'], scope['settings_of']
        self.start = dict(ridge_power=None, round=0, score=1.0, change_squared=0.0)

    def test_the_start_is_taken_where_no_written_state_reads_less(self):
        table = [self.start, dict(ridge_power=3, round=1, score=1.0, change_squared=0.5), dict(ridge_power=2, round=1, score=1.2, change_squared=0.9)]
        self.assertIs(self.least(table), self.start)

    def test_an_exact_tie_goes_to_the_smaller_change_then_the_stronger_ridge_then_the_earlier_round(self):
        row = lambda power, number, change: dict(ridge_power=power, round=number, score=0.5, change_squared=change)
        self.assertEqual(self.least([self.start, row(1, 1, 0.3), row(2, 2, 0.2)])['ridge_power'], 2)
        self.assertEqual(self.least([self.start, row(1, 1, 0.2), row(2, 2, 0.2)])['ridge_power'], 2)
        self.assertEqual(self.least([self.start, row(2, 3, 0.2), row(2, 2, 0.2)])['round'], 2)

    def test_every_round_taken_at_a_ridge_is_a_setting_and_a_fold_that_ended_earlier_stands_at_its_end(self):
        taken = lambda read, change: dict(taken=True, beside=[read], change_from_the_start_squared=change)
        refused = dict(taken=False)
        stages = [dict(each_round=[taken(0.9, 1.0), taken(0.7, 2.0), taken(0.8, 3.0)]), dict(each_round=[taken(0.5, 1.0), refused]), dict(each_round=[refused])]
        rows = self.settings_of(-1, stages, [(1.0, 0.0), (1.0, 0.0), (0.6, 4.0)], [5, 5, 10])
        self.assertEqual([row['round'] for row in rows], [1, 2, 3])
        self.assertEqual(rows[0]['read'], [0.9, 0.5, 0.6])
        self.assertEqual(rows[2]['read'], [0.8, 0.5, 0.6])   # the second fold stands at its stage's end; the third, which wrote nothing here, where it entered
        self.assertAlmostEqual(rows[1]['score'], (5 * 0.7 + 5 * 0.5 + 10 * 0.6) / 20)
        self.assertAlmostEqual(rows[1]['change_squared'], (2.0 + 1.0 + 4.0) / 3)
        self.assertEqual(rows[0]['rounds_each_fold_took'], [3, 1, 0])

    def test_a_ridge_at_which_no_fold_wrote_adds_no_setting(self):
        self.assertEqual(self.settings_of(4, [dict(each_round=[dict(taken=False)])] * 3, [(1.0, 0.0)] * 3, [5, 5, 5]), [])


def laid(wrong, steps, pairs, places):
    """Some answers' steps on an axis, as tube.Layout lays them: which row lies at which place of which answer, each by one over the number of the
    answer's steps at that place."""
    at, cells, weights, start = [], [], [], 0
    for slot, (count, each) in enumerate(zip(steps, pairs)):
        each = np.asarray(each)
        per_place = np.bincount(each[:, 1], minlength=places)
        at.append(start + each[:, 0])
        cells.append(slot * places + each[:, 1])
        weights.append(1 / per_place[each[:, 1]])
        start += count
    return SimpleNamespace(n=len(steps), places=places, at=torch.from_numpy(np.concatenate(at)), cells=torch.from_numpy(np.concatenate(cells)),
                           weight=torch.from_numpy(np.concatenate(weights)).float(), wrong=torch.tensor(wrong))


class AnAnswerOfAnotherText(unittest.TestCase):
    """A model's own answer has other tokens and another number of steps than the original's recording of the same question, so no row of it has a
    row of the original to be counted from. Its movement at a place is its mean there less where that answer stood there in the original."""

    def setUp(self):
        scope = production()
        self.means, self.seen = scope['means'], scope['seen']
        self.wrong, self.places, self.width = [True, False, True, False], 3, 4
        self.steps = [4, 3, 5, 3]
        self.pairs = [[(0, 0), (1, 0), (2, 1), (3, 2)], [(0, 0), (1, 1), (1, 2), (2, 2)], [(0, 0), (1, 1), (2, 1), (3, 1), (4, 2)], [(0, 0), (1, 1), (2, 2)]]
        self.part = laid(self.wrong, self.steps, self.pairs, self.places)
        generator = torch.Generator().manual_seed(3)
        count = sum(self.steps)
        self.state, self.origin = torch.randn(count, self.width, generator=generator), torch.randn(count, self.width, generator=generator)
        self.log, self.log_origin = torch.randn(count, 1, generator=generator), torch.randn(count, 1, generator=generator)

    def stood(self, part, values):
        """Each answer's mean at each place of its rows' values: answers x places x width."""
        out = torch.zeros((part.n * part.places, values.shape[1])).index_add_(0, part.cells, values[part.at] * part.weight[:, None])
        return out.view(part.n, part.places, -1)

    def test_on_the_same_text_counting_by_place_is_counting_row_by_row(self):
        by_row = self.means(self.part, self.state - self.origin, self.log - self.log_origin)
        by_place = self.means(self.part, self.state, self.log, stood=(self.stood(self.part, self.origin), self.stood(self.part, self.log_origin)[..., 0]))
        self.assertTrue(torch.allclose(by_row[0], by_place[0], atol=1e-6))
        self.assertTrue(torch.allclose(by_row[1], by_place[1], atol=1e-6))

    def test_another_text_is_read_by_its_own_steps_at_each_place_and_counted_from_where_the_answer_stood(self):
        stood = self.stood(self.part, self.origin), self.stood(self.part, self.log_origin)[..., 0]
        # each answer written again: other numbers of steps, another registration on the same axis
        steps = [3, 6, 3, 5]
        pairs = [[(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (5, 2)], [(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 1), (2, 1), (3, 2), (4, 2)]]
        own = laid(self.wrong, steps, pairs, self.places)
        generator = torch.Generator().manual_seed(9)
        at_place = torch.randn(len(steps), self.places, self.width, generator=generator)   # where each answer's own text stands at each place
        size_at_place = torch.randn(len(steps), self.places, generator=generator)
        slot, place = own.cells // self.places, own.cells % self.places
        noise = torch.randn(sum(steps), self.width, generator=generator)
        for cell in own.cells.unique():   # the steps of one answer at one place lie around that place's value, and their mean is the value
            here = own.at[own.cells == cell]
            noise[here] -= noise[here].mean(0)
        state, log = torch.zeros(sum(steps), self.width), torch.zeros(sum(steps), 1)
        state[own.at], log[own.at] = at_place[slot, place] + noise[own.at], size_at_place[slot, place][:, None] + noise[own.at][:, :1]
        mean, size = self.means(own, state, log, stood=stood)
        moved, grown = at_place - stood[0], size_at_place - stood[1]
        wrong = torch.tensor(self.wrong)
        self.assertTrue(torch.allclose(mean, torch.stack([moved[wrong].mean(0), moved[~wrong].mean(0)]), atol=1e-5))
        self.assertTrue(torch.allclose(size, torch.stack([grown[wrong].mean(0), grown[~wrong].mean(0)]), atol=1e-5))

    def test_every_merge_read_is_counted_from_its_own_standing_and_rows_beside_the_original_from_none(self):
        moved = [(self.state, self.log, None, None), (self.state * 2, self.log * 2, None, None)]
        paired = self.seen(self.part, moved)   # the part has no standing of its own: its rows are movements already
        self.assertTrue(torch.equal(paired[1][0], self.means(self.part, self.state * 2, self.log * 2)[0]))
        self.part.stood = [(self.stood(self.part, self.origin), self.stood(self.part, self.log_origin)[..., 0]),
                           (self.stood(self.part, self.origin * 2), self.stood(self.part, self.log_origin * 2)[..., 0])]
        own = self.seen(self.part, moved)
        self.assertTrue(torch.allclose(own[0][0], self.means(self.part, self.state - self.origin, self.log - self.log_origin)[0], atol=1e-6))
        self.assertTrue(torch.allclose(own[1][1], self.means(self.part, 2 * (self.state - self.origin), 2 * (self.log - self.log_origin))[1], atol=1e-6))


class EachCorrectMembersOwnErrorInTheCorrectGroupsPlace(unittest.TestCase):
    """correction-members-at-17-original's objective (Astra's specification of November 12): the wrong group's cells as they were and, in the
    place of the correct group's cells, each correct member's own error at every place and at every position of its prompt, direction and size,
    weighed by the reference's own cells over the number of correct members summed over."""

    def setUp(self):
        scope = production()
        self.Cells, self.without_correct, self.charged, self.read, self.nothing_left = (scope[name] for name in ('Cells', 'without_correct', 'charged', 'read', 'nothing_left'))
        # two wrong answers and two correct ones, one step at each of three places; three prompt rows: two of the first correct answer's, one of a wrong answer's
        self.part = laid([True, True, False, False], [3, 3, 3, 3], [[(0, 0), (1, 1), (2, 2)]] * 4, 3)
        self.part.asker = torch.tensor([2, 2, 0])
        target = torch.zeros(2, 3, 4)
        target[0, :, 0] = 1.0   # the wrong group's mean is asked to move one along the first axis
        self.cells = self.Cells(target, torch.full((2, 3), 0.25), torch.tensor([[2.0] * 3, [6.0] * 3]), torch.zeros(2, 3), torch.full((2, 3), 0.1), torch.tensor([[3.0] * 3, [9.0] * 3]))
        self.names = ('correct_places', 'correct_prompt')
        self.wrong_cells = 2.0 * 3 * 0.75 ** 2   # what the wrong group's cells read while its mean has not moved: one from its target, 0.25 of it inside the radius

    def stand(self, turned=None, grown=None, turned_q=None, grown_q=None):
        """Where the rows stand at one merge: every answer row's movement and every prompt row's (nothing unless given)."""
        blank = lambda value, shape: torch.zeros(shape) if value is None else value
        return SimpleNamespace(moved=[(blank(turned, (12, 4)), blank(grown, (12, 1)), blank(turned_q, (3, 4)), blank(grown_q, (3, 1)))])

    def test_what_a_members_error_weighs_is_the_references_whatever_the_sum_holds(self):
        summed = self.without_correct(self.cells)
        quiet = self.charged(self.part, [self.cells], self.names)[0]
        nothing = [0.0] * 3
        self.assertTrue(torch.equal(quiet['direction'], torch.tensor([nothing, nothing, [3.0] * 3, [3.0] * 3])))   # the correct group's weight over its two members
        self.assertTrue(torch.equal(quiet['size'], torch.tensor([nothing, nothing, [4.5] * 3, [4.5] * 3])))
        self.assertTrue(torch.equal(quiet['prompt'], torch.tensor([3.0, 3.0, 0.0])))   # a prompt position weighs what a place does, for its member alone
        self.assertTrue(torch.equal(quiet['prompt_size'], torch.tensor([4.5, 4.5, 0.0])))
        self.assertEqual(float(summed.weight[1].abs().max()), 0.0)   # the cells the sum holds have nothing for the correct group
        self.assertEqual(float(summed.size_weight[1].abs().max()), 0.0)
        self.assertTrue(torch.equal(summed.weight[0], self.cells.weight[0]))
        self.assertTrue(torch.equal(summed.target, self.cells.target))
        self.assertTrue(torch.equal(summed.radius, self.cells.radius))
        self.assertTrue(torch.equal(self.cells.weight[1], torch.full((3,), 6.0)))   # and the reference's own are as they were
        self.assertTrue(torch.equal(self.cells.size_weight[1], torch.full((3,), 9.0)))
        # weighed by cells the group is left out of, its members would weigh nothing: this is why the requests take the reference's
        self.assertEqual(float(self.charged(self.part, [summed], self.names)[0]['direction'].abs().max()), 0.0)

    def test_the_members_error_stands_in_the_groups_place_and_is_not_added_to_it(self):
        turned, grown = torch.zeros(12, 4), torch.zeros(12, 1)
        turned[6:, 1] = 1.0   # both correct answers move one at every place, where none is asked: their mean stands 0.75 beyond its radius
        grown[6:, 0] = 0.5   # and their sizes 0.4 beyond theirs
        stand = self.stand(turned, grown)
        self.part.quiet = self.charged(self.part, [self.cells], self.names)
        members = 3.0 * 6 * 1.0 + 4.5 * 6 * 0.25   # every member at every place: its own squared error, direction and size
        group = 6.0 * 3 * 0.75 ** 2 + 9.0 * 3 * 0.4 ** 2   # what the correct group's cells read of the same movement
        replaced = self.read(self.part, [self.without_correct(self.cells)], None, None, stand=stand)
        added = self.read(self.part, [self.cells], None, None, stand=stand)
        self.assertAlmostEqual(replaced['loss'], self.wrong_cells + members, places=4)
        self.assertAlmostEqual(added['loss'], self.wrong_cells + group + members, places=4)
        self.assertAlmostEqual(replaced['cells'], self.wrong_cells, places=5)
        self.assertEqual(replaced['merges'][0]['direction'][1], 0.0)
        self.assertEqual(replaced['merges'][0]['cells_outside']['direction'][1], 3)   # still told, and no part of the sum

    def test_members_that_cancel_in_their_mean_still_cost(self):
        turned = torch.zeros(12, 4)
        turned[6:9, 1], turned[9:, 1] = 1.0, -1.0   # the two correct answers move opposite ways: their mean has not moved
        self.part.quiet = self.charged(self.part, [self.cells], self.names)
        for frames in ([self.cells], [self.without_correct(self.cells)]):
            told = self.read(self.part, frames, None, None, stand=self.stand(turned))
            self.assertEqual(told['merges'][0]['direction'][1], 0.0)   # the group's cell reads nothing of it
            self.assertAlmostEqual(told['loss'], self.wrong_cells + 3.0 * 6 * 1.0, places=4)   # each member's own error is charged whole

    def test_a_correct_members_prompt_positions_cost_and_a_wrong_members_do_not(self):
        turned_q, grown_q = torch.zeros(3, 4), torch.zeros(3, 1)
        turned_q[0, 2], turned_q[2, 2] = 2.0, 5.0   # a position of the first correct answer's prompt, and one of a wrong answer's
        grown_q[1, 0] = -1.0   # another position of the first correct answer's prompt, in size
        self.part.quiet = self.charged(self.part, [self.cells], self.names)
        told = self.read(self.part, [self.without_correct(self.cells)], None, None, stand=self.stand(turned_q=turned_q, grown_q=grown_q))
        self.assertAlmostEqual(told['loss'], self.wrong_cells + 3.0 * 4.0 + 4.5 * 1.0, places=4)

    def test_where_nothing_has_moved_the_whole_sum_is_what_the_cells_alone_read(self):
        alone = self.read(self.part, [self.cells], None, None, stand=self.stand())
        self.assertEqual(set(alone), {'loss', 'merges'})   # with nothing named, a reading is the cells' and tells nothing else
        self.assertAlmostEqual(alone['loss'], self.wrong_cells, places=5)
        self.assertEqual(self.nothing_left(self.part), 'every cell stands inside its radius')
        self.part.quiet = self.charged(self.part, [self.cells], self.names)
        whole = self.read(self.part, [self.without_correct(self.cells)], None, None, stand=self.stand())
        self.assertEqual(whole['loss'], alone['loss'])   # a correct member at its own original computation costs nothing
        self.assertEqual(whole['quiet'], [0.0])
        self.assertNotEqual(self.nothing_left(self.part), 'every cell stands inside its radius')

    def test_with_nothing_named_a_reading_of_moved_correct_answers_is_the_groups_cells_as_before(self):
        turned = torch.zeros(12, 4)
        turned[6:, 1] = 1.0
        told = self.read(self.part, [self.cells], None, None, stand=self.stand(turned))
        self.assertAlmostEqual(told['loss'], self.wrong_cells + 6.0 * 3 * 0.75 ** 2, places=4)
        self.assertEqual(self.charged(self.part, [self.cells], ()), None)


class AMembersOwnTargetAtAPlace(unittest.TestCase):
    """The row-level request (Astra, November 12, 2026: records/retrospectives/2026-11-12-fork-request-decision-astra.md): one member is asked a
    move of its own at one place, in the same sum as the cells. Off unless a part is given one."""

    def setUp(self):
        scope = production()
        self.Cells, self.without_correct, self.charged, self.read, self.asked_of, self.requested, self.rested, self.quiet_sum = (
            scope[name] for name in ('Cells', 'without_correct', 'charged', 'read', 'asked_of', 'requested', 'rested', 'quiet_sum'))
        # two wrong answers and two correct ones, one step at each of three places; three prompt rows
        self.part = laid([True, True, False, False], [3, 3, 3, 3], [[(0, 0), (1, 1), (2, 2)]] * 4, 3)
        self.part.asker = torch.tensor([2, 2, 0])
        zero = torch.zeros(2, 3, 4)
        self.cells = self.Cells(zero, torch.full((2, 3), 0.25), torch.tensor([[2.0] * 3, [6.0] * 3]), torch.zeros(2, 3), torch.full((2, 3), 0.1), torch.tensor([[3.0] * 3, [9.0] * 3]))
        self.target = torch.tensor([0.0, 2.0, 0.0, 0.0])
        self.request = dict(member=1, place=2, merge=0, direction=self.target, size=-0.5, weight=5.0, size_weight=7.0, source='a made-up record')

    def stand(self, turned=None, grown=None):
        blank = lambda value, shape: torch.zeros(shape) if value is None else value
        return SimpleNamespace(moved=[(blank(turned, (12, 4)), blank(grown, (12, 1)), torch.zeros(3, 4), torch.zeros(3, 1))])

    def asked(self, *requests):
        return self.requested(self.part, self.asked_of(self.part, 1, list(requests) or [self.request]))

    def test_a_member_that_has_not_moved_costs_its_distance_to_the_target(self):
        self.asked()
        told = self.read(self.part, [self.cells], None, None, stand=self.stand())
        self.assertAlmostEqual(told['loss'], 5.0 * 4.0 + 7.0 * 0.25, places=5)
        self.assertAlmostEqual(told['asked'][0], told['loss'], places=5)
        self.assertEqual(told['cells'], 0.0)

    def test_what_is_left_of_the_requests_is_told_member_by_member(self):
        other = dict(member=2, place=0, merge=0, direction=None, size=1.5, weight=5.0, size_weight=2.0, source='a made-up record')
        self.asked(self.request, other)
        told = self.read(self.part, [self.cells], None, None, stand=self.stand())
        members = told['asked_by_member']
        self.assertEqual(len(members), self.part.n)
        self.assertEqual([k for k, each in enumerate(members) if each is not None], [1, 2])   # the two members asked, in the part's order
        self.assertAlmostEqual(members[1], 5.0 * 4.0 + 7.0 * 0.25, places=5)
        self.assertAlmostEqual(members[2], 2.0 * 1.5 ** 2, places=5)
        self.assertAlmostEqual(sum(each for each in members if each is not None), sum(told['asked']), places=5)
        by_member = production()['by_member']
        self.assertEqual(by_member([told, dict(loss=1.0)]), dict(beside_members=[members, None]))
        self.assertEqual(by_member([dict(loss=1.0)]), {})   # a sum without requests: its record is what it was

    def test_a_member_at_its_target_costs_nothing(self):
        self.asked()
        turned, grown = torch.zeros(12, 4), torch.zeros(12, 1)
        turned[5], grown[5, 0] = self.target, -0.5   # the second wrong answer's row at the third place
        cells = self.cells.weighed(torch.zeros(2, 3), torch.zeros(2, 3))   # the groups' own cells left out: the member's move also moves its group's mean
        told = self.read(self.part, [cells], None, None, stand=self.stand(turned, grown))
        self.assertAlmostEqual(told['loss'], 0.0, places=6)
        self.assertEqual(told['asked'], [0.0])

    def test_the_error_is_the_square_of_how_far_the_member_lies_from_its_target(self):
        self.asked()
        turned, grown = torch.zeros(12, 4), torch.zeros(12, 1)
        turned[5, 1], turned[5, 3], grown[5, 0] = 0.5, 1.0, 0.25
        cells = self.cells.weighed(torch.zeros(2, 3), torch.zeros(2, 3))
        told = self.read(self.part, [cells], None, None, stand=self.stand(turned, grown))
        self.assertAlmostEqual(told['loss'], 5.0 * (1.5 ** 2 + 1.0) + 7.0 * 0.75 ** 2, places=4)

    def test_no_other_member_or_place_is_charged(self):
        made = self.asked_of(self.part, 1, [self.request])
        weights = made['quiet'][0]
        self.assertEqual(float(weights['direction'].sum()), 5.0)
        self.assertEqual(float(weights['direction'][1, 2]), 5.0)
        self.assertEqual(float(weights['size'].sum()), 7.0)
        self.assertEqual(float(weights['prompt'].abs().sum() + weights['prompt_size'].abs().sum()), 0.0)
        self.requested(self.part, made)
        turned = torch.zeros(12, 4)
        turned[0, 0], turned[9, 2] = 3.0, 3.0   # another wrong answer and a correct one move where nothing is asked of them
        cells = self.cells.weighed(torch.zeros(2, 3), torch.zeros(2, 3))
        still = self.read(self.part, [cells], None, None, stand=self.stand())
        moved = self.read(self.part, [cells], None, None, stand=self.stand(turned))
        self.assertAlmostEqual(moved['loss'], still['loss'], places=5)

    def test_what_a_step_does_is_added_to_where_the_member_stands_from_its_target(self):
        self.asked()
        rest = self.rested(self.part, self.stand().moved)
        change = (torch.zeros(4, 3, 4), torch.zeros(4, 3), torch.zeros(3, 4), torch.zeros(3))
        change[0][1, 2], change[1][1, 2] = self.target, -0.5   # a step that carries the member to its target
        after = [tuple(a + b for a, b in zip(here, there)) for here, there in zip(rest, [change])]
        self.assertAlmostEqual(float(sum(self.quiet_sum(self.part.quiet, after))), 0.0, places=6)
        self.assertAlmostEqual(float(sum(self.quiet_sum(self.part.quiet, rest))), 5.0 * 4.0 + 7.0 * 0.25, places=5)

    def test_a_direction_alone_or_a_size_alone_may_be_asked(self):
        self.asked(dict(member=0, place=0, merge=0, direction=self.target, weight=1.0, source='a made-up record'), dict(member=2, place=1, merge=0, size=1.0, size_weight=2.0, source='another'))
        told = self.read(self.part, [self.cells], None, None, stand=self.stand())
        self.assertAlmostEqual(told['loss'], 1.0 * 4.0 + 2.0 * 1.0, places=5)
        self.assertFalse(bool(self.part.asked[0]['at_size'][0, 0]) or bool(self.part.asked[0]['at'][2, 1]))

    def test_beside_what_is_charged_already_the_two_are_one_sum(self):
        quiet = self.charged(self.part, [self.cells], ('correct_places', 'correct_prompt'))
        self.requested(self.part, self.asked_of(self.part, 1, [self.request]), quiet)
        turned = torch.zeros(12, 4)
        turned[6:, 1] = 1.0   # both correct answers move one at every place, where none is asked
        told = self.read(self.part, [self.without_correct(self.cells)], None, None, stand=self.stand(turned))
        self.assertAlmostEqual(told['quiet'][0], 3.0 * 6 * 1.0 + 5.0 * 4.0 + 7.0 * 0.25, places=4)
        self.assertAlmostEqual(told['asked'][0], 5.0 * 4.0 + 7.0 * 0.25, places=5)

    def test_one_row_is_not_asked_to_stay_and_to_move(self):
        quiet = self.charged(self.part, [self.cells], ('correct_places',))
        held = dict(self.request, member=2)   # a correct answer's place, which is charged for any movement
        with self.assertRaisesRegex(ValueError, 'to stay and to move'):
            self.requested(self.part, self.asked_of(self.part, 1, [held]), quiet)
        self.assertFalse(hasattr(self.part, 'asked'))

    def test_a_part_is_dressed_with_the_requests_of_the_answers_it_holds(self):
        scope = production()
        dressed, without_groups = scope['dressed'], scope['without_groups']
        asks = [dict(answer=1, place=2, merge=0, direction=self.target, size=-0.5, source='a made-up record'), dict(answer=5, place=0, merge=0, direction=self.target, source='a made-up record')]
        picked = np.array([True, True, False, True, True, False])   # the part holds four of six fitting answers; the request of answer 5 is not this part's
        dressed(self.part, [self.cells], ('correct_places', 'correct_prompt'), asks, picked)
        weights = self.part.quiet[0]
        self.assertAlmostEqual(float(weights['direction'][1, 2]), 2.0 / 2, places=6)   # the wrong group's cell there over the part's two wrong members
        self.assertAlmostEqual(float(weights['size'][1, 2]), 3.0 / 2, places=6)
        self.assertEqual(int(self.part.asked[0]['at'].sum()), 1)
        self.assertAlmostEqual(float(weights['direction'][2:].sum()), 6.0 / 2 * 6, places=5)   # each correct member's own error at its three places, as charged
        told = self.read(self.part, [without_groups(self.cells)], None, None, stand=self.stand())
        self.assertAlmostEqual(told['loss'], 1.0 * 4.0 + 1.5 * 0.25, places=5)   # nothing has moved: the one request's distance, and no cell
        self.assertEqual(told['cells'], 0.0)
        turned = torch.zeros(12, 4)
        turned[0, 0], turned[5] = 3.0, self.target   # a wrong answer with no request moves freely; the asked one reaches its direction
        told = self.read(self.part, [without_groups(self.cells)], None, None, stand=self.stand(turned))
        self.assertAlmostEqual(told['loss'], 1.5 * 0.25, places=5)

    def test_a_part_with_nothing_asked_is_as_charged_alone(self):
        dressed = production()['dressed']
        dressed(self.part, [self.cells], ('correct_places',), None, np.ones(4, bool))
        self.assertFalse(hasattr(self.part, 'asked'))
        self.assertAlmostEqual(float(self.part.quiet[0]['direction'].sum()), 6.0 / 2 * 6, places=5)

    def test_one_row_is_not_given_two_targets_and_a_target_names_its_source_and_its_weight(self):
        with self.assertRaisesRegex(ValueError, 'two targets'):
            self.asked_of(self.part, 1, [self.request, dict(self.request, direction=-self.target)])
        with self.assertRaisesRegex(ValueError, 'names the record'):
            self.asked_of(self.part, 1, [dict(self.request, source=' ')])
        with self.assertRaisesRegex(ValueError, 'no weight'):
            self.asked_of(self.part, 1, [dict(self.request, weight=0.0)])
        with self.assertRaisesRegex(ValueError, 'a direction, a size or both'):
            self.asked_of(self.part, 1, [dict(member=0, place=0, merge=0, source='a made-up record')])
        with self.assertRaisesRegex(ValueError, 'no merge'):
            self.asked_of(self.part, 1, [dict(self.request, place=3)])

    def test_on_a_text_the_original_never_read_the_target_is_counted_from_where_the_member_stood(self):
        self.asked()
        stood = (torch.zeros(4, 3, 4), torch.zeros(4, 3))
        stood[0][1, 2, 0], stood[1][1, 2] = 4.0, 1.0   # where the second wrong answer stood at the third place in the original
        self.part.stood = [stood]
        state, log = torch.zeros(12, 4), torch.zeros(12, 1)
        state[5], log[5, 0] = torch.tensor([4.0, 2.0, 0.0, 0.0]), 0.5   # its row now: where it stood plus the move asked
        cells = self.cells.weighed(torch.zeros(2, 3), torch.zeros(2, 3))
        self.assertAlmostEqual(self.read(self.part, [cells], None, None, stand=self.stand(state, log))['loss'], 0.0, places=6)

    def test_a_part_without_requests_is_read_as_before(self):
        self.part.quiet = self.charged(self.part, [self.cells], ('correct_places', 'correct_prompt'))
        turned = torch.zeros(12, 4)
        turned[6:, 1] = 1.0
        told = self.read(self.part, [self.without_correct(self.cells)], None, None, stand=self.stand(turned))
        self.assertNotIn('asked', told)
        self.assertAlmostEqual(told['loss'], 3.0 * 6 * 1.0, places=4)


RECORDS = Path(__file__).resolve().parents[3] / 'studies/04-round-2-overlap/runs'
ARCHIVED = dict(a=('correction-at-19', -4, 40, -5, None), b=('correction-at-17-original', -3, 25, -8, -5), c=('correction-members-at-17-original', -5, 40, -11, -7))


class WhereThePathsEndAndWhatASettingScores(unittest.TestCase):
    """The allowance of ridges and the score of folds that do not hold the two groups in the cohort's proportion (Astra, November 12, 2026:
    records/retrospectives/2026-11-12-ridge-end-astra.md), on made-up settings and on the three archived candidates' own tables."""

    def setUp(self):
        scope = production()
        self.held_score, self.stalled_after, self.by_group, self.settings_of, self.least = (scope[name] for name in ('held_score', 'stalled_after', 'by_group', 'settings_of', 'least'))
        self.path_end = scope['path_end']

    def test_ridges_down_to_the_unit_are_not_counted(self):
        self.assertEqual(self.stalled_after(0, 5, False), 0)
        self.assertEqual(self.stalled_after(0, 0, False), 0)
        self.assertEqual(self.stalled_after(0, -1, False), 1)

    def test_a_new_least_starts_the_count_again_and_a_ridge_without_one_adds_to_it(self):
        count = 0
        for power, new, wanted in ((-1, True, 0), (-2, False, 1), (-3, True, 0), (-4, False, 1), (-5, False, 2)):
            count = self.stalled_after(count, power, new)
            self.assertEqual(count, wanted)

    def replayed(self, name, patience=2, above=False, record=None):
        """An archived table walked ridge by ridge: the ridge at which the allowance would have ended the paths (None where it is not used
        before the recorded end), and the least setting among those made up to there. `above`: the allowance as it also counts above the
        unit once a setting has scored under the unchanged start (chosen's `above`)."""
        record = json.loads((RECORDS/name/'candidate'/'record.json').read_text()) if record is None else record
        table = record['cross_validation']
        powers = sorted({row['ridge_power'] for row in table if row['ridge_power'] is not None}, reverse=True)
        least_before, count, made, ended = table[0]['score'], 0, [table[0]], None
        for power in range(record['first_ridge_power'], record['last_ridge_power_made'] - 1, -1):
            rows = [row for row in table if row['ridge_power'] == power]
            count = self.stalled_after(count, power, min([row['score'] for row in rows], default=least_before) < least_before, above and least_before < table[0]['score'])
            least_before = min([least_before] + [row['score'] for row in rows])
            made.extend(rows)
            if (power < 0 or above) and count >= patience:
                ended = power
                break
        self.assertTrue(set(powers) <= set(range(record['last_ridge_power_made'], record['first_ridge_power'] + 1)))
        return record, ended, self.least(made)

    @unittest.skipUnless(all((RECORDS/each[0]/'candidate'/'record.json').exists() for each in ARCHIVED.values()), 'the archived candidates\' records are not here')
    def test_the_archived_paths_keep_their_selections_and_end_where_the_decision_says(self):
        for name, power, number, last, wanted in ARCHIVED.values():
            record, ended, taken = self.replayed(name)
            self.assertEqual((record['selected_ridge_power'], record['selected_round'], record['last_ridge_power_made']), (power, number, last))
            self.assertEqual(ended, wanted, name)   # at 19 the paths' own end came first; B ends after 2^-5 and C after 2^-7
            self.assertEqual((taken['ridge_power'], taken['round'], taken['score']), (power, number, record['selected_score']), name)

    @unittest.skipUnless((RECORDS/ARCHIVED['c'][0]/'candidate'/'record.json').exists(), 'the archived candidate\'s record is not here')
    def test_the_recovery_after_one_ridge_without_a_new_least_is_kept_and_an_allowance_of_one_would_lose_it(self):
        record, ended, taken = self.replayed(ARCHIVED['c'][0], patience=1)
        self.assertEqual(ended, -4)
        self.assertEqual((taken['ridge_power'], taken['round']), (-3, 13))
        self.assertGreater(taken['score'], record['selected_score'])

    def walked(self, scores, first, above, patience=2, start=1.0):
        """Made-up ridges from 2^first down, one least score a ridge (None where no state was written): the count after each ridge and the
        ridge at which the allowance ends the paths, as `chosen` walks them."""
        best, count, counts, ended = start, 0, [], None
        for power, score in zip(range(first, first - len(scores), -1), scores):
            count = self.stalled_after(count, power, score is not None and score < best, above and best < start)
            counts.append(count)
            best = best if score is None else min(best, score)
            if ended is None and (power < 0 or above) and count >= patience:
                ended = power
        return counts, ended

    def test_without_the_wider_allowance_nothing_counts_above_the_unit_as_before(self):
        # a new least at 2^4, then none: the ridges down to the unit are made whatever they score, and the two below it use the allowance
        self.assertEqual(self.walked([0.9, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95], 4, above=False), ([0, 0, 0, 0, 0, 1, 2], -2))
        self.assertEqual(self.stalled_after(3, 2, False), 3)   # as the function was: above the unit the count is left as it stands
        self.assertEqual(self.stalled_after(3, 2, True), 3)

    def test_the_flat_first_ridges_cannot_use_the_wider_allowance(self):
        # no setting has scored under the start: five ridges without a new least above the unit count nothing, with it as without
        flat = [1.0, 1.0, None, 1.0, 1.0, 1.0]
        self.assertEqual(self.walked(flat, 5, above=True), ([0, 0, 0, 0, 0, 0], None))
        # and where none ever does, the ridges below the unit count as they did
        self.assertEqual(self.walked(flat + [1.0, 1.0], 5, above=True), self.walked(flat + [1.0, 1.0], 5, above=False))
        self.assertEqual(self.walked(flat + [1.0, 1.0], 5, above=True)[1], -2)

    def test_two_ridges_in_a_row_without_a_new_least_end_the_paths_above_the_unit_once_a_setting_scored_under_the_start(self):
        self.assertEqual(self.walked([1.0, 0.9, 0.95, 0.93, 0.8], 6, above=True), ([0, 0, 1, 2, 0], 3))   # the 0.8 at 2^2 is never made: a budget
        self.assertEqual(self.walked([1.0, 0.9, 0.95, None], 6, above=True), ([0, 0, 1, 2], 3))           # a ridge at which nothing was written is one more

    def test_a_new_least_after_one_ridge_without_one_starts_the_count_again_above_the_unit(self):
        self.assertEqual(self.walked([0.9, 0.95, 0.8, 0.85, 0.85], 4, above=True), ([0, 1, 0, 1, 2], 0))

    def test_a_count_begun_above_the_unit_goes_on_across_it(self):
        self.assertEqual(self.walked([0.9, 0.95, 0.95], 1, above=True), ([0, 1, 2], -1))                # 2^1 a new least, 2^0 and 2^-1 none
        self.assertEqual(self.walked([0.9, 0.95, 0.95, 0.95], 1, above=False), ([0, 0, 1, 2], -2))      # without it the ridge at the unit is not counted

    def test_a_declaration_scopes_the_wider_allowance_by_link(self):
        self.assertEqual(self.path_end({}), dict(patience=None, above=False))
        self.assertEqual(self.path_end(dict(allowance_of_ridges=2), 30), dict(patience=2, above=False))
        scoped = dict(allowance_of_ridges=2, allowance_above_the_unit=dict(from_link=30))
        self.assertEqual([self.path_end(scoped, link)['above'] for link in (29, 30, 31, 34, None)], [False, True, True, True, False])
        self.assertEqual(self.path_end(scoped, 29), dict(patience=2, above=False))   # an earlier link keeps the end it was solved with
        for wrong in (dict(allowance_above_the_unit=dict(from_link=30)), dict(allowance_of_ridges=2, allowance_above_the_unit=True),
                      dict(allowance_of_ridges=2, allowance_above_the_unit=dict(from_link='30'))):
            with self.assertRaisesRegex(ValueError, 'names the first link'):
                self.path_end(wrong, 30)

    def test_a_declaration_scopes_the_second_ridges_held_reading_by_link(self):
        scope = production()
        second_ridge, held = scope['second_ridge'], scope['HELD']
        self.assertEqual([second_ridge({}, 33), second_ridge(dict(second_ridge=0.5), 33), second_ridge(dict(second_ridge='measured'), 33), second_ridge(dict(second_ridge=held), 29)],
                         [0.0, 0.5, 'measured', held])   # with no scope, the declared second ridge at every link
        scoped = dict(second_ridge='measured', second_ridge_holds_the_roundings=dict(from_link=33))
        self.assertEqual([second_ridge(scoped, link) for link in (29, 32, 33, 34, None)], ['measured', 'measured', held, held, 'measured'])   # an earlier link keeps the reading it was solved with
        for wrong in (dict(second_ridge_holds_the_roundings=dict(from_link=33)), dict(second_ridge=0.5, second_ridge_holds_the_roundings=dict(from_link=33)),
                      dict(second_ridge='measured', second_ridge_holds_the_roundings=True), dict(second_ridge='measured', second_ridge_holds_the_roundings=dict(from_link='33'))):
            with self.assertRaisesRegex(ValueError, 'names the first link'):
                second_ridge(wrong, 33)

    @unittest.skipUnless(all((RECORDS/each[0]/'candidate'/'record.json').exists() for each in ARCHIVED.values()), 'the archived candidates\' records are not here')
    def test_the_archived_paths_end_and_select_the_same_with_the_wider_allowance(self):
        for name, power, number, last, wanted in ARCHIVED.values():
            record, ended, taken = self.replayed(name, above=True)
            self.assertEqual(ended, wanted, name)
            self.assertEqual((taken['ridge_power'], taken['round'], taken['score']), (power, number, record['selected_score']), name)

    @unittest.skipUnless(any((RECORDS/'overlap-chain-29-34-original/links/29'/each).exists() for each in ('candidate/record.json', 'elsewhere/solved.json')),
                         'the overlap chain\'s first link is not here')
    def test_the_overlap_chains_first_link_would_have_ended_two_ridges_after_its_least_and_kept_it(self):
        folder = RECORDS/'overlap-chain-29-34-original/links/29'
        record = json.loads(next(folder/each for each in ('candidate/record.json', 'elsewhere/solved.json') if (folder/each).exists()).read_text())
        self.assertEqual((record['selected_ridge_power'], record['selected_round'], record['last_ridge_power_made']), (4, 1, -1))   # as it was solved: every ridge to the unit, and one below
        _, ended, taken = self.replayed(None, above=True, record=record)
        self.assertEqual(ended, 2)   # the least at 2^4, none at 2^3 and 2^2
        self.assertEqual((taken['ridge_power'], taken['round'], taken['score']), (4, 1, record['selected_score']))
        self.assertIsNone(self.replayed(None, above=False, record=record)[1])   # without it the allowance is not used before the end it had

    def test_proportional_folds_score_as_before(self):
        losses, groups = [0.9, 0.5, 0.6], [[0.4, 0.5], [0.1, 0.4], [0.35, 0.25]]
        mean = self.held_score(losses, [10, 10, 10])
        self.assertAlmostEqual(mean, sum(losses) / 3)
        self.assertAlmostEqual(self.held_score(losses, [10, 10, 10], groups, [[1 / 3, 1 / 3]] * 3), mean)

    def test_folds_of_other_proportions_are_summed_by_each_groups_share(self):
        groups = [[0.4, 0.5], [0.1, 0.4], [0.35, 0.25]]   # each fold's reading of the wrong group and of the correct one
        shares = [[5 / 15, 4 / 15], [5 / 15, 6 / 15], [5 / 15, 5 / 15]]
        wanted = (0.4 + 0.1 + 0.35) / 3 + (4 * 0.5 + 6 * 0.4 + 5 * 0.25) / 15
        self.assertAlmostEqual(self.held_score([0.9, 0.5, 0.6], [9, 11, 10], groups, shares), wanted)
        self.assertNotAlmostEqual(wanted, (9 * 0.9 + 11 * 0.5 + 10 * 0.6) / 30)   # the folds' mean by their numbers of answers is another number

    def test_a_group_with_no_answer_in_a_fold_adds_nothing(self):
        self.assertAlmostEqual(self.held_score([7.0, 1.0], [1, 3], [[0.0, 7.0], [0.5, 0.5]], [[0.0, 0.25], [1.0, 0.75]]), 0.25 * 7.0 + 0.5 + 0.75 * 0.5)

    def test_a_readings_two_groups_add_up_to_it_with_the_requests_in_the_wrong_groups(self):
        reading = dict(loss=1.0 + 2.0 + 0.25 + 0.5 + 3.0 + 4.0, merges=[dict(direction=[1.0, 2.0], size=[0.25, 0.5])], quiet=[3.0 + 4.0], asked=[3.0])
        wrong, correct = self.by_group(reading)
        self.assertAlmostEqual(wrong, 1.0 + 0.25 + 3.0)
        self.assertAlmostEqual(correct, 2.0 + 0.5 + 4.0)
        self.assertAlmostEqual(wrong + correct, reading['loss'])
        plain = dict(loss=3.75, merges=[dict(direction=[1.0, 2.0], size=[0.25, 0.5])])   # cells alone
        self.assertEqual(self.by_group(plain), [1.25, 2.5])

    def test_a_ridges_settings_carry_the_groups_and_the_score_by_shares(self):
        taken = lambda read, groups: dict(taken=True, beside=[read], beside_groups=[groups], change_from_the_start_squared=1.0)
        stages = [dict(each_round=[taken(0.9, [0.4, 0.5])]), dict(each_round=[taken(0.5, [0.1, 0.4])]), dict(each_round=[dict(taken=False)])]
        shares = [[5 / 15, 4 / 15], [5 / 15, 6 / 15], [5 / 15, 5 / 15]]
        rows = self.settings_of(-2, stages, [(1.0, 0.0, [0.5, 0.5]), (1.0, 0.0, [0.5, 0.5]), (0.6, 4.0, [0.35, 0.25])], [9, 11, 10], shares)
        self.assertEqual(rows[0]['read_groups'], [[0.4, 0.5], [0.1, 0.4], [0.35, 0.25]])   # the third fold stands where it entered
        self.assertAlmostEqual(rows[0]['score'], (0.4 + 0.1 + 0.35) / 3 + (4 * 0.5 + 6 * 0.4 + 5 * 0.25) / 15)
        self.assertNotIn('read_members', rows[0])   # no reading holds a request

    def test_a_setting_tells_each_folds_held_members(self):
        taken = lambda read, members: dict(taken=True, beside=[read], beside_groups=[[read, 0.0]], beside_members=[members], change_from_the_start_squared=1.0)
        stages = [dict(each_round=[taken(0.9, [0.5, None, 0.4]), taken(0.7, [0.3, None, 0.4])]), dict(each_round=[taken(0.5, [None, 0.5])]), dict(each_round=[])]
        entered = [(1.0, 0.0, [1.0, 0.0], [0.6, None, 0.4]), (1.0, 0.0, [1.0, 0.0], [None, 1.0]), (0.6, 4.0, [0.6, 0.0], [0.25, 0.35])]
        rows = self.settings_of(-2, stages, entered, [3, 2, 2])
        self.assertEqual(rows[0]['read_members'], [[0.5, None, 0.4], [None, 0.5], [0.25, 0.35]])   # the third fold stands where it entered
        self.assertEqual(rows[1]['read_members'], [[0.3, None, 0.4], [None, 0.5], [0.25, 0.35]])   # the second stands at its stage's end
        self.assertEqual(rows[1]['read'], [0.7, 0.5, 0.6])


class TheRowsASumReads(unittest.TestCase):
    """Which rows a step is multiplied into: those some term of the sum weighs, found from the sum's own quadratic."""

    def setUp(self):
        scope = production()
        self.Cells, self.charged, self.asked_of, self.requested, self.with_a_term, self.weighed_change, self.multiplied_where_read = (
            scope[name] for name in ('Cells', 'charged', 'asked_of', 'requested', 'with_a_term', 'weighed_change', 'multiplied_where_read'))
        # two wrong answers and two correct ones, three steps each at three places; the correct answers' three prompt rows and one of a wrong answer's
        self.part = laid([True, True, False, False], [3, 3, 3, 3], [[(0, 0), (1, 1), (2, 2)]] * 4, 3)
        self.part.asker = torch.tensor([2, 2, 0, 3])
        made = torch.Generator().manual_seed(1)
        self.part.x, self.part.xq, self.part.h = torch.randn((12, 6), generator=made), torch.randn((4, 6), generator=made), torch.zeros(12, 4)
        self.cells = self.Cells(torch.zeros(2, 3, 4), torch.zeros(2, 3), torch.tensor([[2.0] * 3, [6.0] * 3]), torch.zeros(2, 3), torch.zeros(2, 3), torch.tensor([[3.0] * 3, [9.0] * 3]))
        self.stand = SimpleNamespace(moves=lambda dy, dy_q: [(dy, dy.sum(1, keepdim=True), dy_q, dy_q.sum(1, keepdim=True))])   # an output change is the movement itself

    def test_with_the_groups_cells_every_answer_row_is_read_and_no_prompt_row(self):
        rows, x, rows_q, xq = self.with_a_term(self.part, [self.cells], self.stand)
        self.assertEqual(rows.tolist(), list(range(12)))
        self.assertEqual(rows_q.tolist(), [])

    def test_with_members_terms_alone_the_rows_read_are_the_correct_answers_and_the_row_asked(self):
        none = self.cells.weighed(torch.zeros(2, 3), torch.zeros(2, 3))
        self.part.quiet = self.charged(self.part, [self.cells], ('correct_places', 'correct_prompt'))
        request = dict(member=1, place=2, merge=0, direction=torch.tensor([0.0, 2.0, 0.0, 0.0]), size=-0.5, weight=5.0, size_weight=7.0, source='a made-up record')
        self.requested(self.part, self.asked_of(self.part, 1, [request]), self.part.quiet)
        rows, x, rows_q, xq = self.with_a_term(self.part, [none], self.stand)
        self.assertEqual(rows.tolist(), [5, 6, 7, 8, 9, 10, 11])   # the second wrong answer's row at the third place, and every row of the two correct answers
        self.assertEqual(rows_q.tolist(), [0, 1, 3])                # the correct answers' prompt rows; the wrong answer's is read by nothing
        self.assertTrue(bool((x == self.part.x[rows]).all()) and bool((xq == self.part.xq[rows_q]).all()))
        step = torch.randn((6, 4), generator=torch.Generator().manual_seed(2))
        whole = self.weighed_change(self.part, [none], self.stand.moves(self.part.x @ step, self.part.xq @ step))
        mine = self.weighed_change(self.part, [none], self.stand.moves(*self.multiplied_where_read(self.part, (rows, x, rows_q, xq), step)))
        self.assertAlmostEqual(float(whole), float(mine), places=3)
        self.assertEqual(self.part.term_rows_told['answer_rows_read'], 7)

    def test_where_every_row_is_read_every_row_is_multiplied(self):
        self.part.quiet = self.charged(self.part, [self.cells], ('correct_prompt', 'wrong_prompt'))
        self.assertIs(self.with_a_term(self.part, [self.cells], self.stand), False)
        step = torch.ones(6, 4)
        out, out_q = self.multiplied_where_read(self.part, False, step)
        self.assertTrue(bool((out == self.part.x @ step).all()) and bool((out_q == self.part.xq @ step).all()))


class TheLastMergeAsTheNormPassesItOn(unittest.TestCase):
    """Behind the last layer's feed-forward matrix: where the rows stand, and what a step does to them, as the output norm passes the model's
    last merge on. Made-up rows in double precision; an output change is taken as the change of the last merge itself."""

    def setUp(self):
        self.scope = production()
        self.Passed, self.passed_on = self.scope['Passed'], self.scope['passed_on']
        made = torch.Generator().manual_seed(11)
        self.norm = dict(weight=torch.rand(12, generator=made, dtype=torch.float64) * 20 - 0.5, scale=0.17, eps=1e-6)
        state = lambda rows, size: torch.randn(rows, 12, generator=made, dtype=torch.float64) * size
        self.states = state(7, 40.0), state(3, 0.02)    # the answer rows, and prompt rows small enough for eps to be felt
        self.origins = state(7, 40.0), state(3, 0.02)   # where the original stood at the same rows
        self.unit = lambda full: (full / full.norm(dim=1, keepdim=True), full.norm(dim=1, keepdim=True).log())
        self.later = [SimpleNamespace(to=self.unit(each)[0], size=each.norm(dim=1, keepdim=True)) for each in self.states]
        (origin, log_origin), (origin_q, log_origin_q) = (self.unit(each) for each in self.origins)
        split = lambda dm, merge: ((dm - merge.to * (merge.to * dm).sum(1, keepdim=True)) / merge.size, (merge.to * dm).sum(1, keepdim=True) / merge.size)   # tube.split
        self.own = ('the feed-forward\'s own merge',)
        self.stand = SimpleNamespace(
            part=SimpleNamespace(behind=SimpleNamespace(origin=origin, log_origin=log_origin, origin_q=origin_q, log_origin_q=log_origin_q)), now=None, asking=None,
            later=(self.later[0], None, self.later[1], None), moved=[self.own, None],
            moves=lambda dy, dy_q: [self.own, (*split(dy, self.later[0]), *split(dy_q, self.later[1]))],
            reaches=lambda: [self.own, tuple(SimpleNamespace(g=1.0, sent=None, rms=1.0, width=12, to=each.to, size=each.size, ratio=1 / each.size) for each in self.later)])
        self.passed = self.Passed(self.stand, self.norm)
        self.through = lambda full: self.passed_on(*self.unit(full), **self.norm)

    def test_the_rows_stand_where_the_norm_passes_them_on_counted_from_what_it_passes_on_of_the_original(self):
        for k, (state, origin) in enumerate(zip(self.states, self.origins)):
            (to, log), (from_to, from_log) = self.through(state), self.through(origin)
            self.assertTrue(torch.allclose(self.passed.moved[1][2 * k], to - from_to, rtol=0, atol=1e-14))
            self.assertTrue(torch.allclose(self.passed.moved[1][2 * k + 1], log - from_log, rtol=0, atol=1e-14))
        self.assertIs(self.passed.moved[0], self.own)   # the feed-forward's own merge is the stand's own

    def test_a_step_moves_the_passed_on_state_as_the_norm_itself_does_to_first_order(self):
        made = torch.Generator().manual_seed(12)
        change = [torch.randn(each.shape, generator=made, dtype=torch.float64) for each in self.states]
        own, (turned, grown, turned_q, grown_q) = self.passed.moves(*change)
        self.assertIs(own, self.own)
        for state, dm, du, dl in zip(self.states, change, (turned, turned_q), (grown, grown_q)):
            small = 1e-6 * state.norm(dim=1, keepdim=True)   # a small part of each row's own size, either way
            (there, there_log), (back, back_log) = self.through(state + small * dm), self.through(state - small * dm)
            self.assertTrue(torch.allclose((there - back) / (2 * small), du, rtol=1e-6, atol=1e-9))
            self.assertTrue(torch.allclose((there_log - back_log) / (2 * small), dl, rtol=1e-6, atol=1e-9))
            self.assertGreater(float(du.norm()), 0.0)

    def test_the_raw_size_reaches_the_passed_on_size_through_eps_and_that_part_is_kept(self):
        own, (turned, grown, turned_q, grown_q) = self.passed.moves(*[each.clone() for each in self.states])   # every row changed along itself: it grows and does not turn
        self.assertLess(float(turned.abs().max()), 1e-12)
        self.assertLess(float(turned_q.abs().max()), 1e-12)
        thin = 12 * self.norm['eps'] / self.norm['scale'] ** 2 / self.states[1].norm(dim=1, keepdim=True) ** 2
        self.assertTrue(torch.allclose(grown_q, thin / (1 + thin), rtol=1e-9))   # the log of the raw size grows by one; the passed-on size takes k of it
        self.assertGreater(float(grown_q.min()), 0.01)   # felt where the raw state is small
        self.assertGreater(float(grown.min()), 0.0)      # and next to nothing, not nothing, where it is large: there the norm divides the raw size out
        self.assertLess(float(grown.max()), 1e-6)

    def test_the_stand_ins_say_how_an_output_change_reaches_the_passed_on_state(self):
        made = torch.Generator().manual_seed(13)
        change = [torch.randn(each.shape, generator=made, dtype=torch.float64) for each in self.states]
        _, (_, grown, _, grown_q) = self.passed.moves(*change)
        own, stand_ins = self.passed.reaches()
        self.assertIs(own, self.own)
        spread = float((self.norm['weight'] ** 2).mean().sqrt())
        for each, merge, at, dm, dl in zip(stand_ins, self.later, self.passed.at, change, (grown, grown_q)):
            self.assertTrue(torch.allclose((each.to * dm).sum(1, keepdim=True) / each.size, dl, rtol=1e-9, atol=1e-12))   # the log of the passed-on size, along the stand-in
            self.assertTrue(torch.allclose(each.ratio, spread / (at['tau'] * merge.size), rtol=1e-12))

    def test_a_part_that_names_no_norm_stands_as_before(self):
        standing = self.scope['standing']
        asked = []
        self.scope['tube'] = SimpleNamespace(Stand=lambda part, weights, g, rounded: asked.append(rounded) or self.stand)
        self.assertIs(standing(SimpleNamespace(), None, None), self.stand)
        self.assertIs(standing(SimpleNamespace(), None, None, rounded='what another stand kept'), self.stand)
        self.assertEqual(asked, [True, 'what another stand kept'])   # as the engine rounds, unless a caller names the roundings to hold
        passed = standing(SimpleNamespace(passes_on=self.norm), None, None)
        self.assertIsInstance(passed, self.Passed)
        self.assertIs(passed.stand, self.stand)

    def test_the_roundings_held_before_the_last_merge_are_the_stands_own(self):
        self.stand.roundings = lambda: 'what each rounding added'
        self.assertEqual(self.passed.roundings(), 'what each rounding added')   # the norm rounds nothing


class AChainsLinksAndFolds(unittest.TestCase):
    def setUp(self):
        self.scope = production()

    def test_every_case_is_in_one_fold_the_fold_of_its_first_answer(self):
        used = [dict(id=name) for name in ('a-channel-h1', 'b-h1', 'c-h3', 'a-channel-h3', 'd-h1', 'b-h3')]
        folds = [np.array([True, False, False, False, True, False]), np.array([False, True, False, True, False, False]), np.array([False, False, True, False, False, True])]
        import re
        made = self.scope['case_folds'](used, folds, case_of=lambda name: re.sub(r'(-channel)?-h\d$', '', name))
        self.assertEqual([each.tolist() for each in made], [[True, False, False, True, True, False], [False, True, False, False, False, True], [False, False, True, False, False, False]])
        self.assertTrue(all(sum(int(each[i]) for each in made) == 1 for i in range(len(used))))

    def test_a_link_starts_from_what_the_last_written_link_left(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            run = root/'runs'/'a-chain'
            self.scope['tube'] = SimpleNamespace(ROOT=root)
            chain = dict(links=[29, 30, 31], matrix='blk.{layer}.ffn_down.weight', source_run='a-sweep', first_state=dict(model='models/original.gguf', model_sha256='0' * 64),
                         model='runs/a-chain/model/a-chain.gguf')
            linked = self.scope['linked']
            first = linked(run, chain, 29)
            self.assertEqual((first['model'], first['matrix'], first['source_rows'], first['links_before']), ('models/original.gguf', 'blk.29.ffn_down.weight', 'runs/a-chain/links/29/rows.npz', []))
            with self.assertRaises(ValueError):
                linked(run, chain, 30)   # the link before it is not finished
            with self.assertRaises(ValueError):
                linked(run, chain, 28)
            (run/'links'/'29').mkdir(parents=True)
            (run/'links'/'29'/'written.json').write_text(json.dumps(dict(written=True, model='runs/a-chain/model/a-chain.gguf', model_sha256='a' * 64)))
            second = linked(run, chain, 30)
            self.assertEqual((second['model'], second['model_sha256'], second['links_before']), ('runs/a-chain/model/a-chain.gguf', 'a' * 64, [dict(link=29, written=True)]))
            (run/'links'/'30').mkdir(parents=True)
            (run/'links'/'30'/'written.json').write_text(json.dumps(dict(written=False, why='no change')))
            third = linked(run, chain, 31)   # a link that wrote nothing leaves the state it found
            self.assertEqual((third['model'], third['model_sha256']), ('runs/a-chain/model/a-chain.gguf', 'a' * 64))
            self.assertEqual(third['links_before'], [dict(link=29, written=True), dict(link=30, written=False)])

    def test_a_first_link_reads_the_rows_another_run_kept_by_their_hash_and_a_later_link_its_own(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            run, kept = root/'runs'/'a-chain', root/'runs'/'another'/'links'/'29'/'rows.npz'
            kept.parent.mkdir(parents=True)
            kept.write_bytes(b'the rows another run kept at this matrix')
            self.scope['tube'] = SimpleNamespace(ROOT=root, digest=digest)
            chain = dict(links=[29, 30], matrix='blk.{layer}.ffn_down.weight', source_run='a-sweep', first_state=dict(model='models/original.gguf', model_sha256='0' * 64),
                         model='runs/a-chain/model/a-chain.gguf', first_rows=dict(path='runs/another/links/29/rows.npz', sha256=digest(kept)))
            linked = self.scope['linked']
            self.assertEqual(linked(run, chain, 29)['source_rows'], 'runs/another/links/29/rows.npz')
            (run/'links'/'29').mkdir(parents=True)
            (run/'links'/'29'/'written.json').write_text(json.dumps(dict(written=True, model='runs/a-chain/model/a-chain.gguf', model_sha256='a' * 64)))
            self.assertEqual(linked(run, chain, 30)['source_rows'], 'runs/a-chain/links/30/rows.npz')   # read through the chain's own file
            kept.write_bytes(b'other rows under the same name')
            with self.assertRaisesRegex(ValueError, 'not the rows the chain declares'):
                linked(run, chain, 29)


class ASolveReturnedFromAnotherMachine(unittest.TestCase):
    """A candidate's solve made on another machine is this command's own problem, held by hashes and counted again, or it is refused."""

    def setUp(self):
        self.scope = production()
        self.held = TemporaryDirectory()
        self.addCleanup(self.held.cleanup)
        root = Path(self.held.name)
        self.run = root/'runs'/'a-chain'
        self.folder = self.run/'links'/'29'
        self.back = self.folder/'elsewhere'
        self.back.mkdir(parents=True)
        self.commits = {}   # what `git show <commit>:<path>` gives, by commit
        ran = lambda command, **named: SimpleNamespace(stdout=('\n'.join(self.commits) if 'log' in command else self.commits[command[-1].split(':')[0]]))
        self.scope['tube'], self.scope['subprocess'] = SimpleNamespace(ROOT=root, digest=digest), SimpleNamespace(run=ran)
        (self.folder/'rows.npz').write_bytes(b'the rows')
        (self.folder/'asked.npz').write_bytes(b'the request')
        self.declaration = dict(method_step=5, hypothesis='a difference recurs', solver=dict(second_ridge='measured'))
        (self.run/'declaration.json').write_text(json.dumps(self.declaration))
        self.stands = torch.zeros(4, 3)
        kept = self.stands.clone()
        kept[0, 0], kept[2, 1] = 1.0, -2.0
        np.save(self.back/'blk.29.ffn_down.weight.npy', kept.numpy())
        (self.back/'solved.json').write_text(json.dumps(dict(status='changed', selected_ridge_power=-6)))
        (self.back/'solve.out').write_text('')
        self.used = [dict(id='a-h1'), dict(id='b-h1'), dict(id='c-h1')]
        self.folds = [np.array([True, False, False]), np.array([False, True, False]), np.array([False, False, True])]
        self.at = dict(state=dict(matrix='blk.29.ffn_down.weight', source_rows='runs/a-chain/links/29/rows.npz'), layer=29, kind='feedforward', folder=self.folder, declaration=self.declaration)
        solver = dict(correction_sha256='c' * 64, tube_sha256='d' * 64)
        self.told = dict(card='a rented card', card_memory_gib=31.4, torch='2', numpy='2', solver_as_imported_here=dict(solver), bundle_sha256='b' * 64, started_ct='then', ended_ct='later', seconds=10.0,
                         max_memory_allocated=1, max_memory_reserved=2, matrix_sha256=digest(self.back/'blk.29.ffn_down.weight.npy'), solved_sha256=digest(self.back/'solved.json'), weights_changed=2,
                         laid=dict(solver, run='a-chain', link=29, tensor='blk.29.ffn_down.weight', layer=29, kind='feedforward', rows='runs/a-chain/links/29/rows.npz',
                                   rows_sha256=digest(self.folder/'rows.npz'), asked_sha256=digest(self.folder/'asked.npz'), fitting_answers=['a-h1', 'b-h1', 'c-h1'], fold_sizes=[1, 1, 1],
                                   rows_asked=1, declaration_sha256=digest(self.run/'declaration.json'), laid_on='a card here', laid_ct='before'))

    def taken(self, **laid):
        told = dict(self.told, laid=dict(self.told['laid'], **laid))
        (self.back/'solved_with.json').write_text(json.dumps(told))
        return self.scope['returned'](self.back, self.at, self.run, 29, self.used, self.folds, [dict(answer=0)], self.stands)

    def test_this_commands_own_problem_is_taken_with_where_and_with_what_it_was_solved(self):
        kept, record, elsewhere = self.taken()
        self.assertEqual(int((kept != self.stands).sum()), 2)
        self.assertEqual(record, dict(status='changed', selected_ridge_power=-6))
        self.assertEqual((elsewhere['solver']['sha256'], elsewhere['card'], elsewhere['declaration'], elsewhere['seconds']), ('c' * 64, 'a rented card', 'the file as it stands', 10.0))

    def test_a_problem_laid_with_another_end_of_the_paths_is_refused(self):
        self.declaration['solver'] = dict(second_ridge='measured', allowance_of_ridges=2, allowance_above_the_unit=dict(from_link=29))
        (self.run/'declaration.json').write_text(json.dumps(self.declaration))
        standing = dict(declaration_sha256=digest(self.run/'declaration.json'))
        with self.assertRaisesRegex(ValueError, 'another end of the paths'):
            self.taken(**standing)   # a file that names none was laid before a declaration could scope it: below the unit only
        with self.assertRaisesRegex(ValueError, 'another end of the paths'):
            self.taken(paths_end=dict(patience=2, above=False), **standing)
        self.assertEqual(self.taken(paths_end=dict(patience=2, above=True), **standing)[2]['paths_end'], dict(patience=2, above=True))
        self.declaration['solver'] = dict(second_ridge='measured', allowance_of_ridges=2, allowance_above_the_unit=dict(from_link=30))   # this link lies before the scope
        (self.run/'declaration.json').write_text(json.dumps(self.declaration))
        self.assertIn('below the unit only', self.taken(declaration_sha256=digest(self.run/'declaration.json'))[2]['paths_end'])

    def test_a_problem_laid_with_another_second_ridge_is_refused(self):
        held = self.scope['HELD']
        self.declaration['solver'] = dict(second_ridge='measured', second_ridge_holds_the_roundings=dict(from_link=29))
        (self.run/'declaration.json').write_text(json.dumps(self.declaration))
        standing = dict(declaration_sha256=digest(self.run/'declaration.json'))
        with self.assertRaisesRegex(ValueError, 'another second ridge'):
            self.taken(**standing)   # a file that names none was laid before a declaration could scope the reading: the declared second ridge as it is
        with self.assertRaisesRegex(ValueError, 'another second ridge'):
            self.taken(second_ridge='measured', **standing)
        self.taken(second_ridge=held, **standing)
        self.declaration['solver'] = dict(second_ridge='measured', second_ridge_holds_the_roundings=dict(from_link=30))   # this link lies before the scope
        (self.run/'declaration.json').write_text(json.dumps(self.declaration))
        self.taken(declaration_sha256=digest(self.run/'declaration.json'))
        with self.assertRaisesRegex(ValueError, 'another second ridge'):
            self.taken(second_ridge=held, declaration_sha256=digest(self.run/'declaration.json'))

    def test_a_solve_still_under_way_is_not_taken(self):
        (self.back/'solved.json').unlink()
        with self.assertRaisesRegex(ValueError, 'under way on another machine'):
            self.taken()

    def test_another_problem_is_refused(self):
        for other in (dict(link=30), dict(rows_sha256='0' * 64), dict(asked_sha256='0' * 64), dict(fold_sizes=[2, 1, 0]), dict(fitting_answers=['a-h1', 'b-h1'])):
            with self.assertRaisesRegex(ValueError, 'another problem'):
                self.taken(**other)

    def test_a_declaration_that_gained_a_dated_revision_since_is_the_same_and_one_that_changed_a_field_is_not(self):
        was = json.dumps(self.declaration).encode()
        self.commits['1234567890'] = was
        self.at['declaration'] = dict(self.declaration, revisions=[dict(at='later', what_changes='where a solve runs')])
        (self.run/'declaration.json').write_text(json.dumps(self.at['declaration']))
        elsewhere = self.taken(declaration_sha256=hashlib.sha256(was).hexdigest())[2]
        self.assertEqual(elsewhere['declaration'], 'as commit 12345678 holds it')
        self.at['declaration'] = dict(self.at['declaration'], hypothesis='another one')
        (self.run/'declaration.json').write_text(json.dumps(self.at['declaration']))
        with self.assertRaisesRegex(ValueError, 'more than its dated revisions'):
            self.taken(declaration_sha256=hashlib.sha256(was).hexdigest())
        with self.assertRaisesRegex(ValueError, 'no commit of'):
            self.taken(declaration_sha256='0' * 64)

    def test_a_problem_laid_with_one_solver_and_solved_with_another_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'laid with one solver and solved with another'):
            self.taken(correction_sha256='e' * 64)

    def test_a_matrix_that_is_not_the_one_its_solve_kept_is_refused(self):
        other = self.stands.clone()
        other[1, 1] = 5.0
        np.save(self.back/'blk.29.ffn_down.weight.npy', other.numpy())
        with self.assertRaisesRegex(ValueError, 'not the one its solve kept the hash of'):
            self.taken()
        self.told['matrix_sha256'] = digest(self.back/'blk.29.ffn_down.weight.npy')   # its hash kept right, and one weight changed where the solve says two
        with self.assertRaisesRegex(ValueError, 'does not differ from the state'):
            self.taken()


class TheActionsOwnDirections(unittest.TestCase):
    """What speeds the linear solves and what a writing is nearest in: the cells' action on the rows' inputs is a gram of one row of inputs for
    each cell of each merge read, and its vectors are read off those rows. The action itself is never made (at an input 12288 wide it did
    not fit a 16 GB card beside a solve's rows). Six made-up answers at four places and two merges: sixteen rows of inputs."""

    def setUp(self):
        self.scope = production()
        self.tube = self.scope['tube'] = of_tube('mean_inputs', 'gram', 'measure_of')
        self.basis_of, self.Cells, self.resolved = self.scope['basis_of'], self.scope['Cells'], self.scope['RESOLVED']
        self.places, self.outputs = 4, 5
        self.made = torch.Generator().manual_seed(7)
        self.steps = [5, 4, 6, 4, 5, 4]
        pairs = [[(0, 0), (1, 1), (2, 1), (3, 2), (4, 3)], [(0, 0), (1, 1), (2, 2), (3, 3)], [(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 3)],
                 [(0, 0), (1, 1), (2, 2), (3, 3)], [(0, 0), (1, 1), (2, 2), (3, 2), (4, 3)], [(0, 0), (1, 1), (2, 2), (3, 3)]]
        self.part = laid([True, False, True, False, True, False], self.steps, pairs, self.places)
        slot, self.part.place = self.part.cells // self.places, self.part.cells % self.places   # as tube.Layout names them
        of_wrong = self.part.wrong[slot]
        self.part.group = (~of_wrong).long()
        self.part.members = torch.where(of_wrong, self.part.wrong.sum(), (~self.part.wrong).sum())
        rows = sum(self.steps)
        merge = lambda: SimpleNamespace(g=torch.rand(self.outputs, generator=self.made) + 0.5, to=torch.randn(rows, self.outputs, generator=self.made),
                                        sent=torch.randn(rows, self.outputs, generator=self.made), width=self.outputs, rms=torch.rand(rows, 1, generator=self.made) + 0.5,
                                        size=torch.rand(rows, 1, generator=self.made) + 0.5, ratio=torch.rand(rows, 1, generator=self.made) + 0.5)
        self.merges = [merge(), merge()]
        self.stand = SimpleNamespace(reaches=lambda: [(each, None) for each in self.merges])
        cells = lambda: self.Cells(torch.zeros(2, self.places, self.outputs), torch.zeros(2, self.places), torch.rand(2, self.places, generator=self.made) + 0.1,
                                   torch.zeros(2, self.places), torch.zeros(2, self.places), torch.rand(2, self.places, generator=self.made) + 0.1)
        self.frames = [cells(), cells()]

    def at(self, inputs):
        """The basis at inputs this wide, and the action made as a matrix: the sum over the merges of the gram of the cells' rows of inputs."""
        self.part.x = torch.randn(sum(self.steps), inputs, generator=self.made)
        share = self.part.weight / self.part.members
        action = sum(self.tube.gram(self.tube.mean_inputs(self.part, share * now.ratio[self.part.at, 0]), cells.weight.flatten()) for cells, now in zip(self.frames, self.merges))
        return self.basis_of(self.part, self.stand, self.frames, self.outputs), action

    def test_the_vectors_kept_make_the_action_and_nothing_else_is_read(self):
        found, action = self.at(40)
        self.assertEqual((tuple(found['vectors'].shape), found['rank'], found['rows']), ((40, 16), 16, 16))   # as many as the rows of inputs, of 40 directions
        vectors, values = found['vectors'].double(), found['values'].double()
        self.assertLess(float(((vectors * values) @ vectors.T - action).norm() / action.norm()), 1e-5)
        self.assertLess(float((vectors.T @ vectors - torch.eye(16, dtype=torch.float64)).abs().max()), 1e-5)
        self.assertTrue(bool((values[1:] >= values[:-1]).all()))   # ascending, as a factoring of the action gives them
        wide = torch.linalg.eigvalsh(action)
        self.assertLess(float((values - wide[-16:]).abs().max() / wide[-1]), 1e-5)
        self.assertLess(float(wide[:-16].abs().max() / wide[-1]), 1e-12)   # the action reads no other direction of the inputs
        self.assertAlmostEqual(found['trace'] / float(action.diagonal().sum()), 1.0, places=9)
        self.assertLess(max(found['rebuilt_within'], found['orthonormal_within']), self.resolved)

    def test_at_inputs_no_wider_than_the_rows_the_vectors_are_every_direction(self):
        found, action = self.at(10)
        self.assertEqual((tuple(found['vectors'].shape), found['rank'], found['rows']), ((10, 10), 10, 16))
        vectors, values = found['vectors'].double(), found['values'].double()
        self.assertLess(float(((vectors * values) @ vectors.T - action).norm() / action.norm()), 1e-5)

    def test_the_size_cells_part_is_made_as_before(self):
        found, _ = self.at(40)
        share, toward = self.part.weight / self.part.members, found['size_direction']
        sized = None
        for cells, now in zip(self.frames, self.merges):
            scaled = now.g * now.to
            reach = (scaled - now.sent * (now.sent * scaled).sum(1, keepdim=True) / now.width) / (now.rms * now.size)
            one = self.tube.gram(self.tube.mean_inputs(self.part, share * (reach @ toward)[self.part.at]), cells.size_weight.flatten())
            sized = one if sized is None else sized.add_(one)
        self.assertTrue(bool((found['size_action'] == sized).all()))
        self.assertEqual(found['size_trace'], float(sized.diagonal().sum()))

    def test_a_writings_measure_from_the_kept_vectors_is_the_one_from_every_eigenvector(self):
        found, action = self.at(40)
        values, vectors = torch.linalg.eigh(action)
        every = dict(found, values=values.clamp(min=0).float(), vectors=vectors.float(), rank=16)   # as the action's own factoring gave it: every eigenvector, the largest 16 read
        for ridge in (1e-1, 1e-4):
            mine, whole = self.tube.measure_of([found], 0.8, ridge), self.tube.measure_of([every], 0.8, ridge)
            for one, other in ((mine['upper'], whole['upper']), (mine['along'][1], whole['along'][1])):
                self.assertLess(float((one - other).norm() / other.norm()), 1e-4)
            self.assertTrue(bool((mine['along'][0] == whole['along'][0]).all()))

    def test_a_cell_that_weighs_less_than_nothing_is_refused(self):
        self.frames[0].weight[0, 0] = -1.0
        with self.assertRaisesRegex(ValueError, 'less than nothing'):
            self.at(40)

    def test_a_parts_rows_are_moved_and_nothing_else_of_it_is_changed(self):
        placed = self.scope['placed']
        self.part.x, self.part.xq = torch.randn(4, 6, generator=self.made), torch.randn(2, 6, generator=self.made)
        x, xq = self.part.x.clone(), self.part.xq.clone()
        self.assertIs(placed(self.part, 'cpu'), self.part)
        self.assertFalse(hasattr(self.part, 'term_rows'))   # not found yet: left to the part's first round
        self.part.term_rows = False   # every row is read
        self.assertIs(placed(self.part, 'cpu').term_rows, False)
        rows, rows_q = torch.tensor([0, 2]), torch.tensor([1])
        self.part.term_rows = (rows, self.part.x[rows], rows_q, self.part.xq[rows_q])
        placed(self.part, 'cpu')
        self.assertTrue(bool((self.part.x == x).all()) and bool((self.part.xq == xq).all()))
        self.assertTrue(self.part.term_rows[0] is rows and self.part.term_rows[2] is rows_q)
        self.assertTrue(bool((self.part.term_rows[1] == x[rows]).all()) and bool((self.part.term_rows[3] == xq[rows_q]).all()))

class TheLastMergeOnATextOfTheModelsOwn(unittest.TestCase):
    """Behind the last layer's feed-forward matrix, on answers the model wrote by itself: an answer's steps have no row of the original, so they
    stand as the norm passes them on and each answer's means are counted from where the norm passes on the original's own rows of it; the
    question's positions keep the original's rows. Made-up rows in double precision, two answers of four and three steps on three places."""

    def setUp(self):
        self.scope = production()
        self.Passed, self.passed_on, self.member_means = self.scope['Passed'], self.scope['passed_on'], self.scope['member_means']
        made = torch.Generator().manual_seed(21)
        self.norm = dict(weight=torch.rand(12, generator=made, dtype=torch.float64) * 20 - 0.5, scale=0.17, eps=1e-6)
        state = lambda rows, size: torch.randn(rows, 12, generator=made, dtype=torch.float64) * size
        self.states = state(7, 40.0), state(3, 0.02)
        self.origins = state(7, 40.0), state(3, 0.02)
        self.unit = lambda full: (full / full.norm(dim=1, keepdim=True), full.norm(dim=1, keepdim=True).log())
        self.through = lambda full: self.passed_on(*self.unit(full), **self.norm)
        self.later = [SimpleNamespace(to=self.unit(each)[0], size=each.norm(dim=1, keepdim=True)) for each in self.states]
        self.layout = laid([True, False], [4, 3], [[(0, 0), (1, 0), (2, 1), (3, 2)], [(0, 0), (1, 1), (2, 2)]], 3)
        self.layout.weight = self.layout.weight.double()
        self.scope['DEVICE'] = 'cpu'

    def stand(self, origin, stood):
        """A stand's stand-in whose answer rows are counted from `origin` (the original's rows, or nothing) and whose part stood at `stood`."""
        (to, log), (to_q, log_q) = origin, self.unit(self.origins[1])
        return SimpleNamespace(part=SimpleNamespace(behind=SimpleNamespace(origin=to, log_origin=log, origin_q=to_q, log_origin_q=log_q), stood=stood), now=None, asking=None,
                               later=(self.later[0], None, self.later[1], None), moved=['the feed-forward\'s own merge', None])

    def means_of(self, values):
        out = torch.zeros((self.layout.n * self.layout.places, values.shape[1]), dtype=torch.float64).index_add_(0, self.layout.cells, values[self.layout.at] * self.layout.weight[:, None])
        return out.view(self.layout.n, self.layout.places, -1)

    def test_an_answers_steps_stand_as_the_norm_passes_them_on_and_the_questions_positions_keep_the_originals_rows(self):
        nothing = torch.zeros(7, 12, dtype=torch.float64), torch.zeros(7, 1, dtype=torch.float64)
        passed = self.Passed(self.stand(nothing, stood='where the answers stood'), self.norm)
        to, log = self.through(self.states[0])
        self.assertTrue(torch.equal(passed.moved[1][0], to) and torch.equal(passed.moved[1][1], log))
        (to_q, log_q), (from_q, from_log_q) = self.through(self.states[1]), self.through(self.origins[1])
        self.assertTrue(torch.allclose(passed.moved[1][2], to_q - from_q, rtol=0, atol=1e-14))
        self.assertTrue(torch.allclose(passed.moved[1][3], log_q - from_log_q, rtol=0, atol=1e-14))
        self.assertTrue(bool(torch.isfinite(torch.cat([each.flatten() for each in passed.moved[1]])).all()))

    def test_on_the_same_text_counting_from_where_the_norm_passes_the_answer_on_is_counting_row_by_row(self):
        by_row = self.Passed(self.stand(self.unit(self.origins[0]), stood=None), self.norm)   # the recordings' own text: a row of the original beside every row
        from_to, from_log = self.through(self.origins[0])
        stood = self.means_of(from_to), self.means_of(from_log)[..., 0]   # stood_of with passes_on: the original's rows through the norm, then each answer's means
        nothing = torch.zeros(7, 12, dtype=torch.float64), torch.zeros(7, 1, dtype=torch.float64)
        by_place = self.Passed(self.stand(nothing, stood=[None, stood]), self.norm)
        self.scope['DEVICE'] = 'cpu'
        double = lambda part, turned, grown, stood=None: self.member_means(part, turned.float(), grown.float(), None if stood is None else (stood[0].float(), stood[1].float()))
        rows, sizes = double(self.layout_float(), by_row.moved[1][0], by_row.moved[1][1])
        places, place_sizes = double(self.layout_float(), by_place.moved[1][0], by_place.moved[1][1], stood)
        self.assertTrue(torch.allclose(rows, places, rtol=0, atol=2e-6))
        self.assertTrue(torch.allclose(sizes, place_sizes, rtol=0, atol=2e-6))
        self.assertGreater(float(rows.abs().max()), 0.1)   # the answers did move: the two counts agree on something

    def layout_float(self):
        return SimpleNamespace(n=self.layout.n, places=self.layout.places, at=self.layout.at, cells=self.layout.cells, weight=self.layout.weight.float(), wrong=self.layout.wrong)

    def test_a_step_does_the_same_whatever_the_rows_are_counted_from(self):
        nothing = torch.zeros(7, 12, dtype=torch.float64), torch.zeros(7, 1, dtype=torch.float64)
        own, beside = self.Passed(self.stand(nothing, stood='where the answers stood'), self.norm), self.Passed(self.stand(self.unit(self.origins[0]), stood=None), self.norm)
        for name in ('to', 'log', 'tau', 'eased'):
            self.assertTrue(torch.equal(own.at[0][name], beside.at[0][name]) and torch.equal(own.at[1][name], beside.at[1][name]))

    def test_positions_that_were_given_no_row_of_the_original_are_refused(self):
        nothing = torch.zeros(7, 12, dtype=torch.float64), torch.zeros(7, 1, dtype=torch.float64)
        stand = self.stand(nothing, stood='where the answers stood')
        stand.part.behind.origin_q, stand.part.behind.log_origin_q = torch.zeros(3, 12, dtype=torch.float64), torch.zeros(3, 1, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, 'the question\'s positions are counted from what the norm passes on'):
            self.Passed(stand, self.norm)

    def test_where_an_answer_stood_at_the_last_merge_is_where_the_norm_passes_its_rows_on(self):
        stood_of = self.scope['stood_of']
        members = [dict(id='first', steps=4, question=2, correct=False), dict(id='left out', steps=5, question=2, correct=True), dict(id='second', steps=3, question=2, correct=True)]
        made = torch.Generator().manual_seed(22)
        kept = torch.randn(12, 12, generator=made, dtype=torch.float64) * 40.0   # the original's reading of all three answers' steps, in their order
        to, log = self.unit(kept)
        with TemporaryDirectory() as folder:
            (Path(folder)/'pairs').mkdir()
            for name, pairs in (('first', [(0, 0), (1, 0), (2, 1), (3, 2)]), ('second', [(0, 0), (1, 1), (2, 2)])):
                np.save(Path(folder)/'pairs'/f'{name}.npy', np.array(pairs))
            self.scope['ladder'] = SimpleNamespace(CORRESPONDENCE=Path(folder))
            self.scope['tube'] = SimpleNamespace(picks=lambda members: ([True, False, True], None), reading_of=lambda source: 'the reading', Layout=of_tube_class('Layout'),
                                                 kept=lambda reading, kind, layer: (to.numpy(), log.numpy()))
            raw = stood_of('the source', members, 'layer', 34, 3)
            passed = stood_of('the source', members, 'layer', 34, 3, self.norm)
        fitting = torch.tensor([0, 1, 2, 3, 9, 10, 11])   # the two fitting answers' rows of the reading
        through_to, through_log = self.passed_on(to[fitting], log[fitting], **self.norm)
        self.assertTrue(torch.allclose(raw[0].double(), self.means_of(to[fitting]), rtol=0, atol=1e-6))
        self.assertTrue(torch.allclose(passed[0].double(), self.means_of(through_to), rtol=0, atol=1e-6))
        self.assertTrue(torch.allclose(passed[1].double(), self.means_of(through_log)[..., 0], rtol=0, atol=1e-5))
        self.assertGreater(float((passed[0] - raw[0]).abs().max()), 0.01)   # the norm turns the state: the two standings are not the same


def of_tube_class(name):
    """One of tube.py's own classes by name, on the CPU."""
    source = Path(__file__).resolve().parents[1] / 'pipeline/weight_edit/tube.py'
    definitions: list[ast.stmt] = [node for node in ast.parse(source.read_text()).body if isinstance(node, ast.ClassDef) and node.name == name]
    assert len(definitions) == 1
    scope: dict[str, Any] = dict(np=np, torch=torch, DEVICE='cpu')
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), scope)
    return scope[name]


if __name__ == '__main__':
    unittest.main()
