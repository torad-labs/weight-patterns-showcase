"""The wrong group's cells aimed at the nearest mixture of the original correct answers' own states (pipeline/weight_edit/mixture.py): the
coefficients are the joint ones, a reading without the option is what it was, identical members give correction.py's own cell, a cell stands
at the wrong group's reference plus its movement, a correct member's own error is charged as before, and cells with their coefficients held
never read under the cells themselves.

Loads the production definitions by name from correction.py and mixture.py and runs them on the CPU with small made-up members; no model, no
card, no file of a run.
"""
import ast
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np
import torch

FROM_CORRECTION = ('Cells', 'means', 'member_means', 'grouped', 'seen', 'without_correct', 'quiet_of', 'REQUESTS', 'charged', 'rested', 'quiet_sum', 'nothing_left', 'read', 'searched')
FROM_MIXTURE = ('FINE', 'LEAST', 'simplex', 'joined', 'Mixed')
EPS = float(torch.finfo(torch.float32).eps)


def production():
    folder = Path(__file__).resolve().parents[1] / 'pipeline/weight_edit'
    named = lambda node: node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None
    scope: dict[str, Any] = dict(json=json, math=math, np=np, torch=torch, copy=copy, DEVICE='cpu', TINY=float(torch.finfo(torch.float32).tiny), EPS=EPS)
    for name, wanted in (('correction.py', FROM_CORRECTION), ('mixture.py', FROM_MIXTURE)):
        definitions: list[ast.stmt] = [node for node in ast.parse((folder / name).read_text()).body if named(node) in wanted]
        assert len(definitions) == len(wanted)
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(folder / name), 'exec'), scope)
    return scope


def grid(steps):
    """Every point of the simplex of three members on a grid: coefficients none negative, summing to one."""
    first, second = np.meshgrid(np.arange(steps + 1), np.arange(steps + 1), indexing='ij')
    keep = first + second <= steps
    return np.stack([first[keep], second[keep], steps - first[keep] - second[keep]], 1) / steps


def cost_of(alpha, where, size, members, sizes, radius, size_radius, weight, size_weight):
    """The module's F at one place for many coefficient rows, by its definition: the cell stands at `where` and `size`, the members at `members`
    (members x width) and `sizes`."""
    away = np.linalg.norm(where[None] - alpha @ members, axis=1)
    off = np.abs(size - alpha @ sizes)
    return weight * np.clip(away - radius, 0, None) ** 2 + size_weight * np.clip(off - size_radius, 0, None) ** 2


class Made:
    """Some places with three members each: the wrong group's reference at nothing (features are counted from it), so a member's feature is its
    offset and a cell stands at the wrong group's movement."""

    def __init__(self, scope, seed, places=6, width=3, radius=0.0625, size_radius=0.03125, weight=2.0, size_weight=40.0, members=3):   # numbers float32 holds, as the cells keep them
        generator = torch.Generator().manual_seed(seed)
        self.members = torch.randn(members, places, width, generator=generator, dtype=torch.float64)
        self.sizes = torch.randn(members, places, generator=generator, dtype=torch.float64) * 0.3
        target = torch.stack([self.members.mean(0).float(), torch.zeros(places, width)])   # the pooled target, and no movement for the correct group
        size_target = torch.stack([self.sizes.mean(0).float(), torch.zeros(places)])
        self.cells = scope['Cells'](target, torch.full((2, places), radius), torch.full((2, places), weight), size_target, torch.full((2, places), size_radius), torch.full((2, places), size_weight))
        self.mixed = scope['Mixed'](self.cells, self.members, self.sizes)
        self.mean = torch.randn(2, places, width, generator=generator) * 0.5
        self.size = torch.randn(2, places, generator=generator) * 0.2
        self.given = dict(radius=radius, size_radius=size_radius, weight=weight, size_weight=size_weight)


class TheNearestPointOfTheSimplex(unittest.TestCase):
    def test_it_is_on_the_simplex_and_no_grid_point_is_nearer(self):
        simplex = production()['simplex']
        generator = torch.Generator().manual_seed(2)
        given = torch.randn(40, 3, generator=generator, dtype=torch.float64)
        found = simplex(given)
        self.assertTrue(bool((found >= 0).all()))
        self.assertTrue(torch.allclose(found.sum(1), torch.ones(40, dtype=torch.float64)))
        every = torch.from_numpy(grid(200))
        nearest = ((given[:, None] - every[None]) ** 2).sum(-1).min(1).values
        self.assertTrue(bool((((given - found) ** 2).sum(1) <= nearest + 1e-12).all()))
        inside = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64)
        self.assertTrue(torch.allclose(simplex(inside), inside))


class TheCoefficientsAreTheJointOnes(unittest.TestCase):
    """One set of coefficients for the direction and the size together, least for the whole cost with its radii (Astra's specification of
    November 12: not the direction's alone, and not a size chosen apart)."""

    def setUp(self):
        self.scope = production()

    def test_the_cost_attained_is_the_least_any_coefficients_give_and_the_bound_holds_it(self):
        for seed in (1, 4, 8):
            made = Made(self.scope, seed)
            found = made.mixed.mixed(made.mean, made.size)
            every = grid(300)
            for place in range(made.mean.shape[1]):
                least = cost_of(every, made.mean[0, place].double().numpy(), float(made.size[0, place]), made.members[:, place].numpy(), made.sizes[:, place].numpy(), **made.given).min()
                attained, bound = float(found['cost'][place]), float(found['bound'][place])
                self.assertLessEqual(attained, least + 1e-12)   # no grid point reads less
                self.assertGreaterEqual(least, attained - bound - 1e-12)   # and the least cost is no further under the attained one than the bound
                own = cost_of(found['alpha'][place].numpy()[None], made.mean[0, place].double().numpy(), float(made.size[0, place]), made.members[:, place].numpy(), made.sizes[:, place].numpy(), **made.given)[0]
                self.assertAlmostEqual(attained, own, places=10)   # what the search says it attained is the definition's cost at its coefficients
            self.assertLessEqual(float(found['bound'].sum()), EPS * float(found['cost'].sum()) + 1e-300)

    def test_the_direction_alone_would_choose_other_coefficients_and_leave_more(self):
        # two members at either end of a line, the cell at the first one's direction but at the second one's size: the direction alone takes the first
        # member whole and leaves the whole size error; the joint coefficients give up some direction for the size
        members = torch.tensor([[[0.0, 0.0]], [[1.0, 0.0]]], dtype=torch.float64)   # members x places x width
        sizes = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        cells = self.scope['Cells'](torch.tensor([[[0.5, 0.0]], [[0.0, 0.0]]]), torch.full((2, 1), 0.125), torch.full((2, 1), 1.0), torch.tensor([[0.5], [0.0]]), torch.full((2, 1), 0.125), torch.full((2, 1), 1.0))
        mixed = self.scope['Mixed'](cells, members, sizes)
        mean, size = torch.zeros(2, 1, 2), torch.tensor([[1.0], [0.0]])   # the wrong group stands at the first member's direction and the second one's size
        found = mixed.mixed(mean, size)
        beta = float(found['alpha'][0, 1])
        # by hand: cost(beta) = max(beta - 0.125, 0)^2 + max(1 - beta - 0.125, 0)^2, least at beta = 0.5
        self.assertAlmostEqual(beta, 0.5, places=6)
        self.assertAlmostEqual(float(found['cost'][0]), 2 * 0.375 ** 2, places=9)
        self.assertAlmostEqual(float(found['size_target'][0, 0]), beta, places=6)   # the size's target is the same coefficients' mixture of the sizes
        alone = 0.0 + (1.0 - 0.125) ** 2   # the direction's own choice: the first member whole
        self.assertLess(float(found['cost'][0]), alone)

    def test_a_cell_inside_the_hull_within_its_radius_costs_nothing(self):
        made = Made(self.scope, 3, radius=10.0, size_radius=10.0)
        told = made.mixed.read(made.mean, made.size)
        self.assertEqual(told['direction'][0], 0.0)
        self.assertEqual(told['size'][0], 0.0)
        self.assertEqual(told['bound'], 0.0)


class IdenticalMembersGiveTheCellAsItWas(unittest.TestCase):
    def test_every_member_at_the_pooled_target_reads_and_aims_as_correction_does(self):
        scope = production()
        made = Made(scope, 6)
        same = scope['Mixed'](made.cells, made.cells.target[0].double()[None].expand(4, -1, -1), made.cells.size_target[0].double()[None].expand(4, -1))
        theirs, ours = made.cells.read(made.mean, made.size), same.read(made.mean, made.size)
        for name in ('loss', 'direction', 'size', 'cells_outside', 'furthest'):
            self.assertEqual(ours[name], theirs[name])
        self.assertEqual(ours['bound'], 0.0)
        for mine, other in zip(same.aims(made.mean, made.size), made.cells.aims(made.mean, made.size)):
            self.assertTrue(torch.equal(mine, other))
        for mine, other in zip(same.errors(made.mean, made.size), made.cells.errors(made.mean, made.size)):
            self.assertTrue(torch.equal(mine, other))

    def test_the_mixture_that_weighs_every_member_alike_is_the_pooled_target(self):
        made = Made(production(), 7)
        mixture = made.mixed.middle + (made.mixed.alpha[:, None, :] @ made.mixed.spread)[:, 0]   # before any search: every member alike
        self.assertTrue(torch.allclose(mixture.float(), made.cells.target[0], atol=1e-6))


class ACellStandsAtTheWrongGroupsReferencePlusItsMovement(unittest.TestCase):
    """u = b + d: the frozen reference of the wrong group plus the mean paired movement of the rows read, never the rows' own absolute mean. The
    members are given as offsets from that reference, so only where they stand from it enters."""

    def setUp(self):
        self.scope = production()
        generator = torch.Generator().manual_seed(12)
        self.reference = torch.randn(5, 3, generator=generator, dtype=torch.float64)   # b, place by place
        self.size_reference = torch.randn(5, generator=generator, dtype=torch.float64)
        self.absolute = torch.randn(3, 5, 3, generator=generator, dtype=torch.float64)   # c_k
        self.absolute_sizes = torch.randn(3, 5, generator=generator, dtype=torch.float64) * 0.3
        self.moved = torch.randn(2, 5, 3, generator=generator) * 0.3   # d, and the correct group's movement
        self.grown = torch.randn(2, 5, generator=generator) * 0.1
        self.given = dict(radius=0.0625, size_radius=0.03125, weight=2.0, size_weight=40.0)

    def made(self, shift=0.0):
        members, sizes = self.absolute + shift - (self.reference + shift), self.absolute_sizes + shift - (self.size_reference + shift)
        target = torch.stack([members.mean(0).float(), torch.zeros(5, 3)])
        size_target = torch.stack([sizes.mean(0).float(), torch.zeros(5)])
        cells = self.scope['Cells'](target, torch.full((2, 5), 0.0625), torch.full((2, 5), 2.0), size_target, torch.full((2, 5), 0.03125), torch.full((2, 5), 40.0))
        return self.scope['Mixed'](cells, members, sizes)

    def test_the_cost_is_the_distance_of_reference_plus_movement_from_the_members_as_they_stand(self):
        found = self.made().mixed(self.moved, self.grown)
        every = grid(300)
        for place in range(5):
            where = (self.reference[place] + self.moved[0, place].double()).numpy()   # b + d, in the features' own coordinates
            size = float(self.size_reference[place] + self.grown[0, place].double())
            least = cost_of(every, where, size, self.absolute[:, place].numpy(), self.absolute_sizes[:, place].numpy(), **self.given).min()
            self.assertLessEqual(float(found['cost'][place]), least + 1e-12)
            self.assertGreaterEqual(least, float(found['cost'][place]) - float(found['bound'][place]) - 1e-9)

    def test_where_nothing_has_moved_it_is_the_wrong_references_own_distance(self):
        still = torch.zeros(2, 5, 3), torch.zeros(2, 5)
        found = self.made().mixed(*still)
        every = grid(300)
        for place in range(5):
            least = cost_of(every, self.reference[place].numpy(), float(self.size_reference[place]), self.absolute[:, place].numpy(), self.absolute_sizes[:, place].numpy(), **self.given).min()
            self.assertLessEqual(float(found['cost'][place]), least + 1e-12)

    def test_the_correct_groups_own_movement_changes_no_coefficient(self):
        first = self.made().mixed(self.moved, self.grown)['alpha']
        other, other_size = self.moved.clone(), self.grown.clone()
        other[1], other_size[1] = other[1] + 3.0, other_size[1] - 2.0
        self.assertTrue(torch.equal(first, self.made().mixed(other, other_size)['alpha']))


def laid(wrong, steps, pairs, places):
    """Some answers' steps on an axis, as tube.Layout lays them (tests/test_correction.py)."""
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


class TheRestOfTheSumIsAsItWas(unittest.TestCase):
    """Only the wrong group's target changes. A correct member's own error, its weight and the correct group's cells are the reference's, and a
    reading of cells without the option tells nothing new."""

    def setUp(self):
        self.scope = production()
        self.part = laid([True, True, False, False], [3, 3, 3, 3], [[(0, 0), (1, 1), (2, 2)]] * 4, 3)
        self.part.asker = torch.tensor([2, 2, 0])
        generator = torch.Generator().manual_seed(21)
        self.members = torch.randn(3, 3, 4, generator=generator, dtype=torch.float64)
        self.sizes = torch.randn(3, 3, generator=generator, dtype=torch.float64) * 0.3
        target = torch.stack([self.members.mean(0).float(), torch.zeros(3, 4)])
        size_target = torch.stack([self.sizes.mean(0).float(), torch.zeros(3)])
        self.cells = self.scope['Cells'](target, torch.full((2, 3), 0.25), torch.tensor([[2.0] * 3, [6.0] * 3]), size_target, torch.full((2, 3), 0.1), torch.tensor([[3.0] * 3, [9.0] * 3]))
        self.mixed = self.scope['Mixed'](self.cells, self.members, self.sizes)
        self.names = ('correct_places', 'correct_prompt')
        self.turned, self.grown = torch.randn(12, 4, generator=generator), torch.randn(12, 1, generator=generator) * 0.2
        self.turned_q, self.grown_q = torch.randn(3, 4, generator=generator), torch.randn(3, 1, generator=generator) * 0.2
        self.stand = SimpleNamespace(moved=[(self.turned, self.grown, self.turned_q, self.grown_q)])

    def test_a_reading_without_the_option_has_no_bound_and_cells_left_out_of_stay_what_they_are(self):
        read, without_correct, Cells, Mixed = (self.scope[name] for name in ('read', 'without_correct', 'Cells', 'Mixed'))
        self.assertEqual(set(read(self.part, [self.cells], None, None, stand=self.stand)), {'loss', 'merges'})
        self.assertIs(type(without_correct(self.cells)), Cells)
        left = without_correct(self.mixed)
        self.assertIs(type(left), Mixed)
        self.assertIs(left.spread, self.mixed.spread)   # the members are shared, not made again
        self.assertEqual(float(left.weight[1].abs().max()), 0.0)
        self.assertTrue(torch.equal(left.weight[0], self.cells.weight[0]))
        self.assertTrue(torch.equal(self.mixed.weight, self.cells.weight))   # and the cells it was made from are as they were
        told = read(self.part, [left], None, None, stand=self.stand)
        self.assertEqual(set(told), {'loss', 'merges', 'bound'})
        self.assertEqual(told['bound'], told['merges'][0]['bound'])

    def test_a_correct_members_own_error_weighs_and_reads_the_same_under_either_target(self):
        read, without_correct, charged = (self.scope[name] for name in ('read', 'without_correct', 'charged'))
        theirs, ours = charged(self.part, [self.cells], self.names)[0], charged(self.part, [self.mixed], self.names)[0]
        for name in theirs:
            self.assertTrue(torch.equal(theirs[name], ours[name]))
        self.part.quiet = charged(self.part, [self.cells], self.names)
        pooled = read(self.part, [without_correct(self.cells)], None, None, stand=self.stand)
        mixture = read(self.part, [without_correct(self.mixed)], None, None, stand=self.stand)
        self.assertEqual(pooled['quiet'], mixture['quiet'])   # the members' part of the sum
        self.assertGreater(pooled['quiet'][0], 0.0)
        self.assertEqual(mixture['merges'][0]['direction'][1], 0.0)   # the correct group's own cells are left out of both
        self.assertLessEqual(mixture['cells'], pooled['cells'] + 1e-6)   # the pooled target is one of the mixtures: the nearest one is no further

    def test_the_wrong_side_is_no_more_than_the_pooled_targets_anywhere(self):
        for seed in (31, 32, 33):
            made = Made(self.scope, seed)
            self.assertLessEqual(made.mixed.read(made.mean, made.size)['loss'], made.cells.read(made.mean, made.size)['loss'] + 1e-6)


class CellsWithTheirCoefficientsHeld(unittest.TestCase):
    """With the coefficients held where a cell stands, the cells are correction.py's own with other targets: equal to the mixture's reading
    there, and never under it anywhere else (the majorize-minimize statement, with the search's bound accounted for)."""

    def test_they_touch_where_they_were_taken_and_lie_above_everywhere_else(self):
        scope = production()
        for seed in (41, 42, 43):
            made = Made(scope, seed)
            held = made.mixed.fixed(made.mean, made.size)
            self.assertIs(type(held), scope['Cells'])
            self.assertEqual(held.read(made.mean, made.size)['loss'], made.mixed.read(made.mean, made.size)['loss'])
            generator = torch.Generator().manual_seed(seed + 100)
            for _ in range(5):
                mean = made.mean + torch.randn(made.mean.shape, generator=generator) * 0.3
                size = made.size + torch.randn(made.size.shape, generator=generator) * 0.1
                above = held.read(mean, size)['loss']   # read first: the mixture's own reading moves its search on
                again = made.mixed.read(mean, size)
                self.assertGreaterEqual(above, again['loss'] - again['bound'] - 1e-6)
            back = made.mixed.read(made.mean, made.size)   # once the search has been elsewhere and come back: the same cost, as far as a search resolves it
            self.assertLessEqual(abs(held.read(made.mean, made.size)['loss'] - back['loss']), EPS * back['loss'])


class EverySearchIsCountedOnce(unittest.TestCase):
    """A solve's record keeps the loops of every search its rounds make (Mixed.searched, correction.searched). The declared diagnostic
    mixture-at-17-original kept them for its readings and not for the searches inside its rounds (Astra's assessment of November 12)."""

    def setUp(self):
        self.scope = production()

    def test_a_search_is_counted_where_it_is_made_and_not_where_it_is_read_again(self):
        made = Made(self.scope, 51)
        self.assertEqual(made.mixed.searched(), dict(searches=0, loops=0, most_loops=0, used_every_loop_allowed=0))
        first = made.mixed.mixed(made.mean, made.size)['loops']
        made.mixed.read(made.mean, made.size)   # the same place: the same search
        made.mixed.aims(made.mean, made.size)
        made.mixed.errors(made.mean, made.size)
        second = made.mixed.read(made.mean + 0.25, made.size)['mixture']['loops']   # another place: another search
        self.assertGreater(first, 0)
        stopped = sum(1 for each in (first, second) if each == made.mixed.loops)
        self.assertEqual(made.mixed.searched(), dict(searches=2, loops=first + second, most_loops=max(first, second), used_every_loop_allowed=stopped))
        self.assertEqual(made.mixed.searched()['searches'], 0)   # asked, they are held no longer

    def test_a_search_that_used_every_loop_allowed_is_told(self):
        made = Made(self.scope, 52)
        short = self.scope['Mixed'](made.cells, made.members, made.sizes, loops=1)
        self.assertEqual(short.mixed(made.mean, made.size)['loops'], 1)
        self.assertEqual(short.searched(), dict(searches=1, loops=1, most_loops=1, used_every_loop_allowed=1))

    def test_cells_made_from_others_count_their_own_searches(self):
        made = Made(self.scope, 53)
        left = self.scope['without_correct'](made.mixed)
        left.read(made.mean, made.size)
        self.assertEqual(left.searched()['searches'], 1)
        self.assertEqual(made.mixed.searched()['searches'], 0)

    def test_a_record_names_them_only_where_cells_search(self):
        searched = self.scope['searched']
        made = Made(self.scope, 54)
        self.assertEqual(searched([made.cells], 'searches_in_the_step'), {})   # this file's own cells: their record is what it was
        made.mixed.read(made.mean, made.size)
        told = searched([made.cells, made.mixed], 'searches_in_the_step')
        self.assertEqual(list(told), ['searches_in_the_step'])
        self.assertIsNone(told['searches_in_the_step'][0])
        self.assertEqual(told['searches_in_the_step'][1]['searches'], 1)
        self.assertEqual(searched([made.cells, made.mixed], 'searches_in_the_step')['searches_in_the_step'][1]['searches'], 0)


if __name__ == '__main__':
    unittest.main()
