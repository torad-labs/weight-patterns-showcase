"""set_points: the nearest point of what a set's points span, held against an exhaustive search of every subset's flat and against the
conditions the nearest point alone meets."""
import itertools
import unittest

import numpy as np
import torch

from pipeline.weight_edit import set_points

F8 = torch.float64


def searched(points, standing):
    """The nearest point by exhaustion: of every subset of the points, the nearest point of its flat where that is a mixture with
    nothing negative; the nearest of those. Exact up to each small solve, and independent of set_points' own method."""
    points, standing = np.asarray(points, dtype='f8'), np.asarray(standing, dtype='f8')
    best, least = None, np.inf
    for many in range(1, len(points) + 1):
        for subset in itertools.combinations(range(len(points)), many):
            y = points[list(subset)]
            system = np.zeros((many + 1, many + 1))
            system[:many, :many], system[:many, many], system[many, :many] = y @ y.T, 1, 1
            mixture = np.linalg.lstsq(system, np.concatenate([y @ standing, [1.0]]), rcond=None)[0][:many]
            if mixture.min() < -1e-12:
                continue
            mixture = np.clip(mixture, 0, None)
            point = (mixture / mixture.sum()) @ y
            squared = float(((standing - point) ** 2).sum())
            if squared < least:
                best, least = point, squared
    return best, least


def meets(case, points, standing, found, places=9):
    """The conditions only the nearest point meets: it is a mixture of the points, and no point of the set lies on the row's side of it."""
    mixture, point = found['coefficients'], found['point']
    case.assertTrue(bool((mixture >= 0).all()))
    np.testing.assert_allclose(mixture.sum(1).numpy(), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(((mixture[:, :, None] * points).sum(1)).numpy(), point.numpy(), rtol=0, atol=10 ** -places)
    toward = ((standing - point)[:, None, :] * (points - point[:, None, :])).sum(2)
    scale = ((points - standing[:, None, :]) ** 2).sum(2).max(1).values
    case.assertLessEqual(float((toward / scale[:, None]).max()), 10 ** -places)
    np.testing.assert_allclose(found['squared'].numpy(), ((standing - point) ** 2).sum(1).numpy(), rtol=0, atol=1e-15)


class TheNearestPointOfASet(unittest.TestCase):
    def test_it_is_the_exhaustive_searchs_point_for_sets_of_every_small_shape(self):
        generator = torch.Generator().manual_seed(11)
        for width, most in ((1, 1), (1, 4), (2, 3), (2, 6), (3, 5), (5, 4), (8, 6), (40, 7)):
            points = torch.randn(24, most, width, generator=generator, dtype=F8)
            standing = torch.randn(24, width, generator=generator, dtype=F8) * 1.5
            found = set_points.nearest(points, standing)
            for pair in range(24):
                point, squared = searched(points[pair], standing[pair])
                np.testing.assert_allclose(found['point'][pair].numpy(), point, rtol=0, atol=1e-9, err_msg=f'{width} wide, {most} points, pair {pair}')
                self.assertAlmostEqual(float(found['squared'][pair]), squared, places=10)
            meets(self, points, standing, found)
            self.assertTrue(bool((found['gap'] <= found['bound']).all()), f'{width} wide, {most} points: {float((found["gap"] / found["bound"]).max())} of the bound')

    def test_a_row_inside_its_set_is_at_no_distance_and_is_its_own_nearest_point(self):
        generator = torch.Generator().manual_seed(3)
        points = torch.randn(16, 6, 3, generator=generator, dtype=F8)
        inside = torch.rand(16, 6, generator=generator, dtype=F8)
        inside = inside / inside.sum(1, keepdim=True)
        standing = (inside[:, :, None] * points).sum(1)
        found = set_points.nearest(points, standing)
        np.testing.assert_allclose(found['point'].numpy(), standing.numpy(), rtol=0, atol=1e-12)
        self.assertLess(float(found['squared'].max()), 1e-24)

    def test_one_point_or_the_same_point_many_times_is_that_point(self):
        generator = torch.Generator().manual_seed(5)
        one = torch.randn(9, 1, 12, generator=generator, dtype=F8)
        standing = torch.randn(9, 12, generator=generator, dtype=F8)
        for points in (one, one.expand(9, 5, 12).clone()):
            found = set_points.nearest(points, standing)
            np.testing.assert_array_equal(found['point'].numpy(), one[:, 0].numpy())
            np.testing.assert_allclose(found['squared'].numpy(), ((standing - one[:, 0]) ** 2).sum(1).numpy(), rtol=1e-15)
            self.assertEqual(float(found['gap'].abs().max()), 0.0)

    def test_points_named_twice_and_points_on_one_line_change_nothing(self):
        generator = torch.Generator().manual_seed(7)
        base = torch.randn(12, 4, 6, generator=generator, dtype=F8)
        standing = torch.randn(12, 6, generator=generator, dtype=F8) * 2
        plain = set_points.nearest(base, standing)
        twice = set_points.nearest(torch.cat([base, base[:, [2, 0]]], 1), standing)
        np.testing.assert_allclose(twice['point'].numpy(), plain['point'].numpy(), rtol=0, atol=1e-10)
        between = torch.cat([base, (0.3 * base[:, :1] + 0.7 * base[:, 1:2]), (0.5 * base[:, 2:3] + 0.5 * base[:, 3:4])], 1)   # points within the set
        lined = set_points.nearest(between, standing)
        np.testing.assert_allclose(lined['point'].numpy(), plain['point'].numpy(), rtol=0, atol=1e-10)
        np.testing.assert_allclose(lined['squared'].numpy(), plain['squared'].numpy(), rtol=0, atol=1e-12)

    def test_points_close_together_far_from_the_row_keep_what_they_differ_by(self):
        """A set a thousandth across, a row a thousand of its widths away: the nearest point is found on the set's own scale."""
        generator = torch.Generator().manual_seed(13)
        middle = torch.randn(10, 1, 30, generator=generator, dtype=F8)
        small = torch.randn(10, 6, 30, generator=generator, dtype=F8) * 1e-3
        points = middle + small
        standing = middle[:, 0] + torch.randn(10, 30, generator=generator, dtype=F8)
        found = set_points.nearest(points, standing)
        about = set_points.nearest(small, standing - middle[:, 0])      # the same sets about their own middle
        np.testing.assert_allclose((found['point'] - middle[:, 0]).numpy(), about['point'].numpy(), rtol=0, atol=1e-13)
        meets(self, small, standing - middle[:, 0], about, places=9)
        self.assertTrue(bool((found['gap'] <= found['bound']).all()))

    def test_states_as_wide_as_the_models_with_a_log_size_beside_them(self):
        generator = torch.Generator().manual_seed(17)
        unit = torch.nn.functional.normalize(torch.randn(64, 18, 1536, generator=generator, dtype=F8), dim=2)
        points = torch.cat([unit, 3 + 0.2 * torch.randn(64, 18, 1, generator=generator, dtype=F8)], 2).to(torch.float32)
        own = torch.nn.functional.normalize(unit[:, :5].mean(1) + 0.02 * torch.randn(64, 1536, generator=generator, dtype=F8), dim=1)
        standing = torch.cat([own, 3 + 0.2 * torch.randn(64, 1, generator=generator, dtype=F8)], 1)
        found = set_points.nearest(points, standing)
        meets(self, points.to(F8), standing, found)
        self.assertTrue(bool((found['gap'] <= found['bound']).all()))
        self.assertGreater(int((found['coefficients'] > 0).sum(1).max()), 2)

    def test_rows_that_are_no_points_are_left_out(self):
        generator = torch.Generator().manual_seed(19)
        points = torch.randn(20, 7, 5, generator=generator, dtype=F8)
        standing = torch.randn(20, 5, generator=generator, dtype=F8)
        valid = torch.ones(20, 7, dtype=torch.bool)
        valid[::2, 4:] = False
        found = set_points.nearest(points, standing, valid)
        short = set_points.nearest(points[::2, :4], standing[::2])
        whole = set_points.nearest(points[1::2], standing[1::2])
        np.testing.assert_allclose(found['point'][::2].numpy(), short['point'].numpy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(found['point'][1::2].numpy(), whole['point'].numpy(), rtol=0, atol=1e-12)
        self.assertEqual(float(found['coefficients'][::2, 4:].abs().max()), 0.0)
        with self.assertRaises(ValueError):
            set_points.nearest(points, standing, torch.zeros(20, 7, dtype=torch.bool))


class SetsDrawnFromOneTable(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(23)
        self.table = torch.randn(60, 9, generator=generator, dtype=F8).to(torch.float32)
        sizes = [3, 1, 5, 3, 2, 5, 4, 1]
        self.members = torch.cat([torch.randperm(60, generator=generator)[:size] for size in sizes])
        self.offsets = torch.tensor(np.cumsum([0] + sizes))
        self.at = torch.tensor([0, 2, 2, 7, 5, 1, 3, 3, 6, 4, 0, 5, 2])
        self.standing = torch.randn(len(self.at), 9, generator=generator, dtype=F8)

    def test_each_pair_is_found_from_its_own_sets_points(self):
        found = set_points.onto(self.table, self.offsets, self.members, self.at, self.standing)
        for pair, which in enumerate(self.at.tolist()):
            rows = self.members[self.offsets[which]:self.offsets[which + 1]]
            alone = set_points.nearest(self.table[rows][None], self.standing[pair][None])
            np.testing.assert_allclose(found['point'][pair].numpy(), alone['point'][0].numpy(), rtol=0, atol=1e-13)
            self.assertAlmostEqual(float(found['squared'][pair]), float(alone['squared'][0]), places=13)
            mine = found['coefficients'][found['first'][pair]:found['first'][pair + 1]]
            np.testing.assert_allclose(mine.numpy(), alone['coefficients'][0].numpy(), rtol=0, atol=1e-12)
            self.assertEqual(int(found['support'][pair]), int((alone['coefficients'][0] > 0).sum()))
        self.assertEqual(int(found['first'][-1]), len(found['coefficients']))

    def test_the_room_it_works_in_changes_no_point(self):
        whole = set_points.onto(self.table, self.offsets, self.members, self.at, self.standing)
        cramped = set_points.onto(self.table, self.offsets, self.members, self.at, self.standing, room=1)
        for name in ('point', 'squared', 'coefficients', 'support'):
            np.testing.assert_array_equal(whole[name].numpy(), cramped[name].numpy())

    def test_a_pair_with_no_set_or_an_empty_one_is_refused(self):
        with self.assertRaises(ValueError):
            set_points.onto(self.table, self.offsets, self.members, torch.tensor([8]), self.standing[:1])
        offsets = torch.tensor([0, 3, 3])
        with self.assertRaises(ValueError):
            set_points.onto(self.table, offsets, self.members[:3], torch.tensor([1]), self.standing[:1])


if __name__ == '__main__':
    unittest.main()
