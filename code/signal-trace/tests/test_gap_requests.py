"""The request a row of a model's own answer takes, held to the comparison it comes from: with the dispersion added, what the solver
reads of the rows is context_score.paired_loss's sum. Made-up values; no model, no card, and no token anywhere."""
import unittest

import numpy as np
import torch

from pipeline.weight_edit import context_score, field, gap_requests

F8 = torch.float64
WIDTH = 7


def reference(seed, rows, unknown=()):
    """A merge's targets as an artifact holds them: unit directions, log sizes, one coefficient for both channels, NaN where unknown."""
    made = np.random.default_rng(seed)
    unit = made.standard_normal((rows, WIDTH))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    log_size, weight, status = made.standard_normal(rows), np.repeat(made.uniform(0.5, 2.0, (rows, 1)), 2, 1), np.zeros((rows, 2), dtype='<i4')
    status[list(unknown)] = 1
    weight[status > 0] = 0
    unit[status[:, 0] > 0], log_size[status[:, 1] > 0] = np.nan, np.nan
    return unit, log_size, weight, status


def asked_of(unit, log_size, weight, status):
    """What gap_targets.Node.asked gives for such a merge: finite buffers, the root of the coefficient, which rows are known."""
    known = (status == 0).all(1)
    u, s, root = np.zeros_like(unit), np.zeros_like(log_size), np.zeros(len(unit))
    u[known], s[known], root[known] = unit[known], log_size[known], np.sqrt(weight[known, 0])
    return dict(unit=torch.from_numpy(u), log_size=torch.from_numpy(s), weight=torch.from_numpy(root), known=torch.from_numpy(known))


def path(seed, own, there):
    """A monotone path of unit steps that lays every own row and every reference row, as a registration by the computation gives one."""
    made = np.random.default_rng(seed)
    pairs, at = [(0, 0)], (0, 0)
    while at != (own - 1, there - 1):
        moves = [move for move in ((1, 0), (0, 1), (1, 1)) if at[0] + move[0] < own and at[1] + move[1] < there]
        move = moves[made.integers(len(moves))]
        at = (at[0] + move[0], at[1] + move[1])
        pairs.append(at)
    return np.array(pairs, dtype='<i8')


def standing(seed, rows):
    """Where some own rows stand: states that are not unit, and the logs of their sizes."""
    made = np.random.default_rng(seed)
    state = made.standard_normal((rows, WIDTH)) * made.uniform(0.5, 3.0, (rows, 1))
    size = np.linalg.norm(state, axis=1)
    return state / size[:, None], np.log(size)


class Paired(unittest.TestCase):
    def held(self, own, there, seed, unknown=()):
        target = reference(seed, there, unknown)
        pairs = path(seed + 1, own, there)
        unit, log_size = standing(seed + 2, own)
        scored = context_score.paired_loss(unit, log_size, *target, pairs)
        request = gap_requests.paired(asked_of(*target), pairs, own)
        return scored, request, gap_requests.summed(request, torch.from_numpy(unit), torch.from_numpy(log_size)), target, pairs

    def test_the_sum_with_the_dispersion_is_the_comparisons(self):
        for own, there, seed in ((31, 23, 0), (17, 23, 10), (23, 23, 20), (1, 9, 30), (9, 1, 40)):
            scored, request, (direction, size), target, _ = self.held(own, there, seed)
            self.assertTrue(scored['complete'])
            self.assertAlmostEqual(direction / scored['direction'], 1.0, places=12)
            self.assertAlmostEqual(size / scored['size'], 1.0, places=12)
            self.assertAlmostEqual(request['mass']['laid'] / scored['known_reference_mass'][0], 1.0, places=12)
            self.assertAlmostEqual(request['mass']['reference'] / target[2][:, 0].sum(), 1.0, places=12)
            self.assertTrue(bool(request['known'].all()))

    def test_the_mean_keeps_its_length_and_the_dispersion_is_not_nothing(self):
        scored, request, (direction, size), _, pairs = self.held(9, 23, 50)   # fewer own rows than reference rows: an own row lies on several
        several = np.bincount(pairs[:, 0]) > 1
        self.assertTrue(several.any())
        lengths = request['unit'].norm(dim=1).numpy()
        self.assertTrue((lengths[several] < 1).all())
        self.assertTrue(np.allclose(lengths[~several], 1.0, atol=1e-14))
        self.assertGreater(float(request['dispersion']['direction'].sum()), 0.0)
        self.assertGreater(float(request['dispersion']['size'].sum()), 0.0)
        self.assertAlmostEqual(direction / scored['direction'], 1.0, places=12)
        self.assertAlmostEqual(size / scored['size'], 1.0, places=12)

    def test_identity_pairs_give_the_reference_back(self):
        target = reference(60, 12)
        asked = asked_of(*target)
        request = gap_requests.paired(asked, np.column_stack([np.arange(12)] * 2), 12)
        for name in ('unit', 'log_size', 'weight'):
            self.assertTrue(torch.allclose(request[name], asked[name].to(F8), rtol=1e-15, atol=1e-15), name)
        self.assertLess(float(request['dispersion']['direction'].abs().max()), 1e-28)
        self.assertLess(float(request['dispersion']['size'].abs().max()), 1e-28)

    def test_an_unknown_reference_row_asks_nothing_and_is_not_counted(self):
        unknown = (3, 8)
        target = reference(70, 12, unknown)
        pairs = np.column_stack([np.arange(12)] * 2)
        unit, log_size = standing(71, 12)
        scored = context_score.paired_loss(unit, log_size, *target, pairs)
        request = gap_requests.paired(asked_of(*target), pairs, 12)
        direction, size = gap_requests.summed(request, torch.from_numpy(unit), torch.from_numpy(log_size))
        self.assertFalse(scored['complete'])            # the comparison says what it could not read; the request asks nothing there
        self.assertAlmostEqual(direction / scored['observed_direction'], 1.0, places=12)
        self.assertAlmostEqual(size / scored['observed_size'], 1.0, places=12)
        self.assertEqual([n for n in range(12) if not bool(request['known'][n])], list(unknown))
        self.assertEqual(float(request['weight'][list(unknown)].abs().sum()), 0.0)
        self.assertEqual(float(request['unit'][list(unknown)].abs().sum()), 0.0)

    def test_an_own_row_on_a_known_and_an_unknown_row_takes_the_known_one(self):
        target = reference(80, 4, unknown=(1,))
        pairs = np.array([(0, 0), (0, 1), (1, 2), (2, 3)], dtype='<i8')
        unit, log_size = standing(81, 3)
        scored = context_score.paired_loss(unit, log_size, *target, pairs)
        request = gap_requests.paired(asked_of(*target), pairs, 3)
        direction, size = gap_requests.summed(request, torch.from_numpy(unit), torch.from_numpy(log_size))
        self.assertTrue(bool(request['known'].all()))
        self.assertTrue(torch.allclose(request['unit'][0], torch.from_numpy(target[0][0])))
        self.assertAlmostEqual(direction / scored['observed_direction'], 1.0, places=12)
        self.assertAlmostEqual(size / scored['observed_size'], 1.0, places=12)

    def test_pairs_that_leave_a_row_out_are_refused(self):
        asked = asked_of(*reference(90, 5))
        whole = path(91, 6, 5)
        for wrong in (whole[whole[:, 0] != 2], whole[whole[:, 1] != 3], np.vstack([whole, [[6, 0]]]), np.vstack([whole, [[0, 5]]]), np.vstack([whole, [[-1, 0]]]),
                      whole.astype('f8'), whole[:, :1], whole[:0]):
            with self.assertRaises(gap_requests.Refused):
                gap_requests.paired(asked, wrong, 6)

    def test_what_the_solver_reads_of_a_merge_is_the_comparisons_sum(self):
        """Through the solver's own reading of a merge: the request a row takes from where the matrix as it stands leaves it, and what a
        changed output leaves of that request (field.asked_of, field.errors), weighed and with the dispersion, is the comparison of the
        changed state with the reference."""
        own, there = 14, 19
        target = reference(100, there)
        pairs = path(101, own, there)
        request = gap_requests.paired(asked_of(*target), pairs, own)
        made = torch.Generator().manual_seed(102)
        incoming, raw, changed = (torch.randn(own, WIDTH, dtype=F8, generator=made) for _ in range(3))
        gain = torch.rand(WIDTH, dtype=F8, generator=made) + 0.5
        direction, size = field.asked_of(incoming, raw, gain, request['unit'], request['log_size'])
        turned, grown = field.errors(incoming, raw, changed, gain, direction, size)
        weight = request['weight'] ** 2
        read = (float((weight * turned).sum() + request['dispersion']['direction'].sum()), float((weight * grown).sum() + request['dispersion']['size'].sum()))
        now, is_ = field.left(incoming, changed, gain)
        scored = context_score.paired_loss(now.numpy(), torch.log(is_).numpy(), *target, pairs)
        self.assertAlmostEqual(read[0] / scored['direction'], 1.0, places=12)
        self.assertAlmostEqual(read[1] / scored['size'], 1.0, places=12)


if __name__ == '__main__':
    unittest.main()
