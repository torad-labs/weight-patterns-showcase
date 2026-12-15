"""One matrix against every row's own request (pipeline/weight_edit/field.py): the row's goal on the sphere of its output, the shared least
squares at every ridge from one decomposition, and the ridge read on answers the solve did not see.

Made-up rows on the processor: no model, no card, no recording."""
import unittest

import torch

from pipeline.weight_edit import field, tube

F8 = torch.float64


def rows(count=60, width=12, seed=0):
    made = torch.Generator().manual_seed(seed)
    incoming = torch.randn(count, width, generator=made, dtype=F8) * 3
    raw = torch.randn(count, width, generator=made, dtype=F8)
    gain = torch.rand(width, generator=made, dtype=F8) + 0.5
    return incoming, raw, gain


class TheRowsGoal(unittest.TestCase):
    def test_a_request_an_output_of_the_same_length_meets_is_met(self):
        incoming, raw, gain = rows()
        turned = raw + 0.3 * torch.randn(raw.shape, generator=torch.Generator().manual_seed(1), dtype=F8)
        turned = turned * (raw.norm(dim=1) / turned.norm(dim=1))[:, None]
        to, size = field.left(incoming, raw, gain)
        now, is_ = field.left(incoming, turned, gain)
        direction, grown = now - to, torch.log(is_ / size)
        found, told = field.goal(incoming, raw, gain, direction, grown)
        turned_left, grown_left = field.errors(incoming, raw, found, gain, direction, grown)
        self.assertEqual(told['asking'], 60)
        self.assertLess(float((turned_left + grown_left).max()), 1e-9)

    def test_a_row_that_asks_nothing_keeps_its_output_bit_for_bit(self):
        incoming, raw, gain = rows()
        direction, grown = torch.zeros_like(raw), torch.zeros(raw.shape[0], dtype=F8)
        direction[:7] = 0.05
        found, told = field.goal(incoming, raw, gain, direction, grown)
        self.assertEqual(told['asking'], 7)
        self.assertTrue(bool((found[7:] == raw[7:]).all()))
        self.assertFalse(bool((found[:7] == raw[:7]).all()))

    def test_the_goal_stays_as_long_as_the_output_and_never_leaves_more_than_it_found(self):
        incoming, raw, gain = rows(seed=3)
        made = torch.Generator().manual_seed(4)
        direction, grown = 0.4 * torch.randn(raw.shape, generator=made, dtype=F8), 0.2 * torch.randn(raw.shape[0], generator=made, dtype=F8)
        found, told = field.goal(incoming, raw, gain, direction, grown)
        before = (direction * direction).sum(1) + grown * grown
        turned_left, grown_left = field.errors(incoming, raw, found, gain, direction, grown)
        self.assertTrue(bool((turned_left + grown_left <= before + 1e-15).all()))
        self.assertTrue(torch.allclose(found.norm(dim=1), raw.norm(dim=1), rtol=1e-12))
        self.assertGreater(told['passes'], 0)

    def test_the_nearest_output_of_that_length_is_nearer_than_any_other_tried(self):
        incoming, raw, gain = rows(seed=7)
        made = torch.Generator().manual_seed(8)
        scale = gain / torch.sqrt((raw * raw).mean(1, keepdim=True) + field.NORM_EPSILON)
        radius = raw.norm(dim=1)
        point = incoming + scale * raw + 0.8 * torch.randn(raw.shape, generator=made, dtype=F8)
        found = field.nearest(incoming, scale, radius, point)
        self.assertTrue(torch.allclose(found.norm(dim=1), radius, rtol=1e-12))
        apart = (incoming + scale * found - point).norm(dim=1)
        for reach in (1e-6, 1e-3, 0.1, 3.0):   # other outputs of the same length, from next to the found one to anywhere on the sphere
            other = found + reach * radius[:, None] * torch.randn(raw.shape, generator=made, dtype=F8)
            other = other * (radius / other.norm(dim=1))[:, None]
            self.assertTrue(bool(((incoming + scale * other - point).norm(dim=1) >= apart - 1e-12).all()), reach)

    def test_the_nearest_output_is_the_bisections_own_bit_for_bit_at_every_size_of_step(self):
        made = torch.Generator().manual_seed(9)
        for width, seed in ((12, 7), (96, 11)):
            incoming, raw, gain = rows(count=200, width=width, seed=seed)
            gain = gain * torch.where(torch.rand(width, generator=made) < 0.2, 1e-3, 1.0)   # a few coordinates the scale nearly ignores
            scale = gain / torch.sqrt((raw * raw).mean(1, keepdim=True) + field.NORM_EPSILON)
            radius = raw.norm(dim=1)
            for step in (3.0, 1e-1, 1e-3, 1e-6, 1e-9):   # from anywhere to next to the row's own state
                point = incoming + scale * raw + step * (incoming + scale * raw).norm(dim=1, keepdim=True) * torch.nn.functional.normalize(torch.randn(raw.shape, generator=made, dtype=F8), dim=1)
                self.assertTrue(torch.equal(field.nearest(incoming, scale, radius, point), field._bisected(incoming, scale, radius, point)), (width, step))

    def test_a_row_nothing_pulls_at_its_least_scaled_coordinate_is_left_to_the_bisection(self):
        incoming, raw, gain = rows(count=20, seed=13)
        scale = gain / torch.sqrt((raw * raw).mean(1, keepdim=True) + field.NORM_EPSILON)
        radius = raw.norm(dim=1)
        point = incoming + scale * raw + 0.5 * torch.randn(raw.shape, generator=torch.Generator().manual_seed(14), dtype=F8)
        least = scale.argmin(dim=1)
        point[torch.arange(20), least] = incoming[torch.arange(20), least]   # the point is the row's own state at that coordinate
        self.assertTrue(torch.equal(field.nearest(incoming, scale, radius, point), field._bisected(incoming, scale, radius, point)))

    def test_a_request_no_output_of_that_length_meets_ends_where_a_float32_state_could_not_show_a_search_from_there_gaining(self):
        incoming, raw, gain = rows(seed=3)
        made = torch.Generator().manual_seed(4)
        direction, grown = 0.4 * torch.randn(raw.shape, generator=made, dtype=F8), 0.2 * torch.randn(raw.shape[0], generator=made, dtype=F8)
        found, told = field.goal(incoming, raw, gain, direction, grown)
        stood, left = (sum(field.errors(incoming, raw, each, gain, direction, grown)) for each in (raw, found))
        self.assertGreater(float(left.min()), 1e-6)   # none of these requests is met: each asks a size no turn of its output gives
        self.assertTrue(bool((left < stood).all()))
        (to, was), (now, is_) = field.left(incoming, raw, gain), field.left(incoming, found, gain)
        again, _ = field.goal(incoming, found, gain, to + direction - now, grown - torch.log(is_ / was))   # the same requests, from where the search ended
        further = left - sum(field.errors(incoming, raw, again, gain, direction, grown))
        self.assertTrue(bool((further <= field.unheld(raw.shape[1], left)).all()), float((further / field.unheld(raw.shape[1], left)).max()))
        self.assertEqual(float(field.unheld(12, torch.zeros(1, dtype=F8))), field.FLOOR(12))   # where a request is met, the floor of states that agree

    def test_a_learned_scale_of_zero_is_refused(self):
        incoming, raw, gain = rows()
        gain[3] = 0
        with self.assertRaisesRegex(ValueError, 'scale of zero'):
            field.goal(incoming, raw, gain, torch.ones_like(raw), torch.zeros(raw.shape[0], dtype=F8))


class EveryRidgeFromOneDecomposition(unittest.TestCase):
    def setUp(self):
        made = torch.Generator().manual_seed(5)
        self.x = torch.randn(80, 10, generator=made)
        self.pull = torch.rand(80, generator=made, dtype=F8) + 0.5
        self.target = torch.randn(80, 6, generator=made, dtype=F8)
        self.counts = torch.rand(6, generator=made, dtype=F8) + 0.2

    def test_a_ridges_change_is_each_coordinates_ridged_least_squares_at_the_ridge_over_its_count(self):
        gram, moment, count = field.normal(self.x, self.pull, self.target)
        shared = field.Shared(gram, moment, count, self.counts, double=True)
        for power in (shared.powers()[0], 0, -3, shared.powers()[-1]):
            made = shared.change(power)
            for coordinate in range(6):   # count (gram change - moment) + ridge change = 0, one coordinate of the output at a time
                ridge = shared.unit * 2.0 ** power / float(self.counts[coordinate])
                direct = torch.linalg.solve(gram + ridge * torch.eye(10, dtype=F8), moment[:, coordinate])
                self.assertTrue(torch.allclose(made[:, coordinate], direct, rtol=1e-8, atol=1e-10), (power, coordinate))

    def test_a_coordinate_counted_less_is_held_as_by_a_ridge_as_many_times_larger(self):
        gram, moment, count = field.normal(self.x, self.pull, self.target)
        alike = field.Shared(gram, moment, count, torch.ones(6, dtype=F8), double=True)
        counts = torch.ones(6, dtype=F8)
        counts[2], counts[5] = 2.0 ** -10, 2.0 ** 3
        counted = field.Shared(gram, moment, count, counts, double=True)
        for power in (4, 0, -6):
            made = counted.change(power)
            self.assertTrue(torch.equal(made[:, [0, 1, 3, 4]], alike.change(power)[:, [0, 1, 3, 4]]))
            self.assertTrue(torch.allclose(made[:, 2], alike.change(power + 10)[:, 2], rtol=1e-12, atol=0))
            self.assertTrue(torch.allclose(made[:, 5], alike.change(power - 3)[:, 5], rtol=1e-12, atol=0))
            self.assertLess(float(made[:, 2].norm()), float(alike.change(power)[:, 2].norm()))

    def test_the_change_made_in_single_precision_is_the_double_one_as_far_as_single_precision_holds_it(self):
        gram, moment, count = field.normal(self.x, self.pull, self.target)
        single, double = field.Shared(gram, moment, count, self.counts), field.Shared(gram, moment, count, self.counts, double=True)
        # ten products and their sums, each rounded once, with the two casts: twelve half-units of single precision, of a row of the
        # vectors times a column of the targets, which is at most the root of ten times the change's largest entry
        held = 12 / 2 * float(torch.finfo(torch.float32).eps) * 10 ** 0.5
        for power in single.powers():
            made, exact = single.change(power), double.change(power)
            self.assertEqual(made.dtype, torch.float32)
            self.assertLessEqual(float((made - exact).abs().max()), held * float(exact.abs().max()), power)

    def test_rows_left_out_are_not_in_the_sums(self):
        out = torch.zeros(80, dtype=torch.bool)
        out[::3] = True
        gram, moment, count = field.normal(self.x, self.pull, self.target)
        part, part_moment, held = field.normal(self.x, self.pull, self.target, rows=out)
        rest, rest_moment, others = field.normal(self.x, self.pull, self.target, rows=~out)
        self.assertEqual((held, others, count), (27, 53, 80))
        self.assertTrue(torch.allclose(gram - part, rest, atol=1e-10) and torch.allclose(moment - part_moment, rest_moment, atol=1e-10))

    def test_the_path_runs_from_the_decompositions_largest_value_to_where_it_stops_resolving(self):
        gram, moment, count = field.normal(self.x, self.pull, self.target)
        shared = field.Shared(gram, moment, count, self.counts)
        powers = shared.powers()
        self.assertEqual(powers, list(range(powers[0], powers[-1] - 1, -1)))
        self.assertGreaterEqual(shared.unit * 2.0 ** powers[0], shared.top)
        self.assertLessEqual(shared.unit * 2.0 ** powers[-1], shared.resolved)


def made_matrix(shared_part, seed=6, answers=9, each=40, wide=16, width=8, louder=()):
    """Rows of several answers through one matrix. A quarter of every answer's rows ask a turn of their state, and those rows alone carry the
    first four coordinates of the input: a change of the matrix on those coordinates moves them and leaves the rows that ask nothing.
    `shared_part` of what the rows ask is what one such change gives every answer, and the rest is each answer's own, which no other answer's
    rows tell. The answers in `louder` ask twice as much."""
    made = torch.Generator().manual_seed(seed)
    count = answers * each
    x = torch.randn(count, wide, generator=made)
    x[torch.arange(count) % 4 != 0, :4] = 0
    w = tube.bf16(torch.randn(wide, width, generator=made) * 0.5)
    gain = (torch.rand(width, generator=made) + 0.5).to(F8)
    incoming = torch.randn(count, width, generator=made, dtype=F8) * 2
    answer = torch.arange(answers).repeat_interleave(each)
    raw = (x @ w).to(F8)
    common = torch.randn(wide, width, generator=made, dtype=F8) * 0.2
    own = torch.randn(answers, wide, width, generator=made, dtype=F8) * 0.2
    common[4:], own[:, 4:] = 0, 0
    asking = torch.zeros(count, dtype=torch.bool)
    asking[torch.arange(count) % 4 == 0] = True   # a quarter of every answer's rows ask; the rest ask nothing
    moved = raw + shared_part * (x.to(F8) @ common) + (1 - shared_part) * torch.einsum('ri,rio->ro', x.to(F8), own[answer])
    to, size = field.left(incoming, raw, gain)
    now, is_ = field.left(incoming, moved, gain)
    direction = torch.where(asking[:, None], now - to, torch.zeros_like(to))
    grown = torch.where(asking, torch.log(is_ / size), torch.zeros_like(size))
    loud = torch.isin(answer, torch.tensor(list(louder), dtype=torch.long))
    direction[loud], grown[loud] = 2 * direction[loud], 2 * grown[loud]
    return field.Matrix(x, incoming, w, gain, direction, grown, torch.ones(count, dtype=F8), answer)


GROUPS = [[0, 3, 6], [1, 4, 7], [2, 5, 8]]


class TheRidgeIsReadOnAnswersTheSolveDidNotSee(unittest.TestCase):
    def test_what_the_answers_share_is_found_on_the_group_left_out(self):
        told = field.path(made_matrix(shared_part=1.0), GROUPS)
        for group in told:
            least = min(group['stages'], key=lambda stage: stage['all'])
            self.assertLess(least['all'], 0.5 * group['as_it_stands']['all'])
            self.assertLess(least['asking'], group['as_it_stands']['asking'])
            self.assertGreater(least['weights_moved'], 0)

    def test_what_each_answer_asks_alone_gains_nothing_on_the_group_left_out(self):
        told = field.path(made_matrix(shared_part=0.0), GROUPS)
        for group in told:
            least = min(group['stages'], key=lambda stage: stage['all'])
            self.assertGreater(least['all'], 0.9 * group['as_it_stands']['all'])

    def test_a_paths_groups_are_summed_once_and_each_groups_least_squares_is_the_other_rows_own(self):
        matrix, summed, plain = made_matrix(shared_part=1.0), [], field.normal

        def counting(x, pull, target, rows=None):
            summed.append(x.shape[0] if rows is None else int(rows.sum()))
            return plain(x, pull, target, rows)

        field.normal = counting
        try:
            field.path(matrix, GROUPS)
            self.assertEqual(sum(summed), matrix.x.shape[0])   # every row once: the three groups, and no row outside them
            field.written_at(matrix, -2)
            self.assertEqual(sum(summed), matrix.x.shape[0])   # the matrix written after its path is solved on the same sums
        finally:
            field.normal = plain
        for number, group in enumerate(GROUPS):
            held = torch.isin(matrix.answer, torch.tensor(group))
            gram, moment, count = field.normal(matrix.x, matrix.pull, matrix.target, rows=~held)
            alone = field.Shared(gram, moment, count, matrix.counts, double=True)
            among = matrix.shared(without=number, double=True)
            self.assertEqual(among.rows, count)
            self.assertTrue(torch.allclose(among.change(-2), alone.change(-2), rtol=1e-9, atol=1e-12))
        every, every_moment, count = field.normal(matrix.x, matrix.pull, matrix.target)
        self.assertTrue(torch.allclose(matrix.gram, every.cpu(), rtol=1e-12, atol=1e-12) and torch.allclose(matrix.moment, every_moment, rtol=1e-12, atol=1e-12))

    def test_rows_in_no_group_are_summed_as_one_part_more_and_two_groups_may_share_no_row(self):
        matrix = made_matrix(shared_part=1.0)
        told = field.path(matrix, GROUPS[:2])   # the third group's answers are in no group: solved on every time, read never
        self.assertEqual(len(matrix.parts), 3)
        self.assertEqual(sum(each[2] for each in matrix.parts), matrix.x.shape[0])
        self.assertEqual([group['rows'] for group in told], [int(torch.isin(matrix.answer, torch.tensor(group)).sum()) for group in GROUPS[:2]])
        mark = torch.isin(matrix.answer, torch.tensor(GROUPS[0]))
        with self.assertRaisesRegex(ValueError, 'share a row'):
            matrix.parted([mark, mark])

    def test_the_first_stage_moves_no_weight_and_reads_the_matrix_as_it_stands(self):
        for group in field.path(made_matrix(shared_part=1.0), GROUPS):
            first = group['stages'][0]
            self.assertEqual(first['weights_moved'], 0)
            self.assertEqual(first['all'], group['as_it_stands']['all'])
            self.assertEqual([stage['power'] for stage in group['stages']], list(range(first['power'], group['stages'][-1]['power'] - 1, -1)))

    def test_a_group_left_out_changes_nothing_of_what_is_solved_for_it(self):
        one, other = made_matrix(shared_part=1.0), made_matrix(shared_part=1.0, louder=GROUPS[0])   # the group left out asks twice as much in one
        held = torch.isin(other.answer, torch.tensor(GROUPS[0]))
        self.assertFalse(torch.allclose(one.shared().change(-2), other.shared().change(-2), atol=1e-6))
        self.assertTrue(torch.allclose(one.shared(without=held).change(-2), other.shared(without=held).change(-2), atol=1e-10))

    def test_a_group_with_every_answer_or_none_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'no row, or every row'):
            field.path(made_matrix(shared_part=1.0), [list(range(9))])
        with self.assertRaisesRegex(ValueError, 'no row, or every row'):
            field.path(made_matrix(shared_part=1.0), [[99]])


class WhatIsWritten(unittest.TestCase):
    def test_it_is_a_matrix_the_file_holds_and_it_is_read_beside_the_one_that_stood(self):
        matrix = made_matrix(shared_part=1.0)
        written, told = field.written_at(matrix, -2)
        self.assertTrue(bool((tube.bf16(written) == written).all()))
        self.assertEqual(told['weights_moved'], int((written != matrix.w).sum()))
        self.assertLess(told['after']['asking'], told['before']['asking'])
        self.assertEqual(told['before']['still'], 0.0)
        self.assertEqual(sorted(told['after']['by_answer']), list(range(9)))

    def test_made_in_single_precision_it_differs_from_the_double_one_only_at_weights_between_two_values_of_the_file(self):
        matrix = made_matrix(shared_part=0.5, each=80, wide=32, width=24)
        single, double = matrix.shared(), matrix.shared(double=True)
        for power in single.powers():
            made, exact = single.change(power), double.change(power)
            one, other = matrix.written(made)[0].to(F8), matrix.written(exact)[0].to(F8)
            asked = matrix.w.to(F8) + exact
            apart = one != other
            # where the two write another value of the file, the weight asked for lies as near one as the other, to what single precision lost
            lost = 2 * (made - exact).abs() + float(torch.finfo(torch.float32).eps) * asked.abs()
            self.assertTrue(bool((((asked - one).abs() - (asked - other).abs()).abs()[apart] <= lost[apart]).all()), power)

    def test_a_matrix_the_file_does_not_hold_is_refused(self):
        matrix = made_matrix(shared_part=1.0)
        with self.assertRaisesRegex(ValueError, 'BF16 does not hold'):
            field.Matrix(matrix.x, matrix.incoming, matrix.w + 1e-4, matrix.gain, matrix.direction, matrix.size, matrix.weight, matrix.answer)


class TheLeastSquaresInSinglePrecision(unittest.TestCase):
    """The same sums and decompositions made in single precision (field.Matrix.in_single): what a card does some fifty times faster."""

    WIDE = dict(shared_part=0.6, each=120, wide=96, width=24)

    def test_the_sums_are_the_double_ones_as_far_as_single_precision_holds_a_blocks_products(self):
        matrix = made_matrix(**self.WIDE)
        gram, moment, count = field.normal(matrix.x, matrix.pull, matrix.target)
        made, made_moment, same = field.normal_single(matrix.x, matrix.pull, matrix.target)
        self.assertEqual((count, made.dtype, made_moment.dtype), (same, F8, F8))
        # a product of 1080 rows' terms, each rounded once and summed in single precision, of entries no larger than the diagonal's
        held = 1080 * float(torch.finfo(torch.float32).eps)
        self.assertLess(float((made - gram).abs().max()), held * float(torch.diagonal(gram).max()))
        self.assertLess(float((made_moment - moment).abs().max()), held * float(moment.abs().max()))
        out = torch.zeros(1080, dtype=torch.bool)
        out[::3] = True
        self.assertEqual(field.normal_single(matrix.x, matrix.pull, matrix.target, rows=out)[2], 360)

    def test_a_matrixs_sums_are_all_of_one_kind(self):
        matrix = made_matrix(shared_part=1.0)
        matrix.parted()
        with self.assertRaisesRegex(ValueError, 'already made'):
            matrix.in_single()
        single = made_matrix(shared_part=1.0).in_single()
        single.parted()
        self.assertEqual({part[0].dtype for part in single.parts}, {torch.float32})
        gram, moment, count = field.normal(single.x, single.pull, single.target)
        with self.assertRaisesRegex(ValueError, 'not both'):
            field.Shared(gram, moment, count, single.counts, double=True, single=True)

    def test_its_path_ends_where_single_rounding_stops_resolving_the_largest_value_and_every_vector_is_kept(self):
        matrix = made_matrix(**self.WIDE).in_single()
        shared, exact = matrix.shared(), made_matrix(**self.WIDE).shared()
        rounding = float(torch.finfo(torch.float32).eps)
        self.assertGreaterEqual(shared.resolved, rounding * shared.top)
        self.assertEqual((shared.vectors.shape[1], shared.vectors.dtype), (96, torch.float32))
        self.assertGreaterEqual(float(shared.values.min()), 0.0)
        self.assertAlmostEqual(shared.unit / exact.unit, 1.0, places=6)   # the same unit: a power names the same ridge either way
        powers, deeper = shared.powers(), exact.powers()
        self.assertEqual(powers[0], deeper[0])
        self.assertLessEqual(shared.unit * 2.0 ** powers[-1], shared.resolved)
        self.assertGreater(shared.unit * 2.0 ** (powers[-1] + 1), shared.resolved)
        self.assertLess(deeper[-1], powers[-1])   # the double decomposition resolves further down

    def test_a_value_found_under_nothing_is_rounding_and_none_is_divided_by(self):
        made = torch.Generator().manual_seed(31)
        x = torch.randn(40, 64, generator=made)   # fewer rows than the input is wide: 24 of the sums' values are nothing
        x[:, 0] *= 3000                           # and one is far above the rest
        pull, target = torch.ones(40, dtype=F8), torch.randn(40, 5, generator=made, dtype=F8)
        gram, moment, count = field.normal_single(x, pull, target)
        shared = field.Shared(gram.to(torch.float32), moment.to(torch.float32), count, torch.ones(5, dtype=F8), single=True)
        values = torch.linalg.eigvalsh(gram.to(torch.float32)).to(F8)
        self.assertLess(float(values.min()), 0.0)   # the fixture has one: a decomposition in single precision finds values under nothing here
        self.assertEqual(shared.resolved, max(-float(values.min()), float(torch.finfo(torch.float32).eps) * shared.top))
        self.assertGreaterEqual(float(shared.values.min()), 0.0)
        self.assertEqual(shared.rank, int((values > shared.resolved).sum()))
        self.assertLess(shared.rank, 64)
        for power in shared.powers():
            self.assertTrue(bool(torch.isfinite(shared.change(power)).all()), power)

    def test_a_path_read_in_single_precision_takes_the_double_ones_ridge_and_writes_what_reads_the_same(self):
        from pipeline.weight_edit import gap_sweep
        for made in (dict(shared_part=1.0), dict(shared_part=0.6), self.WIDE, dict(shared_part=0.3, each=60, wide=256, width=32)):
            double, single = made_matrix(**made), made_matrix(**made).in_single()
            read, read_single = field.path(double, GROUPS), field.path(single, GROUPS)
            power = gap_sweep.least_held('made up', read)
            self.assertEqual(gap_sweep.least_held('made up', read_single), power, made)
            self.assertTrue(all(group['arithmetic'] == 'single' for group in read_single) and all('arithmetic' not in group for group in read))
            for group, other in zip(read, read_single):
                at = {stage['power']: stage['all'] for stage in other['stages']}
                here = next(stage['all'] for stage in group['stages'] if stage['power'] == power)
                self.assertAlmostEqual(at[power] / here, 1.0, places=3)
                self.assertGreater(other['stages'][-1]['power'], group['stages'][-1]['power'])
            written, told = field.written_at(double, power)
            written_single, told_single = field.written_at(single, power)
            self.assertLess(int((written != written_single).sum()), 0.01 * written.numel(), made)
            self.assertAlmostEqual(told_single['after']['all'] / told['after']['all'], 1.0, places=3)
            self.assertEqual(told_single['arithmetic'], 'single')
            self.assertNotIn('arithmetic', told)
            self.assertNotIn('unsolved', told)

    def test_what_a_change_leaves_of_its_normal_equations_is_rounding_where_it_solves_them(self):
        matrix = made_matrix(**self.WIDE).in_single()
        field.path(matrix, GROUPS)
        whole, without = matrix.shared(), matrix.shared(without=1)
        for power in (4, 0, -6):
            ridge = whole.unit * 2.0 ** power
            self.assertLess(field.unsolved(matrix, whole.change(power), ridge), 1e-4, power)
            self.assertLess(field.unsolved(matrix, without.change(power), without.unit * 2.0 ** power, without=1), 1e-4, power)
            self.assertGreater(field.unsolved(matrix, without.change(power), without.unit * 2.0 ** power), 1e-2, power)   # read on every row, it is not their least squares
            self.assertGreater(field.unsolved(matrix, 1.5 * whole.change(power), ridge), 0.4, power)
            self.assertGreater(field.unsolved(matrix, whole.change(power + 3), ridge), 1e-2, power)   # another ridge's change
        _, told = field.written_at(matrix, 0)
        self.assertLess(told['unsolved'], 1e-4)
        nothing = made_matrix(shared_part=1.0)
        nothing.target = torch.zeros_like(nothing.target)
        self.assertEqual(field.unsolved(nothing, torch.zeros(16, 8, dtype=torch.float32), 1.0), 0.0)   # no row asks: nothing to solve, and nothing left of it


def made_final(count, width, seed=11, small=5):
    """A layer's last merge on made-up rows: a gate, a projection, a learned scale and each row's per-layer input; every fourth row is read
    with others, so what goes into its gate and its projection is rounded to BF16. The scale is small, so that the merge adds about a
    twelfth of the state, as the model's does (0.084 at the median at its last layer, records/KNOWN.md, "layer_map.py, layer-map-34.json")."""
    made = torch.Generator().manual_seed(seed)
    together = torch.zeros(count, dtype=torch.bool)
    together[::4] = True
    return dict(gate=torch.randn(width, small, generator=made) * 0.3, proj=torch.randn(small, width, generator=made) * 0.5,
                scale=(0.25 * (torch.rand(width, generator=made) + 0.5)).to(F8), t=torch.randn(count, small, generator=made), together=together)


class TheLayersLastMergeBehindAFeedForward(unittest.TestCase):
    def setUp(self):
        self.incoming, self.raw, self.gain = rows(seed=9)
        self.count, self.width = self.raw.shape
        self.every = torch.arange(self.count)
        self.merged = lambda out: self.incoming + self.gain * out / torch.sqrt((out * out).mean(1, keepdim=True) + field.NORM_EPSILON)

    def final(self, direction=None, size=None, weight=1.0):
        nothing = torch.zeros(self.count, dtype=F8)
        return field.Final(**made_final(self.count, self.width), direction=torch.zeros_like(self.raw) if direction is None else direction,
                           size=nothing if size is None else size, weight=nothing + weight)

    def test_where_rows_are_read_alone_the_merge_is_the_same_function_and_where_they_are_read_with_others_its_inputs_are_rounded(self):
        final = self.final()
        state = self.merged(self.raw)
        smooth, engine = final.smooth(state, self.every)[0], final.left(state, self.every)[0]
        alone = ~final.together
        self.assertLess(float((smooth[alone] - engine[alone]).abs().max()), 1e-5)   # float32 products beside double ones
        self.assertGreater(float((smooth[~alone] - engine[~alone]).abs().max()), float((smooth[alone] - engine[alone]).abs().max()))

    def test_the_stretch_is_one_more_than_the_largest_the_gates_part_makes_of_a_step_and_bounds_what_the_merge_makes(self):
        final = self.final()
        state = self.merged(self.raw)
        found = final.stretch(state, self.every)
        for row in range(0, self.count, 7):   # the merge's whole slope at a few rows, which the bound never forms
            slope = torch.autograd.functional.jacobian(lambda given: final.through(given[None], self.every[row:row + 1])[0], state[row])
            through_the_gate = float(torch.linalg.svdvals(slope - torch.eye(self.width, dtype=F8))[0])
            self.assertAlmostEqual(float(found[row]), 1 + through_the_gate, delta=1e-9 * float(found[row]))
            self.assertLessEqual(float(torch.linalg.svdvals(slope)[0]), float(found[row]) * (1 + 1e-12))

    def passed(self, direction=None, size=None):
        made = torch.Generator().manual_seed(21)
        norm = dict(weight=torch.rand(self.width, generator=made, dtype=F8) * 3 + 0.05, scale=0.7, eps=field.NORM_EPSILON)
        nothing = torch.zeros(self.count, dtype=F8)
        return norm, field.Terminal(**made_final(self.count, self.width), direction=torch.zeros_like(self.raw) if direction is None else direction,
                                    size=nothing if size is None else size, weight=nothing + 1.0, passes_on=norm)

    def test_the_models_last_merge_is_read_as_the_output_norm_passes_it_on(self):
        norm, terminal = self.passed()
        state = self.merged(self.raw)
        to, size = self.final().left(state, self.every)   # the merge itself, as the engine computes it
        out = norm['scale'] * to * size[:, None]          # the layer's output: the merge times the layer's output scale
        on = norm['weight'] * out / torch.sqrt((out * out).mean(1, keepdim=True) + norm['eps'])   # the output norm, as it is defined
        read, read_size = terminal.left(state, self.every)
        self.assertTrue(torch.allclose(read, on / on.norm(dim=1, keepdim=True), rtol=1e-12, atol=1e-14))
        self.assertTrue(torch.allclose(read_size, on.norm(dim=1), rtol=1e-12))
        self.assertFalse(torch.allclose(read, to, atol=1e-3))   # it is another observable than the merge's own unit state

    def test_the_passed_on_reading_bends_no_more_sharply_than_its_bound(self):
        _, terminal = self.passed()
        out = terminal.through(self.merged(self.raw), self.every)

        def features(given):
            to, size, _ = terminal.read(given[None])
            return torch.cat([to[0], torch.log(size)])

        bend = terminal.read(out)[2]
        for row in range(0, self.count, 7):
            slope = torch.autograd.functional.jacobian(features, out[row])
            self.assertLessEqual(float(torch.linalg.svdvals(slope)[0]) ** 2, float(bend[row]) * (1 + 1e-9))

    def test_a_request_of_the_passed_on_state_that_an_output_of_the_same_length_meets_is_met(self):
        turned = self.raw + 0.3 * torch.randn(self.raw.shape, generator=torch.Generator().manual_seed(10), dtype=F8)
        turned = turned * (self.raw.norm(dim=1) / turned.norm(dim=1))[:, None]
        _, terminal = self.passed()
        to, was, _ = terminal.smooth(self.merged(self.raw), self.every)
        now, is_, _ = terminal.smooth(self.merged(turned), self.every)
        terminal.direction, terminal.size = now - to, torch.log(is_ / was)
        nothing = torch.zeros(self.count, dtype=F8)
        found, told = field.goal(self.incoming, self.raw, self.gain, torch.zeros_like(self.raw), nothing, terminal, nothing + 1)
        reached, size, _ = terminal.smooth(self.merged(found), self.every)
        left = ((reached - to - terminal.direction) ** 2).sum(1) + (torch.log(size / was) - terminal.size) ** 2
        asked = (terminal.direction ** 2).sum(1) + terminal.size ** 2
        # a row rests when the bound's own step gains it less than a float32 state holds of its error where it stands; behind the
        # output norm, whose scale counts some coordinates many times more than others, a row nears its request slowly and that
        # leaves more than behind a layer's merge: 5.1e-4 of what was asked at the most here and 2.5e-6 at the median (the bound
        # below is this test's own, set from that reading; the model's own rows are in the record's reach/)
        self.assertLess(float((left / asked).max()), 1e-3)
        self.assertLess(float((left / asked).median()), 1e-5)
        self.assertTrue(torch.allclose(found.norm(dim=1), self.raw.norm(dim=1), rtol=1e-12))

    def test_a_request_at_the_last_merge_that_an_output_of_the_same_length_meets_is_met(self):
        turned = self.raw + 0.3 * torch.randn(self.raw.shape, generator=torch.Generator().manual_seed(10), dtype=F8)
        turned = turned * (self.raw.norm(dim=1) / turned.norm(dim=1))[:, None]
        final = self.final()
        to, was, _ = final.smooth(self.merged(self.raw), self.every)
        now, is_, _ = final.smooth(self.merged(turned), self.every)
        final.direction, final.size = now - to, torch.log(is_ / was)
        nothing = torch.zeros(self.count, dtype=F8)
        found, told = field.goal(self.incoming, self.raw, self.gain, torch.zeros_like(self.raw), nothing, final, nothing + 1)
        reached, size, _ = final.smooth(self.merged(found), self.every)
        left = ((reached - to - final.direction) ** 2).sum(1) + (torch.log(size / was) - final.size) ** 2
        self.assertEqual(told['asking'], self.count)
        self.assertLess(float(left.max()), 1e-9)
        self.assertTrue(torch.allclose(found.norm(dim=1), self.raw.norm(dim=1), rtol=1e-12))

    def test_asked_at_both_merges_a_row_ends_where_a_float32_state_could_not_show_a_search_from_there_gaining(self):
        made = torch.Generator().manual_seed(12)
        direction, grown = 0.3 * torch.randn(self.raw.shape, generator=made, dtype=F8), 0.1 * torch.randn(self.count, generator=made, dtype=F8)
        final = self.final(0.3 * torch.randn(self.raw.shape, generator=made, dtype=F8), 0.1 * torch.randn(self.count, generator=made, dtype=F8))
        share = torch.full((self.count,), 0.5, dtype=F8)
        to, was, _ = final.smooth(self.merged(self.raw), self.every)

        def both(out):
            own = sum(field.errors(self.incoming, self.raw, out, self.gain, direction, grown))
            reached, size, _ = final.smooth(self.merged(out), self.every)
            return 0.5 * own + 0.5 * (((reached - to - final.direction) ** 2).sum(1) + (torch.log(size / was) - final.size) ** 2)

        found, told = field.goal(self.incoming, self.raw, self.gain, direction, grown, final, share)
        left = both(found)
        self.assertTrue(bool((left <= both(self.raw)).all()))
        self.assertLess(float(left.sum()), float(both(self.raw).sum()))
        # the same requests at both merges, from where the search ended: a search from there gains no row more than a float32 state could show
        (mine, mine_was), (now, is_) = field.left(self.incoming, self.raw, self.gain), field.left(self.incoming, found, self.gain)
        reached, size, _ = final.smooth(self.merged(found), self.every)
        from_there = self.final(to + final.direction - reached, final.size - torch.log(size / was))
        again, _ = field.goal(self.incoming, found, self.gain, mine + direction - now, grown - torch.log(is_ / mine_was), from_there, share)
        further = left - both(again)
        self.assertTrue(bool((further <= field.unheld(self.width, left)).all()), float((further / field.unheld(self.width, left)).max()))

    def test_a_matrix_reads_both_merges_in_one_sum_and_a_weight_of_nothing_leaves_a_request_out(self):
        plain = made_matrix(shared_part=1.0)
        made = torch.Generator().manual_seed(13)
        count, width = plain.raw.shape
        parts = made_final(count, width)
        asked = 0.05 * torch.randn(plain.raw.shape, generator=made, dtype=F8)
        weight = torch.ones(count, dtype=F8)
        weight[::3] = 0   # at these rows the last merge's request is not known
        final = field.Final(**parts, direction=asked, size=torch.zeros(count, dtype=F8), weight=weight)
        both = field.Matrix(plain.x, plain.incoming, plain.w, plain.gain, plain.direction, plain.size, plain.weight, plain.answer, final)
        stands = both.read(both.w)
        self.assertEqual(both.unknown, dict(own=0, final=int((weight == 0).sum())))
        self.assertAlmostEqual(stands['last_merge'], float((weight ** 2 * (asked * asked).sum(1)).sum()), places=9)
        self.assertAlmostEqual(stands['own_merge'], plain.read(plain.w)['all'], places=9)
        self.assertAlmostEqual(stands['all'], stands['own_merge'] + stands['last_merge'], places=9)
        silent = field.Final(**parts, direction=asked, size=torch.zeros(count, dtype=F8), weight=torch.zeros(count, dtype=F8))
        alone = field.Matrix(plain.x, plain.incoming, plain.w, plain.gain, plain.direction, plain.size, plain.weight, plain.answer, silent)
        self.assertTrue(torch.allclose(alone.goal, plain.goal, rtol=0, atol=1e-12))
        self.assertTrue(torch.allclose(alone.pull, plain.pull, rtol=1e-12))

    def test_what_the_answers_share_at_the_last_merge_is_found_on_the_group_left_out(self):
        plain = made_matrix(shared_part=1.0)
        count, width = plain.raw.shape
        parts = made_final(count, width)
        every = torch.arange(count)
        probe = field.Final(**parts, direction=torch.zeros_like(plain.raw), size=torch.zeros(count, dtype=F8), weight=torch.ones(count, dtype=F8))
        to, was = probe.left(plain.merged(plain.raw), every)
        now, is_ = probe.left(plain.merged(plain.goal), every)   # where the rows' own requests, met, would leave the last merge
        final = field.Final(**parts, direction=now - to, size=torch.log(is_ / was), weight=torch.ones(count, dtype=F8))
        nothing = torch.zeros(count, dtype=F8)
        there = field.Matrix(plain.x, plain.incoming, plain.w, plain.gain, torch.zeros_like(plain.raw), nothing, nothing, plain.answer, final)
        for group in field.path(there, GROUPS):
            least = min(group['stages'], key=lambda stage: stage['all'])
            self.assertLess(least['all'], 0.5 * group['as_it_stands']['all'])
            self.assertEqual(least['own_merge'], 0.0)


if __name__ == '__main__':
    unittest.main()
