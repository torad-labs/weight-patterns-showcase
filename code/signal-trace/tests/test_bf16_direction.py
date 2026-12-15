"""A proposed joint direction is evaluated only at native representable states."""
import unittest

import numpy as np

from pipeline.weight_edit import bf16_direction as native


class NativeDirectionTests(unittest.TestCase):
    def test_native_rounding_uses_engine_ties_and_flushes_float32_subnormals(self):
        values = np.asarray([1, 1 + 1 / 256, 1 + 3 / 256, np.nextafter(np.float32(0), np.float32(1))],
                            dtype=np.float32)
        rounded = native.rounded({'w': values}, {'w': np.zeros_like(values)}, 0)['w']
        np.testing.assert_array_equal(rounded, np.asarray([1, 1, 1 + 1 / 64, 0], dtype=np.float32))

    def test_the_first_distinct_native_length_is_derived_from_the_actual_grid(self):
        base = {'w': np.asarray([1., 2.], dtype=np.float32)}
        direction = {'w': np.asarray([1., .1], dtype=np.float32)}
        length = native.first_change(base, direction)
        self.assertIsNotNone(length)
        assert length is not None
        self.assertGreater(length, 1 / 256)
        changed = native.rounded(base, direction, length)
        self.assertGreater(changed['w'][0], base['w'][0])
        self.assertEqual(changed['w'][1], base['w'][1])

    def test_search_takes_a_joint_native_update_only_on_certified_fixed_request_decrease(self):
        base = {'a': np.asarray([1.], np.float32), 'b': np.asarray([2.], np.float32)}
        direction = {'a': np.asarray([1.], np.float32), 'b': np.asarray([-1.], np.float32)}
        def objective(weights):
            value = float((weights['a'][0] - 2) ** 2 + (weights['b'][0] - 1) ** 2)
            return native.Value(value, value, value)
        result = native.search(base, direction, length=1., slope=-4., evaluate=objective)
        self.assertEqual(result.status, 'accepted')
        self.assertEqual(result.value.upper, 0)
        np.testing.assert_array_equal(base['a'], [1])
        np.testing.assert_array_equal(base['b'], [2])

    def test_rejected_linear_proposal_uses_measured_curvature_not_a_halving_schedule(self):
        base = {'w': np.asarray([1.], np.float32)}
        direction = {'w': np.asarray([1.], np.float32)}
        def objective(weights):
            value = float((weights['w'][0] - 1.25) ** 2)
            return native.Value(value, value, value)
        result = native.search(base, direction, length=1., slope=-.5, evaluate=objective)
        self.assertEqual(result.status, 'accepted')
        self.assertEqual([trial['length'] for trial in result.trials], [1., .25])
        assert result.weights is not None
        np.testing.assert_array_equal(result.weights['w'], [1.25])

    def test_no_distinct_improving_state_is_a_stall_never_closure(self):
        base = {'w': np.asarray([1.], np.float32)}
        direction = {'w': np.asarray([1.], np.float32)}
        result = native.search(base, direction, length=.004, slope=-1.,
                               evaluate=lambda weights: native.Value(1., 0., 2.))
        self.assertEqual(result.status, 'stalled')
        self.assertFalse(result.closure)
        self.assertEqual(len(result.trials), 1)

    def test_grid_boundaries_change_actual_stored_values_across_signs_and_scales(self):
        rng = np.random.default_rng(35)
        for scale in (np.finfo(np.float32).tiny, 1.e-4, 1., 1000.):
            raw = np.asarray(rng.normal(size=32) * scale, dtype=np.float32)
            base = native.rounded({'w': raw}, {'w': np.zeros_like(raw)}, 0)
            direction = {'w': np.asarray(rng.normal(size=32), dtype=np.float32)}
            length = native.first_change(base, direction)
            assert length is not None
            trial = native.rounded(base, direction, length)
            self.assertFalse(np.array_equal(trial['w'], base['w']))
            previous = native.previous_change(base, direction, trial, length)
            if previous is not None:
                before = native.rounded(base, direction, previous)
                self.assertFalse(np.array_equal(before['w'], trial['w']))

    def test_a_sub_grid_proposal_tries_the_first_actual_change(self):
        base = {'w': np.asarray([0.], np.float32)}
        direction = {'w': np.asarray([1.], np.float32)}
        def objective(weights):
            moved = bool(weights['w'][0] != 0)
            return native.Value(0. if moved else 1., 0. if moved else 1., 0. if moved else 1.)
        result = native.search(base, direction, length=1.e-45, slope=-1., evaluate=objective)
        self.assertEqual(result.status, 'accepted')
        assert result.weights is not None
        self.assertGreaterEqual(result.weights['w'][0], np.finfo(np.float32).tiny)


if __name__ == '__main__':
    unittest.main()
