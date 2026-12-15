"""Regenerate the single training prompt until the same complete trace boundary closes."""
import unittest

from pipeline.weight_edit import pair_loop


class Backend:
    def __init__(self, outside, *, complete=True, can_move=True):
        self.outside = iter(outside)
        self.complete, self.can_move = complete, can_move
        self.events = []
        self.updates = 0

    def observe(self, number):
        self.events.append(('observe', number))
        return dict(outside=next(self.outside), complete=self.complete, ended=True)

    def correct(self, number, observation):
        self.events.append(('correct', number))
        if not self.can_move:
            return dict(status='stalled')
        self.updates += 1
        return dict(status='accepted')

    def finish(self, result):
        self.events.append(('finish', result['status']))

    def post_closure(self):
        self.events.append(('other_answers', self.updates))
        return {'complete': True}


class PairLoopTests(unittest.TestCase):
    def test_same_prompt_is_regenerated_after_every_update_before_other_answers_are_read(self):
        backend = Backend([2, 1, 0])
        result = pair_loop.iterate(backend)
        self.assertEqual(result['updates'], 2)
        self.assertEqual(backend.events[:5],
                         [('observe', 1), ('correct', 1), ('observe', 2), ('correct', 2), ('observe', 3)])
        self.assertEqual(backend.events[5], ('other_answers', 2))

    def test_zero_gradient_or_numerical_stall_is_not_closure(self):
        backend = Backend([1], can_move=False)
        result = pair_loop.iterate(backend)
        self.assertEqual(result['status'], 'stalled')
        self.assertFalse(result['closure'])
        self.assertFalse(any(event[0] == 'other_answers' for event in backend.events))

    def test_incomplete_trace_never_supplies_a_correction_or_closure(self):
        backend = Backend([0], complete=False)
        result = pair_loop.iterate(backend)
        self.assertEqual(result['status'], 'incomplete_acquisition')
        self.assertEqual(result['updates'], 0)
        self.assertFalse(any(event[0] in ('correct', 'other_answers') for event in backend.events))

    def test_original_wrong_trace_already_inside_the_envelope_is_not_learning(self):
        backend = Backend([0])
        result = pair_loop.iterate(backend)
        self.assertEqual(result['status'], 'initially_inside_tolerance')
        self.assertEqual(result['updates'], 0)
        self.assertFalse(result['repair_claim'])
        self.assertFalse(any(event[0] == 'other_answers' for event in backend.events))


if __name__ == '__main__':
    unittest.main()
