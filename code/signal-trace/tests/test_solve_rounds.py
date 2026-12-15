"""correction.solve, run: one ridge's rounds at a made-up feed-forward matrix with the layer's last merge behind its own (tube.Trace, tube.Part,
tube.Behind, correction.Cells), under each way a measured second ridge is read: 'measured', through the merges themselves, and HELD, with
the engine's roundings held as they stand at the round's matrix.

Why. Until November 13, 2026 no test ran solve. That day a commit kept the held roundings under a name that solve's first round gives to
a count of directions, and solve failed at its first trial under both readings at every matrix with a merge behind, while every test
passed; the first run on a card found it. These run the rounds themselves and hold each trial's second ridge to the reading it is read from.

A made-up layer in float32 on the processor: no model, no card, no file of a run.
"""
import unittest

import numpy as np
import torch

from pipeline.weight_edit import correction, ladder, tube


class TheRoundsAtAMatrixWithAMergeBehind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.devices, cls.threads = [(module, module.DEVICE) for module in (tube, ladder, correction)], torch.get_num_threads()
        torch.set_num_threads(2)   # rows of 48 inputs: more threads only wait on each other
        for module, _ in cls.devices:   # the files name the card; here everything is laid on the processor
            module.DEVICE = torch.device('cpu')
        made = torch.Generator().manual_seed(33)
        normal = lambda *shape: torch.randn(*shape, generator=made)
        wrong, steps, questions, places = [True, True, False, False], [5, 5, 6, 6], [5, 5, 5, 5], 3   # two wrong answers and two correct ones
        pairs = [np.array([(k, k * places // count) for k in range(count)]) for count in steps]       # every step at a place, in order
        inputs, width, inner = 48, 32, 16   # the matrix's inputs, the state's width, the per-layer embedding's
        count = sum(steps) + sum(questions)
        cls.w, cls.g = tube.bf16(normal(inputs, width) / inputs ** 0.5), torch.ones(width)
        x, h = normal(count, inputs), normal(count, width)
        behind = dict(gate=normal(width, inner) / width ** 0.5, proj=normal(inner, width) / inner ** 0.5, scale=1.0, bounds=None, t=normal(count, inner),
                      together=tube.read_together(count, steps, 'as generated', 'cpu'), question_bounds={})
        blank = lambda: (torch.zeros(count, width), torch.zeros(count, 1))
        laid = lambda own, later: tube.Trace(x.clone(), h, *own, wrong, steps, questions, pairs, {}, behind=dict(behind, origin=later[0], log_origin=later[1])).part([True] * len(steps), places)
        # where the original stands: the rows' own states at the matrix as it is, at both merges, so that nothing has moved before a step
        stood = tube.Stand(laid(blank(), blank()), cls.w, cls.g).moved
        whole = lambda merge: (torch.cat([merge[0], merge[2]]), torch.cat([merge[1], merge[3]]))
        cls.part = laid(whole(stood[0]), whole(stood[1]))
        gap = normal(places, width) / 20   # what the wrong group's mean is asked to move by at each place; the correct group's, by nothing
        cells = lambda: correction.Cells(torch.stack([gap, torch.zeros(places, width)]), torch.zeros(2, places), torch.ones(2, places),
                                         torch.zeros(2, places), torch.zeros(2, places), torch.ones(2, places))
        cls.frames = [cells(), cells()]   # the matrix's own merge and the layer's last
        cls.ridge = correction.unit_of(cls.part, cls.frames, cls.w, cls.g) / 4
        cls.effort = dict(tube.EFFORT, rounds=3)
        cls.solved = {reading: correction.solve(cls.part, cls.frames, cls.w, cls.g, cls.w.clone(), cls.ridge, effort=cls.effort, damping=reading)
                      for reading in ('measured', correction.HELD)}

    @classmethod
    def tearDownClass(cls):
        for module, device in cls.devices:
            module.DEVICE = device
        torch.set_num_threads(cls.threads)

    def tried(self, reading):
        return [(each, one) for each in self.solved[reading]['rounds'] for one in each['dampings_tried']]

    def asked(self, each, one, read_from):
        """The second ridge the rule asks at a trial, from the reading named: what the first order left out over the step's squared length,
        where that is more than RESOLVED of the round's objective."""
        left_out, length = one[read_from] - one['objective_to_first_order'], (one['step_over_matrix'] * float(self.w.norm())) ** 2
        return left_out / length if left_out > correction.RESOLVED * each['objective_before'] else 0.0

    def test_the_layer_has_a_merge_behind_and_roundings_that_are_not_nothing(self):
        self.assertIsNotNone(self.part.behind)
        kept = tube.Stand(self.part, self.w, self.g).roundings()
        self.assertTrue(all(float(each.abs().max()) > 0 for side in kept for each in side))
        self.assertEqual([float(each.abs().max()) for merge in tube.Stand(self.part, self.w, self.g).moved for each in merge], [0.0] * 8)

    def test_under_each_reading_the_rounds_run_and_the_objective_falls(self):
        for reading, told in self.solved.items():
            rounds = told['rounds']
            self.assertEqual(len(rounds), self.effort['rounds'], reading)
            self.assertTrue(all(each['taken'] and each['dampings_tried'] for each in rounds), reading)
            self.assertLess(told['reading']['loss'], rounds[0]['objective_before'] / 10, reading)

    def test_measured_reads_the_second_ridge_through_the_merges_themselves(self):
        tried = self.tried('measured')
        self.assertTrue(any(one['needed'] > 0 for _, one in tried))
        for each, one in tried:
            self.assertNotIn('objective_at_the_step_with_the_roundings_held', one)
            self.assertAlmostEqual(one['needed'], self.asked(each, one, 'objective_at_the_step'), delta=1e-4 * max(one['needed'], 1e-3))

    def test_held_reads_it_with_the_roundings_held_and_keeps_both_readings(self):
        tried = self.tried(correction.HELD)
        self.assertTrue(any(one['needed'] > 0 for _, one in tried))
        self.assertTrue(any(one['objective_at_the_step'] != one['objective_at_the_step_with_the_roundings_held'] for _, one in tried))
        for each, one in tried:
            self.assertAlmostEqual(one['needed'], self.asked(each, one, 'objective_at_the_step_with_the_roundings_held'), delta=1e-4 * max(one['needed'], 1e-3))

    def test_the_second_ridge_only_rises_within_a_solve(self):
        for reading in self.solved:
            held = [one['damping'] for _, one in self.tried(reading)]
            self.assertEqual(held, sorted(held), reading)

    def test_another_word_is_no_reading(self):
        with self.assertRaises(ValueError):
            correction.solve(self.part, self.frames, self.w, self.g, self.w.clone(), self.ridge, effort=self.effort, damping='held')


if __name__ == '__main__':
    unittest.main()
