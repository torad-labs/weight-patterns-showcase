"""The layer's last merge behind a feed-forward matrix, as the engine rounds it and with the roundings held where a stand stood
(tube.Behind.merges and roundings, tube.Stand), and what a step does to it past the stand's own model of the step to first order
(Stand.moves): through the roundings a step turns over, and with the roundings held, which is what solve's HELD reads the second ridge from.

A made-up layer in float32 on the processor, small enough to read by hand; no model, no card, no file of a run.
"""
from types import SimpleNamespace
import unittest

import torch

from pipeline.weight_edit import tube
from pipeline.weight_edit.ladder import Merge


class TheLastMergeAsTheEngineRoundsItAndWithTheRoundingsHeld(unittest.TestCase):
    def setUp(self):
        made = torch.Generator().manual_seed(33)
        normal = lambda *shape: torch.randn(*shape, generator=made)
        self.steps, inputs, width, inner = [5, 5, 6], 48, 32, 16   # three answers' steps; the matrix's inputs, the state's width, the per-layer embedding's
        answer_rows, question_rows = sum(self.steps), 20
        count = answer_rows + question_rows
        self.g = torch.ones(width)
        self.weights = normal(inputs, width) / inputs ** 0.5
        unit = lambda full: (full / full.norm(dim=1, keepdim=True), full.norm(dim=1, keepdim=True).log())
        origin, log_origin = unit(normal(count, width))
        rows, asking = torch.arange(answer_rows), torch.arange(answer_rows, count)
        whole = dict(gate=normal(width, inner) / width ** 0.5, proj=normal(inner, width) / inner ** 0.5, scale=1.0, bounds=None, t=normal(count, inner),
                     together=tube.read_together(count, self.steps, 'as generated', 'cpu'), origin=origin, log_origin=log_origin, question_bounds={})
        here, here_log = unit(normal(count, width))
        self.part = SimpleNamespace(x=normal(answer_rows, inputs), h=normal(answer_rows, width), xq=normal(question_rows, inputs), hq=normal(question_rows, width),
                                    origin=here[rows], log_origin=here_log[rows], origin_q=here[asking], log_origin_q=here_log[asking],
                                    behind=tube.Behind(whole, rows, asking, torch.arange(0)))
        self.direction = normal(inputs, width) / inputs ** 0.5   # a step's direction, about the matrix's own size
        self.stand = tube.Stand(self.part, self.weights, self.g)
        self.kept = self.stand.roundings()

    def test_the_question_and_each_answers_first_step_are_read_together(self):
        there = self.part.behind
        self.assertEqual(there.together.nonzero().flatten().tolist(), [0, 5, 10])
        self.assertTrue(bool(there.together_q.all()))

    def test_as_the_engine_rounds_it_what_goes_into_the_gate_and_the_projection_is_the_files_bf16_where_rows_are_read_together(self):
        there, stand = self.part.behind, self.stand
        for merge, state, t, together, later in ((stand.now, self.part.h, there.t, there.together, stand.later[0]), (stand.asking, self.part.hq, there.t_q, there.together_q, stand.later[2])):
            merged = state + merge.g * merge.sent
            into = torch.where(together[:, None], tube.bf16(merged), merged)
            sent = tube.gelu(into @ there.gate) * t
            by_hand = Merge(torch.where(together[:, None], tube.bf16(sent), sent), merged, there.proj, there.scale)
            self.assertTrue(torch.equal(later.to, by_hand.to))
            self.assertTrue(torch.equal(later.size, by_hand.size))

    def test_a_rounding_adds_nothing_at_a_row_read_alone_and_something_at_the_rows_read_together(self):
        there = self.part.behind
        (into, sent), (into_q, sent_q) = self.kept
        alone = ~there.together
        self.assertEqual((float(into[alone].abs().max()), float(sent[alone].abs().max())), (0.0, 0.0))
        for each in (into[there.together], sent[there.together], into_q, sent_q):
            self.assertGreater(float(each.abs().max()), 0.0)   # the rounding error the held reading is checked with is not nothing

    def test_held_where_they_stood_the_roundings_make_the_engines_own_rows_at_that_matrix(self):
        held = tube.Stand(self.part, self.weights, self.g, rounded=self.kept)
        for mine, engines in zip(held.moved, self.stand.moved):
            for kept, other in zip(mine, engines):
                self.assertTrue(torch.equal(kept, other))
        for mine, engines in zip(held.later, self.stand.later):   # and the slopes a step's model is made from are the same ones
            self.assertTrue(torch.equal(mine, engines) if torch.is_tensor(mine) else torch.equal(mine.to, engines.to) and torch.equal(mine.size, engines.size))

    def apart(self, size):
        """At a step of this size, how far the question rows of the layer's last merge lie from where the stand's own model of the step to
        first order puts them: as the engine rounds them at the step, and with the roundings held as they stood before it."""
        step = size * self.direction
        model = self.stand.moves(self.part.x @ step, self.part.xq @ step)[1][2]
        rounded, held = tube.Stand(self.part, self.weights + step, self.g), tube.Stand(self.part, self.weights + step, self.g, rounded=self.kept)
        return dict(rounded=float((rounded.moved[1][2] - self.stand.moved[1][2] - model).norm()), held=float((held.moved[1][2] - self.stand.moved[1][2] - model).norm()), model=float(model.norm()))

    def test_with_the_roundings_held_what_the_model_leaves_out_falls_with_the_square_of_the_step(self):
        far, near, nearer = self.apart(2e-2), self.apart(5e-3), self.apart(1.25e-3)   # each step a quarter of the one before
        self.assertLess(near['held'], far['held'] / 12)       # a sixteenth, about: the model's slopes are the held function's own
        self.assertLess(nearer['held'], near['held'] / 12)    # and nothing that goes as the step is left in it
        self.assertLess(nearer['held'], nearer['model'] / 500)

    def test_through_the_roundings_a_step_turns_over_it_does_not(self):
        far, near, nearer = self.apart(2e-2), self.apart(5e-3), self.apart(1.25e-3)
        self.assertGreater(near['rounded'], far['rounded'] / 4)
        self.assertGreater(nearer['rounded'], near['rounded'] / 4)
        self.assertGreater(nearer['rounded'], 100 * nearer['held'])   # what the second ridge was read from, beside what it is read from now


if __name__ == '__main__':
    unittest.main()
