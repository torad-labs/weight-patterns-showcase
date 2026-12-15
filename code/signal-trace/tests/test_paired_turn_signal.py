"""Prefix registration and signed differential of the learned native turn reader."""

import unittest

import torch

from pipeline.weight_edit import paired_turn_signal as reader


class PairedTurnTests(unittest.TestCase):
    def setUp(self):
        self.before = torch.tensor([[1.0, 0.0]] * 7, dtype=torch.float64)
        self.after = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=torch.float64,
        )
        self.artifact = dict(
            format="paired-turn-stage/1",
            key="test",
            merge=0,
            merges=1,
            width=2,
            axis=[1.0, 0.0],
            offset=0.0,
            stage_radius_squared=0.1,
            anchor_pairs=[[0.0, 0.0, -1.0, 1.0]],
        )

    def locations(self, count, prompt=3):
        native = dict(incoming=[self.before[:count]], merged=[self.after[:count]])
        return [
            c["event"]
            for c in reader.locate(native, self.artifact, prompt_events=prompt)
        ]

    def test_future_suffix_cannot_move_or_suppress_earlier_hits(self):
        self.assertEqual(self.locations(3), [])
        self.assertEqual(self.locations(5), [3])
        self.assertEqual(self.locations(7), [3, 5])
        self.assertEqual(self.locations(7, prompt=5), [5])

    def test_ties_at_the_radius_abstain(self):
        self.artifact["stage_radius_squared"] = 0.0
        self.assertEqual(self.locations(7), [])

    def test_signed_weight_response_agrees_with_finite_difference(self):
        cell = dict(key="test", merge=0, event=3)

        def score(shift):
            native = dict(
                incoming=[self.before], merged=[self.after + shift * self.before]
            )
            return reader.score(native, cell, self.artifact)

        x = torch.tensor(0.0, dtype=torch.float64)
        _, derivative = torch.func.jvp(score, (x,), (torch.ones_like(x),))
        eps = 1.0e-6
        finite = (score(x + eps) - score(x - eps)) / (2 * eps)
        self.assertGreater(derivative.item(), 0.0)
        torch.testing.assert_close(derivative, finite)


if __name__ == "__main__":
    unittest.main()
