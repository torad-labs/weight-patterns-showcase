"""Contextual targets are complete fields, not selected rows or model edits."""
import json
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from pipeline.weight_edit import context_targets as c
from pipeline.weight_edit import gap_targets


class ContextTargetsTests(unittest.TestCase):
    def test_affine_reproduces_context_and_minimum_norm_with_duplicate_donors(self):
        donors = [[1, 0, 7], [1, 0, 7], [1, 2, 7]]
        alpha = c.affine_weights(donors, [1, 1, 7])
        self.assertEqual(alpha, [F(1, 4), F(1, 4), F(1, 2)])
        self.assertEqual(c.affine_weights(donors, [1, 4, 7]), [F(-1, 2), F(-1, 2), F(2)])

    def test_outside_affine_span_is_unknown_not_projected(self):
        self.assertIsNone(c.affine_weights([[1, 0, 7], [1, 2, 7]], [1, 1, 8]))

    def test_decimal_constraints_are_exact_and_redundant_columns_are_retained(self):
        alpha = c.affine_weights([[1, "0.1", "0.2"], [1, "0.3", "0.6"]], [1, "0.2", "0.4"])
        self.assertEqual(alpha, [F(1, 2), F(1, 2)])

    def test_mates_balance_changed_parameter_sets_not_their_population(self):
        donors = [{"m": 2, "v": 1}, {"m": 3, "v": 1}, {"m": 1, "v": 2}, {"m": 4, "v": 4}]
        self.assertEqual(c.mate_weights(donors, {"m": 1, "v": 1}), [F(1, 4), F(1, 4), F(1, 2), F(0)])

    def test_terminal_matches_direct_output_normalization(self):
        h = np.array([[3., 4.], [2., -1.]])
        size = np.log(np.linalg.norm(h, axis=1))
        unit = h / np.linalg.norm(h, axis=1)[:, None]
        weight, scale, eps = np.array([2., .5]), .25, .03
        u, s = c.terminal_features(unit, size, weight, scale, eps)
        x = h * scale
        direct = weight * x / np.sqrt(np.mean(x*x, axis=1)[:, None] + eps)
        np.testing.assert_allclose(u, direct / np.linalg.norm(direct, axis=1)[:, None], rtol=1e-14)
        np.testing.assert_allclose(s, np.log(np.linalg.norm(direct, axis=1)), rtol=1e-14)

    def fixture(self):
        members = [
            dict(id="wrong", correct=False, steps=3, question=2, tokens=[1, 2, 3], recorded=[4, 5, 6]),
            dict(id="right", correct=True, steps=2, question=2, tokens=[1, 2, 3], recorded=[7, 8]),
        ]
        pairs = [np.array([[0, 0], [1, 1], [2, 2]]), np.array([[0, 0], [0, 1], [1, 2]])]
        prompts = [np.array([[0, 0], [1, 1]]) for _ in members]
        unit = np.array([[1., 0.]] * 3 + [[0., 1.], [1., 0.]] + [[1., 0.]] * 2 + [[0., 1.], [1., 0.]])
        size = np.arange(9, dtype=float)
        return members, pairs, prompts, unit, size

    def test_full_field_has_correct_identity_and_every_wrong_answer_and_prompt_row(self):
        members, pairs, prompts, u, s = self.fixture()
        result = c.node_targets(members, pairs, prompts, 3, 2, u, s, {"wrong": [F(1)]}, 3)
        target, log, weight, status = (result[k] for k in ("unit", "log_size", "loss_weight", "status"))
        np.testing.assert_array_equal(status, np.zeros((9, 2), dtype=int))
        np.testing.assert_array_equal(target[[3, 4, 7, 8]], u[[3, 4, 7, 8]])
        np.testing.assert_array_equal(log[[3, 4, 7, 8]], s[[3, 4, 7, 8]])
        np.testing.assert_array_equal(target[[0, 1, 2, 5, 6]], u[[3, 3, 4, 7, 8]])
        np.testing.assert_array_equal(log[[0, 1, 2, 5, 6]], s[[3, 3, 4, 7, 8]])
        np.testing.assert_allclose(weight[[0, 1, 2, 5, 6]], 1 / (2*1*5*3))
        np.testing.assert_allclose(weight[[3, 4, 7, 8]], 1 / (2*1*4*3))

    def test_missing_size_does_not_remove_direction_or_renormalize_other_rows(self):
        members, pairs, prompts, u, s = self.fixture()
        s[3] = np.nan
        result = c.node_targets(members, pairs, prompts, 3, 2, u, s, {"wrong": [F(1)]}, 3)
        self.assertTrue((result["status"][[0, 1, 3], 1] > 0).all())
        self.assertTrue((result["status"][:, 0] == 0).all())
        self.assertTrue(np.isnan(result["log_size"][[0, 1, 3]]).all())
        self.assertEqual(result["loss_weight"][0, 1], 0)
        self.assertEqual(result["loss_weight"][0, 0], 1 / 30)

    def test_outside_span_is_not_a_known_zero_request(self):
        members, pairs, prompts, u, s = self.fixture()
        result = c.node_targets(members, pairs, prompts, 3, 2, u, s, {"wrong": None}, 3)
        self.assertTrue((result["status"][[0, 1, 2, 5, 6]] == c.OUTSIDE_SPAN).all())
        self.assertTrue(np.isnan(result["unit"][[0, 1, 2, 5, 6]]).all())
        self.assertTrue((result["loss_weight"][[3, 4, 7, 8]] > 0).all())

    def test_zero_coefficient_donor_with_missing_channel_does_not_poison_target(self):
        combined = c.combine([F(1), F(0)], [np.array([[2., 3.]]), np.array([[np.nan, np.nan]])])
        np.testing.assert_array_equal(combined, [[2., 3.]])

    def test_zero_resultant_direction_is_unknown_but_size_is_known(self):
        u, s, status = c.features(np.array([[0., 0.]]), np.array([2.]))
        self.assertTrue(np.isnan(u).all())
        self.assertEqual(s[0], 2.)
        self.assertGreater(status[0, 0], 0)
        self.assertEqual(status[0, 1], 0)

    def test_registration_cannot_drop_native_steps(self):
        members, pairs, prompts, u, s = self.fixture()
        pairs[0] = np.array([[0, 0], [2, 2]])
        with self.assertRaises(ValueError):
            c.node_targets(members, pairs, prompts, 3, 2, u, s, {"wrong": [F(1)]}, 3)

    def test_row_map_binds_full_prompt_tokens_not_only_question_rows(self):
        members, *_ = self.fixture()
        rowmap = c.row_map(members, {"source": "fixture"})
        self.assertEqual(rowmap["rows"], 9)
        self.assertEqual(rowmap["answers"][0]["question_rows_from"], 5)
        self.assertEqual(rowmap["answers"][1]["answer_rows_from"], 3)
        self.assertEqual(rowmap["answers"][0]["prompt_sha256"], gap_targets.of_tokens([1, 2, 3]))

    def test_only_fitting_slices_enter_the_source_reader(self):
        from pipeline.weight_edit.compile_context_targets import selected_rows, read_selected
        members = [dict(id=str(i), steps=i+1, question=2) for i in range(4)]
        rows, spans, total = selected_rows(members, [True, False, True, False])
        self.assertEqual(rows.tolist(), [0, 3, 4, 5, 10, 11, 14, 15])
        self.assertEqual([s["id"] for s in spans], ["0", "2"])
        data = np.full((total, 2), np.nan, dtype="<f4")
        data[rows] = np.arange(len(rows)*2).reshape(-1, 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data.tofile(root/"state.f32")
            selected, record = read_selected(root/"state.f32", rows, total, 2, root)
            self.assertTrue(np.isfinite(selected).all())
            self.assertEqual(record["selected_shape"], [8, 2])
            with self.assertRaises(ValueError):
                read_selected(root/"state.f32", rows, total+1, 2, root)

    def test_artifact_is_consumable_and_not_published_before_all_nodes_exist(self):
        members, pairs, prompts, u, s = self.fixture()
        values = c.node_targets(members, pairs, prompts, 3, 2, u, s, {"wrong": [F(1)]}, 3)
        schema = [dict(merge=i, connection=f"fixture-{i}", layer=0, kind=k, width=2, space="residual") for i, k in enumerate(("attention", "feedforward", "layer"))]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, value in [("objective.json", {}), ("factory.json", {}), ("schema.json", {"merges": schema})]:
                (root/name).write_text(json.dumps(value))
            binding = lambda name: c.binding(root/name, root)
            writer = c.ArtifactWriter(root/"target", root, c.row_map(members, {}), schema,
                                      binding("objective.json"), binding("factory.json"), binding("schema.json"), "fixture")
            writer.add(schema[0], values)
            with self.assertRaises(ValueError):
                writer.finish()
            self.assertFalse((root/"target/target.json").exists())
            for node in schema[1:]:
                writer.add(node, values)
            writer.finish()
            artifact = gap_targets.read(root/"target", root)
            artifact.held_to(artifact.answers, {m["id"]: (m["tokens"], m["recorded"]) for m in members}, [m["id"] for m in members])
            for node in artifact.nodes.values():
                np.testing.assert_array_equal(node.arrays()["unit"], values["unit"])
            self.assertEqual(artifact.matrix_nodes["blk.0.ffn_down.weight"], {"own": 1, "layer_final": 2})
            with self.assertRaises(FileExistsError):
                writer.add(schema[0], values)


if __name__ == "__main__":
    unittest.main()
