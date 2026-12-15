"""The real direct-state file contract feeds the complete contextual objective."""
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.weight_edit import context_targets as c, gap_targets
from pipeline.weight_edit.whole_context_score import NativeReading, score


def put_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return c.sha256(path)


def put_array(folder, name, array):
    path = folder/name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array, allow_pickle=False)
    return dict(file=name, sha256=c.sha256(path), shape=list(array.shape), dtype=array.dtype.str)


class WholeContextScoreTests(unittest.TestCase):
    def fixture(self, root):
        members = [dict(id="wrong", correct=False, steps=2, question=1, tokens=[1, 2], recorded=[3, 4]),
                   dict(id="right", correct=True, steps=2, question=1, tokens=[5, 6], recorded=[7, 8])]
        rows = c.row_map(members, {})
        schema = [dict(merge=i, layer=0, kind=kind, connection=connection, width=2,
                       space="output_norm" if i==2 else "residual")
                  for i, (kind, connection) in enumerate(zip(("attention", "feedforward", "layer"), ("attn_out-0", "pe_in-0", "pe_out-0")))]
        normal = dict(weight=np.array([2., 1.]), scale=.5, eps=.01)
        raw = np.tile([1., 1.], (6, 1)).astype("<f4")
        folder = root/"reading"
        folder.mkdir()
        row_sha = put_json(folder/"row-map.json", rows)
        table = []
        for m, row in zip(members, rows["answers"]):
            answer = dict(id=m["id"], steps=m["steps"], question=m["question"], tokens=m["recorded"],
                          prompt_sha256=row["prompt_sha256"], text_sha256=row["text_sha256"],
                          first_step_not_its_own=None, steps_not_its_own=0, ended_with_an_end_token=True)
            digest = put_json(folder/"answers"/m["id"]/"answer.json", answer)
            table.append(dict(id=m["id"], group="correct" if m["correct"] else "wrong",
                              limit=3, the_whole_answer_is_this_models_own=True,
                              answer_json_sha256=digest))
        descriptors = [dict(n, space="residual", **put_array(folder, f'nodes/{n["merge"]}/state.npy', raw)) for n in schema]
        terminal = dict(merge=2, l_out=put_array(folder, "terminal/l_out.npy", raw*.5))
        x = raw.astype("f8")*.5
        engine = (normal["weight"]*x/np.sqrt((x*x).mean(1, keepdims=True)+normal["eps"])).astype("<f4")
        terminal["result_norm"] = put_array(folder, "terminal/result_norm.npy", engine[:4])
        record: dict[str, Any] = dict(format="whole-gap-reading/1", rows=6, width=2, row_map=dict(file="row-map.json", sha256=row_sha),
                      model_sha256="a"*64, recorder_sha256="b"*64, libraries_sha256="c"*64,
                      card="fixture", driver="fixture", visible="0", fusion_disabled="1",
                      recorder_arguments=["capture", "residual", "stream"], answers_read=[m["id"] for m in members],
                      table=table, merges=descriptors, terminal=terminal,
                      answers_whose_text_is_not_this_models_own=0, answers_whose_ending_is_unresolved=[])
        put_json(folder/"reading.json", record)
        for name, value in [("objective.json", {}), ("factory.json", {}), ("schema.json", {"merges": schema})]:
            put_json(root/name, value)
        writer = c.ArtifactWriter(root/"target", root, rows, schema,
                                  c.binding(root/"objective.json", root), c.binding(root/"factory.json", root),
                                  c.binding(root/"schema.json", root), "fixture")
        for node in schema:
            norm = np.linalg.norm(raw.astype("f8"), axis=1)
            unit, size = raw.astype("f8")/norm[:,None], np.log(norm)
            if node["space"]=="output_norm":
                unit, size = c.terminal_features(unit, size, **normal)
                unit, size, _ = c.features(unit, size)
            writer.add(node, dict(unit=unit, log_size=size, loss_weight=np.full((6,2), 1/18),
                                  status=np.zeros((6,2), dtype="<i4")))
        writer.finish()
        return folder, root/"target", normal, record

    def test_complete_native_reading_scores_every_node_and_composes_terminal_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); reading, target, normal, _=self.fixture(root)
            result=score(NativeReading(reading), gap_targets.read(target, root), normal)
            self.assertTrue(result["complete"])
            self.assertEqual(result["merges"], 3)
            self.assertEqual(result["reference_rows"], 6)
            self.assertEqual(result["comparisons_per_channel"], 18)
            self.assertAlmostEqual(result["total"], 0, places=28)
            self.assertEqual(result["terminal"]["engine_answer_rows"], 4)
            self.assertEqual(result["terminal"]["derived_prompt_rows"], 2)
            self.assertGreater(result["terminal"]["max_abs_state_difference_from_engine"], 0)

    def test_missing_source_merge_is_not_a_smaller_complete_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); reading, target, normal, record=self.fixture(root)
            record["merges"].pop()
            put_json(reading/"reading.json", record)
            with self.assertRaises(ValueError):
                score(NativeReading(reading), gap_targets.read(target, root), normal)

    def test_changed_array_is_refused_by_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); reading, target, normal, _=self.fixture(root)
            np.save(reading/"nodes/1/state.npy", np.zeros((6,2), dtype="<f4"))
            with self.assertRaises(ValueError):
                score(NativeReading(reading), gap_targets.read(target, root), normal)

    def test_wrong_prompt_with_same_lengths_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); reading, target, normal, record=self.fixture(root)
            rows=json.loads((reading/"row-map.json").read_text())
            rows["answers"][0]["prompt_sha256"]="d"*64
            record["row_map"]["sha256"]=put_json(reading/"row-map.json",rows)
            put_json(reading/"reading.json",record)
            with self.assertRaises(ValueError):
                score(NativeReading(reading),gap_targets.read(target,root),normal)

    def test_unresolved_ending_cannot_be_called_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); reading, _, _, record=self.fixture(root)
            path=reading/"answers/wrong/answer.json"
            answer=json.loads(path.read_text());answer["ended_with_an_end_token"]=False
            record["table"][0]["answer_json_sha256"]=put_json(path,answer)
            put_json(reading/"reading.json",record)
            with self.assertRaises(ValueError):
                NativeReading(reading)

    def test_changed_longer_history_requires_bound_mapping_and_keeps_original_mass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder, target, normal, record=self.fixture(root)
            rows=json.loads((folder/"row-map.json").read_text())
            rows["rows"]=record["rows"]=7
            rows["answers"][0].update(steps=3, question_rows_from=5,
                                       text_sha256=gap_targets.of_tokens([3,9,4]))
            rows["answers"][1].update(answer_rows_from=3, question_rows_from=6)
            record["row_map"]["sha256"]=put_json(folder/"row-map.json",rows)
            path=folder/"answers/wrong/answer.json"
            answer=json.loads(path.read_text())
            answer.update(steps=3,tokens=[3,9,4],text_sha256=rows["answers"][0]["text_sha256"])
            record["table"][0]["answer_json_sha256"]=put_json(path,answer)
            raw=np.tile([1.,1.],(7,1)).astype("<f4")
            for node in record["merges"]:
                node.update(put_array(folder,node["file"],raw))
            record["terminal"]["l_out"]=put_array(folder,"terminal/l_out.npy",raw*.5)
            x=raw.astype("f8")*.5
            engine=(normal["weight"]*x/np.sqrt((x*x).mean(1,keepdims=True)+normal["eps"])).astype("<f4")
            record["terminal"]["result_norm"]=put_array(folder,"terminal/result_norm.npy",engine[:5])
            put_json(folder/"reading.json",record)
            reading=NativeReading(folder); targets=gap_targets.read(target,root)
            with self.assertRaises(ValueError):
                score(reading,targets,normal)
            mapping=dict(reading_sha256=reading.sha256,target_manifest_sha256=targets.sha256,
                         basis="original-computation",answers={"wrong":dict(
                             current_text_sha256=rows["answers"][0]["text_sha256"],
                             original_text_sha256=targets.answers[0]["text_sha256"],
                             pairs=[[0,0],[1,0],[2,1]])})
            result=score(reading,targets,normal,mapping)
            self.assertTrue(result["complete"])
            self.assertEqual(result["comparisons_per_channel"],18)
            self.assertAlmostEqual(result["total"],0,places=28)
            mapping["reading_sha256"]="0"*64
            with self.assertRaises(ValueError):
                score(reading,targets,normal,mapping)

    def test_raw_terminal_cannot_be_silently_labeled_output_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); reading, target, normal, record=self.fixture(root)
            record["merges"][-1]["space"]="output_norm"
            put_json(reading/"reading.json",record)
            with self.assertRaises(ValueError):
                score(NativeReading(reading),gap_targets.read(target,root),normal)


if __name__=="__main__":
    unittest.main()
