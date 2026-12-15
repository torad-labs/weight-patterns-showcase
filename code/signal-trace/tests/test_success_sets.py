"""Immutable successful native points, not averages or edited-model targets."""
import json
from typing import Any

import numpy as np
import pytest

from pipeline.weight_edit import context_targets as c, success_sets as sets
from pipeline.weight_edit.whole_context_score import NativeReading
from tests.test_whole_context_score import put_array, put_json


def fixture(root):
    members: list[dict[str, Any]] = [
        dict(id="wrong", correct=False, steps=2, question=1, tokens=[1, 2], recorded=[3, 4]),
        dict(id="right-a", correct=True, steps=2, question=1, tokens=[5, 6], recorded=[7, 8]),
        dict(id="right-b", correct=True, steps=3, question=1, tokens=[9, 10], recorded=[11, 12, 13]),
    ]
    rows = c.row_map(members, {})
    for row in rows["answers"]:
        row.pop("correct")  # Real whole-gap-reading/1 row maps carry no outcome label.
    schema = [dict(merge=i, layer=0, kind=kind, connection=connection, width=2, space="residual")
              for i, (kind, connection) in enumerate(zip(
                  ("attention", "feedforward", "layer"), ("attn_out-0", "pe_in-0", "pe_out-0")))]
    folder = root/"reading"
    table = []
    for m, row in zip(members, rows["answers"]):
        answer = dict(id=m["id"], steps=m["steps"], question=m["question"], tokens=m["recorded"],
                      prompt_sha256=row["prompt_sha256"], text_sha256=row["text_sha256"],
                      first_step_not_its_own=None, steps_not_its_own=0, ended_with_an_end_token=True)
        digest = put_json(folder/"answers"/m["id"]/"answer.json", answer)
        table.append(dict(id=m["id"], group="correct" if m["correct"] else "wrong",
                          limit=m["steps"]+1, the_whole_answer_is_this_models_own=True,
                          answer_json_sha256=digest))
    raw = np.array([[1., 1.]]*2 + [[1., 0.]]*2 + [[0., 1.]]*3 + [[1., 0.]]*3, dtype="<f4")
    merges = [dict(n, **put_array(folder, f'nodes/{n["merge"]}/state.npy', raw)) for n in schema]
    normalization = dict(weight=np.array([2., 1.]), scale=.5, eps=.01)
    scaled = raw.astype("f8")*.5
    terminal = dict(merge=2, l_out=put_array(folder, "terminal/l_out.npy", (raw*.5).astype("<f4")),
                    result_norm=put_array(folder, "terminal/result_norm.npy",
                        (scaled[:7]*normalization["weight"]/np.sqrt(
                            (scaled[:7]**2).mean(1, keepdims=True)+.01)).astype("<f4")))
    record = dict(format="whole-gap-reading/1", rows=rows["rows"], width=2,
                  row_map=dict(file="row-map.json", sha256=put_json(folder/"row-map.json", rows)),
                  model_sha256="a"*64, recorder_sha256="b"*64, libraries_sha256="c"*64,
                  card="fixture", driver="fixture", visible="0", fusion_disabled="1",
                  recorder_arguments=["capture", "residual", "stream"], table=table, merges=merges,
                  answers_read=[m["id"] for m in members], terminal=terminal,
                  answers_whose_text_is_not_this_models_own=0, answers_whose_ending_is_unresolved=[])
    put_json(folder/"reading.json", record)
    reading = NativeReading(folder)
    turns = {}
    for m in members:
        turns[m["id"]] = {}
        for domain, length in (("answer", m["steps"]), ("question", m["question"])):
            # The longer donor has two distinct points mapped to one recipient row.
            values = np.zeros((length, len(schema), 2), dtype="<f4")
            values[:, :, 0] = 1
            values[-1, :, :] = [0, 1] if length > 1 else [1, 0]
            relative = f'turns/{m["id"]}/{domain}.npy'
            descriptor = put_array(root, relative, values)
            turns[m["id"]][domain] = dict(record=relative, **{k:v for k,v in descriptor.items() if k!="file"})
    turn_record = dict(format="whole-gap-reference-turns/1", reading_sha256=reading.sha256,
                       model_sha256=record["model_sha256"], execution=reading.execution,
                       definition="unit(merged)-unit(incoming)", merges=[{k:n[k] for k in sets.NODE_KEYS} for n in schema],
                       answers=turns)
    put_json(root/"turns.json", turn_record)
    put_json(root/"objective.md", {"fixture": True})
    return reading, c.binding(root/"turns.json", root), normalization


def compiled(root):
    reading, turns, normal = fixture(root)
    sets.compile_reference(root/"reference", root, reading, turns, normal,
                           c.binding(root/"objective.md", root))
    return sets.Reference(root/"reference", root), normal


def test_memberships_keep_each_mapped_native_donor_point_and_both_domains(tmp_path):
    reference, _ = compiled(tmp_path)
    assert reference.rows == 10
    assert reference.donors == ["right-a", "right-b"]
    assert set(reference.paths) == {"wrong", "right-a", "right-b"}
    assert reference.offsets.shape == (reference.rows+1,)
    assert np.all(np.diff(reference.offsets) >= 2)
    # The first wrong frame has both rows 4 and 5 of the longer successful donor.
    points = reference.donor_rows[reference.offsets[0]:reference.offsets[1]]
    assert set(points) == {2, 4, 5}
    for row in range(7, 10):
        assert set(reference.donor_rows[reference.offsets[row]:reference.offsets[row+1]]) == {8, 9}
    assert reference.paths["right-a"]["right-a"]["answer"] == [[0, 0], [1, 1]]
    assert reference.paths["right-b"]["right-b"]["answer"] == [[0, 0], [1, 1], [2, 2]]


def test_labels_come_from_the_bound_table_not_an_invented_row_map_key(tmp_path):
    reference, _ = compiled(tmp_path)
    assert all("correct" not in row for row in reference.reading.answers)
    assert [a["correct"] for a in reference.answers] == [False, True, True]
    assert reference.manifest["group_source"] == "original_reading.table.group"


@pytest.mark.parametrize("group", [None, "unknown", "", True])
def test_missing_or_unknown_group_is_not_silently_a_success(tmp_path, group):
    reading, _, _ = fixture(tmp_path)
    if group is None:
        reading.record["table"][0].pop("group")
    else:
        reading.record["table"][0]["group"] = group
    with pytest.raises(ValueError):
        sets.labeled_answers(reading)


def test_redundant_row_label_cannot_disagree_with_the_bound_group(tmp_path):
    reading, _, _ = fixture(tmp_path)
    reading.answers[0]["correct"] = True
    with pytest.raises(ValueError):
        sets.labeled_answers(reading)


def test_weights_count_the_original_inventory_not_current_rows(tmp_path):
    reference, _ = compiled(tmp_path)
    np.testing.assert_allclose(reference.weights[:2], 1/(2*1*3*3))
    np.testing.assert_allclose(reference.weights[2:4], 1/(2*2*3*3))
    np.testing.assert_allclose(reference.weights[4:7], 1/(2*2*4*3))
    assert reference.weights.sum() == pytest.approx(1/3)


def test_native_feature_convention_composes_terminal_once(tmp_path):
    reference, normal = compiled(tmp_path)
    node = reference.schema[-1]
    points, valid, terminal = sets.native_points(reference.reading, node, normal)
    raw = np.load(reference.reading.folder/"nodes/2/state.npy").astype("f8")
    norm = np.linalg.norm(raw, axis=1)
    unit, size = c.terminal_features(raw, np.log(norm), **normal)
    np.testing.assert_allclose(points[:, :-1], unit)
    np.testing.assert_allclose(points[:, -1], size)
    assert valid.all()
    assert terminal["engine_answer_rows"] == 7
    assert terminal["derived_prompt_rows"] == 3
    assert reference.schema[0]["space"] == "residual"


@pytest.mark.parametrize("mutation", ["missing-prompt", "missing-donor", "wrong-reading", "wrong-model", "wrong-card", "short-turn", "wrong-depth"])
def test_compiler_refuses_incomplete_or_foreign_turn_sources(tmp_path, mutation):
    reading, bound, normal = fixture(tmp_path)
    source = json.loads((tmp_path/"turns.json").read_text())
    if mutation == "missing-prompt":
        source["answers"]["wrong"].pop("question")
    elif mutation == "missing-donor":
        source["answers"].pop("right-b")
    elif mutation == "wrong-reading":
        source["reading_sha256"] = "d"*64
    elif mutation == "wrong-model":
        source["model_sha256"] = "d"*64
    elif mutation == "wrong-card":
        source["execution"]["card"] = "other"
    elif mutation == "wrong-depth":
        source["merges"].pop()
    else:
        descriptor = put_array(tmp_path, "turns/wrong/answer.npy", np.ones((1, 3, 2), dtype="<f4"))
        source["answers"]["wrong"]["answer"] = dict(record=descriptor.pop("file"), **descriptor)
    put_json(tmp_path/"turns.json", source)
    bound = c.binding(tmp_path/"turns.json", tmp_path)
    with pytest.raises(ValueError):
        sets.compile_reference(tmp_path/"reference", tmp_path, reading, bound, normal,
                               c.binding(tmp_path/"objective.md", tmp_path))


@pytest.mark.parametrize("which", ["reading/nodes/1/state.npy", "reference/donor-rows.npy"])
def test_bound_bytes_cannot_change_after_compilation(tmp_path, which):
    reference, _ = compiled(tmp_path)
    path = tmp_path/which
    values = np.load(path)
    values.flat[0] += 1
    np.save(path, values)
    with pytest.raises(ValueError):
        found = sets.Reference(tmp_path/"reference", tmp_path)
        found.points(found.schema[1])


def test_compilation_never_overwrites_a_partial_or_finished_artifact(tmp_path):
    reference, normal = compiled(tmp_path)
    with pytest.raises(FileExistsError):
        sets.compile_reference(reference.folder, tmp_path, reference.reading,
                               c.binding(tmp_path/"turns.json", tmp_path), normal,
                               c.binding(tmp_path/"objective.md", tmp_path))


def test_wrong_members_cannot_be_inserted_as_donors(tmp_path):
    reference, _ = compiled(tmp_path)
    manifest = json.loads((reference.folder/"manifest.json").read_text())
    manifest["donors"].append("wrong")
    put_json(reference.folder/"manifest.json", manifest)
    with pytest.raises(ValueError):
        sets.Reference(reference.folder, tmp_path)
