"""Synthetic, producer-backed comparisons across a qualified reader transition."""
import copy
import importlib.util
import json
from unittest.mock import patch
from pathlib import Path

import pytest

from pipeline.weight_edit import whole_context_compare as comparison
from pipeline.weight_edit.whole_context_conditional import ConditionalReading, compare_conditional
from pipeline.weight_edit.whole_context_score import NativeReading, score
from tests.test_whole_context_conditional import fixture as conditional_fixture
from tests.test_whole_context_score import put_json


def instrument(name):
    """Load the retained producer directly, independent of the retired evaluator."""
    path = Path(__file__).resolve().parents[3] / "records/development/2026-11-12-path-forward" / (name + ".py")
    spec = importlib.util.spec_from_file_location("reader_role_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transition(root, args):
    source = args["protocol"]
    validator = "records/development/2026-11-12-path-forward/recorder_engine.py"
    source["instruments"][validator] = comparison.c.sha256(Path(__file__).resolve().parents[3]/validator)
    old = copy.deepcopy(source["execution"])
    engine = dict(form="recorder-engine/1", sha256="8"*64,
                  libraries={"libggml-base.so.0": {"file": "kept/base.so", "sha256": "b"*64}},
                  settings={"GGML_SCHED_EVAL_KEPT": "1", "GGML_CUDA_DISABLE_FUSION": "1"},
                  installed={"libraries_sha256": old["libraries_sha256"]},
                  overlay={"sha256": "b"*64},
                  apart_from_the_installed_engine={"libggml-base.so.0": {
                      "installed": {"sha256": "a"*64}, "effective": {"sha256": "b"*64}}})
    account = dict(engine_sha256=engine["sha256"], scheduler=dict(splits=2, ranges=2, splits_not_marked=0))
    qualified = root/"qualification"
    qualified.mkdir()
    declared = dict(model_sha256=args["original"].record["model_sha256"],
                    admission={"by": "weight-research-astra"}, implementation=dict(
                        kept_library_sha256="b"*64, installed_library_sha256="a"*64,
                        recorder_sha256=old["recorder_sha256"]))
    evidence = {
        "declaration.json": declared,
        "result.json": {"status": "finished fixture"},
        "compare/kept.json": {"answers_read": 2, "same_bytes": 2, "apart": []},
    }
    hashes = {name: put_json(qualified/name, record) for name, record in evidence.items()}
    source.update(format="whole-gap-reader-protocol/2",
                  capture_execution=dict(old, libraries_sha256=engine["sha256"], engine=engine),
                  the_two_executions=dict(
                      the_same=[k for k in old if k != "libraries_sha256"],
                      differ={"libraries_sha256": {"control": old["libraries_sha256"], "capture": engine["sha256"]}},
                      libraries_that_are_other_files=engine["apart_from_the_installed_engine"],
                      rests_on=dict(run="qualification", declaration_sha256=hashes["declaration.json"],
                                    result_sha256=hashes["result.json"], comparison_sha256=hashes["compare/kept.json"],
                                    answers_read=2, answers_of_the_same_bytes=2,
                                    model_sha256=declared["model_sha256"])))
    for role in ("candidate",):
        reading = args[role]
        record = copy.deepcopy(reading.record)
        record.update(libraries_sha256=engine["sha256"], engine=dict(engine, passes=[copy.deepcopy(account)]))
        put_json(reading.folder/"reading.json", record)
        args[role] = NativeReading(reading.folder) if role == "candidate" else ConditionalReading(reading.folder)
    folder = args.pop("conditional_folder")
    record = json.loads((folder/"reading.json").read_text())
    record.update(libraries_sha256=engine["sha256"], engine=dict(engine, passes=[copy.deepcopy(account)]))
    put_json(folder/"reading.json", record)
    args["conditional"] = ConditionalReading(folder)
    capture = args["capture"]
    text = json.loads((capture/"own/text.json").read_text())
    text.update(libraries_sha256=engine["sha256"], engine=dict(engine, passes=[copy.deepcopy(account)]))
    put_json(capture/"own/text.json", text)
    protocol_sha = put_json(root/"transition-protocol.json", source)
    args["protocol_sha256"] = protocol_sha
    recorded = {k:v["tokens"] for k,v in args["original"].histories.items()}
    producer = instrument("states_conditional")
    primary = producer.primary_record.record(args["candidate"], args["targets"], capture, recorded, source, protocol_sha)
    primary_sha = put_json(capture/"correspondence.json", primary)
    conditional = args["conditional"]
    mapping = producer.record(conditional, args["targets"], capture, recorded, source, protocol_sha)
    checker = instrument("states_conditional_check")
    args["check"] = checker.check(checker.Reading(conditional.folder), checker.Reading(args["original"].folder))
    args.update(primary=primary, primary_sha256=primary_sha, mapping=mapping,
                candidate_score=score(args["candidate"], args["targets"], args["normalization"], primary))
    return args


def test_qualified_capture_keeps_historical_control_identity(tmp_path):
    args = transition(tmp_path, conditional_fixture(tmp_path))
    original_execution = copy.deepcopy(args["original"].execution)
    with patch.object(comparison, "ROOT", tmp_path):
        held = comparison.comparison_protocol(args["protocol"], args["protocol_sha256"], args["original"],
                args["candidate"], args["targets"].sha256, args["candidate"].record["model_sha256"], "recordings")
        result, candidate = comparison.compare(args["original"], args["candidate"], args["targets"],
                args["normalization"], held, args["original_score"], args["primary"])
    assert result["prediction_vs_result"]["complete"]
    assert held["original_execution"] == original_execution
    assert held["execution"] == args["candidate"].execution != original_execution
    assert candidate["execution"] == args["candidate"].execution
    assert args["original_score"]["execution"] == original_execution


def test_conditional_weights_share_capture_engine_not_historical_engine(tmp_path):
    args = transition(tmp_path, conditional_fixture(tmp_path))
    with patch.object(comparison, "ROOT", tmp_path):
        result, reading = compare_conditional(**args)
    assert result["prediction_vs_result"]["complete"]
    assert reading["execution"] == args["candidate"].execution


@pytest.mark.parametrize("mutation", ["missing-bridge", "card", "qualification", "library", "missing-account", "unmarked", "validator", "legacy"])
def test_transition_does_not_admit_unqualified_or_unobserved_execution(tmp_path, mutation):
    args = transition(tmp_path, conditional_fixture(tmp_path))
    source = args["protocol"]
    if mutation == "missing-bridge": source.pop("the_two_executions")
    elif mutation == "card": source["capture_execution"]["card"] = "different card"
    elif mutation == "qualification": (tmp_path/"qualification/result.json").write_text("{}")
    elif mutation == "library": source["the_two_executions"]["differ"]["libraries_sha256"]["capture"] = "f"*64
    elif mutation == "missing-account": args["candidate"].record["engine"]["passes"] = []
    elif mutation == "unmarked": args["candidate"].record["engine"]["passes"][0]["scheduler"]["splits_not_marked"] = 1
    elif mutation == "validator": source["instruments"]["records/development/2026-11-12-path-forward/recorder_engine.py"] = "f"*64
    else: source["format"] = "whole-gap-reader-protocol/1"
    with patch.object(comparison, "ROOT", tmp_path), pytest.raises(ValueError):
        comparison.comparison_protocol(source, args["protocol_sha256"], args["original"], args["candidate"],
                args["targets"].sha256, args["candidate"].record["model_sha256"], "recordings")
