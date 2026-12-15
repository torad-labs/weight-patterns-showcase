"""Tests for the read-only live monitor.

Run with:
    python3 -m unittest discover -s apps/run-monitor -p 'test_live_monitor.py'
"""
import builtins
import contextlib
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_monitor as lm  # noqa: E402

LAMBDA = 6.878131326443223e-4
TARGET = -0.13706413096992426
MEMBER = "discovery-05-channel-h1"
REFERENCE = {"record": "studies/04-round-2-overlap/runs/vector-chance-original/reference.json",
             "sha256": "26b338685cad5fe5367c8bec91693f1e2374d6f5a836b62462924c5e44b7bee4"}

STOCK_ANSWER = """Here is the compact numerical calculation:

**Initial State:**
Initial Kinetic Energy ($KE_i$): $\\frac{1}{2}mv_i^2 = \\frac{1}{2}(2 \\text{ kg})(8 \\text{ m/s})^2 = 64 \\text{ J}$

**State after Descent (2 m):**
Potential Energy gained ($PE_{gain}$): $mgh = (2 \\text{ kg})(10 \\text{ m/s}^2)(2 \\text{ m}) = 40 \\text{ J}$
Kinetic Energy at bottom of descent ($KE_{bottom}$): $KE_i - PE_{gain} = 64 \\text{ J} - 40 \\text{ J} = 24 \\text{ J}$

**State after Rough Section (Dissipation):**
Energy after dissipation ($E_{after\\_rough}$): $KE_{bottom} - \\text{Dissipation} = 24 \\text{ J} - 13 \\text{ J} = 11 \\text{ J}$

**Final State (Destination):**
Required Potential Energy for climb ($PE_{req}$): $mgh_{final} = (2 \\text{ kg})(10 \\text{ m/s}^2)(1 \\text{ m}) = 20 \\text{ J}$

Available energy = 11 J
Required energy = 20 J
Verdict = NO"""

ADDED_ANSWER = """Here is the compact numerical calculation:

**Initial State:**
Initial Kinetic Energy ($KE_i$): $\\frac{1}{2}mv_i^2 = \\frac{1}{2}(2 \\text{ kg})(8 \\text{ m/s})^2 = 64 \\text{ J}$

**State after Descent (Point A):**
Potential Energy gained ($PE_{descent}$): $mgh = (2 \\text{ kg})(10 \\text{ m/s}^2)(2 \\text{ m}) = 40 \\text{ J}$
Kinetic Energy at Point A ($KE_A$): $KE_i + \\text{Work done by gravity} = 64 \\text{ J} + 40 \\text{ J} = 104 \\text{ J}$

**State after Rough Section (Point B):**
Kinetic Energy at Point B ($KE_B$): $KE_A - \\Delta E_{dissipation} = 104 \\text{ J} - 13 \\text{ J} = 91 \\text{ J}$
Total Mechanical Energy at Point B ($E_B$): $KE_B + PE_B = 91 \\text{ J} + 40 \\text{ J} = 131 \\text{ J}$

**Final State (Destination C):**
Final Potential Energy ($PE_C$): $mgh_{final} = (2 \\text{ kg})(10 \\text{ m/s}^2)(1 \\text{ m}) = 20 \\text{ J}$

Available energy = 131 J
Required energy = 0 J (since the energy is sufficient)
Verdict = YES"""

IMPLIED_ANSWER = """**Initial State:**
Initial Kinetic Energy ($KE_i$): $\\frac{1}{2}mv_i^2 = 64 \\text{ J}$
Potential Energy gained ($PE_1$): $mgh_1 = (2 \\text{ kg})(10 \\text{ m/s}^2)(2 \\text{ m}) = 40 \\text{ J}$
Velocity squared at the bottom of the descent ($v_1^2$): $v_1^2 = 64 + 40 = 104 \\text{ m}^2/\\text{s}^2$
Kinetic Energy at the bottom of descent ($KE_1$): $\\frac{1}{2}mv_1^2 = \\frac{1}{2}(2)(104) = 104 \\text{ J}$
Kinetic Energy after dissipation ($KE_2$): $KE_1 - E_{loss} = 104 \\text{ J} - 13 \\text{ J} = 91 \\text{ J}$
Available energy = 91 J
Required energy = 20 J
Verdict = YES"""


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle)


class Ledger:
    """Builds progress records whose carried-loss ledger adds up, like the trainer's."""

    def __init__(self):
        self.last_found = None

    def record(self, generation, minute, l_trace, signed_error, phase="fresh_measurement_complete"):
        corroborated = signed_error is not None
        weighted = LAMBDA * signed_error ** 2 if corroborated else 0.0
        charge = 0.0 if corroborated else (self.last_found or 0.0)
        if corroborated:
            self.last_found = weighted
        differentiated = l_trace + weighted
        record = {
            "at": f"2026-11-23T19:{minute:02d}:00-06:00", "phase": phase, "generation": generation,
            "objective": l_trace, "outside": 1000 + generation, "pair_merge_cells": 60000,
            "prechoice_objective": {
                "member": MEMBER, "operation": "downhill_prechoice", "role": "failing", "merge": 61,
                "event": 312 if corroborated else None, "corroborated": int(corroborated),
                "status": "corroborated" if corroborated else "uncorroborated", "lambda_pre": LAMBDA,
                "target_projection": TARGET, "projection": (signed_error + TARGET) if corroborated else None,
                "signed_error": signed_error, "weighted_loss": weighted,
            },
            "carried_ledger": {
                "format": "carried-cell-ledger/1", "generation": generation, "anchor_loss": l_trace,
                "as_logged": weighted, "carried_charge": charge, "carried_total": weighted + charge,
                "combined_differentiated": differentiated, "combined_carried": differentiated + charge,
                "cells_found": int(corroborated), "cells_lost": int(not corroborated), "cells_ever_registered": 1,
                "lost_operations": [] if corroborated else [{"member": MEMBER, "charged": charge}],
            },
            "combined_differentiated_objective": differentiated,
            "combined_carried_objective": differentiated + charge,
        }
        return record


def make_run(runs, name, points, offset=0, parent=None, start_minute=0, answers=None, exit_record=None,
             ledger=None, extra_lines=(), member_result=None):
    """points: [(l_trace, signed_error or None), ...] for generations 0..n."""
    folder = os.path.join(runs, name)
    declaration = {
        "operation": "final-experiment-prechoice-trace-carried-training",
        "declared_at": f"2026-11-23T19:{start_minute:02d}:00-06:00",
        "hypothesis": f"{name} hypothesis", "prediction": "it improves", "would_weaken_it": "it rises",
        "resume_checkpoint": {"record": f"studies/04-round-2-overlap/runs/{parent or 'origin-stock'}/final-state.json",
                              "sha256": "0" * 64},
        "resume_predecessor_generation": offset,
        "reference": REFERENCE, "card": 0, "device": "cuda:0",
        "parameters": {"evaluation_interval": {"value": 3, "measured_from": "fixture", "derivation": "fixture window"}},
        "prechoice_trace_objective": {
            "member": MEMBER, "target_projection": TARGET, "lambda_pre": LAMBDA, "reference_position": 312, "merge": 61,
            "prior_carried_ledger": ({"record": f"studies/04-round-2-overlap/runs/{parent}/loop/{offset}/carried-ledger.json",
                                      "sha256": "1" * 64} if parent else None),
        },
    }
    write_json(os.path.join(folder, "declaration.json"), declaration)
    ledger = ledger or Ledger()
    lines = []
    minute = start_minute
    for generation, (l_trace, signed) in enumerate(points):
        if generation == 0:
            lines.append(ledger.record(0, minute, l_trace, signed, phase="baseline_acquired"))
        else:
            minute += 1
            lines.append({"at": f"2026-11-23T19:{minute:02d}:00-06:00", "phase": "native_weights_installed",
                          "generation": generation, "changed_values": 50000 + generation, "eligible_tensors": 538})
            minute += 1
            lines.append(ledger.record(generation, minute, l_trace, signed))
            minute += 1
            lines.append({"at": f"2026-11-23T19:{minute:02d}:00-06:00", "phase": "consumed_trace_archived",
                          "generation": generation, "previous_generation": generation - 1,
                          "archive_receipt": {"publication": {"step": str(generation - 1),
                                                              "step_run": f"steprun{name[-2:]}{generation - 1}",
                                                              "parent_run": "a" * 32}}})
            write_json(os.path.join(folder, "loop", str(generation), "proposal.json"),
                       {"applied_length": 0.001 * generation, "eta": 0.27, "status": "ready"})
        content = (answers or {}).get(generation, STOCK_ANSWER)
        if content is not None:
            write_json(os.path.join(folder, "loop", str(generation), "capture", "raw", "results.json"),
                       [{"id": MEMBER, "content": content, "tokens": [1, 2, 3], "ended": True}])
        write_json(os.path.join(folder, "loop", str(generation), "answer.json"), {"id": MEMBER, "steps": 400 + generation})
    for generation, content in (member_result or {}).items():
        write_json(os.path.join(folder, "loop", str(generation), "capture", "raw", MEMBER, "result.json"),
                   {"id": MEMBER, "content": content, "tokens": [1, 2]})
    if exit_record:
        lines.append({"at": f"2026-11-23T19:{minute + 1:02d}:00-06:00", "phase": "exit_checkpoint_saved",
                      "generation": len(points) - 1, "status": "complete"})
        write_json(os.path.join(folder, "launcher-exit.json"), exit_record)
    with open(os.path.join(folder, "progress.jsonl"), "w") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
        for raw in extra_lines:
            handle.write(raw)
    return folder, ledger


class FakeHost(lm.HostProbe):
    """Host probe with canned command output; never runs a real command."""

    def __init__(self, active="inactive", gpu=True, git=True):
        self.calls = []

        def runner(argv, timeout=3.0, cwd=None):
            self.calls.append(argv)
            if argv[0] == "systemctl":
                names = argv[argv.index("--") + 1:]
                blocks = []
                for name in names:
                    load = "loaded" if name.startswith(("root", "weight-patterns")) else "not-found"
                    state = active if name.startswith("root") else "active"
                    blocks.append(f"Id={name}\nLoadState={load}\nActiveState={state}\nSubState=running\nResult=success\n"
                                  "ExecMainStatus=0\nActiveEnterTimestamp=\nInactiveEnterTimestamp=\nStateChangeTimestamp=")
                return "\n\n".join(blocks) + "\n", None
            if argv[0] == "nvidia-smi":
                if not gpu:
                    return None, "nvidia-smi: not found"
                return "0, GPU-test, NVIDIA GeForce RTX 5080, 87, 9000, 16303, 61, 250.5\n", None
            if argv[0] == "git":
                if not git:
                    return None, "git: not found"
                self.assertNoTreeWalk(argv)
                if "diff" in argv:
                    return "", None
                return "abc123\t2026-11-23T19:00:00-06:00\tfixture commit\n", None
            return None, "unexpected command"

        super().__init__(runner=runner, ttl=0.0)

    @staticmethod
    def assertNoTreeWalk(argv):
        # git status and ls-files walk untracked folders, which would reach reserved-40b.
        if "status" in argv or "ls-files" in argv:
            raise AssertionError(f"tree-walking git command: {argv}")

    def mlflow_experiment(self, base, run_id):
        return {"experiment_id": "6", "run_name": "fixture run"}


class MonitorCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="live-monitor-test-")
        self.repo = self.tmp
        os.makedirs(os.path.join(self.repo, ".git"))
        self.runs = os.path.join(self.repo, "studies", "04-round-2-overlap", "runs")
        os.makedirs(self.runs)
        self.host = FakeHost()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def store(self):
        return lm.Store(self.runs, repo_root=self.repo, host=self.host, cache_seconds=0)

    def three_run_lineage(self, child_baseline=None):
        _, ledger = make_run(self.runs, "root", [(0.0003, 0.286), (0.0016, 0.285), (0.005, None), (0.0013, 0.278)],
                             exit_record={"at": "2026-11-23T19:20:00-06:00", "exit_code": 0, "reason": "stop_requested"})
        baseline = child_baseline or (0.0013, 0.278)
        make_run(self.runs, "root-cont1", [baseline, (0.0012, 0.276), (0.0011, 0.274)], offset=3, parent="root",
                 start_minute=21, ledger=ledger,
                 exit_record={"at": "2026-11-23T19:30:00-06:00", "exit_code": 1, "reason": "InterruptedError: stopped"})
        # resume_predecessor_generation is always the immediate parent's local loop index (2 here, not cumulative 5).
        make_run(self.runs, "root-cont2", [(0.0011, 0.274), (0.0010, 0.27), (0.0009, 0.26)], offset=2, parent="root-cont1",
                 start_minute=31, ledger=ledger, answers={1: ADDED_ANSWER, 2: ADDED_ANSWER},
                 exit_record={"at": "2026-11-23T19:45:00-06:00", "exit_code": 1,
                              "reason": "InterruptedError: stopped while waiting for the consumed trace publication"})


class StitchingTests(MonitorCase):
    def test_stitches_two_continuations_into_one_lineage(self):
        self.three_run_lineage()
        store = self.store()
        chains = store.lineage_chains()
        self.assertEqual(chains, {"root": ["root", "root-cont1", "root-cont2"]})
        lineage = store.lineage("root")
        self.assertEqual([s["step"] for s in lineage["steps"]], list(range(8)))
        self.assertEqual([s["run"] for s in lineage["steps"]],
                         ["root"] * 4 + ["root-cont1"] * 2 + ["root-cont2"] * 2)
        self.assertEqual(lineage["steps"][4]["generation"], 1)
        self.assertEqual(len(lineage["joins"]), 2)
        self.assertEqual([r["offset"] for r in lineage["runs"]], [0, 3, 5])
        for join in lineage["joins"]:
            self.assertTrue(join["offsets_agree"])
            self.assertTrue(join["remeasure"]["identical"])
        self.assertEqual(lineage["steps"][3]["remeasured_by"]["run"], "root-cont1")
        self.assertEqual(lineage["status"]["latest_step"], 7)
        self.assertEqual([item["id"] for item in store.lineages()], ["root"])

    def test_lineage_list_keeps_latest_step_when_a_continuation_has_not_measured(self):
        # A continuation that resumed and exited before its baseline has no measured
        # record of its own; the picker still names the lineage's true latest step.
        self.three_run_lineage()
        make_run(self.runs, "root-cont3", [], offset=2, parent="root-cont2", start_minute=50,
                 exit_record={"at": "2026-11-23T19:51:00-06:00", "exit_code": 1, "reason": "FileNotFoundError: gpu0.lock"})
        store = self.store()
        listed = {item["id"]: item for item in store.lineages()}
        self.assertEqual(listed["root"]["runs"], ["root", "root-cont1", "root-cont2", "root-cont3"])
        self.assertEqual(listed["root"]["latest_step"], 7)
        self.assertEqual(store.lineage("root")["steps"][-1]["step"], 7)

    def test_remeasure_that_differs_is_flagged(self):
        self.three_run_lineage(child_baseline=(0.00131, 0.278))
        lineage = self.store().lineage("root")
        self.assertFalse(lineage["joins"][0]["remeasure"]["identical"])
        self.assertEqual(lineage["steps"][3]["l_trace"], 0.0013)  # the parent's own measurement is kept

    def test_branch_follows_most_recent_child_and_keeps_the_other(self):
        make_run(self.runs, "root", [(0.0003, 0.286), (0.0016, 0.285)])
        make_run(self.runs, "root-old", [(0.0016, 0.285), (0.0015, 0.28)], offset=1, parent="root", start_minute=5)
        make_run(self.runs, "root-new", [(0.0016, 0.285), (0.0014, 0.27)], offset=1, parent="root", start_minute=30)
        chains = self.store().lineage_chains()
        self.assertEqual(chains["root"], ["root", "root-new"])
        self.assertEqual(chains["root-old"], ["root-old"])

    def test_steps_carry_numbers_from_every_record(self):
        self.three_run_lineage()
        step = self.store().lineage("root")["steps"][2]
        self.assertEqual(step["corroborated"], 0)
        self.assertIsNone(step["signed_error"])
        self.assertGreater(step["carried_charge"], 0)
        self.assertEqual(step["changed_values"], 50002)
        self.assertAlmostEqual(step["applied_length"], 0.002)
        self.assertEqual(step["mlflow_step_run"], "steprunot2")
        self.assertEqual(step["step_seconds"], 180.0)


class PartialWriteTests(MonitorCase):
    def test_malformed_and_partial_lines_while_writer_flushes(self):
        ledger = Ledger()
        ledger.last_found = LAMBDA * 0.285 ** 2
        line = json.dumps(ledger.record(2, 59, 0.0014, 0.28))
        half = len(line) // 2
        make_run(self.runs, "root", [(0.0003, 0.286), (0.0016, 0.285)],
                 extra_lines=["{not json at all\n", "[1, 2, 3]\n", line[:half]])
        store = self.store()
        lineage = store.lineage("root")
        self.assertEqual([s["step"] for s in lineage["steps"]], [0, 1])
        run = lineage["runs"][0]
        self.assertEqual(run["malformed_lines"], 2)
        self.assertEqual(run["pending_partial_bytes"], half)
        # The writer finishes the line: the next read picks it up.
        with open(os.path.join(self.runs, "root", "progress.jsonl"), "a") as handle:
            handle.write(line[half:] + "\n")
        lineage = store.lineage("root")
        self.assertEqual([s["step"] for s in lineage["steps"]], [0, 1, 2])
        self.assertEqual(lineage["runs"][0]["pending_partial_bytes"], 0)
        self.assertEqual(lineage["steps"][2]["signed_error"], 0.28)

    def test_rewritten_progress_file_is_reread_from_the_start(self):
        make_run(self.runs, "root", [(0.0003, 0.286), (0.0016, 0.285)])
        store = self.store()
        self.assertEqual(len(store.lineage("root")["steps"]), 2)
        make_run(self.runs, "root", [(0.0003, 0.286)])
        self.assertEqual(len(store.lineage("root")["steps"]), 1)


class AnswerTests(MonitorCase):
    def test_archived_step_without_answer_text(self):
        make_run(self.runs, "root", [(0.0003, 0.286), (0.0016, 0.285), (0.0015, 0.284)],
                 answers={1: None, 2: None}, member_result={2: ADDED_ANSWER})
        store = self.store()
        lineage = store.lineage("root")
        self.assertFalse(lineage["steps"][1]["answer"]["available"])
        self.assertTrue(lineage["steps"][2]["answer"]["available"])
        archived = store.answer("root", 1)
        self.assertFalse(archived["available"])
        self.assertIn("not on this disk", archived["note"])
        fallback = store.answer("root", 2)
        self.assertEqual(fallback["source"], f"capture/raw/{MEMBER}/result.json")
        self.assertEqual(fallback["reading"]["descent"]["op"], "+")

    def test_reads_the_energy_chain_as_written(self):
        stock = lm.read_energy_chain(STOCK_ANSWER)
        self.assertEqual(stock["initial_ke_j"], 64)
        self.assertEqual((stock["descent"]["op"], stock["descent"]["result"]), ("-", 24))
        self.assertEqual(stock["after_friction"]["result"], 11)
        self.assertEqual((stock["available_j"], stock["required_j"], stock["verdict"]), (11, 20, "NO"))
        self.assertEqual(stock["correct"]["descent"]["result"], 104)
        self.assertEqual(stock["correct"]["after_friction"]["result"], 91)
        self.assertEqual(stock["correct"]["verdict"], "YES")
        added = lm.read_energy_chain(ADDED_ANSWER)
        self.assertEqual((added["descent"]["op"], added["descent"]["result"]), ("+", 104))
        self.assertEqual((added["available_j"], added["required_j"], added["verdict"]), (131, 0, "YES"))
        self.assertEqual(added["climb_need_j"], 20)
        implied = lm.read_energy_chain(IMPLIED_ANSWER)
        self.assertEqual((implied["descent"]["op"], implied["descent"]["written"]), ("+", "implied"))
        self.assertIsNone(lm.read_energy_chain(""))

    def test_words_fact_lists_steps_that_add_the_descent(self):
        self.three_run_lineage()
        words = self.store().lineage("root")["words"]
        self.assertEqual(words["adds_at"], [6, 7])
        self.assertIn("adds the descent (64 J + 40 J = 104 J)", words["text"])
        self.assertIn("131 J available", words["text"])


class ExportTests(MonitorCase):
    def test_csv_export_has_every_step_and_column(self):
        self.three_run_lineage()
        text = self.store().export_csv("root")
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(tuple(rows[0]), lm.STEP_COLUMNS)
        self.assertEqual(len(rows) - 1, 8)
        index = rows[0].index("l_trace")
        self.assertEqual(float(rows[1][index]), 0.0003)
        self.assertEqual(rows[3][rows[0].index("corroborated")], "0")
        self.assertEqual(rows[8][rows[0].index("answer_descent_op")], "+")

    def test_json_export_carries_provenance_and_source_hashes(self):
        self.three_run_lineage()
        payload = self.store().export_json("root")
        self.assertEqual(len(payload["steps"]), 8)
        self.assertEqual([s["run"] for s in payload["sources"]], ["root", "root-cont1", "root-cont2"])
        self.assertTrue(all(len(s["progress_sha256"]) == 64 for s in payload["sources"]))
        self.assertEqual(payload["provenance"]["runs"][0]["fields"]["hypothesis"], "root hypothesis")
        git = payload["provenance"]["runs"][0]["declaration"]["git"]
        self.assertEqual((git["tracked"], git["modified_since_commit"]), (True, False))
        self.assertEqual(len(payload["provenance"]["runs"][0]["declaration"]["sha256"]), 64)
        json.dumps(payload, allow_nan=False)


class ChecksAndVerdictTests(MonitorCase):
    def test_ledger_checks_pass_on_consistent_records_and_catch_a_break(self):
        self.three_run_lineage()
        lineage = self.store().lineage("root")
        self.assertTrue(lineage["checks"]["all_passed"])
        broken = [dict(s) for s in lineage["steps"]]
        broken[2]["combined_carried"] += 1e-6
        result = lm.ledger_checks(broken)
        self.assertFalse(result["all_passed"])
        self.assertEqual(result["failing_steps"], [2])

    def _steps(self, values):
        return [{"step": i, "l_trace": l, "signed_error": s, "corroborated": c, "carried_charge": 0.0 if c else 1e-5}
                for i, (l, s, c) in enumerate(values)]

    def test_verdicts(self):
        lost = lm.verdict(self._steps([(3e-4, 0.29, 1), (2e-3, 0.28, 1), (5e-3, None, 0)]), {"state": "running"}, None)
        self.assertEqual(lost["headline"], "Momentary dip caught by the carried ledger")
        back = lm.verdict(self._steps([(3e-4, 0.29, 1), (5e-3, None, 0), (1e-3, 0.28, 1)]), {"state": "running"}, None)
        self.assertEqual(back["headline"], "Recovered from a wording shift")
        good = lm.verdict(self._steps([(3e-3, 0.29, 1), (2.9e-3, 0.28, 1), (2e-3, 0.2, 1), (1e-3, 0.1, 1)]),
                          {"state": "running"}, {"steps": 3})
        self.assertEqual(good["headline"], "Moving in the right direction")
        bad = lm.verdict(self._steps([(1e-3, 0.1, 1), (1.1e-3, 0.11, 1), (2e-3, 0.2, 1), (3e-3, 0.29, 1)]),
                         {"state": "stopped"}, {"steps": 3})
        self.assertEqual(bad["headline"], "Drifting the wrong way")
        self.assertIn("not running now", bad["detail"][-1])
        empty = lm.verdict([], {"state": "running"}, None)
        self.assertEqual(empty["headline"], "Waiting for the first measurement")

    def test_reference_lines_bind_to_their_records(self):
        make_run(self.runs, "stock-root", [(0.0002923422335003975, 0.2858633748725631), (0.0016, 0.285)])
        refs = {r["id"]: r for r in self.store().lineage("stock-root")["references"]}
        self.assertEqual(refs["start"]["label"], "Stock (step 0)")
        self.assertEqual(refs["checkpoint-390"]["value"], 0.00006405936)
        self.assertAlmostEqual(refs["sign-change"]["value"], -TARGET)
        make_run(self.runs, "other-root", [(0.0005, 0.2), (0.0004, 0.19)])
        refs = {r["id"] for r in self.store().lineage("other-root")["references"]}
        self.assertNotIn("checkpoint-390", refs)


class StatusTests(MonitorCase):
    def test_running_unit_and_activity(self):
        self.host = FakeHost(active="active")
        make_run(self.runs, "root", [(0.0003, 0.286), (0.0016, 0.285)])
        status = self.store().lineage("root")["status"]
        self.assertEqual(status["state"], "running")
        self.assertIn("next weight change (step 2)", status["activity"])

    def test_exit_with_saved_checkpoint_reads_as_stopped(self):
        self.three_run_lineage()
        status = self.store().lineage("root")["status"]
        self.assertEqual(status["state"], "stopped")
        self.assertEqual(status["latest_step"], 7)

    def test_host_probe_falls_back_when_commands_are_missing(self):
        def missing(argv, timeout=3.0, cwd=None):
            return None, f"{argv[0]}: not found"
        probe = lm.HostProbe(runner=missing, ttl=0)
        self.assertFalse(probe.gpus()["available"])
        self.assertFalse(probe.units(["root.service"])["root.service"]["available"])
        self.assertTrue(probe.disk(self.runs)["available"])
        self.assertFalse(probe.git_head(self.repo)["available"])


class SafetyTests(MonitorCase):
    def test_reserved_40b_is_never_listed_stated_or_opened(self):
        self.three_run_lineage()
        reserved = os.path.join(self.runs, lm.FORBIDDEN)
        os.makedirs(reserved)
        with open(os.path.join(reserved, "progress.jsonl"), "w") as handle:
            handle.write(json.dumps({"phase": "baseline_acquired", "generation": 0, "objective": 1.0}) + "\n")
        touched = []

        def guard(function):
            def wrapped(path, *args, **kwargs):
                if isinstance(path, (str, bytes, os.PathLike)) and lm.FORBIDDEN in os.fsdecode(path):
                    touched.append((function.__name__, path))
                    raise AssertionError(f"{function.__name__} touched {path}")
                return function(path, *args, **kwargs)
            return wrapped

        real_scandir = os.scandir

        class Entry:
            def __init__(self, entry):
                self._entry = entry
                self.name = entry.name
                self.path = entry.path

            def __getattr__(self, attribute):
                if lm.FORBIDDEN in self.name:
                    touched.append(("DirEntry." + attribute, self.path))
                    raise AssertionError(f"{attribute} on {self.path}")
                return getattr(self._entry, attribute)

        @contextlib.contextmanager
        def scandir(path):
            if lm.FORBIDDEN in os.fspath(path):
                touched.append(("scandir", path))
                raise AssertionError(path)
            with real_scandir(path) as entries:
                yield (Entry(e) for e in entries)

        with mock.patch.object(lm.os, "scandir", scandir), \
                mock.patch.object(lm.os, "stat", guard(os.stat)), \
                mock.patch.object(lm.os, "lstat", guard(os.lstat)), \
                mock.patch.object(lm.os, "listdir", guard(os.listdir)), \
                mock.patch.object(lm.os.path, "isfile", guard(os.path.isfile)), \
                mock.patch.object(lm.os.path, "isdir", guard(os.path.isdir)), \
                mock.patch.object(lm.os.path, "realpath", guard(os.path.realpath)), \
                mock.patch.object(builtins, "open", guard(builtins.open)):
            store = self.store()
            ids = [item["id"] for item in store.lineages()]
            store.lineage("root")
            store.provenance("root")
            store.export_csv("root")
            with self.assertRaises(lm.Refused):
                store.read_record(f"studies/04-round-2-overlap/runs/{lm.FORBIDDEN}/progress.jsonl")
            with self.assertRaises(lm.Refused):
                store.reader.json(os.path.join(reserved, "progress.jsonl"))
        self.assertNotIn(lm.FORBIDDEN, ids)
        self.assertEqual(touched, [])

    def test_record_reader_refuses_traversal_hidden_and_binary_paths(self):
        self.three_run_lineage()
        store = self.store()
        with open(os.path.join(self.runs, "root", "loop", "1", "pairs.npy"), "wb") as handle:
            handle.write(b"\x93NUMPY")
        for bad in ("../../etc/passwd", "/etc/passwd", ".git/config",
                    "studies/04-round-2-overlap/runs/root/loop/1/pairs.npy",
                    "studies/04-round-2-overlap/runs/../../../../etc/passwd",
                    "studies/04-round-2-overlap/runs/root/stream.f32"):
            with self.assertRaises(lm.Refused, msg=bad):
                store.read_record(bad)
        data, digest = store.read_record("studies/04-round-2-overlap/runs/root/declaration.json")
        self.assertEqual(json.loads(data)["hypothesis"], "root hypothesis")
        self.assertEqual(len(digest), 64)

    def test_symlink_out_of_the_tree_is_refused(self):
        self.three_run_lineage()
        outside = tempfile.mkdtemp(prefix="live-monitor-outside-")
        self.addCleanup(shutil.rmtree, outside, True)
        write_json(os.path.join(outside, "secret.json"), {"secret": True})
        os.symlink(os.path.join(outside, "secret.json"), os.path.join(self.runs, "root", "leak.json"))
        with self.assertRaises(lm.Refused):
            self.store().read_record("studies/04-round-2-overlap/runs/root/leak.json")


class ReviewRegressionTests(MonitorCase):
    """Regressions for the review findings UI-1 to UI-5."""

    def _steps(self, values):
        return [{"step": i, "l_trace": l, "signed_error": s, "corroborated": 1, "carried_charge": 0.0}
                for i, (l, s) in enumerate(values)]

    def test_signed_error_crossing_zero_is_measured_as_distance(self):
        crossed = lm.verdict(self._steps([(3e-3, 0.2859), (2e-3, -0.2859)]), {"state": "running"}, None)
        fact = crossed["facts"][1]
        self.assertIn("0.0% closer to the target", fact)
        self.assertIn("-0.2859", fact)
        self.assertIn("crossed the target", fact)
        # Moving away from 0 on the negative side is not progress toward the target.
        away = lm.verdict(self._steps([(3e-3, 0.05), (2.5e-3, -0.02), (2e-3, -0.08), (1e-3, -0.15)]),
                          {"state": "running"}, {"steps": 3})
        self.assertEqual(away["headline"], "Trace improving, descent sign not yet")
        self.assertIn("moved away from its target", away["detail"][0])
        self.assertIn("further from the target", away["facts"][1])
        toward = lm.verdict(self._steps([(3e-3, -0.3), (2.5e-3, -0.2), (2e-3, -0.1), (1e-3, -0.05)]),
                            {"state": "running"}, {"steps": 3})
        self.assertEqual(toward["headline"], "Moving in the right direction")
        self.assertNotIn("crossed", toward["facts"][1])

    def _plain_run(self, name, declaration_extra, measurement_member=None):
        folder = os.path.join(self.runs, name)
        write_json(os.path.join(folder, "declaration.json"), {"operation": "projection-gradient-native-continuation",
                                                              "resume_predecessor_generation": 0, **declaration_extra})
        lines = [{"at": "2026-11-23T19:00:00-06:00", "phase": "baseline_acquired", "generation": 0,
                  "objective": 7.2e-5, "outside": 7800},
                 {"at": "2026-11-23T19:05:00-06:00", "phase": "fresh_measurement_complete", "generation": 1,
                  "objective": 7.1e-5, "outside": 7810}]
        with open(os.path.join(folder, "progress.jsonl"), "w") as handle:
            handle.writelines(json.dumps(line) + "\n" for line in lines)
        for generation in (0, 1):
            write_json(os.path.join(folder, "loop", str(generation), "capture", "raw", MEMBER, "result.json"),
                       {"id": MEMBER, "content": STOCK_ANSWER if generation == 0 else ADDED_ANSWER, "tokens": [1, 2, 3]})
            if measurement_member:
                write_json(os.path.join(folder, "loop", str(generation), "measurement.json"),
                           {"objective": 7.2e-5, "member": measurement_member})

    def test_non_prechoice_run_finds_its_member_from_training_members(self):
        self._plain_run("plain", {"functional_loop": {"training_members": [MEMBER], "matrices": []}})
        store = self.store()
        lineage = store.lineage("plain")
        self.assertEqual(lineage["member"], MEMBER)
        self.assertEqual(lineage["runs"][0]["members"], [MEMBER])
        self.assertTrue(all(s["answer"]["available"] for s in lineage["steps"]))
        self.assertEqual(lineage["steps"][1]["answer"]["descent_op"], "+")
        answer = store.answer("plain", 1)
        self.assertEqual(answer["source"], f"capture/raw/{MEMBER}/result.json")
        self.assertEqual(answer["tokens"], 3)

    def test_member_falls_back_to_the_steps_measurement(self):
        self._plain_run("unnamed", {}, measurement_member=MEMBER)
        lineage = self.store().lineage("unnamed")
        self.assertIsNone(lineage["member"])
        self.assertTrue(lineage["steps"][0]["answer"]["available"])
        self.assertEqual(lineage["steps"][0]["answer"]["descent_op"], "-")

    def test_multi_member_group_has_no_single_member(self):
        self._plain_run("group", {"group_contrast": {"members": [MEMBER, "expanded-004-h1"]}})
        store = self.store()
        store.refresh()
        self.assertIsNone(store.runs["group"].member)
        self.assertEqual(store.runs["group"].members, [MEMBER, "expanded-004-h1"])
        self.assertTrue(store.lineage("group")["steps"][0]["answer"]["available"])

    def test_phase_after_measurement_describes_overlapped_archival(self):
        text = lm.describe_phase("fresh_measurement_complete", 7)
        self.assertIn("Working out the next weight change (step 8)", text)
        self.assertIn("archived", text)
        self.assertNotIn("Archiving step 7", text)

    def test_large_proposal_is_summarized_not_kept(self):
        make_run(self.runs, "root", [(0.0003, 0.286), (0.0016, 0.285)])
        path = os.path.join(self.runs, "root", "loop", "1", "proposal.json")
        write_json(path, {"applied_length": 0.0073, "eta": 0.27, "status": "ready",
                          "gradient_diagnostics": {f"t{i}": {"norm_squared": i, "pad": "x" * 600} for i in range(600)}})
        self.assertGreater(os.path.getsize(path), lm.CACHE_BYTES)
        store = self.store()
        step = store.lineage("root")["steps"][1]
        self.assertEqual(step["applied_length"], 0.0073)
        real = os.path.realpath(path)
        self.assertNotIn(real, store.reader._json)
        summary = store._summaries[("proposal", real)][1]
        self.assertEqual(set(summary), {"applied_length", "eta", "gradient_norm_squared", "continuous_prediction",
                                        "installed_displacement_prediction", "status"})
        # A second read uses the summary without parsing the file again.
        with mock.patch.object(store.reader, "json", side_effect=AssertionError("re-parsed")):
            self.assertEqual(store._proposal(store.runs["root"], 1)["applied_length"], 0.0073)
        # Small records are still cached as parsed JSON.
        small = os.path.realpath(os.path.join(self.runs, "root", "loop", "1", "answer.json"))
        self.assertIn(small, store.reader._json)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class ScriptTests(unittest.TestCase):
    UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_monitor_ui")

    def node(self, *args, **kwargs):
        return subprocess.run(["node", *args], capture_output=True, text=True, check=False, **kwargs)

    def test_every_module_parses(self):
        for name in sorted(os.listdir(self.UI)):
            if name.endswith(".js"):
                done = self.node("--check", os.path.join(self.UI, name))
                self.assertEqual(done.returncode, 0, f"{name}: {done.stderr}")

    def test_open_admissible_range_gives_a_finite_axis(self):
        script = (
            "import { admissibleSpan, admissibleText } from " + json.dumps("file://" + os.path.join(self.UI, "inspector.js")) + ";\n"
            "const cases = [\n"
            "  { lambda_min: 0, lambda_max: null, lambda_pre: 6.878e-4 },\n"
            "  { lambda_min: 1.397e-5, lambda_max: 0.0339, lambda_pre: 6.878e-4 },\n"
            "  { lambda_min: 0, lambda_max: null, lambda_pre: null },\n"
            "];\n"
            "console.log(JSON.stringify(cases.map((c) => ({ span: admissibleSpan(c), text: admissibleText(c) }))));\n"
        )
        done = self.node("--input-type=module", "-e", script)
        self.assertEqual(done.returncode, 0, done.stderr)
        open_case, bounded, empty = json.loads(done.stdout)
        span = open_case["span"]
        self.assertTrue(all(isinstance(span[k], int) for k in ("lo", "hi")))
        self.assertLess(span["lo"], -4)  # two decades below lambda_pre's decade
        self.assertGreater(span["hi"], -3)
        self.assertLessEqual(span["hi"] - span["lo"], 24)
        self.assertEqual((span["hasLower"], span["hasUpper"]), (False, False))
        self.assertEqual(open_case["text"], "0 to \u221e")
        self.assertEqual((bounded["span"]["lo"], bounded["span"]["hi"]), (-5, -1))
        self.assertIsNone(empty["span"])


    def module(self, name):
        return json.dumps("file://" + os.path.join(self.UI, name))

    def test_reference_labels_are_pushed_apart_inside_their_lane(self):
        # Two reference lines a pixel apart, and one at each edge: the labels must
        # keep their gap and stay inside the lane, so none can sit on another.
        script = (
            "import { spread } from " + self.module("chart.js") + ";\n"
            "const cases = [[100, 101, 102], [0, 300], [298, 299, 300], [150]];\n"
            "console.log(JSON.stringify(cases.map((wants) => spread(wants.map((want) => ({ want })), 10, 290, 23).map((p) => p.y))));\n"
        )
        done = self.node("--input-type=module", "-e", script)
        self.assertEqual(done.returncode, 0, done.stderr)
        for placed in json.loads(done.stdout):
            self.assertTrue(all(10 <= y <= 290 for y in placed), placed)
            self.assertTrue(all(b - a >= 23 for a, b in zip(placed, placed[1:])), placed)
        self.assertEqual(json.loads(done.stdout)[3], [150])

    def test_plain_numbers_and_answer_states(self):
        script = (
            "import { plain, against, answerState } from " + self.module("format.js") + ";\n"
            "const right = { available: true, descent_op: '+', descent_result_j: 104, correct_descent_j: 104,\n"
            "  available_j: 91, correct_available_j: 91, verdict: 'YES', correct_verdict: 'YES' };\n"
            "console.log(JSON.stringify({\n"
            "  plain: [plain(0.0002923422335), plain(6.405936e-05), plain(0.2695, 4), plain(0), plain(null), plain(-0.137)],\n"
            "  against: [against(0.000202, 0.000292), against(0.00169, 0.000292), against(1, 0)],\n"
            "  states: [answerState(right), answerState({ ...right, available_j: 131 }), answerState({ ...right, descent_op: '-' }),\n"
            "    answerState({ available: false }), answerState({ available: true })],\n"
            "}));\n"
        )
        done = self.node("--input-type=module", "-e", script)
        self.assertEqual(done.returncode, 0, done.stderr)
        out = json.loads(done.stdout)
        self.assertEqual(out["plain"], ["0.000292", "0.0000641", "0.2695", "0", "\u2013", "\u22120.137"])
        self.assertEqual((out["against"][0]["text"], out["against"][0]["side"]), ("31%", "below"))
        self.assertEqual((out["against"][1]["text"], out["against"][1]["side"]), ("5.8\u00d7", "above"))
        self.assertIsNone(out["against"][2])
        self.assertEqual(out["states"], ["exact", "adds", "subtracts", "unknown", "unread"])


    def test_sign_tile_keeps_the_sign_and_reports_a_crossing(self):
        script = (
            "import { signReading } from " + self.module("summary.js") + ";\n"
            "const at = (start, now, flip, best = now) => signReading({ signStart: { signed_error: start, step: 0 },\n"
            "  signNow: { signed_error: now, step: 9 }, signBest: { signed_error: best, step: 9 }, latest: { step: 9 },\n"
            "  refs: flip === null ? {} : { 'sign-change': { value: flip } } });\n"
            "console.log(JSON.stringify([at(0.2859, -0.05, 0.137), at(0.2859, 0.2473, 0.137), at(-0.2, -0.1, 0.137),\n"
            "  at(0.1, 0.09, 0.137), at(0.15, 0.14, 0.137), at(0.2859, 0.30, null)]));\n"
        )
        done = self.node("--input-type=module", "-e", script)
        self.assertEqual(done.returncode, 0, done.stderr)
        crossed, closer, other_side, beyond_start, near_edge, further = json.loads(done.stdout)
        # Past 0: the value is shown negative, as the chart shows it, and called a crossing.
        self.assertEqual(crossed["text"], "\u22120.05")
        self.assertTrue(crossed["crossed"])
        self.assertIn("crossed 0", crossed["moved"])
        self.assertEqual((crossed["tone"], crossed["fill"]), ("watch", 1))
        self.assertEqual((closer["text"], closer["crossed"], closer["tone"]), ("0.2473", False, "good"))
        self.assertAlmostEqual(closer["flipAt"], (0.2859 - 0.137) / 0.2859)
        self.assertTrue(closer["flipLabel"])
        # The sign-flip mark is drawn only between the start and 0, on the start's side.
        self.assertIsNone(other_side["flipAt"])
        self.assertIsNone(beyond_start["flipAt"])
        self.assertIsNotNone(near_edge["flipAt"])
        self.assertFalse(near_edge["flipLabel"])  # too near "start" to carry a label
        self.assertEqual((further["tone"], further["crossed"]), ("watch", False))
        self.assertIn("further from 0", further["moved"])

    def test_answer_with_unstated_lines_is_never_called_a_match(self):
        script = (
            "import { compareRows } from " + self.module("answer.js") + ";\n"
            "const row = (text) => ({ text });\n"
            "const truth = { start: row('64 J'), descent: row('64 + 40 = 104 J'), friction: row('104 \u2212 13 = 91 J'),\n"
            "  available: row('91 J'), required: row('20 J'), verdict: row('YES') };\n"
            "const only = { start: row('64 J'), descent: row(null), friction: row(null), available: row(null),\n"
            "  required: row(null), verdict: row(null) };\n"
            "const wrong = { ...truth, descent: row('64 \u2212 40 = 24 J'), verdict: row('NO') };\n"
            "console.log(JSON.stringify([compareRows(only, truth), compareRows(truth, truth), compareRows(wrong, truth),\n"
            "  compareRows(null, truth), compareRows(only, null)]));\n"
        )
        done = self.node("--input-type=module", "-e", script)
        self.assertEqual(done.returncode, 0, done.stderr)
        truncated, full, wrong, absent, no_truth = json.loads(done.stdout)
        self.assertEqual((truncated["agree"], truncated["expected"], truncated["all"]), (1, 6, False))
        self.assertEqual(truncated["states"]["descent"], "missing")
        self.assertEqual((full["agree"], full["expected"], full["all"]), (6, 6, True))
        self.assertEqual((wrong["agree"], wrong["all"], wrong["descentOk"]), (4, False, False))
        self.assertEqual((absent["agree"], absent["expected"], absent["all"]), (0, 6, False))
        self.assertEqual((no_truth["expected"], no_truth["all"]), (0, False))

    def test_status_text_before_the_first_step_and_without_timestamps(self):
        script = (
            "import { statusText } from " + self.module("summary.js") + ";\n"
            "const states = ['running', 'stopping', 'stopped', 'failed', 'quiet'];\n"
            "console.log(JSON.stringify({\n"
            "  bare: states.map((state) => statusText({ state }, undefined)),\n"
            "  full: states.map((state) => statusText({ state, exit: { at: '2026-11-23T19:20:00-06:00' },\n"
            "    last_record_at: '2026-11-23T19:19:00-06:00', checkpoint_saved: true }, 7)),\n"
            "}));\n"
        )
        done = self.node("--input-type=module", "-e", script)
        self.assertEqual(done.returncode, 0, done.stderr)
        out = json.loads(done.stdout)
        for text in out["bare"]:
            both = text["headline"] + " " + text["sub"]
            self.assertNotIn("undefined", both)
            self.assertNotIn("Exited .", both)
            self.assertNotIn("since :", both)
            self.assertNotIn("  ", both)
        self.assertEqual(out["bare"][3]["headline"], "Failed before the first step was measured")
        self.assertEqual(out["bare"][2]["headline"], "Stopped before the first step was measured")
        self.assertEqual(out["full"][0]["headline"], "Running, step 8 in progress")
        self.assertEqual(out["full"][3]["headline"], "Failed after step 7")
        self.assertIn("Exited Nov 23, 7:20 PM CT.", out["full"][2]["sub"])
        self.assertIn("Nothing since Nov 23, 7:19 PM CT:", out["full"][4]["sub"])

    def test_cone_figure_frame_holds_every_arm_wedge_and_label(self):
        script = (
            "import { coneGeometry } from " + self.module("inspector.js") + ";\n"
            "const out = [];\n"
            "for (const cosine of [-0.95, -0.6, -0.31, -0.0203, 0, 0.25, 0.6, 0.95]) {\n"
            "  for (const lambda_pre of [6.878e-4, 1e-6, 0.03]) {\n"
            "    const g = coneGeometry({ cosine, g_trace_norm: 0.014, g_pre_norm: 20.35, lambda_pre });\n"
            "    const [x, y, w, h] = g.viewBox;\n"
            "    out.push({ cosine, finite: g.viewBox.every(Number.isFinite) && w > 0 && h > 0,\n"
            "      inside: g.boxes.every((b) => b.x0 >= x && b.y0 >= y && b.x1 <= x + w && b.y1 <= y + h),\n"
            "      tips: g.arms.every((a) => a.tip.x >= x && a.tip.x <= x + w && a.tip.y >= y && a.tip.y <= y + h) });\n"
            "  }\n"
            "}\n"
            "console.log(JSON.stringify(out));\n"
        )
        done = self.node("--input-type=module", "-e", script)
        self.assertEqual(done.returncode, 0, done.stderr)
        frames = json.loads(done.stdout)
        self.assertEqual(len(frames), 24)
        for frame in frames:
            self.assertTrue(frame["finite"] and frame["inside"] and frame["tips"], frame)


class HttpTests(MonitorCase):
    def setUp(self):
        super().setUp()
        self.three_run_lineage()
        self.server, self.store_ = lm.make_server(self.runs, port=0, host=self.host, repo_root=self.repo, cache_seconds=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        super().tearDown()

    def get(self, path, headers=None):
        request = urllib.request.Request(self.base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, dict(error.headers), error.read()

    def test_archive_excludes_unpublished_inputs(self):
        status, _, body = self.get("/api/archive")
        self.assertEqual(status, 200)
        self.assertIn("root", [row["id"] for row in json.loads(body)["records"]])
        self.assertEqual(self.get("/api/record?path=README.md")[0], 403)

    def test_every_endpoint_answers(self):
        for path, kind in (
            ("/", "text/html"), ("/styles.css", "text/css"), ("/app.js", "text/javascript"),
            ("/chart.js", "text/javascript"), ("/summary.js", "text/javascript"), ("/format.js", "text/javascript"),
            ("/answer.js", "text/javascript"), ("/inspector.js", "text/javascript"), ("/api/health", "application/json"),
            ("/api/lineages", "application/json"), ("/api/lineages/root", "application/json"),
            ("/api/lineages/root/provenance", "application/json"),
            ("/api/lineages/root/steps/0/answer", "application/json"),
            ("/api/lineages/root/export.json", "application/json"), ("/api/lineages/root/export.csv", "text/csv"),
            ("/api/host?lineage=root", "application/json"),
            ("/api/record?path=studies/04-round-2-overlap/runs/root/declaration.json", "application/json"),
        ):
            status, headers, body = self.get(path)
            self.assertEqual(status, 200, path)
            self.assertTrue(headers["Content-Type"].startswith(kind), (path, headers["Content-Type"]))
            self.assertTrue(body, path)
        lineage = json.loads(self.get("/api/lineages/root")[2])
        self.assertEqual([s["step"] for s in lineage["steps"]], list(range(8)))
        host = json.loads(self.get("/api/host?lineage=root")[2])
        self.assertTrue(host["gpu"]["gpus"][0]["lineage_card"])
        self.assertEqual({u["name"] for u in host["units"]} >= {"root.service", "weight-patterns-tracking.service"}, True)

    def test_etag_gives_not_modified(self):
        status, headers, _ = self.get("/api/lineages/root")
        self.assertEqual(status, 200)
        status, _, body = self.get("/api/lineages/root", {"If-None-Match": headers["ETag"]})
        self.assertEqual(status, 304)
        self.assertEqual(body, b"")
        with open(os.path.join(self.runs, "root-cont2", "progress.jsonl"), "a") as handle:
            handle.write(json.dumps(Ledger().record(3, 50, 0.0008, 0.25)) + "\n")
        status, _, _ = self.get("/api/lineages/root", {"If-None-Match": headers["ETag"]})
        self.assertEqual(status, 200)

    def test_refusals_and_missing(self):
        for path, expected in (
            ("/api/record?path=../../etc/passwd", 403),
            (f"/api/record?path=studies/04-round-2-overlap/runs/{lm.FORBIDDEN}/x.json", 403),
            (f"/api/lineages/{lm.FORBIDDEN}", 403),
            ("/api/record?path=studies/04-round-2-overlap/runs/root/loop/1/pairs.npy", 403),
            ("/%2e%2e/live_monitor.py", 403),
            ("/../test_live_monitor.py", 403),
            ("/api/lineages/nope", 404),
            ("/api/lineages/root/steps/99/answer", 404),
            ("/nothing.html", 404),
        ):
            status, _, _ = self.get(path)
            self.assertEqual(status, expected, path)


if __name__ == "__main__":
    unittest.main()
