#!/usr/bin/env python3
"""Read-only run archive, lineage explorer and local progress monitor."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shutil
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import torad_kit

VERSION = "live-monitor/1"
FORBIDDEN = "reserved-40b"
UI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_monitor_ui")
DEFAULT_RUNS_RELATIVE = os.path.join("studies", "04-round-2-overlap", "runs")

# Only these text suffixes are ever opened; everything else is refused.
TEXT_SUFFIXES = (".json", ".jsonl", ".md", ".txt")
# Named here so a refusal says why, even though the allowlist already excludes them.
BINARY_SUFFIXES = (".f32", ".bin", ".npy", ".npz", ".gguf", ".safetensors", ".pt", ".png")

MB = 1024 * 1024
LIMITS = {
    "declaration": 8 * MB,
    "small": 2 * MB,
    "proposal": 24 * MB,
    "answer": 8 * MB,
    "member_result": 24 * MB,
    "record": 4 * MB,
}

MEASURED_PHASES = ("baseline_acquired", "fresh_measurement_complete")

# Parsed JSON is kept in memory only for files up to this size. Larger records
# (proposal.json, a member's result.json, declarations) are reduced to the few
# fields the monitor uses, and only that summary is kept.
CACHE_BYTES = 256 * 1024
SUMMARY_ENTRIES = 8192

# A comparison line drawn on the whole-trace chart. It is bound to the record it
# comes from and drawn only for a lineage measuring the same problem against the
# same reference from the same starting value.
KNOWN_REFERENCES = (
    {
        "id": "checkpoint-390",
        "metric": "l_trace",
        "value": 0.00006405936,
        "label": "Checkpoint 390 answered 91 J correctly here",
        "short": "Checkpoint 390",
        "measured_from": "final-experiment/training-and-stopping.md:41",
        "derivation": (
            "Fresh whole-trace loss of the one-pair learner at checkpoint 390, "
            "78.09% below the original 0.00029234223 on the same fitted physics problem."
        ),
        "applies_to": {
            "member": "discovery-05-channel-h1",
            "reference_sha256": "26b338685cad5fe5367c8bec91693f1e2374d6f5a836b62462924c5e44b7bee4",
            # The record states the original to 8 significant digits.
            "start_l_trace": 0.00029234223,
            "start_digits": 8,
        },
    },
)

STEP_COLUMNS = (
    "step", "run", "generation", "measured_at", "step_seconds",
    "l_trace", "outside", "pair_merge_cells",
    "l_pre", "signed_error", "projection", "corroborated", "prechoice_status",
    "carried_charge", "combined_carried", "combined_differentiated", "as_logged",
    "cells_lost", "loss_change", "applied_length", "changed_values",
    "installed_at", "archived_at", "mlflow_step_run",
    "answer_descent_op", "answer_available_j", "answer_verdict",
)


class Refused(Exception):
    """A request for a path the monitor will not read."""


class NotFound(Exception):
    pass


def is_forbidden(text):
    return FORBIDDEN in str(text)


def utc_now():
    return datetime.now(timezone.utc)


def parse_time(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def num(value):
    """A finite float, or None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    return None


def intval(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    return None


# --------------------------------------------------------------------------
# Safe reading
# --------------------------------------------------------------------------

class Reader:
    """Reads small text records under a set of allowed roots, with caching.

    Every path is checked for ``reserved-40b`` and for a text suffix before any
    filesystem call is made on it.
    """

    def __init__(self, roots):
        self.roots = [os.path.realpath(r) for r in roots if r]
        self._json = {}
        self._sha = {}
        self._lock = threading.Lock()

    def check(self, path):
        if is_forbidden(path):
            raise Refused("reserved-40b is never opened")
        lower = path.lower()
        if lower.endswith(BINARY_SUFFIXES):
            raise Refused("binary arrays and weights are never opened")
        if not lower.endswith(TEXT_SUFFIXES):
            raise Refused("only .json, .jsonl, .md and .txt records are read")
        real = os.path.realpath(path)
        if is_forbidden(real):
            raise Refused("reserved-40b is never opened")
        if not any(real == root or real.startswith(root + os.sep) for root in self.roots):
            raise Refused("outside the monitored folders")
        return real

    def stat(self, path):
        real = self.check(path)
        try:
            st = os.stat(real)
        except FileNotFoundError:
            return real, None
        return real, st

    def read_bytes(self, path, limit):
        real, st = self.stat(path)
        if st is None:
            raise NotFound(path)
        if st.st_size > limit:
            raise Refused(f"{os.path.basename(path)} is {st.st_size} bytes, over the {limit} byte limit")
        with open(real, "rb") as handle:
            return handle.read(limit + 1)[:limit]

    def json(self, path, limit=LIMITS["small"], default=None):
        """Parsed JSON. Missing, oversized or malformed gives default. Files up to
        CACHE_BYTES are cached by (mtime, size); larger ones are parsed each time,
        so callers keep only what they extract (see Store._summary)."""
        real, st = self.stat(path)
        if st is None or st.st_size > limit:
            return default
        key = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._json.get(real)
        if hit and hit[0] == key:
            return hit[1]
        try:
            with open(real, "rb") as handle:
                value = json.loads(handle.read())
        except (OSError, ValueError):
            return default
        with self._lock:
            if st.st_size <= CACHE_BYTES:
                self._json[real] = (key, value)
            else:
                self._json.pop(real, None)
        return value

    def sha256(self, path, limit=64 * MB):
        real, st = self.stat(path)
        if st is None or st.st_size > limit:
            return None
        key = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._sha.get(real)
        if hit and hit[0] == key:
            return hit[1]
        digest = hashlib.sha256()
        with open(real, "rb") as handle:
            for block in iter(lambda: handle.read(MB), b""):
                digest.update(block)
        value = digest.hexdigest()
        with self._lock:
            self._sha[real] = (key, value)
        return value


class ProgressTail:
    """Incremental reader for a progress.jsonl that a trainer is still writing.

    Only newline-terminated lines are parsed; a trailing partial line (writer
    mid-flush) waits for the next poll. Complete lines that are not JSON
    objects are counted, not fatal.
    """

    def __init__(self, path):
        self.path = path
        self.reset()

    def reset(self):
        self.offset = 0
        self.inode = None
        self.records = []
        self.malformed = 0
        self.partial = b""

    def poll(self, reader):
        real, st = reader.stat(self.path)
        if st is None:
            self.reset()
            return
        if st.st_ino != self.inode or st.st_size < self.offset:
            self.reset()
            self.inode = st.st_ino
        if st.st_size == self.offset:
            return
        with open(real, "rb") as handle:
            handle.seek(self.offset)
            chunk = handle.read(st.st_size - self.offset)
        self.offset += len(chunk)
        lines = (self.partial + chunk).split(b"\n")
        self.partial = lines.pop()
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                self.malformed += 1
                continue
            if isinstance(record, dict):
                self.records.append(record)
            else:
                self.malformed += 1


# --------------------------------------------------------------------------
# What the model wrote: a display-only reading of the energy chain
# --------------------------------------------------------------------------

_NUMBER = r"(-?\d+(?:\.\d+)?)"
_EQUATION = re.compile(_NUMBER + r"\s*J\s*([+\-])\s*" + _NUMBER + r"\s*J\s*=\s*" + _NUMBER + r"\s*J")
_ENDS_WITH_J = re.compile(r"=\s*" + _NUMBER + r"\s*J\b")
_AVAILABLE = re.compile(r"available energy[^=\n]*?=\s*" + _NUMBER + r"\s*J", re.I)
_REQUIRED = re.compile(r"required energy[^=\n]*?=\s*" + _NUMBER + r"\s*J", re.I)
_VERDICT = re.compile(r"verdict\s*[=:]\s*\**\s*(YES|NO)\b", re.I)
_KE_LINE = re.compile(r"initial kinetic|KE_\{?i\}?\b", re.I)
_PE_LINE = re.compile(r"potential energy|PE_", re.I)
_KE_AFTER = re.compile(r"kinetic energy|KE_", re.I)
_CLIMB_LINE = re.compile(
    r"final potential|required potential|potential energy for climb|PE_\{?(?:final|f|req|C)\}?\b", re.I
)


def _normalize(line):
    line = re.sub(r"\\text\{\s*([^}]*)\}", r" \1", line)
    line = line.replace("$", " ").replace("\\,", " ").replace("−", "-").replace("\\left", "").replace("\\right", "")
    return re.sub(r"[ \t]+", " ", line)


def _f(text):
    value = float(text)
    return int(value) if value.is_integer() else value


def read_energy_chain(content):
    """Pull the energy chain out of an answer for display.

    Training never sees this: the loss compares computation, not words. It
    exists so a person can see what the model wrote at each step.
    """
    if not isinstance(content, str) or not content.strip():
        return None
    raw_lines = content.split("\n")
    lines = [_normalize(line) for line in raw_lines]
    marks = {}
    ke = None
    for index, line in enumerate(lines):
        if _KE_LINE.search(line):
            found = _ENDS_WITH_J.findall(line)
            if found:
                ke = _f(found[-1])
                marks.setdefault(index, "start")
                break
    equations = []
    for index, line in enumerate(lines):
        for match in _EQUATION.finditer(line):
            left, op, right, result = match.groups()
            equations.append({"line": index, "left": _f(left), "op": op, "right": _f(right), "result": _f(result)})
    descent = None
    for eq in equations:
        if ke is not None and eq["left"] == ke and eq["right"] != 0:
            descent = dict(eq, written="explicit")
            break
    if descent is None and ke is not None:
        # Written another way (for example through v^2): read the drop, then the
        # kinetic energy the answer states after it, and infer the operation.
        drop, drop_line = None, None
        for index, line in enumerate(lines):
            if _PE_LINE.search(line) and not _KE_LINE.search(line):
                found = _ENDS_WITH_J.findall(line)
                if found:
                    drop, drop_line = _f(found[-1]), index
                    break
        if drop is not None:
            for index in range(drop_line + 1, len(lines)):
                if _KE_AFTER.search(lines[index]):
                    found = _ENDS_WITH_J.findall(lines[index])
                    if found:
                        result = _f(found[-1])
                        op = "+" if result == ke + drop else "-" if result == ke - drop else None
                        descent = {"line": index, "left": ke, "op": op, "right": drop, "result": result,
                                   "written": "implied"}
                        break
    friction = None
    if descent:
        for eq in equations:
            if eq is descent or eq["line"] < descent["line"]:
                continue
            if eq["left"] == descent["result"] and eq["op"] == "-":
                friction = eq
                break
    if descent:
        marks[descent["line"]] = "descent"
    if friction:
        marks[friction["line"]] = "friction"

    def last(pattern, kind):
        value, where = None, None
        for index, line in enumerate(lines):
            for match in pattern.finditer(line):
                value, where = match.group(1), index
        if where is not None:
            marks[where] = marks.get(where, kind)
        return value

    available = last(_AVAILABLE, "available")
    required = last(_REQUIRED, "required")
    verdict = last(_VERDICT, "verdict")
    climb = None
    for index, line in enumerate(lines):
        if _CLIMB_LINE.search(line):
            found = _ENDS_WITH_J.findall(line)
            if found:
                climb = _f(found[-1])
                marks.setdefault(index, "climb")
                break
    reading = {
        "initial_ke_j": ke,
        "descent": descent,
        "after_friction": friction,
        "available_j": _f(available) if available is not None else None,
        "required_j": _f(required) if required is not None else None,
        "climb_need_j": climb,
        "verdict": verdict.upper() if verdict else None,
        "descent_adds": (descent["op"] == "+") if descent else None,
        "marks": [{"line": k, "kind": v} for k, v in sorted(marks.items())],
    }
    correct = None
    if descent and ke is not None:
        drop = descent["right"]
        after_descent = _f(str(ke + drop))
        correct = {"descent": {"left": ke, "op": "+", "right": drop, "result": after_descent}}
        if friction:
            loss = friction["right"]
            available_ok = _f(str(after_descent - loss))
            correct["after_friction"] = {"left": after_descent, "op": "-", "right": loss, "result": available_ok}
            need = climb if climb is not None else reading["required_j"]
            if need is not None:
                correct["required_j"] = need
                correct["verdict"] = "YES" if available_ok >= need else "NO"
    reading["correct"] = correct
    return reading


# --------------------------------------------------------------------------
# Runs, lineages and steps
# --------------------------------------------------------------------------

def run_name_from_record(record, runs_folder_name):
    """'studies/04-round-2-overlap/runs/<name>/...' -> '<name>'."""
    if isinstance(record, dict):
        record = record.get("record")
    if not isinstance(record, str):
        return None
    parts = [p for p in record.replace("\\", "/").split("/") if p]
    name = None
    for index in range(len(parts) - 1):
        if parts[index] == runs_folder_name:
            name = parts[index + 1]
    if name and not is_forbidden(name) and name not in (".", ".."):
        return name
    return None


def slim_declaration(decl):
    if not isinstance(decl, dict):
        return {}
    pto = decl.get("prechoice_trace_objective") if isinstance(decl.get("prechoice_trace_objective"), dict) else {}
    params = decl.get("parameters") if isinstance(decl.get("parameters"), dict) else {}
    keep = (
        "operation", "status", "declared_at", "description", "why_this_direction", "repeating_pattern_check",
        "hypothesis", "prediction", "would_weaken_it", "rule", "stopping", "resume_checkpoint",
        "resume_predecessor_generation", "predecessor_exit", "start_fresh", "whole_build_review",
        "research_context", "plan", "reference", "original_model", "loss_identity", "card", "device",
        "hardware", "counter_semantics", "tolerance_policy", "method_step",
    )
    out = {k: decl.get(k) for k in keep if k in decl}
    loop = decl.get("functional_loop") if isinstance(decl.get("functional_loop"), dict) else {}
    group = decl.get("group_contrast") if isinstance(decl.get("group_contrast"), dict) else {}
    out["training_members"] = [m for m in (loop.get("training_members") or []) if isinstance(m, str)]
    out["group_members"] = [m for m in (group.get("members") or []) if isinstance(m, str)]
    out["prechoice"] = {
        k: pto.get(k)
        for k in ("member", "reference_position", "merge", "target_projection", "lambda_pre",
                  "calibration", "policy", "prior_carried_ledger")
        if k in pto
    }
    for key in ("evaluation_interval", "lambda_prechoice", "prechoice_target", "eta", "carried_cell_charge"):
        if isinstance(params.get(key), dict):
            out.setdefault("parameters", {})[key] = {
                k: params[key].get(k) for k in ("value", "measured_from", "derivation", "scales_with")
            }
    return out


class Run:
    def __init__(self, name, path):
        self.name = name
        self.path = path
        self.tail = ProgressTail(os.path.join(path, "progress.jsonl"))
        self.decl = {}
        self.decl_present = False
        self.parent = None
        self.parent_via = None
        self.offset = 0

    @property
    def members(self):
        """Every member the declaration names, the descent-term member first."""
        out = []
        for name in ([(self.decl.get("prechoice") or {}).get("member")]
                     + list(self.decl.get("training_members") or []) + list(self.decl.get("group_members") or [])):
            if isinstance(name, str) and name not in out:
                out.append(name)
        return out

    @property
    def member(self):
        """The member whose answer this run's steps show: the descent-term member,
        else the only training (or group) member. None when that is ambiguous."""
        pre = (self.decl.get("prechoice") or {}).get("member")
        if isinstance(pre, str):
            return pre
        for key in ("training_members", "group_members"):
            names = self.decl.get(key) or []
            if len(names) == 1:
                return names[0]
        return None


class Store:
    def __init__(self, runs_dir, repo_root=None, host=None, mlflow_url="http://127.0.0.1:5000", cache_seconds=1.5):
        self.runs_dir = os.path.realpath(runs_dir)
        self.runs_name = os.path.basename(self.runs_dir)
        self.repo_root = os.path.realpath(repo_root) if repo_root else None
        self.reader = Reader([self.runs_dir] + ([self.repo_root] if self.repo_root else []))
        self.host = host
        self.mlflow_url = mlflow_url.rstrip("/") if mlflow_url else None
        self.runs = {}
        self._lock = threading.RLock()
        self._discovered_at = 0.0
        self.cache_seconds = cache_seconds
        self._mlflow_experiment = {}
        self._summaries = collections.OrderedDict()

    def _summary(self, kind, path, limit, extract, default=None):
        """extract(parsed JSON) for one file, remembered by (mtime, size) so a
        large record is parsed once and only the small result is kept."""
        try:
            real, st = self.reader.stat(path)
        except Refused:
            return default
        if st is None or st.st_size > limit:
            return default
        key = (kind, real)
        stamp = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._summaries.get(key)
            if hit and hit[0] == stamp:
                self._summaries.move_to_end(key)
                return hit[1]
        parsed = self.reader.json(path, limit)
        value = extract(parsed) if parsed is not None else default
        with self._lock:
            self._summaries[key] = (stamp, value)
            self._summaries.move_to_end(key)
            while len(self._summaries) > SUMMARY_ENTRIES:
                self._summaries.popitem(last=False)
        return value

    # -- discovery -----------------------------------------------------------

    def _run_names(self):
        names = []
        with os.scandir(self.runs_dir) as entries:
            for entry in entries:
                # The name is checked before anything else is asked of the entry.
                if is_forbidden(entry.name) or entry.name.startswith("."):
                    continue
                names.append(entry.name)
        found = []
        for name in sorted(names):
            if os.path.isfile(os.path.join(self.runs_dir, name, "progress.jsonl")):
                found.append(name)
        return found

    def refresh(self, max_age=None):
        max_age = self.cache_seconds if max_age is None else max_age
        with self._lock:
            now = time.monotonic()
            if now - self._discovered_at < max_age and self.runs:
                return
            names = self._run_names()
            for gone in set(self.runs) - set(names):
                del self.runs[gone]
            for name in names:
                run = self.runs.get(name)
                if run is None:
                    run = self.runs[name] = Run(name, os.path.join(self.runs_dir, name))
                slim = self._summary("declaration", os.path.join(run.path, "declaration.json"), LIMITS["declaration"],
                                     lambda decl: slim_declaration(decl) if isinstance(decl, dict) else None)
                run.decl_present = slim is not None
                run.decl = slim or {}
                run.tail.poll(self.reader)
            local_offset = {
                name: (intval(run.decl.get("resume_predecessor_generation")) or 0)
                for name, run in self.runs.items()
            }
            for run in self.runs.values():
                run.parent, run.parent_via = None, None
                for via, record in (
                    ("resume_checkpoint", run.decl.get("resume_checkpoint")),
                    ("prior_carried_ledger", (run.decl.get("prechoice") or {}).get("prior_carried_ledger")),
                ):
                    parent = run_name_from_record(record, self.runs_name)
                    if parent and parent != run.name and parent in self.runs:
                        run.parent, run.parent_via = parent, via
                        break
            for name, run in self.runs.items():
                total, cur, seen = 0, run, {name}
                while cur is not None:
                    total += local_offset[cur.name]
                    if not cur.parent or cur.parent in seen:
                        break
                    seen.add(cur.parent)
                    cur = self.runs.get(cur.parent)
                run.offset = total
            self._discovered_at = now

    def _children(self):
        children = {}
        for run in self.runs.values():
            if run.parent:
                children.setdefault(run.parent, []).append(run.name)
        return children

    def _recency(self, name):
        run = self.runs[name]
        last = run.tail.records[-1].get("at") if run.tail.records else None
        return (str(last or ""), str(run.decl.get("declared_at") or ""), name)

    def lineage_chains(self):
        """{lineage id: [run names root..leaf]}. A branch point follows its most
        recently active child; every other child starts a lineage of its own."""
        self.refresh()
        children = self._children()
        heads = sorted(name for name, run in self.runs.items() if not run.parent)
        chains, queue = {}, list(heads)
        while queue:
            head = queue.pop(0)
            chain, seen = [head], {head}
            while True:
                kids = [k for k in children.get(chain[-1], []) if k not in seen]
                if not kids:
                    break
                kids.sort(key=self._recency)
                chosen = kids[-1]
                queue.extend(k for k in kids[:-1] if k not in chains)
                chain.append(chosen)
                seen.add(chosen)
            chains[head] = chain
        return chains

    # -- per-run step assembly -------------------------------------------------

    def _loop_path(self, run, generation, *parts):
        return os.path.join(run.path, "loop", str(int(generation)), *parts)

    def _proposal(self, run, generation):
        if generation <= 0:
            return None

        def extract(proposal):
            if not isinstance(proposal, dict):
                return None
            return {
                "applied_length": num(proposal.get("applied_length")),
                "eta": num(proposal.get("eta")),
                "gradient_norm_squared": num(proposal.get("gradient_norm_squared")),
                "continuous_prediction": num(proposal.get("continuous_prediction")),
                "installed_displacement_prediction": num(proposal.get("installed_displacement_prediction")),
                "status": proposal.get("status") if isinstance(proposal.get("status"), str) else None,
            }
        return self._summary("proposal", self._loop_path(run, generation, "proposal.json"), LIMITS["proposal"], extract)

    def _step_member(self, run, generation):
        """The member a step's own measurement names, when the declaration does not settle it."""
        def extract(measurement):
            value = measurement.get("member") if isinstance(measurement, dict) else None
            return value if isinstance(value, str) else None
        return self._summary("measurement-member", self._loop_path(run, generation, "measurement.json"),
                             LIMITS["small"], extract)

    def answer_record(self, run, generation, member=None):
        """The answer text for one step, from the small results.json, then the
        member's own result.json. Archived steps may have neither."""
        member = member or run.member or self._step_member(run, generation)
        results = None
        try:
            results = self.reader.json(self._loop_path(run, generation, "capture", "raw", "results.json"), LIMITS["answer"])
        except Refused:
            results = None
        entries = results if isinstance(results, list) else []
        members = [e.get("id") for e in entries if isinstance(e, dict) and isinstance(e.get("id"), str)]
        chosen = None
        for entry in entries:
            if isinstance(entry, dict) and (member is None or entry.get("id") == member):
                chosen = entry
                break
        source = "capture/raw/results.json" if chosen else None
        candidates = [member] if member else run.members
        for name in candidates:
            if chosen is not None:
                break
            if not isinstance(name, str) or is_forbidden(name) or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
                continue
            single = self._summary(
                "member-result", self._loop_path(run, generation, "capture", "raw", name, "result.json"),
                LIMITS["member_result"],
                lambda r: {k: r.get(k) for k in ("id", "content", "ended")} | {
                    "token_count": len(r["tokens"]) if isinstance(r.get("tokens"), list) else None}
                if isinstance(r, dict) else None)
            if isinstance(single, dict):
                chosen = single
                source = f"capture/raw/{name}/result.json"
                members = members or [name]
        tokens = None
        try:
            answer = self.reader.json(self._loop_path(run, generation, "answer.json"), LIMITS["small"])
        except Refused:
            answer = None
        if isinstance(answer, dict):
            tokens = intval(answer.get("steps")) or (len(answer["tokens"]) if isinstance(answer.get("tokens"), list) else None)
        content = chosen.get("content") if isinstance(chosen, dict) else None
        if tokens is None and isinstance(chosen, dict):
            tokens = len(chosen["tokens"]) if isinstance(chosen.get("tokens"), list) else chosen.get("token_count")
        return {
            "available": isinstance(content, str),
            "source": source,
            "member": (chosen or {}).get("id") if isinstance(chosen, dict) else member,
            "members": members,
            "tokens": tokens,
            "ended": chosen.get("ended") if isinstance(chosen, dict) else None,
            "content": content if isinstance(content, str) else None,
        }

    def _run_steps(self, run):
        records = run.tail.records
        slots, publications = {}, {}
        for record in records:
            generation = intval(record.get("generation"))
            if generation is None:
                continue
            phase = record.get("phase")
            slot = slots.setdefault(generation, {})
            if phase in MEASURED_PHASES:
                slot["measured"] = record
            elif phase == "native_weights_installed":
                slot["installed"] = record
            elif phase == "consumed_trace_archived":
                previous = intval(record.get("previous_generation"))
                if previous is not None:
                    slots.setdefault(previous, {})["archived"] = record
                publication = ((record.get("archive_receipt") or {}).get("publication") or {})
                try:
                    published_step = int(publication.get("step"))
                except (TypeError, ValueError):
                    published_step = None
                if published_step is not None:
                    publications[published_step] = publication
        steps, previous_time = [], None
        for generation in sorted(g for g, s in slots.items() if "measured" in s):
            slot = slots[generation]
            rec = slot["measured"]
            pre = rec.get("prechoice_objective") if isinstance(rec.get("prechoice_objective"), dict) else {}
            ledger = rec.get("carried_ledger") if isinstance(rec.get("carried_ledger"), dict) else {}
            measured_at = parse_time(rec.get("at"))
            seconds = (measured_at - previous_time).total_seconds() if (measured_at and previous_time) else None
            previous_time = measured_at or previous_time
            corroborated = intval(pre.get("corroborated")) if pre else None
            proposal = self._proposal(run, generation) or {}
            publication = publications.get(generation) or {}
            installed = slot.get("installed") or {}
            steps.append({
                "step": run.offset + generation,
                "run": run.name,
                "generation": generation,
                "member": rec.get("member") if isinstance(rec.get("member"), str) else (
                    pre.get("member") if isinstance(pre.get("member"), str) else None),
                "measured_at": rec.get("at"),
                "step_seconds": seconds,
                "l_trace": num(rec.get("objective")),
                "outside": intval(rec.get("outside")),
                "pair_merge_cells": intval(rec.get("pair_merge_cells")),
                "l_pre": num(pre.get("weighted_loss")) if corroborated else (0.0 if pre else None),
                "signed_error": num(pre.get("signed_error")),
                "projection": num(pre.get("projection")),
                "target_projection": num(pre.get("target_projection")),
                "corroborated": corroborated,
                "prechoice_status": pre.get("status"),
                "prechoice_event": intval(pre.get("event")),
                "carried_charge": num(ledger.get("carried_charge")),
                "combined_carried": num(ledger.get("combined_carried", rec.get("combined_carried_objective"))),
                "combined_differentiated": num(ledger.get("combined_differentiated", rec.get("combined_differentiated_objective"))),
                "as_logged": num(ledger.get("as_logged")),
                "anchor_loss": num(ledger.get("anchor_loss")),
                "cells_found": intval(ledger.get("cells_found")),
                "cells_lost": intval(ledger.get("cells_lost")),
                "lost_operations": ledger.get("lost_operations") if isinstance(ledger.get("lost_operations"), list) else [],
                "loss_change": num(rec.get("loss_change")),
                "applied_length": proposal.get("applied_length"),
                "proposal": proposal or None,
                "changed_values": intval(installed.get("changed_values")),
                "installed_at": installed.get("at"),
                "archived_at": (slot.get("archived") or {}).get("at"),
                "mlflow_step_run": publication.get("step_run"),
                "mlflow_parent_run": publication.get("parent_run"),
            })
        return steps

    def _attach_answers(self, steps):
        for step in steps:
            run = self.runs.get(step["run"])
            answer = self.answer_record(run, step["generation"], step.get("member")) if run else {"available": False}
            reading = read_energy_chain(answer.get("content")) if answer.get("available") else None
            descent = (reading or {}).get("descent") or {}
            correct = (reading or {}).get("correct") or {}
            step["answer"] = {
                "available": bool(answer.get("available")),
                "source": answer.get("source"),
                "tokens": answer.get("tokens"),
                "initial_ke_j": (reading or {}).get("initial_ke_j"),
                "descent_op": descent.get("op"),
                "descent_drop_j": descent.get("right"),
                "descent_result_j": descent.get("result"),
                "available_j": (reading or {}).get("available_j"),
                "verdict": (reading or {}).get("verdict"),
                "correct_descent_j": (correct.get("descent") or {}).get("result"),
                "correct_available_j": (correct.get("after_friction") or {}).get("result"),
                "correct_verdict": correct.get("verdict"),
            }

    # -- lineage --------------------------------------------------------------

    def lineage(self, lineage_id):
        chains = self.lineage_chains()
        if lineage_id not in chains:
            raise NotFound(lineage_id)
        chain = chains[lineage_id]
        steps, joins, by_step = [], [], {}
        for index, name in enumerate(chain):
            run = self.runs[name]
            run_steps = self._run_steps(run)
            if index > 0:
                parent = self.runs[chain[index - 1]]
                parent_last = max((s["step"] for s in steps if s["run"] == parent.name), default=None)
                join = {
                    "child": name, "parent": parent.name, "via": run.parent_via,
                    "child_offset": run.offset, "parent_last_step": parent_last,
                    "offsets_agree": parent_last == run.offset if parent_last is not None else None,
                }
                joins.append(join)
            for step in run_steps:
                existing = by_step.get(step["step"])
                if existing is not None:
                    # The continuation re-measures the state it resumed from: keep the
                    # parent's step and record whether the re-measurement matched.
                    same = (existing["l_trace"] == step["l_trace"]
                            and existing["signed_error"] == step["signed_error"]
                            and existing["combined_carried"] == step["combined_carried"])
                    existing["remeasured_by"] = {
                        "run": step["run"], "generation": step["generation"], "measured_at": step["measured_at"],
                        "l_trace": step["l_trace"], "signed_error": step["signed_error"],
                        "combined_carried": step["combined_carried"], "identical": same,
                    }
                    if joins and joins[-1]["child"] == step["run"]:
                        joins[-1]["remeasure"] = {
                            "step": step["step"], "identical": same,
                            "parent_l_trace": existing["l_trace"], "child_l_trace": step["l_trace"],
                            "parent_signed_error": existing["signed_error"], "child_signed_error": step["signed_error"],
                        }
                    continue
                by_step[step["step"]] = step
                steps.append(step)
        steps.sort(key=lambda s: s["step"])
        self._attach_answers(steps)
        leaf = self.runs[chain[-1]]
        status = self._status(leaf, steps)
        window = self._evaluation_window(chain)
        return {
            "id": lineage_id,
            "title": self._title(chain),
            "runs": [self._run_summary(self.runs[n], steps) for n in chain],
            "joins": joins,
            "steps": steps,
            "status": status,
            "verdict": verdict(steps, status, window),
        "words": words_fact(steps),
            "references": self._references(chain, steps),
            "checks": ledger_checks(steps),
            "member": self.runs[chain[0]].member or leaf.member,
            "evaluation_window": window,
            "generated_at": utc_now().isoformat(),
        }

    def _title(self, chain):
        root = self.runs[chain[0]]
        member = root.member
        return f"{chain[0]}" + (f" · {member}" if member else "")

    def _evaluation_window(self, chain):
        for name in reversed(chain):
            param = (self.runs[name].decl.get("parameters") or {}).get("evaluation_interval")
            value = intval((param or {}).get("value"))
            if value and value > 0:
                return {"steps": value, "run": name, "measured_from": param.get("measured_from"),
                        "derivation": param.get("derivation")}
        return None

    def _run_summary(self, run, steps):
        own = [s["step"] for s in steps if s["run"] == run.name]
        exit_record = self.reader.json(os.path.join(run.path, "launcher-exit.json"))
        result = self.reader.json(os.path.join(run.path, "result.json"))
        last = run.tail.records[-1] if run.tail.records else {}
        mlflow = None
        if isinstance(result, dict) and isinstance(result.get("mlflow_run_id"), str):
            mlflow = result["mlflow_run_id"]
        if not mlflow:
            for record in reversed(run.tail.records):
                parent = (((record.get("archive_receipt") or {}).get("publication") or {}).get("parent_run"))
                if isinstance(parent, str):
                    mlflow = parent
                    break
        return {
            "name": run.name,
            "parent": run.parent,
            "parent_via": run.parent_via,
            "offset": run.offset,
            "first_step": min(own) if own else None,
            "last_step": max(own) if own else None,
            "declared_at": run.decl.get("declared_at"),
            "declaration_present": run.decl_present,
            "operation": run.decl.get("operation"),
            "member": run.member,
            "members": run.members,
            "last_phase": last.get("phase"),
            "last_record_at": last.get("at"),
            "records": len(run.tail.records),
            "malformed_lines": run.tail.malformed,
            "pending_partial_bytes": len(run.tail.partial),
            "launcher_exit": exit_record if isinstance(exit_record, dict) else None,
            "result": {k: result.get(k) for k in ("prediction_vs_result", "failures_only", "what_this_changes", "completed_updates")}
                      if isinstance(result, dict) else None,
            "mlflow_run_id": mlflow,
            "unit": f"{run.name}.service",
        }

    def _references(self, chain, steps):
        refs = []
        first = steps[0] if steps else None
        root = self.runs[chain[0]]
        if first and first["l_trace"] is not None:
            origin = json.dumps(root.decl.get("resume_checkpoint") or "")
            stock = "stock" in origin or "stock" in root.name
            refs.append({
                "id": "start", "metric": "l_trace", "value": first["l_trace"],
                "label": ("Stock" if stock else "Start") + f" (step {first['step']})",
                "short": "Stock" if stock else "Start",
                "measured_from": f"{root.name}/progress.jsonl, step {first['step']}",
            })
        reference_sha = ((root.decl.get("reference") or {}).get("sha256")
                         or (root.decl.get("loss_identity") or {}).get("reference_sha256"))
        for known in KNOWN_REFERENCES:
            want = known["applies_to"]
            if (root.member == want["member"] and reference_sha == want["reference_sha256"] and first
                    and first["l_trace"] and float(f"{first['l_trace']:.{want['start_digits']}g}") == want["start_l_trace"]):
                refs.append({k: known[k] for k in ("id", "metric", "value", "label", "short", "measured_from", "derivation")})
        target = num((root.decl.get("prechoice") or {}).get("target_projection"))
        if target is None:
            target = next((s["target_projection"] for s in steps if s.get("target_projection") is not None), None)
        if target is not None:
            refs.append({"id": "target", "metric": "signed_error", "value": 0.0,
                         "label": "Target: where correct answers sit", "short": "Target",
                         "measured_from": "prechoice target_projection (declaration)"})
            refs.append({"id": "sign-change", "metric": "signed_error", "value": -target,
                         "label": "Projection changes sign here", "short": "Sign change",
                         "measured_from": f"signed_error = projection - target; projection 0 at {-target:.4f}"})
        return refs

    # -- status -----------------------------------------------------------------

    def _status(self, run, steps):
        records = run.tail.records
        last = records[-1] if records else {}
        exit_record = self.reader.json(os.path.join(run.path, "launcher-exit.json"))
        exit_record = exit_record if isinstance(exit_record, dict) else None
        unit = self.host.unit(f"{run.name}.service") if self.host else None
        seconds = [s["step_seconds"] for s in steps if s.get("step_seconds")]
        recent = seconds[-11:]
        pace = statistics.median(recent) if recent else None
        last_at = parse_time(last.get("at"))
        age = (utc_now() - last_at).total_seconds() if last_at else None
        saved = any(r.get("phase") == "exit_checkpoint_saved" for r in records[-3:])
        active = (unit or {}).get("active")
        if active in ("active", "activating", "reloading"):
            state, evidence = "running", f"systemd unit {run.name}.service is {active}"
        elif active == "deactivating":
            state, evidence = "stopping", f"systemd unit {run.name}.service is deactivating"
        elif exit_record:
            code = exit_record.get("exit_code")
            state = "stopped" if (code == 0 or saved) else "failed"
            evidence = "launcher-exit.json"
        elif active == "failed":
            state, evidence = "failed", f"systemd unit {run.name}.service failed"
        elif last.get("phase") == "exit_checkpoint_saved":
            state, evidence = "stopped", "exit checkpoint saved"
        elif age is not None and age < 3 * (pace or 300):
            state, evidence = "running", "recent progress record (no systemd unit found)"
        else:
            state, evidence = "quiet", "no recent progress record and no exit record"
        measured = steps[-1] if steps else None
        generation = intval(last.get("generation"))
        current_step = run.offset + generation if generation is not None else None
        return {
            "state": state,
            "evidence": evidence,
            "run": run.name,
            "unit": unit,
            "last_phase": last.get("phase"),
            "last_record_at": last.get("at"),
            "last_record_age_seconds": age,
            "activity": describe_phase(last.get("phase"), current_step) if state in ("running", "stopping") else None,
            "latest_step": measured["step"] if measured else None,
            "pace_seconds": pace,
            "next_expected_at": (parse_time(measured["measured_at"]).timestamp() + pace)
                                if (state == "running" and measured and pace and parse_time(measured["measured_at"])) else None,
            "exit": exit_record,
            "checkpoint_saved": saved,
        }

    # -- listing, answers, provenance, export --------------------------------------

    def archive(self):
        """Public exports omit progress logs. Keep their results separate from live steps."""
        def describe(doc):
            if not isinstance(doc, dict):
                return None
            return {key: doc[key] for key in ("hypothesis", "prediction", "why_this_direction")
                    if isinstance(doc.get(key), str)}

        def summarize(doc):
            if not isinstance(doc, dict):
                return None
            passes = [{"pass": step["pass_idx"], "distance": step["dist_to_correct"]}
                      for step in doc.get("steps") or [] if isinstance(step, dict)
                      and intval(step.get("pass_idx")) is not None and num(step.get("dist_to_correct")) is not None]
            return {"passes": passes, "best": doc.get("best_step"),
                    "finding": doc.get("what_this_changes") if isinstance(doc.get("what_this_changes"), str) else ""}

        rows = []
        for name in sorted(os.listdir(self.runs_dir)):
            if is_forbidden(name) or name.startswith(".") or not NAME.fullmatch(name):
                continue
            root = os.path.join(self.runs_dir, name)
            if not os.path.isdir(root) or os.path.islink(root):
                continue
            decl = self._summary("archive-decl", os.path.join(root, "declaration.json"), LIMITS["declaration"], describe)
            if decl is None:
                continue
            result = self._summary("archive-result", os.path.join(root, "result.json"), LIMITS["record"], summarize)
            rows.append({"id": name, "declaration": decl, "result": result})
        return rows

    def lineages(self):
        out = []
        for lineage_id, chain in self.lineage_chains().items():
            leaf = self.runs[chain[-1]]
            # The latest measured step, from the newest run that has measured one: a
            # continuation that has resumed but not measured yet does not hide its
            # predecessors' steps.
            steps_hint = None
            for name in reversed(chain):
                run = self.runs[name]
                for record in reversed(run.tail.records):
                    if record.get("phase") in MEASURED_PHASES and intval(record.get("generation")) is not None:
                        steps_hint = run.offset + intval(record.get("generation"))
                        break
                if steps_hint is not None:
                    break
            out.append({
                "id": lineage_id,
                "runs": chain,
                "member": self.runs[chain[0]].member or leaf.member,
                "latest_step": steps_hint,
                "last_record_at": (leaf.tail.records[-1].get("at") if leaf.tail.records else None),
                "prechoice": bool(self.runs[chain[0]].decl.get("prechoice")),
            })
        out.sort(key=lambda item: str(item["last_record_at"] or ""), reverse=True)
        return out

    def answer(self, lineage_id, step_number, member=None):
        payload = self.lineage(lineage_id)
        match = next((s for s in payload["steps"] if s["step"] == step_number), None)
        if match is None:
            raise NotFound(f"step {step_number}")
        run = self.runs[match["run"]]
        record = self.answer_record(run, match["generation"], member or match.get("member"))
        record["reading"] = read_energy_chain(record["content"]) if record["available"] else None
        record.update({"step": step_number, "run": run.name, "generation": match["generation"]})
        if not record["available"]:
            record["note"] = ("The answer text for this step is not on this disk (its capture was archived). "
                              "Its numbers are still in progress.jsonl.")
        return record

    def _record_path(self, record):
        """Turn a repo-relative record path into a local file path (runs first)."""
        if isinstance(record, dict):
            record = record.get("record")
        if not isinstance(record, str) or is_forbidden(record):
            return None
        name = run_name_from_record(record, self.runs_name)
        if name:
            parts = [p for p in record.split("/") if p]
            tail = parts[parts.index(name) + 1:] if name in parts else []
            return os.path.join(self.runs_dir, name, *tail)
        if self.repo_root:
            return os.path.join(self.repo_root, *[p for p in record.split("/") if p])
        return None

    def _bound(self, binding):
        """A {record, sha256} binding with the on-disk hash checked."""
        if not isinstance(binding, dict) or not isinstance(binding.get("record"), str):
            return None
        path = self._record_path(binding)
        on_disk = None
        readable = False
        if path:
            try:
                on_disk = self.reader.sha256(path)
                readable = on_disk is not None
            except Refused:
                on_disk = None
        return {
            "record": binding["record"],
            "declared_sha256": binding.get("sha256"),
            "on_disk_sha256": on_disk,
            "matches": (on_disk == binding.get("sha256")) if on_disk and binding.get("sha256") else None,
            "readable": readable and bool(path and path.lower().endswith(TEXT_SUFFIXES)),
        }

    def provenance(self, lineage_id):
        chains = self.lineage_chains()
        if lineage_id not in chains:
            raise NotFound(lineage_id)
        runs = []
        calibration = None
        for name in chains[lineage_id]:
            run = self.runs[name]
            decl_path = os.path.join(run.path, "declaration.json")
            decl = run.decl
            pre = decl.get("prechoice") or {}
            info = {
                "name": name,
                "declaration": {
                    "path": self._repo_relative(decl_path),
                    "sha256": self.reader.sha256(decl_path) if run.decl_present else None,
                    "git": self.host.git_record(self.repo_root, decl_path) if (self.host and self.repo_root) else None,
                },
                "fields": {k: decl.get(k) for k in (
                    "operation", "declared_at", "description", "hypothesis", "prediction", "would_weaken_it",
                    "why_this_direction", "repeating_pattern_check", "stopping", "card", "device", "counter_semantics")},
                "prechoice": {k: pre.get(k) for k in ("member", "reference_position", "merge", "target_projection", "lambda_pre")},
                "parameters": decl.get("parameters"),
                "bindings": {
                    key: self._bound(value) for key, value in (
                        ("whole_build_review", decl.get("whole_build_review")),
                        ("resume_checkpoint", decl.get("resume_checkpoint")),
                        ("prior_carried_ledger", pre.get("prior_carried_ledger")),
                        ("calibration", pre.get("calibration")),
                        ("policy", pre.get("policy")),
                        ("reference", decl.get("reference")),
                        ("plan", decl.get("plan")),
                        ("research_context", decl.get("research_context")),
                    ) if isinstance(value, dict)
                },
                "original_model": decl.get("original_model"),
                "loss_identity": decl.get("loss_identity"),
            }
            summary = self._run_summary(run, [])
            info["mlflow"] = self._mlflow_link(summary["mlflow_run_id"])
            info["launcher_exit"] = summary["launcher_exit"]
            info["result"] = summary["result"]
            boundary = self.reader.json(os.path.join(run.path, "evaluation-boundary.json"))
            info["evaluation_boundary"] = boundary if isinstance(boundary, dict) else None
            runs.append(info)
            if calibration is None and isinstance(pre.get("calibration"), dict):
                calibration = self._calibration(pre["calibration"])
        return {
            "id": lineage_id,
            "runs": runs,
            "calibration": calibration,
            "repository": self.host.git_head(self.repo_root) if (self.host and self.repo_root) else None,
            "runs_dir": self.runs_dir,
            "generated_at": utc_now().isoformat(),
        }

    def _repo_relative(self, path):
        real = os.path.realpath(path)
        if self.repo_root and real.startswith(self.repo_root + os.sep):
            return os.path.relpath(real, self.repo_root).replace(os.sep, "/")
        return os.path.relpath(real, os.path.dirname(self.runs_dir)).replace(os.sep, "/")

    def _calibration(self, binding):
        bound = self._bound(binding)
        path = self._record_path(binding)
        data = self.reader.json(path) if path else None
        if not isinstance(data, dict):
            return {"binding": bound, "available": False}
        g_trace = num(data.get("g_trace_norm_sq"))
        g_pre = num(data.get("g_pre_norm_sq"))
        return {
            "binding": bound,
            "available": True,
            "g_trace_norm": math.sqrt(g_trace) if g_trace is not None else None,
            "g_pre_norm": math.sqrt(g_pre) if g_pre is not None else None,
            "cosine": num(data.get("gradient_cosine")),
            "lambda_min": num(data.get("lambda_min")),
            "lambda_max": num(data.get("lambda_max")),
            "lambda_balanced": num(data.get("lambda_balanced")),
            "lambda_pre": num(data.get("lambda_pre")),
            "dot_trace_at_lambda_pre": num(data.get("dot_trace_at_lambda_pre")),
            "dot_pre_at_lambda_pre": num(data.get("dot_pre_at_lambda_pre")),
            "admissible": data.get("admissible"),
            "prechoice_signed_error": num(data.get("prechoice_signed_error")),
            "ordinary_objective": num(data.get("ordinary_objective")),
            "eligible_tensors": intval(data.get("eligible_tensors")),
            "prechoice_connected_tensors": intval(data.get("prechoice_connected_tensors")),
            "measured_at": data.get("measured_at"),
            "member": data.get("member"),
            "merge": intval(data.get("merge")),
            "reference_position": intval(data.get("reference_position")),
        }

    def _mlflow_link(self, run_id):
        if not run_id or not self.mlflow_url:
            return None
        if run_id not in self._mlflow_experiment:
            experiment = None
            if self.host is not None:
                experiment = self.host.mlflow_experiment(self.mlflow_url, run_id)
            if experiment is not None:
                self._mlflow_experiment[run_id] = experiment
        experiment = self._mlflow_experiment.get(run_id)
        url = (f"{self.mlflow_url}/#/experiments/{experiment['experiment_id']}/runs/{run_id}"
               if experiment else None)
        return {"run_id": run_id, "url": url, "experiment_id": (experiment or {}).get("experiment_id"),
                "run_name": (experiment or {}).get("run_name")}

    def export_json(self, lineage_id):
        payload = self.lineage(lineage_id)
        payload["provenance"] = self.provenance(lineage_id)
        payload["sources"] = [
            {"run": name, "progress_sha256": self.reader.sha256(os.path.join(self.runs[name].path, "progress.jsonl"))}
            for name in [r["name"] for r in payload["runs"]]
        ]
        payload["exported_at"] = utc_now().isoformat()
        payload["exporter"] = VERSION
        return payload

    def export_csv(self, lineage_id):
        payload = self.lineage(lineage_id)
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(STEP_COLUMNS)
        for step in payload["steps"]:
            answer = step.get("answer") or {}
            row = dict(step)
            row["answer_descent_op"] = answer.get("descent_op")
            row["answer_available_j"] = answer.get("available_j")
            row["answer_verdict"] = answer.get("verdict")
            writer.writerow(["" if row.get(col) is None else (repr(row[col]) if isinstance(row[col], float) else row[col])
                             for col in STEP_COLUMNS])
        return buffer.getvalue()

    def read_record(self, relative):
        """A small text record by repo-relative path, for provenance links."""
        if not isinstance(relative, str) or not relative or is_forbidden(relative):
            raise Refused("reserved-40b is never opened")
        if "\x00" in relative or relative.startswith(("/", "\\")):
            raise Refused("absolute paths are not served")
        clean = posixpath.normpath(relative.replace("\\", "/"))
        if clean.startswith("..") or "/../" in f"/{clean}/":
            raise Refused("paths may not leave the repository")
        if any(part.startswith(".") for part in clean.split("/")):
            raise Refused("hidden folders are not served")
        path = self._record_path(clean)
        if path and os.path.commonpath([self.runs_dir, os.path.realpath(path)]) != self.runs_dir:
            raise Refused("not a run record")
        if path is None:
            raise NotFound(relative)
        data = self.reader.read_bytes(path, LIMITS["record"])
        return data, self.reader.sha256(path)


def describe_phase(phase, step):
    nxt = (step + 1) if isinstance(step, int) else None
    if phase in ("baseline_acquired", "consumed_trace_archived"):
        return f"Working out the next weight change (step {nxt})" if nxt is not None else "Working out the next weight change"
    if phase == "native_weights_installed":
        return f"Writing a fresh answer with step {step}'s weights and measuring it"
    if phase == "fresh_measurement_complete":
        # The trainer may archive the previous trace in the background while it
        # computes the next proposal, so this phase covers both.
        if nxt is None:
            return "Working out the next weight change while the previous trace is archived"
        return f"Working out the next weight change (step {nxt}) while the previous step's trace is archived"
    if phase == "exit_checkpoint_saved":
        return "Saving its final checkpoint"
    if isinstance(phase, str):
        return phase.replace("_", " ").capitalize()
    return "Starting up"


# --------------------------------------------------------------------------
# Checks and the plain-English verdict
# --------------------------------------------------------------------------

def _close(a, b):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-18)


def ledger_checks(steps):
    """Per-step invariants of the carried-loss ledger, as the records state them."""
    rows, last_found = [], None
    for step in steps:
        if step.get("combined_carried") is None:
            continue
        checks = {}
        if step.get("anchor_loss") is not None and step.get("as_logged") is not None:
            checks["differentiated_is_anchor_plus_logged"] = _close(
                step["combined_differentiated"], step["anchor_loss"] + step["as_logged"])
        if step.get("carried_charge") is not None:
            checks["carried_is_differentiated_plus_charge"] = _close(
                step["combined_carried"], step["combined_differentiated"] + step["carried_charge"])
            lost = step.get("cells_lost")
            if lost is not None:
                checks["charge_only_when_a_cell_is_lost"] = (step["carried_charge"] > 0) == (lost > 0)
            if lost and last_found is not None:
                checks["charge_equals_last_measured_loss"] = _close(step["carried_charge"], last_found["l_pre"])
        if step.get("corroborated"):
            last_found = step
        rows.append({"step": step["step"], "checks": checks, "passed": all(checks.values()) if checks else None})
    failing = [r["step"] for r in rows if r["passed"] is False]
    return {"rows": rows, "all_passed": not failing and bool(rows), "failing_steps": failing}


def _episodes(steps):
    """Runs of steps where the pre-choice cell was lost, and how long each took to come back."""
    out, start = [], None
    for index, step in enumerate(steps):
        lost = step.get("corroborated") == 0
        if lost and start is None:
            start = index
        if not lost and start is not None:
            out.append({"from": steps[start]["step"], "to": steps[index - 1]["step"],
                        "recovered_at": step["step"], "length": index - start})
            start = None
    if start is not None:
        out.append({"from": steps[start]["step"], "to": steps[-1]["step"], "recovered_at": None,
                    "length": len(steps) - start})
    return out


def _trend(values):
    """'down', 'up' or 'flat' for the net change over a window, judged against the
    window's own typical step-to-step movement."""
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None, None
    net = values[-1] - values[0]
    moves = [abs(b - a) for a, b in zip(values, values[1:])]
    typical = statistics.median(moves) if moves else 0.0
    if abs(net) <= typical:
        return "flat", net
    return ("down" if net < 0 else "up"), net


def _fmt(value, digits=3):
    if value is None:
        return "n/a"
    if value == 0:
        return "0"
    if abs(value) < 0.01:
        return f"{value:.{digits}g}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _ranges(numbers):
    numbers = sorted(numbers)
    parts, start, prev = [], None, None
    for n in numbers:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            parts.append(f"{start}" if start == prev else f"{start}\u2013{prev}")
            start = prev = n
    if start is not None:
        parts.append(f"{start}" if start == prev else f"{start}\u2013{prev}")
    return ", ".join(parts)


def words_fact(steps):
    """What the latest written answer says about the descent, for display only."""
    readable = [s for s in steps if (s.get("answer") or {}).get("descent_op")]
    if not readable:
        return None
    last = readable[-1]
    answer = last["answer"]
    ke, drop, result = answer.get("initial_ke_j"), answer.get("descent_drop_j"), answer.get("descent_result_j")
    if answer["descent_op"] == "+":
        text = f"In words, step {last['step']} adds the descent ({ke} J + {drop} J = {result} J)"
        if answer.get("available_j") is not None and answer.get("correct_available_j") not in (None, answer["available_j"]):
            text += (f", then reports {answer['available_j']} J available where the correct physics gives "
                     f"{answer['correct_available_j']} J")
    else:
        text = f"In words, step {last['step']} still subtracts the descent ({ke} J \u2212 {drop} J = {result} J)"
    if answer.get("verdict"):
        text += f"; its verdict is {answer['verdict']}."
    else:
        text += "."
    adds = [s["step"] for s in readable if s["answer"]["descent_op"] == "+"]
    return {
        "latest_step": last["step"],
        "latest_op": answer["descent_op"],
        "text": text,
        "adds_at": adds,
        "adds_at_text": _ranges(adds) if adds else None,
    }


def verdict(steps, status, window):
    measured = [s for s in steps if s.get("l_trace") is not None]
    if not measured:
        return {"tone": "neutral", "headline": "Waiting for the first measurement",
                "detail": ["No step has been measured yet."], "facts": []}
    last = measured[-1]
    first = measured[0]
    facts = []
    if first["l_trace"]:
        ratio = last["l_trace"] / first["l_trace"]
        if ratio >= 1:
            facts.append(f"Whole-trace distance is {ratio:.1f} times what it was at step {first['step']} "
                         f"({_fmt(last['l_trace'])} against {_fmt(first['l_trace'])}).")
        else:
            facts.append(f"Whole-trace distance is {100 * (1 - ratio):.0f}% below what it was at step {first['step']} "
                         f"({_fmt(last['l_trace'])} against {_fmt(first['l_trace'])}).")
    signed = [s for s in measured if s.get("signed_error") is not None]
    if signed and signed[0]["signed_error"]:
        base, latest_signed = signed[0], signed[-1]
        # The target is 0 from either side, so distance is the absolute value.
        share = (abs(base["signed_error"]) - abs(latest_signed["signed_error"])) / abs(base["signed_error"])
        text = (f"Descent sign distance is {_fmt(latest_signed['signed_error'])} "
                f"(step {base['step']}: {_fmt(base['signed_error'])}), "
                f"{abs(100 * share):.1f}% {'closer to' if share >= 0 else 'further from'} the target at 0.")
        if latest_signed["signed_error"] != 0 and (latest_signed["signed_error"] > 0) != (base["signed_error"] > 0):
            text += " It has crossed the target and now sits on the other side of it."
        facts.append(text)
    episodes = _episodes(measured)
    recovered = [e for e in episodes if e["recovered_at"] is not None]
    if last.get("corroborated") == 0:
        history = ""
        if recovered:
            longest = max(e["length"] for e in recovered)
            history = (f" Earlier losses in this lineage came back {len(recovered)} of {len(recovered)} times, "
                       f"within {longest} step{'s' if longest != 1 else ''}.")
        return {
            "tone": "watch",
            "headline": "Momentary dip caught by the carried ledger",
            "detail": [
                f"At step {last['step']} the matcher could not find the pre-choice descent step, usually because "
                "the answer's wording changed.",
                f"The ledger keeps charging its last measured loss ({_fmt(last.get('carried_charge'))}), so the "
                "total cannot look better than it is." + history,
            ],
            "facts": facts,
        }
    if len(measured) >= 2 and measured[-2].get("corroborated") == 0:
        episode = recovered[-1] if recovered else None
        span = f" after {episode['length']} step{'s' if episode['length'] != 1 else ''}" if episode else ""
        return {
            "tone": "good",
            "headline": "Recovered from a wording shift",
            "detail": [f"The pre-choice descent step is matched again at step {last['step']}{span}, "
                       "and the ledger has stopped charging for it."],
            "facts": facts,
        }
    size = (window or {}).get("steps") or len(measured)
    recent = measured[-(size + 1):]
    trace_dir, _ = _trend([s["l_trace"] for s in recent])
    sign_dir, _ = _trend([abs(s["signed_error"]) for s in recent
                          if s.get("corroborated") != 0 and s.get("signed_error") is not None])
    span = f"over the last {len(recent) - 1} steps"
    if trace_dir == "down" and sign_dir in ("down", None):
        headline, tone = "Moving in the right direction", "good"
        detail = [f"The whole-trace distance fell {span}" + (" and the descent sign moved toward its target."
                                                             if sign_dir == "down" else ".")]
    elif trace_dir == "down":
        headline, tone = "Trace improving, descent sign not yet", "watch"
        detail = [f"The whole-trace distance fell {span}, but the descent sign "
                  + ("moved away from its target." if sign_dir == "up" else "did not move more than its usual wobble.")]
    elif sign_dir == "down" and trace_dir in ("flat", "up"):
        headline, tone = "Descent sign improving, trace not yet", "watch"
        detail = [f"The descent sign moved toward its target {span}, while the whole-trace distance "
                  + ("rose." if trace_dir == "up" else "held about level.")]
    elif trace_dir == "up" and sign_dir in ("up", "flat", None):
        headline, tone = "Drifting the wrong way", "caution"
        detail = [f"The whole-trace distance rose {span}" + (" and the descent sign moved away from its target."
                                                            if sign_dir == "up" else ".")]
    else:
        headline, tone = "Holding steady", "neutral"
        detail = [f"Neither signal moved more than its usual step-to-step wobble {span}. "
                  "A plateau is a valid result to report; it is not a repair."]
    if status and status.get("state") in ("stopped", "failed", "quiet"):
        detail.append("Training is not running now, so these are the last measured values.")
    return {"tone": tone, "headline": headline, "detail": detail, "facts": facts}


# --------------------------------------------------------------------------
# Host probes (read-only commands, cached, with graceful fallback)
# --------------------------------------------------------------------------

def _run_command(argv, timeout=3.0, cwd=None):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return None, str(error)
    if done.returncode != 0 and not done.stdout:
        return None, (done.stderr or "").strip()[:300] or f"exit {done.returncode}"
    return done.stdout, None


class HostProbe:
    UNIT_PROPS = ("Id", "LoadState", "ActiveState", "SubState", "Result", "ExecMainStatus",
                  "ActiveEnterTimestamp", "InactiveEnterTimestamp", "StateChangeTimestamp")

    def __init__(self, runner=_run_command, ttl=5.0):
        self.runner = runner
        self.ttl = ttl
        self._cache = {}
        self._lock = threading.Lock()

    def _cached(self, key, compute, ttl=None):
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(key)
            if hit and now - hit[0] < (ttl or self.ttl):
                return hit[1]
        value = compute()
        with self._lock:
            self._cache[key] = (now, value)
        return value

    def units(self, names):
        names = [n for n in names if re.fullmatch(r"[A-Za-z0-9@._-]+\.service", n) and not is_forbidden(n)]
        if not names:
            return {}

        def compute():
            out, error = self.runner(["systemctl", "--user", "show", "--no-pager",
                                      "--property=" + ",".join(self.UNIT_PROPS), "--", *names])
            if out is None:
                return {name: {"name": name, "available": False, "error": error} for name in names}
            blocks = [b for b in out.strip().split("\n\n") if b.strip()]
            parsed = {}
            for name, block in zip(names, blocks):
                props = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
                parsed[name] = {
                    "name": name, "available": True,
                    "load": props.get("LoadState"), "active": props.get("ActiveState"),
                    "sub": props.get("SubState"), "result": props.get("Result"),
                    "exec_status": props.get("ExecMainStatus"),
                    "active_since": props.get("ActiveEnterTimestamp") or None,
                    "inactive_since": props.get("InactiveEnterTimestamp") or None,
                    "changed": props.get("StateChangeTimestamp") or None,
                }
                if parsed[name]["load"] == "not-found":
                    parsed[name]["active"] = None
            return parsed

        return self._cached(("units",) + tuple(names), compute)

    def unit(self, name):
        unit = self.units([name]).get(name)
        if unit and (not unit.get("available") or unit.get("load") == "not-found"):
            return {**unit, "active": None}
        return unit

    def gpus(self):
        def compute():
            out, error = self.runner([
                "nvidia-smi",
                "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ])
            if out is None:
                return {"available": False, "error": error, "gpus": []}
            gpus = []
            for row in csv.reader(io.StringIO(out)):
                if len(row) < 8:
                    continue
                cells = [c.strip() for c in row]

                def number(text):
                    try:
                        return float(text)
                    except ValueError:
                        return None
                gpus.append({
                    "index": int(number(cells[0]) or 0), "uuid": cells[1], "name": cells[2],
                    "utilization_pct": number(cells[3]), "memory_used_mib": number(cells[4]),
                    "memory_total_mib": number(cells[5]), "temperature_c": number(cells[6]),
                    "power_w": number(cells[7]),
                })
            return {"available": True, "gpus": gpus}
        return self._cached(("gpus",), compute)

    def disk(self, path):
        try:
            usage = shutil.disk_usage(path)
        except OSError as error:
            return {"available": False, "error": str(error)}
        return {"available": True, "total": usage.total, "used": usage.used, "free": usage.free}

    def git_head(self, repo):
        def compute():
            out, error = self.runner(["git", "-C", repo, "log", "-1", "--format=%H%x09%cI%x09%s"])
            branch, _ = self.runner(["git", "-C", repo, "rev-parse", "--abbrev-ref", "HEAD"])
            if out is None:
                return {"available": False, "error": error}
            sha, when, subject = (out.strip().split("\t") + ["", "", ""])[:3]
            return {"available": True, "commit": sha, "committed_at": when, "subject": subject,
                    "branch": (branch or "").strip() or None, "path": repo}
        return self._cached(("git_head", repo), compute, ttl=30.0)

    def git_record(self, repo, path):
        real = os.path.realpath(path)
        if not real.startswith(os.path.realpath(repo) + os.sep):
            return None
        relative = os.path.relpath(real, repo)

        def compute():
            out, error = self.runner(["git", "-C", repo, "log", "-1", "--format=%H%x09%cI%x09%s", "--", relative])
            if out is None:
                return {"available": False, "error": error}
            if not out.strip():
                return {"available": True, "tracked": False}
            sha, when, subject = (out.strip().split("\t") + ["", "", ""])[:3]
            # A diff of this one tracked file; never a status, which walks the untracked tree.
            dirty, _ = self.runner(["git", "-C", repo, "diff", "--name-only", "HEAD", "--", relative])
            return {"available": True, "tracked": True, "commit": sha, "committed_at": when, "subject": subject,
                    "modified_since_commit": bool((dirty or "").strip())}
        return self._cached(("git_record", relative), compute, ttl=60.0)

    def mlflow_experiment(self, base, run_id):
        if not re.fullmatch(r"[0-9a-f]{32}", run_id or ""):
            return None
        url = f"{base}/api/2.0/mlflow/runs/get?run_id={urllib.parse.quote(run_id)}"
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                info = json.loads(response.read(MB)).get("run", {}).get("info", {})
        except (OSError, ValueError):
            return None
        if not info.get("experiment_id"):
            return None
        return {"experiment_id": info["experiment_id"], "run_name": info.get("run_name")}


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

CLOCK_FIELDS = ("generated_at", "last_record_age_seconds")


def _without_clock(value):
    if isinstance(value, dict):
        return {k: _without_clock(v) for k, v in value.items() if k not in CLOCK_FIELDS}
    if isinstance(value, list):
        return [_without_clock(v) for v in value]
    return value


STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
}
NAME = re.compile(r"[A-Za-z0-9._-]+")


class Handler(BaseHTTPRequestHandler):
    server_version = "LiveMonitor/1"
    store: Store = None
    host: HostProbe = None
    ui_dir = UI_DIR

    def log_message(self, fmt, *args):  # quiet by default
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send(self, status, body, content_type, headers=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload, status=HTTPStatus.OK, headers=None):
        body = json.dumps(payload, allow_nan=False, default=str).encode("utf-8")
        # The tag ignores the clock fields, so a poll with nothing new gets 304.
        basis = json.dumps(_without_clock(payload), allow_nan=False, default=str, sort_keys=True).encode("utf-8")
        etag = '"' + hashlib.sha256(basis).hexdigest()[:32] + '"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        self._send(status, body, "application/json; charset=utf-8", {"ETag": etag, **(headers or {})})

    def _error(self, status, message):
        self._send(status, json.dumps({"error": message}), "application/json; charset=utf-8")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(parsed.path)
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if is_forbidden(path) or is_forbidden(parsed.query):
                raise Refused("reserved-40b is never opened")
            if torad_kit.try_serve_torad_asset(self, head_only=(self.command == "HEAD")):
                return
            if path.startswith("/api/"):
                self._api(path, query)
            else:
                self._static(path)
        except Refused as error:
            self._error(HTTPStatus.FORBIDDEN, str(error))
        except NotFound as error:
            self._error(HTTPStatus.NOT_FOUND, f"not found: {error}")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:  # report, never crash the server
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")

    def _static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        relative = path.lstrip("/")
        if relative.startswith("ui/"):
            relative = relative[3:]
        parts = relative.split("/")
        if any(part in ("", ".", "..") or part.startswith(".") for part in parts):
            raise Refused("not a UI file")
        if not all(NAME.fullmatch(part) for part in parts):
            raise Refused("not a UI file")
        ext = os.path.splitext(relative)[1].lower()
        if ext not in STATIC_TYPES:
            raise NotFound(path)
        root = os.path.realpath(self.ui_dir)
        real = os.path.realpath(os.path.join(root, *parts))
        if not real.startswith(root + os.sep) or not os.path.isfile(real):
            raise NotFound(path)
        with open(real, "rb") as handle:
            body = handle.read()
        self._send(HTTPStatus.OK, body, STATIC_TYPES[ext])

    def _api(self, path, query):
        store = self.store
        parts = [p for p in path.split("/") if p][1:]
        if parts == ["health"]:
            return self._json({"ok": True, "version": VERSION, "runs_dir": store.runs_name})
        if parts == ["archive"]:
            return self._json({"records": store.archive()})
        if parts == ["lineages"]:
            return self._json({"lineages": store.lineages(), "runs_dir": store.runs_name,
                               "generated_at": utc_now().isoformat()})
        if parts == ["host"]:
            return self._json(self._host(query))
        if parts == ["record"]:
            relative = (query.get("path") or [""])[0]
            data, digest = store.read_record(relative)
            kind = "application/json; charset=utf-8" if relative.endswith((".json", ".jsonl")) else "text/plain; charset=utf-8"
            return self._send(HTTPStatus.OK, data, kind, {"X-Record-SHA256": digest or ""})
        if len(parts) >= 2 and parts[0] == "lineages":
            lineage_id = parts[1]
            if not NAME.fullmatch(lineage_id):
                raise NotFound(lineage_id)
            rest = parts[2:]
            if not rest:
                return self._json(store.lineage(lineage_id))
            if rest == ["provenance"]:
                return self._json(store.provenance(lineage_id))
            if rest == ["export.json"]:
                body = json.dumps(store.export_json(lineage_id), indent=2, allow_nan=False, default=str)
                return self._send(HTTPStatus.OK, body, "application/json; charset=utf-8",
                                  {"Content-Disposition": f'attachment; filename="{lineage_id}.json"'})
            if rest == ["export.csv"]:
                return self._send(HTTPStatus.OK, store.export_csv(lineage_id), "text/csv; charset=utf-8",
                                  {"Content-Disposition": f'attachment; filename="{lineage_id}.csv"'})
            if len(rest) == 3 and rest[0] == "steps" and rest[2] == "answer":
                try:
                    number = int(rest[1])
                except ValueError:
                    raise NotFound(rest[1])
                member = (query.get("member") or [None])[0]
                if member is not None and (not NAME.fullmatch(member) or is_forbidden(member)):
                    raise Refused("bad member name")
                return self._json(store.answer(lineage_id, number, member))
        raise NotFound(path)

    def _host(self, query):
        store = self.store
        lineage_id = (query.get("lineage") or [None])[0]
        chain = []
        if lineage_id and NAME.fullmatch(lineage_id):
            chain = store.lineage_chains().get(lineage_id, [])
        units = [f"{name}.service" for name in chain] + ["weight-patterns-tracking.service"]
        card, uuid = None, None
        if chain:
            decl = store.runs[chain[-1]].decl
            card = intval(decl.get("card"))
            uuid = (decl.get("hardware") or {}).get("native_gpu_uuid")
        gpus = self.host.gpus()
        for gpu in gpus.get("gpus", []):
            gpu["lineage_card"] = (gpu.get("uuid") == uuid) if uuid else (gpu.get("index") == card)
        return {
            "units": list(self.host.units(units).values()),
            "gpu": gpus,
            "disk": self.host.disk(store.runs_dir),
            "generated_at": utc_now().isoformat(),
        }


def find_repo_root(start):
    current = os.path.realpath(start)
    while True:
        if os.path.exists(os.path.join(current, ".git")):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def default_runs_dir():
    return os.environ.get("WP_RUNS_DIR") or str(Path(__file__).resolve().parents[2] / DEFAULT_RUNS_RELATIVE)


def make_server(runs_dir, port=8092, bind="127.0.0.1", host=None, repo_root=None, mlflow_url=None,
                ui_dir=UI_DIR, verbose=False, cache_seconds=1.5, handler_class=Handler):
    if is_forbidden(runs_dir):
        raise SystemExit("refusing to monitor a path that names reserved-40b")
    if not os.path.isdir(runs_dir):
        raise SystemExit(f"runs folder not found: {runs_dir}")
    host = host or HostProbe(runner=lambda *args, **kwargs: (None, "Host probes not enabled"))
    repo_root = repo_root or find_repo_root(runs_dir)
    store = Store(runs_dir, repo_root=repo_root, host=host, mlflow_url=mlflow_url, cache_seconds=cache_seconds)
    handler = type("BoundHandler", (handler_class,), {"store": store, "host": host, "ui_dir": ui_dir})
    server = ThreadingHTTPServer((bind, port), handler)
    server.daemon_threads = True
    server.verbose = verbose
    return server, store


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only live monitor for weight-patterns training lineages.")
    parser.add_argument("--runs-dir", default=None,
                        help="studies/04-round-2-overlap/runs of the checkout to watch (default: this checkout's)")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--bind", choices=["127.0.0.1", "localhost"], default="127.0.0.1")
    parser.add_argument("--mlflow-url", default=None)
    parser.add_argument("--host-metrics", action="store_true", help="Enable local device and service readings")
    parser.add_argument("--verbose", action="store_true", help="log each request")
    args = parser.parse_args(argv)
    runs_dir = os.path.realpath(args.runs_dir or default_runs_dir())
    server, store = make_server(runs_dir, args.port, args.bind, host=HostProbe() if args.host_metrics else None, mlflow_url=args.mlflow_url, verbose=args.verbose)
    print(f"Live monitor on http://{args.bind}:{server.server_address[1]}/  (runs: {store.runs_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
