#!/usr/bin/env python3
"""Comprehensive lexical, kernel-axiom, and executable-witness auditor across all Lean 4 specifications.

Only positively inventoried, source-hashed proofs. Core executable output must match
the complete recorded witness, not merely a zero exit status.
  - Single-pass lexical scan: zero `import` (self-contained core Lean 4), zero `sorry`, `admit`,
    `axiom`, `opaque`, `partial`, `noncomputable`, `native_decide`, `implemented_by`, `extern`,
    `unsafe`, `sorryAx`, `ofReduceBool`, `trustCompiler`, zero guillemet escapes, zero unclosed comments.
  - Full `lean` typecheck (exit 0) and kernel `#print axioms` audit on EVERY `theorem` and `lemma`
    declared in the file, permitting ONLY `{propext, Classical.choice, Quot.sound}`.
  - Executable `lean --run` witness execution on every `spec/lean/*.lean` file defining `def main : IO Unit`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from pipeline.research_guard.lean_spec import (
    ALLOWED_KERNEL_AXIOMS,
    FORBIDDEN,
    _strip_comments,
    lean_binary,
)

REPO = Path(__file__).resolve().parents[4]

CORE_SPECS = (
    "spec/lean/MixedWidthHubAndRotationGate.lean",
    "spec/lean/ComputationalTraining.lean",
    "spec/lean/CapabilityRelationships.lean",
    "spec/lean/InfluenceOrganization.lean",
    "spec/lean/EquivariantRelayAndExecution.lean",
    "spec/lean/DeadZoneCvAndRelationalStars.lean",
    "spec/lean/StockZeroDzAndReceiverStars.lean",
    "spec/lean/VSubspaceUnblockingAndCoupling.lean",
    "spec/lean/PostBankQueriesAndRAnchor.lean",
    "spec/lean/DualFourMateAndThreeMatrixHub.lean",
    "spec/lean/ComposeHub3AndRetainUnblocking.lean",
    "spec/lean/SecondDomainSymbolicPostBank.lean",
    "spec/lean/LowRankReceiverRotations.lean",
    "spec/lean/OrthogonalComplementReceiverRotations.lean",
    "spec/lean/MultiRankSubspaceAndThreeDomainTower.lean",
    "spec/lean/SameHistoryDampedMultiRankAndRelationalTower.lean",
)


def _extract_qualified_theorems(stripped_code: str) -> list[str]:
    """Track `namespace` / `end` scopes line-by-line to qualify every `theorem` and `lemma`."""
    ns_stack: list[str] = []
    sec_stack: list[tuple[str, str]] = []  # ("namespace"|"section", name)
    qualified: list[str] = []
    for raw_line in stripped_code.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_ns = re.match(r"^namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)\b", line)
        if m_ns:
            name = m_ns.group(1)
            ns_stack.append(name)
            sec_stack.append(("namespace", name))
            continue
        m_sec = re.match(r"^section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b", line)
        if m_sec:
            sec_stack.append(("section", m_sec.group(1) or ""))
            continue
        m_end = re.match(r"^end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b", line)
        if m_end and sec_stack:
            kind, _ = sec_stack.pop()
            if kind == "namespace" and ns_stack:
                ns_stack.pop()
            continue
        m_thm = re.match(r"^(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'.]*)", line)
        if m_thm:
            tname = m_thm.group(1)
            prefix = ".".join(ns_stack)
            qualified.append(f"{prefix}.{tname}" if prefix else tname)
    return qualified


def inventory(root):
    return json.loads((root / "spec/lean/lean_inventory.json").read_text())


def discover_lean_files(root: Path) -> list[Path]:
    records = inventory(root)
    if len(records) != 42 or not set(CORE_SPECS) <= records.keys():
        raise ValueError("expected all 42 proofs including the 16 core specifications")
    allowed = ("spec/lean/", "records/development/", "studies/04-round-2-overlap/runs/")
    files = []
    for rel, entry in records.items():
        if (not rel.startswith(allowed) or not rel.endswith(".lean") or
                any(p.startswith(".") or not p for p in rel.split("/"))):
            raise ValueError(f"outside approved proof roots: {rel}")
        path = root
        for component in rel.split("/"):
            path = path / component
            if path.is_symlink():
                raise ValueError(f"symlink in proof path: {rel}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"proof hash mismatch: {rel}")
        files.append(path)
    return files


def audit_one_file(lean_bin: str, root: Path, path: Path) -> tuple[int, bool, list[str]]:
    rel = path.relative_to(root).as_posix()
    problems: list[str] = []
    raw_text = path.read_text(encoding="utf-8")
    code, unclosed = _strip_comments(raw_text)
    if unclosed:
        problems.append(f"{rel}: unclosed `/- ... -/` block comment")
    if "«" in code or "»" in code:
        problems.append(f"{rel}: guillemet identifier escapes are forbidden")
    if re.search(r"^\s*import\s", code, flags=re.M):
        problems.append(f"{rel}: imports an external library; must be self-contained core Lean 4")
    for word in FORBIDDEN:
        if re.search(rf"(?<![A-Za-z0-9_.]){word}(?![A-Za-z0-9_])", code):
            problems.append(f"{rel}: `{word}` assumes or escapes instead of proving")
    theorems = _extract_qualified_theorems(code)
    if not theorems:
        problems.append(f"{rel}: declares zero theorems or lemmas")
    if problems:
        return 0, False, problems

    probe_lines = [raw_text, ""]
    for qname in theorems:
        probe_lines.append(f"#print axioms {qname}")
    fd, tmp_name = tempfile.mkstemp(prefix="all_lean_axioms_", suffix=".lean")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(probe_lines) + "\n")
        res = subprocess.run([lean_bin, str(tmp_path)], capture_output=True, text=True, cwd=str(root))
    finally:
        tmp_path.unlink(missing_ok=True)

    stderr_clean = "\n".join(
        ln for ln in res.stderr.splitlines()
        if not ln.strip().startswith("info: Version ") or " of elan is available!" not in ln
    )
    combined = (res.stdout + "\n" + stderr_clean).strip()
    if res.returncode != 0:
        first = combined.splitlines()[0] if combined else f"exit {res.returncode}"
        return 0, False, [f"{rel}: does not check under {lean_bin}: {first}"]

    collapsed = re.sub(r"\n\s+", " ", res.stdout.strip())
    seen: dict[str, set[str]] = {}
    for line in collapsed.splitlines():
        line = line.strip()
        if not line:
            continue
        m_none = re.match(r"^'([^']+)' does not depend on any axioms$", line)
        if m_none:
            seen[m_none.group(1)] = set()
            continue
        m_ax = re.match(r"^'([^']+)' depends on axioms:\s*\[([^\]]*)\]$", line)
        if m_ax:
            axs = {a.strip() for a in m_ax.group(2).split(",") if a.strip()}
            seen[m_ax.group(1)] = axs
            continue

    for qname in theorems:
        # Private theorems in Lean 4 receive internal `_private...` names in `#print axioms`; match suffix if needed.
        axs_found = seen.get(qname)
        if axs_found is None:
            matches = [v for k, v in seen.items() if k.endswith("." + qname)]
            if len(matches) == 1:
                axs_found = matches[0]
        if axs_found is None:
            problems.append(f"{rel}: missing `#print axioms` report for {qname}")
            continue
        bad = sorted(axs_found - ALLOWED_KERNEL_AXIOMS)
        if bad:
            problems.append(f"{rel}: {qname} depends on disallowed axioms {bad}")

    ran_exec = False
    is_core = rel.startswith("spec/lean/")
    has_top_main = bool(re.search(r"(?m)^\s*def\s+main\s*:\s*IO\s+Unit\b", code))
    expected = inventory(root)[rel]["expected_stdout"]
    if (is_core and has_top_main) != (expected is not None):
        problems.append(f"{rel}: missing or unexpected witness")
    if is_core and has_top_main and not problems:
        sim = subprocess.run([lean_bin, "--run", str(path)], capture_output=True, text=True, cwd=str(root))
        if sim.returncode != 0:
            problems.append(f"{rel}: `lean --run` failed (exit {sim.returncode}): {sim.stderr.strip()}")
        elif sim.stdout != expected:
            problems.append(f"{rel}: witness differs from pinned output")
        else:
            ran_exec = True

    return len(theorems), ran_exec, problems


def check_all(root: Path | None = None) -> tuple[int, int, int, list[str]]:
    repo = REPO if root is None else Path(root)
    problems: list[str] = []
    for req in CORE_SPECS:
        if not (repo / req).is_file():
            problems.append(f"Missing core Lean 4 specification: {req}")
    lean_bin = lean_binary()
    if lean_bin is None:
        return 0, 0, 0, ["`lean` compiler not found in PATH or $HOME/.elan/bin/lean"]
    try:
        files = discover_lean_files(repo)
    except (OSError, ValueError) as exc:
        return 0, 0, 0, [str(exc)]
    total_thms = 0
    total_exec = 0
    for f in files:
        n_thms, ran_exec, errs = audit_one_file(lean_bin, repo, f)
        total_thms += n_thms
        if ran_exec:
            total_exec += 1
        problems.extend(errs)
    return len(files), total_thms, total_exec, problems


def main() -> int:
    n_files, n_thms, n_exec, problems = check_all()
    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        return 1
    print(
        f"all_lean_specs: {n_files} Lean 4 files ({len(CORE_SPECS)} core specs), "
        f"{n_thms} theorems/lemmas kernel-audited (0 sorry, 0 imports), "
        f"{n_exec} executable exact-Rat witnesses OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
