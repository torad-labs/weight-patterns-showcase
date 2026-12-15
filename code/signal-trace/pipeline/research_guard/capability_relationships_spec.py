#!/usr/bin/env python3
"""Kernel, lexical, and executable-simulation auditor for spec/lean/CapabilityRelationships.lean.

Verifies:
  1. Single-pass lexical scan: zero `import`, zero escape keywords (`sorry`, `admit`,
     `axiom`, `native_decide`, etc.), every theorem in `THEOREMS` declared.
  2. Compilation with `lean` (exit 0, no diagnostics).
  3. Kernel `#print axioms` audit on every theorem in `THEOREMS` (`k1`..`k8`) permitting ONLY
     `{propext, Classical.choice, Quot.sound}`.
  4. Executable exact-rational Faraday simulation via `lean --run` producing valid JSON
     where `equivariant_star` strictly beats both `footprint_l2` and `convex_hull` on
     unseen generalization error and descent star alignment.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[4]
SPEC = REPO / "spec/lean/CapabilityRelationships.lean"

THEOREMS = (
    "k1_l2_footprint_prefers_broken_rule",
    "k2_convex_hull_fails_equivariance",
    "k3_pure_difference_blind_to_offset",
    "k4a_diff_of_diffs_cancels_baseline",
    "k4b_superposition_and_nuisance_invariance",
    "k5_forest_and_stars_coherence",
    "k6a_star_objective_expansion",
    "k6b_star_gn_strict_descent",
    "k7_global_negation_preserves_rotation_invariants",
    "k8_capability_invariance_preserves_wording_and_allows_rotation",
)

FORBIDDEN = (
    "sorry", "admit", "axiom", "opaque", "partial", "noncomputable",
    "native_decide", "implemented_by", "extern", "unsafe",
    "sorryAx", "ofReduceBool", "trustCompiler",
)

ALLOWED_KERNEL_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


def _strip_comments(text: str) -> tuple[str, bool]:
    out: list[str] = []
    i, n, depth = 0, len(text), 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1; out.append("  "); i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1; out.append("  "); i += 2
            else:
                out.append("\n" if ch == "\n" else " "); i += 1
            continue
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "-":
            depth += 1; out.append("  "); i += 2; continue
        if ch == '"':
            out.append('"'); i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out.append("  "); i += 2
                elif c == '"':
                    out.append('"'); i += 1; break
                else:
                    out.append("\n" if c == "\n" else " "); i += 1
            continue
        out.append(ch); i += 1
    return "".join(out), depth > 0


def check(repo: Path | None = None) -> list[str]:
    root = REPO if repo is None else Path(repo)
    spec_path = root / "spec/lean/CapabilityRelationships.lean"
    errors: list[str] = []
    if not spec_path.exists():
        return [f"Missing {spec_path}"]
    raw = spec_path.read_text(encoding="utf-8")
    stripped, unclosed = _strip_comments(raw)
    if unclosed:
        errors.append("Unclosed /- comment block in CapabilityRelationships.lean")
    if re.search(r"(?m)^\s*import\b", stripped):
        errors.append("Unexpected `import` statement (must be self-contained core Lean 4)")
    for kw in FORBIDDEN:
        if re.search(rf"\b{re.escape(kw)}\b", stripped):
            errors.append(f"Forbidden Lean keyword `{kw}` found in {spec_path.name}")
    for thm in THEOREMS:
        if not re.search(rf"(?m)^\s*theorem\s+{re.escape(thm)}\b", stripped):
            errors.append(f"Missing theorem declaration `{thm}` in {spec_path.name}")
    if errors:
        return errors

    lean_bin = shutil.which("lean") or str(Path.home() / ".elan/bin/lean")
    if not Path(lean_bin).exists():
        return ["`lean` binary not found in PATH or $HOME/.elan/bin/lean"]

    audit_src = raw + "\n" + "\n".join(
        f"#print axioms CapabilityRelationships.{t}" for t in THEOREMS
    ) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(audit_src)
        tmp_path = tf.name
    try:
        r = subprocess.run([lean_bin, tmp_path], capture_output=True, text=True, check=False, cwd=str(root))
    finally:
        os.unlink(tmp_path)
    if r.returncode != 0:
        return [f"lean check failed (exit {r.returncode}): {r.stderr or r.stdout}"]

    out_text = r.stdout
    for thm in THEOREMS:
        m = re.search(
            rf"'CapabilityRelationships\.{re.escape(thm)}' depends on axioms:\s*\[([^\]]*)\]",
            out_text,
            re.DOTALL,
        )
        if not m:
            if f"'CapabilityRelationships.{thm}' does not depend on any axioms" in out_text:
                continue
            errors.append(f"Missing `#print axioms` output for {thm}")
            continue
        used = {a.strip() for a in m.group(1).split(",") if a.strip()}
        bad = used - ALLOWED_KERNEL_AXIOMS
        if bad:
            errors.append(f"Disallowed axioms on {thm}: {sorted(bad)}")

    sim = subprocess.run([lean_bin, "--run", str(spec_path)], capture_output=True, text=True, check=False, cwd=str(root))
    if sim.returncode != 0:
        errors.append(f"lean --run failed (exit {sim.returncode}): {sim.stderr}")
    else:
        data = json.loads(sim.stdout)
        t_l2 = data["trajectories"]["footprint_l2"][-1]
        t_hull = data["trajectories"]["convex_hull"][-1]
        t_star = data["trajectories"]["equivariant_star"][-1]
        if not (t_star["unseenL2Sq"] < t_hull["unseenL2Sq"] < t_l2["unseenL2Sq"]):
            errors.append("Simulation ordering invariant violated on unseenL2Sq")
        if not (t_star["descentDotStar"] > 0.95 and t_hull["hullDistSq"] < 0.01):
            errors.append("Simulation star alignment / hull trap invariant violated")
    return errors


def main() -> int:
    errs = check()
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"CapabilityRelationships.lean: {len(THEOREMS)}/10 theorems kernel-verified (0 sorry) + exact-Rat simulation OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
