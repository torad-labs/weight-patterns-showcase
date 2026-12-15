"""Unit tests for `lean_spec.py`: lexical soundness, compilation, and kernel `#print axioms` audit."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from pipeline.research_guard import lean_spec

ROOT = Path(__file__).resolve().parents[4]


class TestLeanSpec(unittest.TestCase):
    def test_documented_inventory_matches_bound_sources(self):
        from pipeline.research_guard import all_lean_specs as specs
        inventory = specs.inventory(ROOT)
        counts = {}
        for path in specs.discover_lean_files(ROOT):
            code, unclosed = lean_spec._strip_comments(path.read_text())
            self.assertFalse(unclosed)
            counts[path.relative_to(ROOT).as_posix()] = len(specs._extract_qualified_theorems(code))
        core = [n for name,n in counts.items() if name.startswith("spec/lean/")]
        witnesses = sum(r["expected_stdout"] is not None for r in inventory.values())
        card = (f"{len(core)} core files ({sum(core)} declarations), "
                f"{len(inventory)} files overall ({sum(counts.values())} declarations), "
                f"{witnesses} pinned witnesses")
        guides = ["spec/lean/EQUATIONS.md"]
        if (ROOT/"EDITION-MATRIX.md").exists():
            guides.extend(["reports/README.md","code/signal-trace/ARCHITECTURE.md"])
        for guide in guides:
            self.assertIn(card,(ROOT/guide).read_text(),guide)

    def _copy(self, folder, text):
        path = Path(folder) / lean_spec.SPEC
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding='utf-8')
        return path

    def test_live_specification_is_whole_and_passes_kernel_axiom_audit(self):
        self.assertIsNotNone(lean_spec.lean_binary(), 'lean must be installed on this host')
        problems = []
        state = lean_spec.check(ROOT, problems)
        self.assertEqual(problems, [])
        self.assertEqual(state, 'compiled')
        self.assertGreaterEqual(len(lean_spec.THEOREMS), 28)

    def test_assumption_smuggled_comment_guillemet_removed_theorem_and_import_are_refused(self):
        text = (ROOT / lean_spec.SPEC).read_text(encoding='utf-8')
        cases = {
            'sorry': text.replace(':= by', ':= by sorry --', 1),
            'axiom': text + '\naxiom cheat : False\n',
            'smuggled_line_block_comment': text + '\n-- /-\naxiom cheat : False\n-- -/\n',
            'opaque': text + '\nopaque hole : Rat\n',
            'guillemet': text + '\ndef «sorry» : Nat := 0\n',
            'unclosed_block': text + '\n/- unclosed comment\n',
            'theorem gn_positive_definite is no longer stated': text.replace(
                'theorem gn_positive_definite', 'theorem gn_positive_definite_renamed'),
            'imports a library': 'import Init\n' + text,
        }
        for label, changed in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                self._copy(folder, changed)
                problems = []
                self.assertEqual(lean_spec.check(folder, problems, compile_proofs=False), 'failed')
                self.assertTrue(len(problems) > 0, label)

    def test_nested_comments_and_line_comments_do_not_trigger_false_positives(self):
        text = (ROOT / lean_spec.SPEC).read_text(encoding='utf-8')
        extra = '\n-- no sorry or axiom here\n/- outer /- nested sorry axiom opaque -/ still comment -/\n'
        with tempfile.TemporaryDirectory() as folder:
            self._copy(folder, text + extra)
            problems = []
            self.assertEqual(lean_spec.check(folder, problems, compile_proofs=False), 'not_compiled')
            self.assertEqual(problems, [])

    def test_missing_lean_binary_is_refused_by_default_and_explicit_when_optional(self):
        text = (ROOT / lean_spec.SPEC).read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as folder:
            self._copy(folder, text)
            with mock.patch.object(lean_spec, 'lean_binary', return_value=None):
                problems = []
                self.assertEqual(lean_spec.check(folder, problems, require_lean=True), 'failed')
                self.assertTrue(any('not found' in p for p in problems))
                opt_problems = []
                self.assertEqual(lean_spec.check(folder, opt_problems, require_lean=False), 'not_compiled_no_lean')
                self.assertEqual(opt_problems, [])

    def test_false_statement_fails_to_compile(self):
        text = (ROOT / lean_spec.SPEC).read_text(encoding='utf-8')
        false = text.replace('end ComputationalTraining',
                             'theorem not_true : (1 : Rat) = 2 := by grind\n\nend ComputationalTraining')
        self.assertNotEqual(false, text)
        with tempfile.TemporaryDirectory() as folder:
            self._copy(folder, false)
            problems = []
            self.assertEqual(lean_spec.check(folder, problems), 'failed')
            self.assertTrue(any('does not check' in problem for problem in problems), problems)

    def test_compiling_change_to_frozen_math_is_reported(self):
        text = (ROOT / lean_spec.SPEC).read_text()
        with tempfile.TemporaryDirectory() as folder:
            self._copy(folder, text + '\ndef unreviewedChange : Rat := 1\n')
            problems = []
            self.assertEqual(lean_spec.check(folder, problems), 'failed')
            self.assertIn('frozen mathematical specification', problems[-1])

    def test_missing_specification_is_a_problem(self):
        with tempfile.TemporaryDirectory() as folder:
            problems = []
            self.assertEqual(lean_spec.check(folder, problems), 'failed')
            self.assertIn('missing', problems[0])


if __name__ == '__main__':
    unittest.main()
