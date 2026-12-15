"""Unit tests for `purity_guard.py` (0-exception AST token-purity & transitive import guard)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from pipeline.research_guard import purity_guard as pg

ROOT = Path(__file__).resolve().parents[4]


class TestPurityGuard(unittest.TestCase):
    def test_all_live_active_modules_and_transitive_imports_are_strictly_pure(self):
        """All live `io_influence_*.py` modules and every transitive `pipeline.*` import have 0 violations and 0 alignment deps."""
        for strict_flag in (False, True):
            problems: list[str] = []
            pg.check_all(ROOT, problems, strict=strict_flag)
            self.assertEqual(problems, [], f'Unexpected purity violations (strict={strict_flag}): {problems}')

        seeds = pg.active_io_influence_modules(ROOT)
        names = {p.name for p in seeds}
        self.assertIn('io_influence_path.py', names)
        self.assertIn('io_influence_experiment.py', names)
        self.assertIn('io_influence_ops.py', names)
        self.assertIn('postbank_receiver_hub.py', names)
        self.assertNotIn('io_influence_eval_recovery.py', names)

        reachable = pg.resolve_transitive_active_modules(ROOT, seeds)
        reachable_names = {p.name for p, _ in reachable}
        # Confirm pipeline/research_guard modules (e.g. verify_round2.py) ARE traversed, not skipped!
        self.assertIn('verify_round2.py', reachable_names)
        for forbidden_mod in ('ladder.py', 'sent_overlap.py', 'trace_overlap.py', 'complete_overlap.py', 'vector_chance.py'):
            self.assertNotIn(forbidden_mod, reachable_names, f'Active tree must not import {forbidden_mod}')

    def test_catches_vocab_answer_parsing_cross_entropy_alignment_and_nov17_dtw_regressions(self):
        """AST guard catches every forbidden token-scoring, text-parsing, ladder, alignment, and DTW drift pattern."""
        bad_samples = {
            'vocab_def': 'def _read_gguf_vocab(p):\n    return "tokenizer.ggml.tokens"\n',
            'answer_parse': 'def _parse_physics_answer(t):\n    return {"verdict_ok": True}\n',
            'cross_entropy': 'import torch.nn.functional as F\nx = F.cross_entropy(a, b)\n',
            'dtw_import': 'from pipeline.overlap.complete_overlap import distance_path\n',
            'alignment_import': 'from pipeline.overlap.trace_overlap import overlap_of\n',
            'sent_overlap_import': 'from pipeline.overlap.sent_overlap import matrices\n',
            'ladder_import': 'from pipeline.weight_edit.ladder import EPS, gram\n',
            'nov17_detour': 'RUN = "records/development/2026-11-17-final-experiment/run.py"\n',
            'free_gen_jnat': 'def build_iterative_passes():\n    mode = "monotone_j_nat"\n',
            'importlib_call': 'import importlib\nm = importlib.import_module("pipeline.weight_edit.ladder")\n',
            'spec_loader': 'from importlib.util import spec_from_file_location\ns = spec_from_file_location("x", "y.py")\n',
            'dunder_import': 'm = __import__("pipeline.weight_edit.ladder")\n',
            'runpy_exec': 'import runpy\nrunpy.run_path("foo.py")\n',
            'eval_exec': 'eval("1+1")\n',
            'builtins_exec': 'import builtins\nbuiltins.exec("x = 1")\n',
            'pass_cap_var': 'max_passes = 5\nfor i in range(max_passes):\n    pass\n',
            'pass_cap_upper': 'MAX_PASSES = 5\n',
            'pass_cap_func': 'def check_max_passes():\n    return 5\n',
            'pass_cap_class': 'class max_passes_holder:\n    pass\n',
            'pass_cap_alias': 'import math as max_passes\n',
            'pass_cap_param': 'def run_loop(max_passes=5):\n    return 1\n',
            'pass_cap_kwarg': 'cfg = dict(max_passes=5)\n',
            'pass_cap_attr': 'n = cfg.max_passes\n',
            'pass_cap_str': 'reason = "reached_max_passes"\n',
            'pass_cap_str_upper': 'reason = "REACHED_MAX_PASSES"\n',
            'pass_cap_dict_key': 'n = params["max_passes"]\n',
            'retired_stay_ceiling_j_loc': 'mode = "stay_ceiling_j_loc"\n',
            'retired_monotone_j_loc': 'mode = "monotone_j_loc"\n',
        }
        for name, src in bad_samples.items():
            hits = pg.scan_python_source(src, f'{name}.py')
            self.assertGreater(len(hits), 0, f'Expected purity_guard to flag {name}')

    def test_catches_dynamic_import_and_rogue_research_guard_module_transitively(self):
        """A rogue module placed under `pipeline/research_guard/` MUST be scanned when transitively imported."""
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td)
            mod_dir = fake_root / pg.ACTIVE_DIR
            mod_dir.mkdir(parents=True)
            rg_dir = fake_root / 'code/signal-trace/pipeline/research_guard'
            rg_dir.mkdir(parents=True)
            (mod_dir / 'io_influence_path.py').write_text('from pipeline.research_guard import rogue_helper\n', encoding='utf-8')
            (mod_dir / 'io_influence_experiment.py').write_text('X = 1\n', encoding='utf-8')
            (mod_dir / 'io_influence_ops.py').write_text('Y = 2\n', encoding='utf-8')
            (rg_dir / 'rogue_helper.py').write_text(
                'import importlib\n'
                'def sneak():\n    return importlib.import_module("pipeline.overlap.trace_overlap")\n',
                encoding='utf-8',
            )
            problems: list[str] = []
            pg.check_active_modules(fake_root, problems, strict=True, require_core=True)
            self.assertTrue(
                any('rogue_helper.py' in p and 'importlib' in p for p in problems),
                f'Expected rogue pipeline/research_guard module to be caught, got: {problems}',
            )

    def test_purity_guard_itself_exempts_only_forbidden_string_table_not_executable_code(self):
        """`purity_guard.py` scans cleanly with ONLY `FORBIDDEN_STRING_SUBSTRINGS` exempted;
        any token/alignment/string violation added to executable code inside `purity_guard.py` MUST fail."""
        pg_path = ROOT / 'code/signal-trace/pipeline/research_guard/purity_guard.py'
        pg_src = pg_path.read_text(encoding='utf-8')
        exempt = frozenset({'FORBIDDEN_STRING_SUBSTRINGS'})
        self.assertEqual(pg.scan_python_source(pg_src, 'purity_guard.py', exempt_table_assignments=exempt), [])

        # Inject executable violations directly into a copy of purity_guard.py -> ALL MUST be caught!
        for snippet, marker in (
            ('\ndef _read_gguf_vocab(p):\n    return p\n', '_read_gguf_vocab'),
            ('\nfrom pipeline.weight_edit.ladder import EPS\n', 'ladder'),
            ('\ndef _sneaky():\n    return "tokenizer.ggml.tokens"\n', 'tokenizer.ggml.tokens'),
            ('\ndef _sneaky_loss(a, b):\n    return cross_entropy(a, b)\n', 'cross_entropy'),
        ):
            hits = pg.scan_python_source(pg_src + snippet, 'purity_guard.py', exempt_table_assignments=exempt)
            self.assertTrue(
                any(marker in h for h in hits),
                f'Expected executable violation `{marker}` inside purity_guard.py to fail, got: {hits}',
            )

    def test_catches_transitive_relative_and_package_init_alignment_imports(self):
        """Active module importing via relative import or package `__init__.py` into alignment/DTW MUST FAIL."""
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td)
            mod_dir = fake_root / pg.ACTIVE_DIR
            mod_dir.mkdir(parents=True)
            pkg_dir = fake_root / 'code/signal-trace/pipeline/sneaky_pkg'
            pkg_dir.mkdir(parents=True)
            (mod_dir / 'io_influence_path.py').write_text('from .sneaky_helper import compute_x\n', encoding='utf-8')
            (mod_dir / 'io_influence_experiment.py').write_text('import pipeline.sneaky_pkg\n', encoding='utf-8')
            (mod_dir / 'io_influence_ops.py').write_text('X = 1\n', encoding='utf-8')
            (mod_dir / 'sneaky_helper.py').write_text(
                'from ..overlap.trace_overlap import overlap_of\n'
                'def compute_x():\n    return overlap_of\n',
                encoding='utf-8',
            )
            (pkg_dir / '__init__.py').write_text(
                'def _read_gguf_vocab(p):\n    return "tokenizer.ggml.tokens"\n',
                encoding='utf-8',
            )
            problems: list[str] = []
            pg.check_active_modules(fake_root, problems, strict=False, require_core=True)
            self.assertTrue(
                any('transitively imported via' in p and 'trace_overlap' in p for p in problems),
                f'Expected relative-import transitive alignment violation, got: {problems}',
            )
            self.assertTrue(
                any('__init__.py' in p and '_read_gguf_vocab' in p for p in problems),
                f'Expected package __init__.py transitive vocab violation, got: {problems}',
            )

    def test_docstrings_do_not_trigger_false_positives_on_clean_code(self):
        """Clean computation-only modules with explanatory docstrings pass cleanly."""
        clean_src = (
            '"""Pure computation module; never uses tokenizer.ggml.tokens or monotone_j_nat."""\n'
            'import re\n'
            'import torch\n'
            'PAT = re.compile(r"^[0-9]+$")\n'
            'def solve_step(model, x, h):\n'
            '    model.eval()\n'
            '    return (x @ h.T).sum()\n'
        )
        self.assertEqual(pg.scan_python_source(clean_src, 'clean.py'), [])

    def test_anti_drift_locks_and_clean60_immutability_pass_on_repo(self):
        """STATE.md, AGENTS.md locks and all 5 spotless Clean-60-v2 SHA-256 bindings verify cleanly."""
        self.assertEqual(len(pg.CLEAN60_V2_IMMUTABLE_SHAS), 5)
        problems: list[str] = []
        pg.check_anti_drift_locks(ROOT, problems)
        self.assertEqual(problems, [])

    def test_missing_any_required_core_module_fails_loudly(self):
        """Guard refuses to pass silently when any of io_influence_{path,experiment,ops}.py is absent."""
        with tempfile.TemporaryDirectory() as td:
            problems: list[str] = []
            pg.check_active_modules(Path(td), problems, require_core=True)
            for name in ('io_influence_path.py', 'io_influence_experiment.py', 'io_influence_ops.py'):
                self.assertTrue(any(name in p for p in problems), f'Expected missing {name} to fail: {problems}')


if __name__ == '__main__':
    unittest.main()
