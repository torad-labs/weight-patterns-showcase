"""A locally validated terminal solve can be exported without a remote repository.

The filesystem/serialization path is real. Small CPU problem providers stand in for
native acquisition; the existing numerical terminal check is a preparation boundary.
"""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pipeline.weight_edit.correction import HELD, path_end, second_ridge


ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "records/development/2026-11-13-rented-solve/bundle.py"
spec = importlib.util.spec_from_file_location("rented_solve_bundle", BUNDLE)
assert spec is not None and spec.loader is not None
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class Trace:
    pass


class Ending(Trace):
    def __init__(self):
        self.passes_on = dict(weight=torch.tensor([1.0, 2.0]), scale=0.5, eps=1e-6)


class LocallyPreparedSolve(unittest.TestCase):
    def prepare(self, root, *, terminal=True, captured=True, permitted=True, check_error=None, solver=None):
        run = root / "runs/example"
        folder = run / "links/34"
        folder.mkdir(parents=True)
        declaration = dict(permitted=permitted, solver=solver or {})
        (run / "declaration.json").write_text(json.dumps(declaration))
        arrays: dict[str, Any] = dict(rows0=np.eye(2, dtype=np.float32), rows1=np.ones((2, 2), dtype=np.float32))
        if captured:
            arrays["rows2"] = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
        rows = folder / "rows.npz"
        np.savez(rows, **arrays)
        trace = Ending() if terminal else Trace()
        state = dict(source_rows=str(rows.relative_to(root)), matrix="blk.34.ffn_down.weight")
        at = dict(folder=folder, declaration=declaration, state=state, source=run, layer=34, kind="feedforward")
        on = dict(trace=trace, frames=[], w=torch.eye(2), g=torch.ones(2), stands=torch.eye(2),
                  used=[dict(id="example")], fitting=np.array([True]), groups=[np.array([True])], places=1)

        def guard(output, declaration_path):
            declared = json.loads(declaration_path.read_text())
            if not declared["permitted"]:
                raise ValueError("Round-two drift; refusing to run")
            return declared

        def terminal_check(problem, kept):
            if check_error:
                raise ValueError(check_error)
            actual = kept["rows2"]
            return dict(positions=len(actual), greatest_relative_difference=0.0)

        correction: Any = types.ModuleType("pipeline.weight_edit.correction")
        correction.__file__ = str(BUNDLE)
        correction.Ending = Ending
        correction.REQUESTS = {}
        correction.started_from = lambda path, link: at
        correction.laid = lambda current, kept: on
        correction.rows_asked = lambda current, used: None
        correction.last_merge_held = terminal_check
        correction.path_end = path_end
        correction.second_ridge = second_ridge
        tube: Any = types.ModuleType("pipeline.weight_edit.tube")
        tube.__file__ = str(BUNDLE)
        tube.ROOT = root
        tube.declared = lambda source: None
        weight_edit: Any = types.ModuleType("pipeline.weight_edit")
        weight_edit.__path__ = []
        weight_edit.correction, weight_edit.tube = correction, tube
        paths: Any = types.ModuleType("pipeline.paths")
        paths.ROUND_TWO_RUNS = root / "runs"
        declarations: Any = types.ModuleType("pipeline.native_records.run_declaration")
        declarations.check_native_run = guard
        native = types.ModuleType("pipeline.native_records")
        native.__path__ = []
        pipeline = types.ModuleType("pipeline")
        pipeline.__path__ = []
        modules = {
            "pipeline": pipeline, "pipeline.paths": paths,
            "pipeline.native_records": native,
            "pipeline.native_records.run_declaration": declarations,
            "pipeline.weight_edit": weight_edit,
            "pipeline.weight_edit.correction": correction,
            "pipeline.weight_edit.tube": tube,
        }
        return modules, root / "problem.pt"

    def export(self, root, **options):
        modules, out = self.prepare(root, **options)
        with patch.dict(sys.modules, modules), patch.object(torch.cuda, "is_available", return_value=False), redirect_stdout(StringIO()):
            bundle.lay("example", 34, out)
        return out, torch.load(out, map_location="cpu", weights_only=False)

    def test_terminal_problem_keeps_local_validation_and_native_normalization(self):
        with TemporaryDirectory() as temporary:
            out, held = self.export(Path(temporary))
            terminal = held["laid"]["the_models_last_merge"]
            self.assertEqual(terminal["held_against_the_engines_own_output"],
                             dict(positions=2, greatest_relative_difference=0.0))
            self.assertEqual(terminal["terminal"]["layer_output_scale"], 0.5)
            self.assertEqual(terminal["terminal"]["eps"], 1e-6)
            self.assertIsInstance(held["positional"][0], Ending)
            manifest = json.loads(Path(str(out) + ".json").read_text())
            self.assertEqual(manifest["the_models_last_merge"], terminal)
            self.assertEqual(manifest["sha256"], bundle.sha(out))

    def test_export_keeps_the_declared_ridge_budget_for_this_link(self):
        with TemporaryDirectory() as temporary:
            _, held = self.export(Path(temporary), solver={
                "allowance_of_ridges": 2, "allowance_above_the_unit": {"from_link": 30},
            })
            self.assertEqual(held["laid"]["paths_end"], {"patience": 2, "above": True})
            self.assertEqual(held["named"]["patience"], 2)
            self.assertTrue(held["named"]["above"])

    def test_export_keeps_the_declared_second_ridge_for_this_link(self):
        with TemporaryDirectory() as temporary:
            _, held = self.export(Path(temporary), solver={"second_ridge": "measured"})
            self.assertEqual((held["laid"]["second_ridge"], held["named"]["damping"]), ("measured", "measured"))
        for first, taken in ((34, HELD), (35, "measured")):   # the export is of link 34: held from that link on, and as declared before it
            with TemporaryDirectory() as temporary:
                _, held = self.export(Path(temporary), solver={"second_ridge": "measured", "second_ridge_holds_the_roundings": {"from_link": first}})
                self.assertEqual((held["laid"]["second_ridge"], held["named"]["damping"]), (taken, taken))

    def test_terminal_problem_without_native_terminal_rows_is_not_exported(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "terminal.*rows|rows2"):
                self.export(root, captured=False)
            self.assertFalse((root / "problem.pt").exists())

    def test_failed_local_terminal_check_is_not_exported(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "native terminal check failed"):
                self.export(root, check_error="native terminal check failed")
            self.assertFalse((root / "problem.pt").exists())

    def test_nonterminal_problem_needs_no_terminal_capture(self):
        with TemporaryDirectory() as temporary:
            _, held = self.export(Path(temporary), terminal=False, captured=False)
            self.assertIsNone(held["laid"].get("the_models_last_merge"))
            self.assertEqual(held["laid"]["fitting_answers"], ["example"])

    def test_full_tree_refusal_still_prevents_any_bundle(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "Round-two drift"):
                self.export(root, permitted=False)
            self.assertFalse((root / "problem.pt").exists())


if __name__ == "__main__":
    unittest.main()
