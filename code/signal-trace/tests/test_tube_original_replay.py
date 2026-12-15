"""Original-only replay must not need an editable model or its bindings.

Exercise the production read_merges entrypoint through binding selection using
real metadata files; stop at the native-pass boundary, without loading a model.
"""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
import unittest


class AtNativePass(Exception):
    pass


class OriginalReplayBindings(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run_dir = self.root / 'run'
        self.run_dir.mkdir()
        self.original = self.root / 'original.gguf'
        tensors = self.root / 'tensors.json'
        tensors.write_text(json.dumps({'blk.0.attn_output.weight': {'identity': 'original'}}))
        (self.root / 'members.json').write_text(json.dumps({'axis_steps': 1}))
        source = Path(__file__).resolve().parents[1] / 'pipeline/weight_edit/tube.py'
        definition = next(node for node in ast.parse(source.read_text()).body
                          if isinstance(node, ast.FunctionDef) and node.name == 'read_merges')

        def native_pass(model, run, name, picked, layers, weights):
            raise AtNativePass(weights(0, 'attention'))

        scope: dict[str, Any] = dict(json=json, ORIGINAL_MODEL=self.original,
                     ladder=SimpleNamespace(TENSORS=tensors, CORRESPONDENCE=self.root,
                         cohort=lambda run: (None, [], {'layers': [0]}),
                         matrix_in=lambda model, binding: binding['identity'],
                         weights_of=lambda tensors, layer, kind: (None, None, 'scale')),
                     Layout=lambda *args: None, KINDS={'attention': (None, 'attn_output')},
                     passes=native_pass)
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), 'exec'), scope)
        self.read_merges = scope['read_merges']

    def bindings(self):
        folder = self.run_dir / 'model'
        folder.mkdir()
        (folder / 'bindings.json').write_text(json.dumps({'blk.0.attn_output.weight': {'identity': 'edited'}}))

    def reaches_native_pass_with(self, model, expected):
        with self.assertRaises(AtNativePass) as reached:
            self.read_merges(self.run_dir, model, 'reading', [], None)
        self.assertEqual(reached.exception.args[0], (expected, 'scale'))

    def test_original_replay_needs_no_model_setup(self):
        self.reaches_native_pass_with(self.original, 'original')

    def test_original_replay_ignores_edited_bindings(self):
        self.bindings()
        self.reaches_native_pass_with(self.original, 'original')

    def test_edited_replay_uses_its_own_bindings(self):
        self.bindings()
        self.reaches_native_pass_with(self.root / 'edited.gguf', 'edited')

    def test_edited_replay_does_not_fall_back_to_original_bindings(self):
        with self.assertRaises(FileNotFoundError):
            self.read_merges(self.run_dir, self.root / 'edited.gguf', 'reading', [], None)


if __name__ == '__main__':
    unittest.main()
