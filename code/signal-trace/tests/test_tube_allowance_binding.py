"""A run's declared allowance is bound to the reference its bounds are read from.

The reference is frozen with the allowance it was made under. A declaration that
names another one, in the run itself or in a later sweep of its chain, is refused
before any bound is read; a later sweep that names none is held to its chain's.
Loads the production functions by name and reads real files; no model, no card.
"""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np

ROWS, APART = 'the rows', 'the mean and the rows apart'
WANTED = ('allowance_of', 'anchor', 'allowance_held', 'bounds_of')


class OnNoCard:
    def __init__(self, values):
        self.values = values

    def to(self, device):
        return self.values


class AllowanceBinding(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runs = Path(self.temp.name)
        source = Path(__file__).resolve().parents[1] / 'pipeline/weight_edit/tube.py'
        definitions: list[ast.stmt] = [node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name in WANTED]
        self.assertEqual(len(definitions), len(WANTED))
        scope: dict[str, Any] = dict(json=json, np=np, ROUND_TWO_RUNS=self.runs, DEVICE=None, ALLOWANCES=(ROWS, APART), MEANS=('direction_mean', 'size_mean'),
                                     torch=SimpleNamespace(from_numpy=OnNoCard), Bounds=lambda *values: values)
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), scope)
        self.bounds_of, self.allowance_held = scope['bounds_of'], scope['allowance_held']

    def run_with(self, name, declared=None, starts_from=None, reference=None, means=None):
        """A run folder: its declaration, and, where `reference` is given, a reference whose index names that allowance (None in a tuple: an index
        made before the allowances had names) and whose one merge holds the means' bounds or not."""
        run = self.runs / name
        run.mkdir()
        declaration = {}
        if declared is not None:
            declaration['allowance'] = declared
        if starts_from is not None:
            declaration['starts_from'] = starts_from
        (run / 'declaration.json').write_text(json.dumps(declaration))
        if reference is not None:
            (run / 'reference').mkdir()
            named = reference[0]
            (run / 'reference' / 'index.json').write_text(json.dumps({} if named is None else {'allowance': named}))
            arrays: dict[str, Any] = dict(gap=np.zeros((2, 3)), chance=np.zeros(2), direction=np.ones((2, 2)), size=np.ones((2, 2)), question=np.ones(4), question_size=np.ones(4))
            if (named == APART) if means is None else means:
                arrays.update(direction_mean=np.ones((2, 2)), size_mean=np.ones((2, 2)))
            with open(run / 'reference' / 'attention-0.npz', 'wb') as file:
                np.savez(file, **arrays)
        return run

    def families(self, run):
        bounds, questions = self.bounds_of(run, 'attention', 0, np.array([True, False, True, False]))
        self.assertEqual(sorted(questions), ['question', 'question_size'])
        return len(bounds)

    def test_a_reference_made_before_the_names_is_the_rows(self):
        run = self.run_with('first', reference=(None,))
        self.assertEqual(self.allowance_held(run), ROWS)
        self.assertEqual(self.families(run), 4)

    def test_a_run_declared_apart_reads_the_means_bounds_of_its_own_reference(self):
        run = self.run_with('apart', declared=APART, reference=(APART,))
        self.assertEqual(self.allowance_held(run), APART)
        self.assertEqual(self.families(run), 6)

    def test_a_declaration_apart_over_its_own_rows_reference_is_refused(self):
        run = self.run_with('mixed', declared=APART, reference=(None,))
        with self.assertRaises(ValueError):
            self.bounds_of(run, 'attention', 0, np.array([True] * 4))

    def test_a_declaration_of_the_rows_over_its_own_apart_reference_is_refused(self):
        for declared in (ROWS, None):   # named, or left out: a run's own declaration that names none has the first
            with self.subTest(declared=declared):
                run = self.run_with(f'mixed-{declared}', declared=declared, reference=(APART,))
                with self.assertRaises(ValueError):
                    self.bounds_of(run, 'attention', 0, np.array([True] * 4))

    def test_a_later_sweep_that_names_none_is_held_to_its_chains(self):
        self.run_with('first', declared=APART, reference=(APART,))
        later = self.run_with('later', starts_from='first')
        self.assertEqual(self.allowance_held(later), APART)
        self.assertEqual(self.families(later), 6)

    def test_a_later_sweep_cannot_declare_another_allowance_than_its_chains(self):
        self.run_with('rows-first', reference=(None,))
        self.run_with('apart-first', declared=APART, reference=(APART,))
        for name, declared, first in (('apart-over-rows', APART, 'rows-first'), ('rows-over-apart', ROWS, 'apart-first')):
            with self.subTest(name=name):
                later = self.run_with(name, declared=declared, starts_from=first)
                with self.assertRaises(ValueError):
                    self.bounds_of(later, 'attention', 0, np.array([True] * 4))

    def test_a_reference_whose_files_disagree_with_its_index_is_refused(self):
        for name, named, means in (('index-apart-files-rows', APART, False), ('index-rows-files-apart', None, True)):
            with self.subTest(name=name):
                run = self.run_with(name, declared=APART if named == APART else None, reference=(named,), means=means)
                with self.assertRaises(ValueError):
                    self.bounds_of(run, 'attention', 0, np.array([True] * 4))

    def test_an_unknown_allowance_is_refused(self):
        run = self.run_with('unknown', declared='something else', reference=(None,))
        with self.assertRaises(ValueError):
            self.allowance_held(run)


if __name__ == '__main__':
    unittest.main()
