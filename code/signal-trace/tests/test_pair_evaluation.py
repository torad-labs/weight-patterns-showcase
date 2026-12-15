"""Only the fixed closed model can enter the prospectively chosen other-answer reading."""
import json
from pathlib import Path
import tempfile
import unittest
from typing import Any

from pipeline.weight_edit import pair_evaluation
from pipeline.weight_edit.functional_reading import digest


class PairEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp')
        self.root = Path(self.tmp.name)
        self.measurement = dict(complete=True, ended=True, outside=0, model_sha256='m', reference_sha256='r')
        self.proposed: dict[str, Any] = dict(cases={'record': 'cases.json', 'sha256': 'c'},
                             reader_protocol={'record': 'protocol.json', 'sha256': 'p'},
                             members=['other-wrong', 'other-correct'])
        self.closure: dict[str, Any] = dict(closure=True, updates=2, model_file='closed.gguf', model_sha256='m',
                            reference_sha256='r', protocol=self.proposed)
        self.declaration: dict[str, Any] = dict(reference={'sha256': 'r'}, functional_loop=dict(
            acquisition='native-events-only', first_state=dict(file='closed.gguf', model_sha256='m'),
            cases=dict(self.proposed['cases']), reader_protocol=dict(self.proposed['reader_protocol']),
            training_members=list(self.proposed['members'])))
        self.bind()

    def tearDown(self):
        self.tmp.cleanup()

    def bind(self):
        measured = self.root / 'measurement.json'
        measured.write_text(json.dumps(self.measurement))
        self.closure['measurement'] = dict(record=measured.name, sha256=digest(measured))
        closed = self.root / 'closure.json'
        closed.write_text(json.dumps(self.closure))
        self.declaration['closure_source'] = dict(record=closed.name, sha256=digest(closed))

    def test_closed_model_and_predeclared_population_are_admitted(self):
        actual = pair_evaluation.admitted(self.root, self.declaration)
        self.assertEqual(actual['model_sha256'], 'm')

    def test_a_numerical_stall_or_partial_trace_cannot_open_other_answers(self):
        for field, value in (('complete', False), ('ended', False), ('outside', 1)):
            with self.subTest(field=field):
                self.measurement = dict(complete=True, ended=True, outside=0,
                                        model_sha256='m', reference_sha256='r') | {field: value}
                self.bind()
                with self.assertRaisesRegex(ValueError, 'closure'):
                    pair_evaluation.admitted(self.root, self.declaration)

    def test_a_model_or_reference_cannot_be_selected_after_closure(self):
        self.declaration['functional_loop']['first_state']['model_sha256'] = 'another'
        with self.assertRaisesRegex(ValueError, 'closed model'):
            pair_evaluation.admitted(self.root, self.declaration)

    def test_a_measurement_from_another_model_or_reference_is_not_closure(self):
        for field in ('model_sha256', 'reference_sha256'):
            with self.subTest(field=field):
                original = self.measurement[field]
                self.measurement[field] = 'another'
                self.bind()
                with self.assertRaisesRegex(ValueError, 'closed model'):
                    pair_evaluation.admitted(self.root, self.declaration)
                self.measurement[field] = original

    def test_a_favorable_subset_cannot_replace_the_originally_declared_population(self):
        self.declaration['functional_loop']['training_members'] = ['other-wrong']
        with self.assertRaisesRegex(ValueError, 'fixed before'):
            pair_evaluation.admitted(self.root, self.declaration)


if __name__ == '__main__':
    unittest.main()
