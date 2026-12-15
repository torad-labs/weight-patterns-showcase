"""Native acquisition is bound to actual joint reached states, not invented sweeps."""
import importlib.util
import json
from typing import Any
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline.weight_edit import functional_capture as capture, functional_install
from pipeline.weight_edit.functional_reading import digest
from tests.test_gap_state import Made


class CaptureBindingTests(Made, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.declared = self.root / 'run'
        self.declared.mkdir()
        self.cohort = self.root / 'cohort'
        self.cohort.mkdir()
        self.start = self.working()
        self.names = list(self.bindings)
        protocol = self.root / 'protocol.json'
        protocol.write_text(json.dumps(dict(instruments={})))
        self.declaration: dict[str, Any] = dict(functional_loop=dict(
            cohort='cohort', history_before='recordings', matrices=self.names,
            first_state=dict(file=self.start.file.name, model_sha256=str(self.start.kept()['model_sha256'])),
            reader_protocol=dict(record=protocol.name, sha256=digest(protocol))))

    def named_selection(self):
        file = self.declared / 'training-cases.json'
        file.write_text(json.dumps(dict(format='whole-gap-cases/1', role='fitting-named',
                                        cohort='cohort', ids=['wrong-one'], groups={'wrong-one': 'wrong'})))
        binding = dict(record=str(file.relative_to(self.root)), sha256=digest(file))
        self.declaration['functional_loop'].update(cases=binding, training_members=['wrong-one'])
        protocol = self.root / 'protocol.json'
        protocol.write_text(json.dumps(dict(instruments={}, cases=dict(
            role='fitting-named', manifest_sha256=binding['sha256']))))
        self.declaration['functional_loop']['reader_protocol']['sha256'] = digest(protocol)
        return file

    def test_one_declared_fitting_prompt_is_admitted_by_manifest_identity(self):
        file = self.named_selection()
        spec = self.declaration['functional_loop']
        made = capture.admitted(self.root, self.declared, self.declaration, self.cohort,
                                spec['first_state']['model_sha256'], 'recordings',
                                self.declared / 'loop/1/capture/own', 1, case_manifest=file)
        self.assertEqual(made['training_members'], ['wrong-one'])
        self.assertEqual(made['cases_sha256'], spec['cases']['sha256'])
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.admit(1, spec['first_state']['model_sha256'])

    def test_environment_cannot_substitute_another_selection_or_expand_the_declared_one(self):
        file = self.named_selection()
        spec = self.declaration['functional_loop']
        args = (self.root, self.declared, self.declaration, self.cohort,
                spec['first_state']['model_sha256'], 'recordings',
                self.declared / 'loop/1/capture/own', 1)
        with self.assertRaisesRegex(ValueError, 'manifest'):
            capture.admitted(*args, case_manifest=self.root / 'different.json')
        spec['training_members'] = ['wrong-one', 'another']
        with self.assertRaisesRegex(ValueError, 'members'):
            capture.admitted(*args, case_manifest=file)

    def admit(self, number, model_sha):
        return capture.admitted(self.root, self.declared, self.declaration, self.cohort, model_sha,
                                'recordings', self.declared / 'loop' / str(number) / 'capture/own', number)

    def test_first_capture_uses_the_declared_start_without_a_sweep_record(self):
        result = self.admit(1, self.declaration['functional_loop']['first_state']['model_sha256'])
        self.assertEqual(result['pass_number'], 1)
        self.assertEqual(result['starts_from']['file'], self.start.file.name)
        self.assertFalse((self.declared / 'sweep').exists())

    def test_actual_capture_entry_routes_functional_states_without_loading_the_legacy_sweep(self):
        (self.declared / 'declaration.json').write_text(json.dumps(self.declaration))
        file = Path(__file__).resolve().parents[3] / 'records/development/2026-11-12-path-forward/capture_bound.py'
        spec = importlib.util.spec_from_file_location('capture_bound_for_joint_test', file)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        made = module.admitted(self.root, self.declared, self.declaration, self.cohort,
                               self.declaration['functional_loop']['first_state']['model_sha256'],
                               'recordings', self.declared / 'loop/1/capture/own', 1)
        self.assertTrue(made['functional_state'])
        selection = self.named_selection()
        with patch.dict('os.environ', {'CASES': str(selection)}):
            made = module.admitted(self.root, self.declared, self.declaration, self.cohort,
                                   self.declaration['functional_loop']['first_state']['model_sha256'],
                                   'recordings', self.declared / 'loop/1/capture/own', 1)
        self.assertEqual(made['training_members'], ['wrong-one'])
        with self.assertRaisesRegex(ValueError, 'numbered'):
            module.admitted(self.root, self.declared, self.declaration, self.cohort,
                            self.declaration['functional_loop']['first_state']['model_sha256'],
                            'recordings', self.declared / 'loop/1/capture/own')

    def test_next_capture_requires_a_whole_published_joint_state_and_its_hash(self):
        at = self.declared / 'loop/1'
        at.mkdir(parents=True)
        output = at / 'model.gguf'
        made = functional_install.install(self.start, str(self.start.kept()['model_sha256']), self.names,
                                          {name: self.other(name, 11).T for name in self.names}, output)
        pointer = dict(format='functional-reached-state/1', step=1,
                       file=str(output.relative_to(self.root)), model_sha256=made['model_sha256'],
                       joint_sha256=digest(functional_install.manifest(output)))
        (at / 'reached.json').write_text(json.dumps(pointer))
        result = self.admit(2, made['model_sha256'])
        self.assertEqual(result['starts_from']['file'], pointer['file'])
        with self.assertRaisesRegex(ValueError, 'model'):
            self.admit(2, '0' * 64)

    def test_an_unfinished_or_missing_joint_update_cannot_admit_a_next_capture(self):
        with self.assertRaisesRegex(ValueError, 'reached'):
            self.admit(2, '0' * 64)

    def test_another_cohort_history_or_output_cannot_reuse_the_admission(self):
        args = (self.root, self.declared, self.declaration, self.cohort,
                self.declaration['functional_loop']['first_state']['model_sha256'])
        with self.assertRaisesRegex(ValueError, 'history'):
            capture.admitted(*args, 'another-history', self.declared / 'loop/1/capture/own', 1)
        with self.assertRaisesRegex(ValueError, 'capture'):
            capture.admitted(*args, 'recordings', self.root / 'outside', 1)

    def test_changed_protocol_cannot_silently_rebind_acquisition(self):
        (self.root / 'protocol.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'sha256'):
            self.admit(1, self.declaration['functional_loop']['first_state']['model_sha256'])


if __name__ == '__main__':
    unittest.main()
