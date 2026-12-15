"""An accepted joint update becomes a new native file, never a partial reached state."""
import json
import unittest
from typing import cast

import numpy as np

from pipeline.weight_edit import functional_install
from tests.test_gap_state import Made


class JointInstallTests(Made, unittest.TestCase):
    def test_all_declared_matrices_are_installed_in_native_layout_without_touching_start(self):
        start = self.working()
        initial = cast(str, start.kept()['model_sha256'])
        names = tuple(self.bindings)
        updates = {name: self.other(name, index + 10).T for index, name in enumerate(names)}
        out = self.root / 'steps/1/joint.bin'
        result = functional_install.install(start, initial, names, updates, out)
        self.assertEqual(cast(str, start.kept()['model_sha256']), initial)
        self.assertNotEqual(result['model_sha256'], initial)
        self.assertEqual(result['status'], 'complete')
        taken = functional_install.load(out, result['model_sha256'], names)
        self.assertEqual(taken['matrices'], list(names))
        state = type(start).taken_up(out, self.original, self.bindings)
        for name in names:
            np.testing.assert_array_equal(state.held(name), updates[name].T)

    def test_missing_matrix_cannot_publish_a_partial_joint_state(self):
        start = self.working()
        names = tuple(self.bindings)
        out = self.root / 'joint.bin'
        with self.assertRaisesRegex(ValueError, 'every'):
            functional_install.install(start, cast(str, start.kept()['model_sha256']), names,
                                       {names[0]: self.matrices[names[0]].T}, out)
        self.assertFalse(out.exists())

    def test_unfinished_or_different_native_file_is_not_a_reached_state(self):
        start = self.working()
        names = tuple(self.bindings)
        out = self.root / 'joint.bin'
        result = functional_install.install(start, cast(str, start.kept()['model_sha256']), names,
                                            {name: self.matrices[name].T for name in names}, out)
        manifest = functional_install.manifest(out)
        record = json.loads(manifest.read_text())
        record['status'] = 'writing'
        manifest.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'complete'):
            functional_install.load(out, result['model_sha256'], names)


if __name__ == '__main__':
    unittest.main()
