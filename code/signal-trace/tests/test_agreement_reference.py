"""Original-only agreement bands survive serialization and recipient exclusion."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.weight_edit import agreement_reference as reference


class ReferenceTests(unittest.TestCase):
    def test_serialized_extrema_equal_direct_leave_recipient_out(self):
        names = ['a', 'b', 'c', 'd']
        relations = {name: {domain: np.full((3, 2, 3), i, dtype=np.float32)
                            for domain in ('question', 'answer')} for i, name in enumerate(names)}
        paths = lambda axis, donor, domain: np.array([[0, 0], [1, 1], [2, 2]])
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            reference.compile_arrays(Path(tmp), names, relations, paths, chunk=2, source={'kind': 'fixture'})
            bank = reference.Bank(tmp)
            for axis in names:
                for recipient in [None] + [name for name in names if name != axis]:
                    lower, upper, support = bank.bounds(axis, recipient, 'answer')
                    kept = [relations[name]['answer'] for name in names if name not in (axis, recipient)]
                    np.testing.assert_array_equal(lower, np.min(kept, axis=0))
                    np.testing.assert_array_equal(upper, np.max(kept, axis=0))
                    self.assertTrue(support.all())
            with self.assertRaisesRegex(ValueError, 'own original'):
                bank.bounds('a', 'a', 'answer')

    def test_original_witness_multiplicity_keeps_extrema_without_cancellation(self):
        names = ['axis', 'one', 'two']
        relations = {
            'axis': {'answer': np.zeros((1, 1, 2), np.float32)},
            'one': {'answer': np.array([[[0, 4]], [[4, 8]]], np.float32)},
            'two': {'answer': np.array([[[3, 5]]], np.float32)},
        }
        def paths(axis, donor, domain):
            if len(relations[axis][domain]) == 1:
                return np.array([[i, 0] for i in range(len(relations[donor][domain]))])
            return np.array([[0, i] for i in range(len(relations[axis][domain]))])
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            reference.compile_arrays(Path(tmp), names, relations, paths, chunk=1, source={'kind': 'fixture'})
            lower, upper, supported = reference.Bank(tmp).bounds('axis', None, 'answer')
            np.testing.assert_array_equal(lower, [[[0, 4]]])
            np.testing.assert_array_equal(upper, [[[4, 8]]])
            self.assertTrue(supported.all())

    def test_modified_reference_bytes_are_refused_before_loading(self):
        names = ['a', 'b', 'c']
        relations = {name: {'answer': np.zeros((2, 1, 2), np.float32)} for name in names}
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            reference.compile_arrays(Path(tmp), names, relations,
                                     lambda *args: np.array([[0, 0], [1, 1]]), chunk=1, source={'kind': 'fixture'})
            bank = reference.Bank(tmp)
            bank.bounds('a', None, 'answer')
            path = Path(tmp) / 'axes/a/answer/lower.npy'
            values = np.load(path)
            values[...] = -1
            np.save(path, values)
            with self.assertRaisesRegex(ValueError, 'changed|sha256'):
                bank.bounds('a', None, 'answer')

    def test_missing_original_witness_path_is_refused(self):
        names = ['a', 'b', 'c']
        relations = {name: {'answer': np.zeros((2, 1, 2), np.float32)} for name in names}
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            with self.assertRaisesRegex(ValueError, 'cover'):
                reference.compile_arrays(Path(tmp), names, relations,
                                         lambda *args: np.array([[0, 0]]), chunk=1, source={'kind': 'fixture'})


if __name__ == '__main__':
    unittest.main()
