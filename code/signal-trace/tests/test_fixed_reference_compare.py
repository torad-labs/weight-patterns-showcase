"""What a declaration must say before a swept model is read against a field its sweep was not solved against. Made-up blocks only: the
arithmetic is whole_context_compare.compare's, which has its own tests."""
import copy
import unittest

from pipeline.weight_edit.fixed_reference_compare import OWN, SHARED, held

ORIGINAL, PRIMARY, REFERENCE = 'a' * 64, 'b' * 64, 'c' * 64


def blocks():
    shared = dict(protocol=dict(record='run/reader-protocol.json', sha256='7' * 64), sweep_record='sweep/swept.json', candidate_reading='reading', capture='.',
                  history_before='recordings', normalization=dict(model='model.gguf', tensors=dict(record='tensors.json', sha256='1' * 64), reference=dict(record='reference.json', sha256='2' * 64)))
    primary = dict(shared, target='runs/new/field', target_sha256=PRIMARY, control_score=dict(record='runs/new/original-score.json', sha256='3' * 64),
                   correspondence='correspondence.json', output='comparison')
    asked = dict(copy.deepcopy(shared), target='runs/base/mates', target_sha256=REFERENCE, control_score=dict(record='runs/score/mates-score.json', sha256='4' * 64),
                 correspondence='matched-reference/correspondence.json', output='matched-reference/comparison')
    state = dict(kind='state', sha256='5' * 64)
    frozen = dict(sweep=dict(original_sha256=ORIGINAL, target_sha256=PRIMARY, matrices=['first', 'second']),
                  matrices=[dict(matrix='first', state_after=dict(kind='state', sha256='6' * 64)), dict(matrix='second', state_after=state)],
                  last_state=dict(every_other_byte_is_the_originals=True, identity=state, model_sha256='d' * 64))
    return asked, primary, frozen


class Held(unittest.TestCase):
    def test_a_reference_field_with_its_own_records_and_the_primarys_reading_is_taken(self):
        asked, primary, frozen = blocks()
        self.assertEqual(held(asked, primary, frozen, ORIGINAL)['model_sha256'], 'd' * 64)

    def test_a_second_capture_protocol_or_normalization_is_refused(self):
        for name in SHARED:
            with self.subTest(name=name):
                asked, primary, frozen = blocks()
                asked[name] = 'another'
                with self.assertRaisesRegex(ValueError, f"The diagnostic's {name} is not the primary comparison's"):
                    held(asked, primary, frozen, ORIGINAL)
                del asked[name]
                with self.assertRaises(ValueError):
                    held(asked, primary, frozen, ORIGINAL)

    def test_the_sweeps_own_field_score_record_or_folder_is_refused(self):
        for name in OWN:
            with self.subTest(name=name):
                asked, primary, frozen = blocks()
                asked[name] = primary[name]
                with self.assertRaisesRegex(ValueError, f"The diagnostic's {name} must be its own"):
                    held(asked, primary, frozen, ORIGINAL)
                asked[name] = None
                with self.assertRaises(ValueError):
                    held(asked, primary, frozen, ORIGINAL)

    def test_a_sweep_of_another_model_or_solved_against_another_field_is_refused(self):
        for change in (lambda frozen: frozen['sweep'].update(original_sha256='e' * 64), lambda frozen: frozen['sweep'].update(target_sha256=REFERENCE)):
            asked, primary, frozen = blocks()
            change(frozen)
            with self.assertRaisesRegex(ValueError, "not the declared sweep from the original against the run's primary target"):
                held(asked, primary, frozen, ORIGINAL)

    def test_a_partial_sweep_or_a_last_state_that_is_not_the_records_is_refused(self):
        asked, primary, frozen = blocks()
        frozen['matrices'].pop()
        with self.assertRaisesRegex(ValueError, 'A partial sweep'):
            held(asked, primary, frozen, ORIGINAL)
        for change in (lambda frozen: frozen['last_state'].update(every_other_byte_is_the_originals=False), lambda frozen: frozen['last_state'].update(identity=dict(kind='state', sha256='9' * 64))):
            asked, primary, frozen = blocks()
            change(frozen)
            with self.assertRaisesRegex(ValueError, 'Frozen final state'):
                held(asked, primary, frozen, ORIGINAL)


if __name__ == '__main__':
    unittest.main()
