import unittest

from pipeline.overlap.same_card import error_stage


class ErrorPositionTests(unittest.TestCase):
    def test_wrong_token_prediction_is_not_conditioned_on_itself(self):
        label = {'first_quantitative_error': {
            'statement_first_decision': 10,
            'first_wrong_operator': {'decision': 15},
            'first_error_conditioned_decision': 16}}
        self.assertEqual(error_stage(label, 9), 'before_statement')
        self.assertEqual(error_stage(label, 10), 'statement_before_wrong_token')
        self.assertEqual(error_stage(label, 14), 'statement_before_wrong_token')
        self.assertEqual(error_stage(label, 15), 'wrong_token_prediction')
        self.assertEqual(error_stage(label, 16), 'error_conditioned')

    def test_success_has_no_invented_error_boundary(self):
        self.assertEqual(error_stage({'first_quantitative_error': None}, 100),
                         'no_target_error')


if __name__ == '__main__':
    unittest.main()
