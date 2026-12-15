from pathlib import Path
import sys,unittest,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from challenger_test3 import queue_summary, dose, ledger

class Evidence(unittest.TestCase):
    def test_an_order_and_its_opposite_question_both_have_to_work(self):
        people=['Ada','Bea','Cy','Dee']
        common=dict(domain='one',ops=['same'],names=people,ask_p='Ada',truth={'st3_true':people})
        panel={key:dict(common,pos_ask=i) for i,key in enumerate(('a','b'),1)}
        # Two consistent verdicts, but changing the position query moved the order.
        rows={'a':dict(ended=True,got_ord=people,got_verd='YES'),
              'b':dict(ended=True,got_ord=people[::-1],got_verd='NO')}
        summary=queue_summary(panel,rows)
        self.assertEqual(summary['consistent'],2)
        self.assertEqual(summary['both_exact'],[])
        self.assertEqual(summary['different_orders'],[['a','b']])

    def test_matching_an_operand_shift_does_not_establish_correct_totals(self):
        rows=json.loads((Path(__file__).parent/'carbon_test5_round3a_results.json').read_text())
        w=rows['live_generation_arms']['quiet_star_201matrices']['conditional_30']['per_case_30']
        z=ledger(w)
        self.assertIn('cond05',z['active_correct_shift_wrong_base'])
        self.assertNotIn('cond05',z['whole_groups'])

    def test_a_median_does_not_certify_every_row(self):
        rows=json.loads((Path(__file__).parent/'carbon_test5_round3a_results.json').read_text())
        z=dose(rows['part2_post_bf16_matched_dose_2x2']['per_matrix_69'])
        self.assertIn('0f',z['postBF16_scalar_matched']['unequal_as_printed'])

if __name__=='__main__':unittest.main()
