import unittest
from pipeline.acquisition.prepare_a_cases import make
from pipeline.acquisition.single_card_plan import build_plan, deficits, matched_members


class SingleCardAcquisitionTests(unittest.TestCase):
    def cases(self):
        return [make('f','a',3,6,1,12,3,'channel'),
                make('s','a',3,6,1,16,1,'channel'),
                make('s3','a',3,6,1,17,1,'channel'),
                make('s2','b',4,8,2,20,1,'channel')]

    def test_deficits_enumerate_physical_cells_and_both_outcomes(self):
        rows=deficits(self.cases(),{'f':'failure','s':'natural_numerical_success',
            's3':'natural_numerical_success','s2':'natural_numerical_success'})
        self.assertEqual([(r['cell'],r['need_failure'],r['need_success']) for r in rows],
                         [([3,6,1],1,0),([4,8,2],0,0)])
        self.assertEqual([r['matched_quota'] for r in rows], [2,0])

    def test_queue_spans_physical_range_and_uses_empirical_rate_for_its_prefix(self):
        cases=self.cases();roles={'f':'failure','s':'natural_numerical_success',
            's3':'natural_numerical_success','s2':'natural_numerical_success'}
        excluded=make('old','old',3,6,1,20,3,'channel')['prompt']
        plan=build_plan(cases,roles,{excluded})
        candidates=plan['candidates'];self.assertTrue(candidates)
        self.assertEqual(len({c['prompt'] for c in candidates}),len(candidates))
        self.assertFalse({c['prompt'] for c in candidates}&({excluded}|{c['prompt'] for c in cases}))
        for c in candidates:
            p=c['parameters'];self.assertIn((p['m'],p['v'],p['drop']),{(3,6,1),(4,8,2)})
            total=p['m']*p['v']**2/2+10*p['m']*p['drop']
            self.assertGreater(p['loss'],0);self.assertLess(p['loss'],total)
            self.assertGreater(p['rise'],0)
            self.assertLessEqual(p['rise'],c['expected']['availableJ']//(10*p['m'])+1)
            self.assertEqual(c['template'],'channel');self.assertEqual(c['max_tokens'],768)
            self.assertFalse(any(k.startswith('teacher_') for k in c))
        self.assertGreater(max(c['parameters']['loss'] for c in candidates),20)
        self.assertEqual({c['expected']['answer'] for c in candidates},{'YES','NO'})
        first=next(c for c in plan['cells'] if c['cell']==[3,6,1])
        self.assertEqual(first['planned_draws'],3) # one missing failure / (one failure in three)
        zero=next(c for c in plan['cells'] if c['cell']==[4,8,2])
        self.assertEqual(zero['rate_based_draws'],0)
        self.assertEqual(zero['planned_draws'],0)

    def test_missing_either_class_has_no_search_or_negative_deficit(self):
        cases=self.cases()
        for role in ('failure','natural_numerical_success','other_failure'):
            with self.subTest(role=role):
                plan=build_plan(cases,{c['id']:role for c in cases},set())
                self.assertEqual(plan['initial_screening_ceiling'],0)
                self.assertEqual(plan['conditional_matched_per_class'],0)
                self.assertEqual(plan['initial_match_deficit'],0)

    def test_matching_has_equal_cell_counts_and_reports_surplus_without_pair_targets(self):
        cases=self.cases()+[make('newf','a',3,6,1,13,2,'channel'),
                           make('extra','a',3,6,1,14,2,'channel')]
        roles={'f':'failure','newf':'failure','extra':'failure',
               's':'natural_numerical_success','s3':'natural_numerical_success',
               's2':'natural_numerical_success'}
        match=matched_members(cases,roles,['f','s','s3','s2','newf','extra'])
        self.assertEqual(match['failure'],['f','newf'])
        self.assertEqual(match['natural_numerical_success'],['s','s3'])
        self.assertEqual(set(match['unmatched']),{'extra','s2'})

    def test_generation_order_does_not_depend_on_input_list_order(self):
        cases=self.cases();roles={'f':'failure','s':'natural_numerical_success',
            's3':'natural_numerical_success','s2':'natural_numerical_success'}
        self.assertEqual(build_plan(cases,roles,set()),build_plan(list(reversed(cases)),roles,set()))


if __name__=='__main__':unittest.main()
