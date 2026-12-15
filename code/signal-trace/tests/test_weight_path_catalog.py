"""Recorded shared-cache fanout and tied-weight uses survive the analysis join."""
import unittest

from pipeline.observation.catalog_a_weight_paths import catalog_documents


class WeightPathCatalogTest(unittest.TestCase):
    def test_keeps_all_cache_branches_and_distinguishes_tied_output_use(self):
        connections = [dict(layer=14, kind='attention'), dict(layer=19, kind='attention')]
        weights = ['blk.14.attn_k.weight', 'blk.19.attn_output.weight', 'token_embd.weight']
        schema = [dict(operation='MUL_MAT', name=n, ports=[dict(weight=n)]) for n in weights]
        schema.append(dict(operation='GET_ROWS', name='embd', ports=[dict(weight=weights[2])]))
        records = [dict(weight=dict(name=n, native_type='bf16', shape=[2,2,1,1], offset_bytes=i*8, bytes=8),
                        template='schema', node=i, prediction=5, execution=6, first_merges=m)
                   for i,(n,m) in enumerate(zip(weights,[[0,1],[1],[]]))]
        document = dict(summary=dict(case='one', gpu=0), records=records,
                        templates={'schema':dict(schema=schema,connections=connections)})
        result=catalog_documents([document])
        self.assertEqual(result['merges'][1]['projections'],weights[:2])
        self.assertEqual(result['projections'][weights[0]]['first_merges'],[0,1])
        self.assertEqual(result['projections'][weights[2]]['first_merges'],[])
        self.assertEqual(result['other_weighted_uses'][0]['weight'],weights[2])
        self.assertEqual(result['other_weighted_uses'][0]['operation'],'GET_ROWS')
        self.assertEqual(result['coverage']['prediction_observations'],1)
        self.assertEqual(result['coverage']['matrix_occurrences'],3)

    def test_rejects_conflating_different_native_weight_bindings(self):
        from copy import deepcopy
        record=dict(weight=dict(name='w',native_type='bf16',shape=[2,2,1,1],offset_bytes=0,bytes=8),
                    template='s',node=0,prediction=5,execution=6,first_merges=[0])
        document=dict(summary=dict(case='one',gpu=0),records=[record],
                      templates={'s':dict(schema=[dict(operation='MUL_MAT',name='out',ports=[dict(weight='w')])],
                                         connections=[dict(layer=0,kind='attention')])})
        changed=deepcopy(document);changed['summary']['case']='two'
        changed['records'][0]['weight']['offset_bytes']=8
        with self.assertRaisesRegex(ValueError,'Native binding'):
            catalog_documents([document,changed])


if __name__=='__main__':
    unittest.main()
