"""Pristine admission accepts only a measured stock generation zero."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from pipeline.weight_edit import final_experiment as baseline, group_development_origin as origin


class PristineOriginTest(TestCase):
    def setUp(self):
        scratch = self.enterContext(TemporaryDirectory())
        self.root = Path(scratch).resolve()
        self.folder = self.root / 'runs' / 'stock-origin'
        self.folder.mkdir(parents=True)
        self.enterContext(mock.patch.multiple(baseline, ROOT=self.root, RUNS=self.folder.parent))
        program = self.folder / 'materialize.py'
        program.write_text('pass\n')
        self.enterContext(mock.patch.object(origin, '__file__', str(program)))
        self.program = baseline.binding(program)
        self.stock = self.write('stock.gguf', {'stock': True})
        self.cases = self.write('cases.json', [{'id': 'example', 'tokens': [1, 2], 'max_tokens': 3}])
        self.lineage = {
            'eta': 0.5, 'original_model': self.stock,
            'reference': self.write('reference.json', {}),
            'native_reading': self.write('native-reading.json', {}),
            'native_inputs': self.write('native-inputs.json', {'member': 'example'}),
            'loss_identity': {'loss_version': 'example'},
        }
        self.declaration = self.write('declaration.json', self.lineage | {
            'operation': 'joint-pristine-stock-origin', 'cases': self.cases, 'program': self.program,
        })
        self.revision = dict(kind='native-working-revision/1', run='runs/stock-origin', generation=0,
                             original_sha256=self.stock['sha256'])
        self.capture = self.write('loop/0/capture/capture.json', dict(model_identity=self.revision, cases=self.cases))
        self.observed = dict(model_identity=self.revision, step=0, generation=0, previous_measurement=None,
                             complete=True, ended=True, merges=105, member='example', capture=self.capture,
                             loss_identity=self.lineage['loss_identity'])
        self.state = dict(format='full-native-state/1', status='complete', iteration=0, model_identity=self.revision,
                          base_identity={'file': self.stock['record'], 'model_sha256': self.stock['sha256']},
                          inventory_identity={'sha256': 'example'}, transition=None)
        payload = self.write('final-checkpoint/native.bin', {'tensor': 1})
        empty = self.folder / 'final-checkpoint/remainder.f32'
        empty.touch()
        self.manifest = self.state | dict(complete=True, layout=[{'remainder': {'kind': 'zero'}}],
            native=dict(file='native.bin', bytes=(self.root / payload['record']).stat().st_size),
            remainder=dict(file='remainder.f32', bytes=0, sha256=baseline.digest(empty)))

    def write(self, name, value):
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return baseline.binding(path)

    def origin_binding(self):
        measurement = self.write('loop/0/measurement.json', self.observed)
        manifest = self.write('final-checkpoint/state.json', self.manifest)
        checkpoint = self.write('final-state.json', self.state | {
            'checkpoint': manifest, 'last_measurement': measurement,
            'eta': self.lineage['eta'], 'loss_identity': self.lineage['loss_identity'],
        })
        exit_record = self.write('launcher-exit.json', dict(status='completed_pristine_measurement',
            installed_updates=0, measurement=measurement, checkpoint=checkpoint))
        return self.write('origin.json', dict(format=origin.PRISTINE_FORMAT, declaration=self.declaration,
            checkpoint=checkpoint, measurement=measurement, capture=self.capture, exit_record=exit_record,
            stock_verified=self.stock, program=self.program))

    def test_admits_measured_stock(self):
        record = origin.checked_origin(self.origin_binding(), self.lineage, predecessor=self.folder)
        self.assertIn('pristine_exit', record)

    def test_rejects_old_or_incomplete_observation(self):
        self.observed['generation'] = 27
        with self.assertRaisesRegex(ValueError, 'measured unedited stock'):
            origin.checked_origin(self.origin_binding(), self.lineage)

    def test_rejects_different_origin(self):
        with self.assertRaisesRegex(ValueError, 'inside the declared predecessor'):
            origin.checked_origin(self.origin_binding(), self.lineage, predecessor=self.folder.parent / 'other')

    def test_rejects_optimizer_rows_on_pristine_checkpoint(self):
        self.manifest['layout'][0]['remainder'] = {'kind': 'rows', 'rows': [0]}
        with self.assertRaisesRegex(ValueError, 'nonzero remainder'):
            origin.checked_origin(self.origin_binding(), self.lineage)


class StockLineageContinuationTest(TestCase):
    def setUp(self):
        from pipeline.weight_edit import joint_stock_lineage
        self.lineage_reader = joint_stock_lineage
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.runs = self.root/'runs'
        self.enterContext(mock.patch.multiple(baseline,ROOT=self.root,RUNS=self.runs))
        self.seed = self.runs/'pristine'
        self.folder = self.runs/'first'
        stock = self.put(self.seed/'stock.json', {'model': 'test'})
        self.loss = {'version':'example'}
        self.lineage = dict(original_model=stock,eta=0.25,loss_identity=self.loss)
        self.policy=self.put(self.seed/'policy.json',{'target':'stock'})
        seed=self.put(self.seed/'final-state.json',{'status':'complete'})
        measurement=self.put(self.seed/'measurement.json',{'stock':True})
        self.origin={'origin':self.put(self.seed/'origin.json',{'stock':True}),'pristine_exit':True,
                     'checkpoint':seed,'measurement':measurement}
        self.enterContext(mock.patch.object(origin,'checked_origin',return_value=self.origin))
        self.prior=dict(operation='final-experiment-signed-group-contrast-training',
                        group_development_origin=self.origin,group_contrast=dict(primary='fit',policy=self.policy),
                        resume_checkpoint=seed,start_fresh=measurement,counter_semantics=dict(historical_predecessor=0),
                        **self.lineage)
        self.make_endpoint(self.folder,self.prior,3)

    def put(self,path,data):
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(data))
        return baseline.binding(path)

    def make_endpoint(self,folder,prior,step):
        self.put(folder/'declaration.json',prior)
        revision=dict(kind='native-working-revision/1',run=str(folder.relative_to(self.root)),generation=step,
                      original_sha256=prior['original_model']['sha256'])
        state=dict(format='full-native-state/1',status='complete',iteration=step,model_identity=revision,
                   base_identity=dict(file=prior['original_model']['record'],model_sha256=revision['original_sha256']),
                   inventory_identity='test',transition=None)
        manifest=self.put(folder/'final-checkpoint/state.json',dict(state,complete=True))
        observed=self.put(folder/'loop'/str(step)/'measurement.json',
                          dict(model_identity=revision,generation=step,step=step,complete=True,ended=True))
        group=self.put(folder/'loop'/str(step)/'group-measurement.json',
                       dict(model_identity=revision,generation=step,policy=self.policy,
                            members=[dict(id='fit',measurement=observed)],complete=False))
        state=self.put(folder/'final-state.json',dict(state,eta=prior['eta'],loss_identity=self.loss,
                       checkpoint=manifest,last_measurement=observed))
        exited=self.put(folder/'launcher-exit.json',dict(exit_code=0,installed_updates=step,last_measurement=observed))
        self.put(folder/'group-boundary.json',dict(installed_updates=step,state=state,launcher_exit=exited,
                                                   group_measurement=group))

    def successor(self,folder):
        line=self.lineage_reader.from_parent(folder,self.lineage)
        result=dict(self.prior,joint_stock_lineage=line,resume_checkpoint=line['checkpoint'],
                    start_fresh=line['measurement'],resume_predecessor_generation=line['local_updates'],
                    counter_semantics={'historical_predecessor':line['historical_updates']},
                    predecessor_exit={'record':line['exit']})
        del result['group_development_origin']
        return result

    def test_stock_origin_survives_two_sealed_continuations(self):
        successor=self.successor(self.folder)
        self.lineage_reader.check_successor(successor['joint_stock_lineage'],successor)
        self.assertEqual(successor['joint_stock_lineage']['origin'],self.origin['origin'])
        self.assertEqual(successor['resume_predecessor_generation'],3)
        self.assertNotEqual(successor['resume_checkpoint'],self.origin['checkpoint'])
        second=self.runs/'second'
        self.make_endpoint(second,successor,2)
        third=self.successor(second)
        self.assertEqual(third['counter_semantics']['historical_predecessor'],5)
        self.assertEqual(third['resume_predecessor_generation'],2)

    def test_refuses_substituted_policy_endpoint_or_optimizer_fraction(self):
        successor=self.successor(self.folder)
        for change in (dict(group_contrast={'policy':self.origin['origin']}),
                       dict(resume_checkpoint=self.origin['checkpoint']),dict(eta=0.5)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError,'same group objective'):
                self.lineage_reader.check_successor(successor['joint_stock_lineage'],dict(successor,**change))

    def test_refuses_removed_stock_origin(self):
        prior=dict(self.prior)
        del prior['group_development_origin']
        self.put(self.folder/'declaration.json',prior)
        with self.assertRaisesRegex(ValueError,'lacks its measured pristine'):
            self.lineage_reader.from_parent(self.folder,self.lineage)
