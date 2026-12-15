"""A declared native comparison binds control, changed history and original source."""
import copy
import json
import shutil
import tempfile
import unittest
from typing import Any

import numpy as np
from pathlib import Path

from pipeline.weight_edit import gap_targets
from pipeline.weight_edit.whole_context_score import NativeReading, score
from pipeline.weight_edit.whole_context_compare import compare
from tests import test_whole_context_score as base


class NativeComparisonTests(unittest.TestCase):
    def fixture(self, root, changed=False):
        folder, target, normal, record = base.WholeContextScoreTests().fixture(root)
        control = NativeReading(folder)
        targets = gap_targets.read(target, root)
        cached = score(control, targets, normal)
        candidate_folder = root/'candidate'
        shutil.copytree(folder, candidate_folder)
        record = copy.deepcopy(record)
        record['model_sha256'] = 'd'*64
        if changed:
            rows = json.loads((candidate_folder/'row-map.json').read_text())
            rows['answers'][0]['text_sha256'] = gap_targets.of_tokens([3, 9])
            record['row_map']['sha256'] = base.put_json(candidate_folder/'row-map.json', rows)
            answer = json.loads((candidate_folder/'answers/wrong/answer.json').read_text())
            answer.update(tokens=[3, 9], text_sha256=rows['answers'][0]['text_sha256'])
            record['table'][0]['answer_json_sha256'] = base.put_json(candidate_folder/'answers/wrong/answer.json', answer)
        base.put_json(candidate_folder/'reading.json', record)
        candidate = NativeReading(candidate_folder)
        protocol: dict[str, Any] = dict(original_model_sha256='a'*64, candidate_model_sha256='d'*64,
                        target_manifest_sha256=targets.sha256, execution=control.execution,
                        reader_protocol_sha256='7'*64, original_control_reading_sha256=control.sha256,
                        registration=dict(cohort='fixture', reference_sha256='e'*64,
                                          registration={'axis': 'fixture'}, tube_sha256='f'*64, the_text_before='recordings'),
                        original_computation={'wrong': {'record': 'original/wrong/turns.npy', 'sha256': '1'*64}})
        mapping: Any = None
        if changed:
            mapping = dict(format='whole-gap-correspondence/2', basis='original-computation',
                           reading_sha256=candidate.sha256, target_manifest_sha256=targets.sha256,
                           model_sha256='d'*64, execution={k:candidate.record[k] for k in ('recorder_sha256','libraries_sha256','card','driver','visible')},
                           protocol=dict(sha256='7'*64,original_control_reading_sha256=control.sha256),
                           capture=dict(text_json_sha256='2'*64, **protocol['registration']),
                           unchanged=['right'], answers={'wrong':dict(current_text_sha256=candidate.answers[0]['text_sha256'],
                              original_text_sha256=targets.answers[0]['text_sha256'], pairs=[[0,0],[1,1]],
                              original_computation=protocol['original_computation']['wrong'])})
        return control, candidate, targets, normal, protocol, cached, mapping

    def test_complete_comparison_reuses_bound_control_without_reopening_arrays(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            control, candidate, targets, normal, protocol, cached, mapping = self.fixture(root)
            (control.folder/'nodes/1/state.npy').unlink()
            result, native = compare(control, candidate, targets, normal, protocol, cached, mapping)
            self.assertTrue(result['prediction_vs_result']['complete'])
            self.assertEqual(native['comparisons_per_channel'], 18)
            self.assertEqual(set(result['prediction_vs_result']['members']), {'wrong','right'})
            self.assertEqual(result['prediction_vs_result']['total_change'], 0.)
            self.assertIn('failures_only', result)
            self.assertIn('what_this_changes', result)

    def test_changed_history_needs_v2_and_bound_original_computation(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            args = self.fixture(Path(tmp), changed=True)
            control, candidate, targets, normal, protocol, cached, mapping = args
            result, native = compare(*args)
            self.assertTrue(native['complete'])
            self.assertEqual(result['prediction_vs_result']['changed_histories'], ['wrong'])
            with self.assertRaises(ValueError):
                compare(control,candidate,targets,normal,protocol,cached,None)
            mapping['format']='whole-gap-correspondence/1'
            with self.assertRaises(ValueError):
                compare(*args)
            mapping['format']='whole-gap-correspondence/2'
            mapping['answers']['wrong']['original_computation']={'sha256':'3'*64}
            with self.assertRaises(ValueError):
                compare(*args)

    def test_another_card_or_library_cannot_supply_the_comparison(self):
        for key in ('card','libraries_sha256','recorder_arguments'):
            with self.subTest(key=key), tempfile.TemporaryDirectory(dir='/tmp') as tmp:
                args = list(self.fixture(Path(tmp)))
                args[1].execution[key]='another'
                with self.assertRaises(ValueError):
                    compare(*args)

    def test_cached_control_is_bound_to_reading_target_execution_and_complete_inventory(self):
        for mutation in ('reading','target','execution','member','incomplete'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(dir='/tmp') as tmp:
                args = list(self.fixture(Path(tmp)))
                cached = args[5]
                if mutation=='reading': cached['reading_sha256']='4'*64
                elif mutation=='target': cached['target_manifest_sha256']='4'*64
                elif mutation=='execution': cached['execution']={}
                elif mutation=='member': cached['members'].pop('right')
                else: cached['complete']=False
                with self.assertRaises(ValueError):
                    compare(*args)

    def test_registration_reference_and_capture_execution_cannot_drift(self):
        for mutation in ('reference','capture_execution','extra_member','protocol'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(dir='/tmp') as tmp:
                args=list(self.fixture(Path(tmp),changed=True))
                mapping=args[6]
                if mutation=='reference': mapping['capture']['reference_sha256']='5'*64
                elif mutation=='capture_execution': mapping['execution']['card']='another'
                elif mutation=='protocol': mapping['protocol']['sha256']='8'*64
                else: mapping['answers']['not-fitting']=mapping['answers']['wrong']
                with self.assertRaises(ValueError):
                    compare(*args)

    def test_consumed_pairs_are_still_the_producers_bytes_and_match_inline_record(self):
        from pipeline.weight_edit.whole_context_compare import verify_correspondence_files
        from pipeline.weight_edit.context_targets import sha256
        for mutation in ('file', 'inline'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(dir='/tmp') as tmp:
                root=Path(tmp)
                control,candidate,targets,normal,protocol,cached,mapping=self.fixture(root,changed=True)
                capture=root/'capture'
                files={}
                for answer in candidate.answers:
                    folder=capture/'own'/answer['id']
                    folder.mkdir(parents=True)
                    shutil.copyfile(candidate.folder/'answers'/answer['id']/'answer.json',folder/'answer.json')
                    np.save(folder/'pairs-original.npy',np.array([[0,0],[1,1]],dtype=np.int64))
                    files[answer['id']]={name:sha256(folder/name) for name in ('answer.json','pairs-original.npy')}
                text=dict(model_sha256=candidate.record['model_sha256'],files=files,**protocol['registration'],**mapping['execution'],
                          original_computation=protocol['original_computation'])
                mapping['capture']['text_json_sha256']=base.put_json(capture/'own/text.json',text)
                mapping['answers']['wrong'].update(pairs_sha256=files['wrong']['pairs-original.npy'],answer_json_sha256=files['wrong']['answer.json'])
                verify_correspondence_files(mapping,capture,candidate)
                if mutation=='file': np.save(capture/'own/wrong/pairs-original.npy',np.array([[0,0],[0,1],[1,1]],dtype=np.int64))
                else: mapping['answers']['wrong']['pairs']=[[0,0],[0,1],[1,1]]
                with self.assertRaises(ValueError):
                    verify_correspondence_files(mapping,capture,candidate)

    def test_acquisition_protocol_adapter_binds_the_original_and_current_reader_versions(self):
        from pipeline.weight_edit.whole_context_compare import comparison_protocol
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            control,candidate,targets,_,protocol,_,_=self.fixture(Path(tmp))
            readers={name:'9'*64 for name in ('states_reading.py','whole_reading.py','reading_identity.py')}
            candidate.record['made_with']=readers
            source=dict(format='whole-gap-reader-protocol/1', original_control=dict(reading_sha256=control.sha256,
                        model_sha256=control.record['model_sha256'],rows=control.record['rows'],merges=len(control.record['merges']),
                        answers=[a['id'] for a in control.answers],made_with=control.record.get('made_with')),
                        execution=control.execution,original_computation=protocol['original_computation'],
                        instruments={**{'instruments/'+k:v for k,v in readers.items()},'code/signal-trace/pipeline/weight_edit/tube.py':'f'*64},
                        **{k:protocol['registration'][k] for k in ('cohort','reference_sha256','registration')})
            normalized=comparison_protocol(source,'7'*64,control,candidate,targets.sha256,'d'*64,'recordings')
            self.assertEqual(normalized,protocol)
            candidate.record['made_with']={}
            with self.assertRaises(ValueError):
                comparison_protocol(source,'7'*64,control,candidate,targets.sha256,'d'*64,'recordings')

    def test_candidate_is_the_frozen_model_not_merely_any_complete_reading(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            args=list(self.fixture(Path(tmp)))
            args[4]['candidate_model_sha256']='6'*64
            with self.assertRaises(ValueError):
                compare(*args)


if __name__=='__main__':
    unittest.main()
