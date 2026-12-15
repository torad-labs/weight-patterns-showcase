"""Conditional controls use fixed primary mappings without becoming own answers."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.weight_edit import gap_targets
from pipeline.weight_edit.context_targets import sha256
from pipeline.weight_edit.whole_context_score import NativeReading, score
from tests import test_whole_context_score as base

put_json, put_array = base.put_json, base.put_array


def fixture(root) -> dict[str, Any]:
    folder, target, normal, source = base.WholeContextScoreTests().fixture(root)
    original = NativeReading(folder)
    targets = gap_targets.read(target, root)
    cached_original = score(original, targets, normal)
    readers = {name: '9'*64 for name in ('states_reading.py', 'whole_reading.py', 'reading_identity.py')}
    candidate_run = root/'candidate'
    changed = candidate_run/'reading'
    shutil.copytree(folder, changed)
    record = copy.deepcopy(source)
    record.update(model_sha256='d'*64, made_with=readers)
    rows = json.loads((changed/'row-map.json').read_text())
    rows['answers'][0]['text_sha256'] = gap_targets.of_tokens([9, 4])
    record['row_map']['sha256'] = put_json(changed/'row-map.json', rows)
    answer = json.loads((changed/'answers/wrong/answer.json').read_text())
    answer.update(tokens=[9, 4], text_sha256=rows['answers'][0]['text_sha256'])
    record['table'][0]['answer_json_sha256'] = put_json(changed/'answers/wrong/answer.json', answer)
    raw = np.ones((6, 2), dtype='<f4')
    raw[1] = [2, 2]
    record['merges'][0].update(put_array(changed, 'nodes/0/state.npy', raw))
    put_json(changed/'reading.json', record)
    candidate = NativeReading(changed)
    registration = dict(cohort='fixture', reference_sha256='e'*64, registration={'axis':'fixture'},
                        tube_sha256='f'*64, the_text_before='recordings')
    original_computation = {'wrong': dict(record='original/wrong/turns.npy', sha256='1'*64)}
    files = {}
    for a in candidate.answers:
        here = candidate_run/'own'/a['id']
        here.mkdir(parents=True)
        shutil.copyfile(changed/'answers'/a['id']/'answer.json', here/'answer.json')
        np.save(here/'pairs-original.npy', np.array([[0, 0], [1, 1]], dtype=np.int64))
        files[a['id']] = {name: sha256(here/name) for name in ('answer.json', 'pairs-original.npy')}
    execution = {k:record[k] for k in ('recorder_sha256','libraries_sha256','card','driver','visible')}
    text = dict(model_sha256='d'*64, files=files, original_computation=original_computation,
                **registration, **execution)
    capture_sha = put_json(candidate_run/'own/text.json', text)
    primary: dict[str, Any] = dict(format='whole-gap-correspondence/2', basis='original-computation',
                   reading_sha256=candidate.sha256, target_manifest_sha256=targets.sha256,
                   model_sha256='d'*64, execution=execution,
                   protocol=dict(sha256='7'*64, original_control_reading_sha256=original.sha256),
                   capture=dict(text_json_sha256=capture_sha, **registration),
                   unchanged=['right'], answers={'wrong':dict(
                       current_text_sha256=candidate.answers[0]['text_sha256'],
                       original_text_sha256=targets.answers[0]['text_sha256'],
                       steps=2, original_steps=2, pairs=[[0,0],[1,1]],
                       pairs_sha256=files['wrong']['pairs-original.npy'],
                       answer_json_sha256=files['wrong']['answer.json'],
                       original_computation=original_computation['wrong'])})
    primary_sha = put_json(candidate_run/'correspondence.json', primary)
    cached_candidate = score(candidate, targets, normal, primary)
    conditional_folder = root/'conditional'
    shutil.copytree(changed, conditional_folder)
    record = copy.deepcopy(record)
    record.update(model_sha256=source['model_sha256'], answers_whose_text_is_not_this_models_own=1)
    for table in record['table']:
        first, count = (0, 1) if table['id']=='wrong' else (None, 0)
        path = conditional_folder/'answers'/table['id']/'answer.json'
        answer = json.loads(path.read_text())
        answer.update(first_step_not_its_own=first, steps_not_its_own=count)
        table.update(first_step_not_its_own=first, steps_not_its_own=count,
                     the_whole_answer_is_this_models_own=first is None,
                     answer_json_sha256=put_json(path, answer))
    raw[1] = [2, 1]
    record['merges'][0].update(put_array(conditional_folder, 'nodes/0/state.npy', raw))
    conditional_sha = put_json(conditional_folder/'reading.json', record)
    protocol = dict(format='whole-gap-reader-protocol/1', execution=original.execution,
                    original_control=dict(reading_sha256=original.sha256, model_sha256=original.record['model_sha256'],
                        rows=6, merges=3, answers=['wrong','right'], made_with=original.record.get('made_with')),
                    instruments={**{'instruments/'+k:v for k,v in readers.items()},
                                 'code/signal-trace/pipeline/weight_edit/tube.py':'f'*64},
                    original_computation=original_computation,
                    **{k:registration[k] for k in ('cohort','reference_sha256','registration')})
    mapping: dict[str, Any] = dict(format='whole-gap-conditional-correspondence/1', basis='original-computation',
                   reading_sha256=conditional_sha, reading_model_sha256=source['model_sha256'],
                   target_manifest_sha256=targets.sha256, execution=execution,
                   history=dict(model_sha256='d'*64,capture_text_json_sha256=capture_sha),
                   primary_correspondence=dict(format=primary['format'],sha256=primary_sha,
                       reading_sha256=candidate.sha256, protocol_sha256='7'*64),
                   protocol=dict(sha256='8'*64, original_control_reading_sha256=original.sha256,
                                 execution=original.execution),
                   capture=copy.deepcopy(primary['capture']), unchanged=['right'],
                   answers=copy.deepcopy(primary['answers']), answers_whose_text_is_not_the_originals_own=1)
    mapping['answers']['wrong'].update(first_step_not_the_originals_own=0,steps_not_the_originals_own=1,
                                      the_whole_text_is_the_originals_own=False)
    check = dict(format='whole-gap-conditional-check/1', control_reading_sha256=conditional_sha,
                 original_control_reading_sha256=original.sha256,
                 one_model_on_one_execution=dict(model_sha256=source['model_sha256'], **original.execution),
                 answer_rows_compared=3, question_rows_compared=2, rows_compared=5, rows_of_the_control=6,
                 merges_compared=3, merges_with_a_row_not_the_same_bits=[], the_same_bits_everywhere=True,
                 answers=2, answers_whose_first_step_not_its_own_is_where_the_text_leaves_the_recording=2,
                 table=[dict(id='wrong',first_step_not_the_recordings=0,first_step_not_its_own=0,
                             the_same_step=True,answer_rows_compared=1,steps=2,recorded_steps=2),
                        dict(id='right',first_step_not_the_recordings=None,first_step_not_its_own=None,
                             the_same_step=True,answer_rows_compared=2,steps=2,recorded_steps=2)],
                 terminal={k:dict(rows_compared=n,rows_not_the_same_bits=0,largest_difference=0.)
                           for k,n in (('l_out',5),('result_norm',3))})
    return dict(original=original, candidate=candidate, conditional_folder=conditional_folder,
                targets=targets, normalization=normal, mapping=mapping, primary=primary,
                primary_sha256=primary_sha, protocol=protocol, protocol_sha256='8'*64, check=check,
                capture=candidate_run, original_score=cached_original, candidate_score=cached_candidate)


class ConditionalScoreTests(unittest.TestCase):
    def execute(self, args):
        from pipeline.weight_edit.whole_context_conditional import ConditionalReading, compare_conditional
        args = dict(args)
        args['conditional'] = ConditionalReading(args.pop('conditional_folder'))
        return compare_conditional(**args)

    def test_primary_refusal_stays_and_fixed_mapping_scores_all_rows(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            args = fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'not this model'):
                NativeReading(args['conditional_folder'])
            # Cached original and candidate scores require metadata, not another array read.
            (args['original'].folder/'nodes/1/state.npy').unlink()
            (args['candidate'].folder/'nodes/1/state.npy').unlink()
            before = copy.deepcopy(args['candidate_score'])
            report, native = self.execute(args)
            self.assertEqual(native['format'], 'whole-gap-conditional-score/1')
            self.assertEqual(native['comparisons_per_channel'], 18)
            self.assertEqual(args['candidate_score'], before)
            self.assertTrue(report['prediction_vs_result']['complete'])
            parts = report['prediction_vs_result']['groups']['wrong']
            self.assertGreater(parts['history_change']['direction'], 0.)
            for channel in ('direction','size','total'):
                self.assertAlmostEqual(parts['total_change'][channel],
                                       parts['history_change'][channel]+parts['weight_change'][channel])
            self.assertEqual(set(report['prediction_vs_result']['members']), {'wrong','right'})

    def test_provenance_or_fixed_mapping_drift_is_refused(self):
        changes = [
            lambda a:a['mapping'].update(reading_sha256='other'),
            lambda a:a['mapping']['history'].update(model_sha256='other'),
            lambda a:a['mapping']['primary_correspondence'].update(sha256='other'),
            lambda a:a['mapping']['protocol'].update(sha256='other'),
            lambda a:a['mapping']['answers']['wrong'].update(pairs=[[0,0],[0,1],[1,1]]),
            lambda a:a['mapping']['answers']['wrong'].update(original_computation={}),
            lambda a:a['mapping'].update(unchanged=[]),
            lambda a:a['mapping']['capture'].update(reference_sha256='other'),
            lambda a:a['mapping']['execution'].update(card='other'),
            lambda a:a['protocol']['execution'].update(card='other'),
            lambda a:a['primary']['answers']['wrong'].update(original_computation={}),
        ]
        for i, change in enumerate(changes):
            with self.subTest(i=i), tempfile.TemporaryDirectory(dir='/tmp') as tmp:
                args = fixture(Path(tmp)); change(args)
                with self.assertRaises(ValueError): self.execute(args)

    def test_failed_incomplete_or_unbound_shared_input_check_is_refused(self):
        changes = [
            lambda a:a['check'].update(control_reading_sha256='other'),
            lambda a:a['check'].update(the_same_bits_everywhere=False),
            lambda a:a['check'].update(merges_compared=2),
            lambda a:a['check'].update(rows_compared=4),
            lambda a:a['check']['table'].pop(),
            lambda a:a['check']['terminal']['l_out'].update(rows_not_the_same_bits=1),
            lambda a:a['check'].update(answers_whose_first_step_not_its_own_is_where_the_text_leaves_the_recording=1),
        ]
        for i, change in enumerate(changes):
            with self.subTest(i=i), tempfile.TemporaryDirectory(dir='/tmp') as tmp:
                args = fixture(Path(tmp)); change(args)
                with self.assertRaises(ValueError): self.execute(args)

    def test_each_cached_score_remains_bound_to_its_actual_reading(self):
        for which in ('original_score','candidate_score'):
            for key, value in (('reading_sha256','other'),('complete',False),('merges',2)):
                with self.subTest(which=which,key=key), tempfile.TemporaryDirectory(dir='/tmp') as tmp:
                    args = fixture(Path(tmp)); args[which][key] = value
                    with self.assertRaises(ValueError): self.execute(args)

    def test_conditional_array_change_is_refused(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            args = fixture(Path(tmp))
            np.save(args['conditional_folder']/'nodes/0/state.npy', np.zeros((6,2),dtype='<f4'))
            with self.assertRaises(ValueError): self.execute(args)

    def test_primary_compare_does_not_accept_conditional_correspondence(self):
        from pipeline.weight_edit.whole_context_compare import compare, comparison_protocol
        from pipeline.weight_edit.whole_context_conditional import ConditionalReading
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            a = fixture(Path(tmp)); conditional = ConditionalReading(a['conditional_folder'])
            protocol = comparison_protocol(a['protocol'],a['protocol_sha256'],a['original'],conditional,
                                           a['targets'].sha256,a['original'].record['model_sha256'],'recordings')
            with self.assertRaises(ValueError):
                compare(a['original'],conditional,a['targets'],a['normalization'],protocol,a['original_score'],a['mapping'])


if __name__ == '__main__':
    unittest.main()
