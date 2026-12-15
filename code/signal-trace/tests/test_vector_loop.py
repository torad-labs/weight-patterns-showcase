"""Native-loop orchestration uses one fresh selected trace and never invents closure."""
import copy
import json
from pathlib import Path
import unittest
from typing import Any

import numpy as np

from pipeline.weight_edit import pair_loop, vector_chance_run, vector_loop, gap_state, functional_install, state_tensors
from pipeline.weight_edit.functional_reading import digest
from tests import test_turn_reference_run as source_fixture


class VectorLoopTests(unittest.TestCase):
    def setUp(self):
        self.source = source_fixture.TurnReferenceRunTests()
        self.source.setUp()
        self.addCleanup(self.source.doCleanups)
        self.source.compile()
        root = self.source.root
        self.output = root / 'loop-run'
        self.output.mkdir()
        calibrated = root / 'chance'
        calibrated.mkdir()
        vector_chance_run.compile_original(calibrated, dict(implementation=[],
            basis=self.source.binding(self.source.output_run / 'reference.json')), root=root)
        self.member = 'unread-wrong'
        cases = root / 'cases.json'
        cases.write_text(json.dumps(dict(format='whole-gap-cases/1', role='fitting-named',
                                         cohort='cohort', ids=[self.member])))
        protocol = root / 'protocol.json'
        protocol.write_text(json.dumps(dict(format='whole-gap-reader-protocol/4',
            acquisition='native-events-only', cohort='cohort', instruments={},
            cases=dict(role='fitting-named', manifest_sha256=digest(cases)))))
        post_cases = root / 'post-cases.json'
        post_cases.write_text(json.dumps(dict(format='whole-gap-cases/1', role='fitting-named',
                                              cohort='cohort', ids=list(self.source.names))))
        post_protocol = root / 'post-protocol.json'
        post_protocol.write_text(json.dumps(dict(format='whole-gap-reader-protocol/4',
            acquisition='native-events-only', cohort='cohort', instruments={},
            cases=dict(role='fitting-named', manifest_sha256=digest(post_cases)))))
        tensors = json.loads((root / 'tensors.json').read_text())
        names = [name for name in tensors if name.endswith(('.attn_output.weight', '.ffn_down.weight'))]
        original = self.source.definition['sources']['model']
        self.declaration: dict[str, Any] = dict(operation='single-vector-chance-loop', device='cpu', implementation=[],
            original_model=original, source_definition=self.source.binding(root / 'definition.json'),
            forward=self.source.binding(root / 'bound_forward.py'),
            architecture=self.source.binding(root / 'architecture.json'),
            tensors=self.source.binding(root / 'tensors.json'),
            reference=self.source.binding(calibrated / 'reference.json'),
            functional_loop=dict(acquisition='native-events-only', training_members=[self.member],
                matrices=names, cohort='cohort', history_before='recordings',
                cases=self.source.binding(cases), reader_protocol=self.source.binding(protocol),
                first_state=dict(file=original['record'], model_sha256=original['sha256'])),
            post_closure=dict(members=list(self.source.names), cases=self.source.binding(post_cases),
                              reader_protocol=self.source.binding(post_protocol)))
        self.calls = []

    def acquire(self, number, model, *, ended=True):
        self.calls.append((number, Path(model)))
        out = self.output / 'loop' / str(number) / 'reading'
        out.mkdir(parents=True)
        root = self.source.root
        answer = json.loads((root / 'reading/answers/first/answer.json').read_text())
        answer['ended_with_an_end_token'] = ended
        at = out / 'answers' / self.member / 'answer.json'
        at.parent.mkdir(parents=True)
        at.write_text(json.dumps(answer))
        q, steps = answer['question'], answer['steps']
        rows = q + steps
        row_map = dict(order='all_answers_then_all_questions', rows=rows,
            answers=[dict(id=self.member, question=q, steps=steps, answer_rows_from=0,
                          question_rows_from=steps, prompt_sha256=answer['prompt_sha256'],
                          text_sha256=answer['text_sha256'])])
        (out / 'row-map.json').write_text(json.dumps(row_map))
        merges = []
        for index, value in enumerate(self.source.native['merged']):
            path = out / f'nodes/{index}/state.npy'
            path.parent.mkdir(parents=True)
            np.save(path, np.concatenate((value[q:].numpy(), value[:q].numpy())))
            merges.append(dict(merge=index, file=str(path.relative_to(out)), sha256=digest(path),
                               shape=[rows, value.shape[1]], dtype='<f4'))
        reading = dict(format='whole-gap-reading/1', model_sha256=digest(model),
            rows=rows, width=self.source.native['merged'][0].shape[1], merges=merges,
            row_map=dict(file='row-map.json', sha256=digest(out / 'row-map.json')),
            answers_read=[self.member],
            table=[dict(id=self.member, answer_json_sha256=digest(at),
                        the_whole_answer_is_this_models_own=True)])
        (out / 'reading.json').write_text(json.dumps(reading))
        return out

    def test_initial_agreement_on_a_fresh_native_fixture_is_not_claimed_as_repair(self):
        backend = vector_loop.Backend(self.output, self.declaration, root=self.source.root,
                                      acquire=self.acquire)
        result = pair_loop.iterate(backend)
        self.assertEqual(result['status'], 'initially_inside_tolerance')
        self.assertFalse(result['closure'])
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((self.output / 'seed.gguf').exists())
        self.assertFalse((self.output / 'closure.json').exists())
        measured = json.loads((self.output / 'loop/1/measurement.json').read_text())
        self.assertEqual(measured['outside'], 0)
        self.assertEqual(measured['member'], self.member)

    def test_limited_native_acquisition_cannot_be_called_closed(self):
        backend = vector_loop.Backend(self.output, self.declaration, root=self.source.root,
            acquire=lambda number, model: self.acquire(number, model, ended=False))
        result = pair_loop.iterate(backend)
        self.assertEqual(result['status'], 'incomplete_acquisition')
        self.assertFalse(result['closure'])
        self.assertFalse((self.output / 'seed.gguf').exists())

    def test_rms_artifact_is_refused_before_capture(self):
        declaration = copy.deepcopy(self.declaration)
        declaration['reference'] = self.source.binding(self.source.output_run / 'reference.json')
        with self.assertRaisesRegex(ValueError, 'vector'):
            vector_loop.Backend(self.output, declaration, root=self.source.root, acquire=self.acquire)
        self.assertEqual(self.calls, [])

    def test_post_closure_requires_its_prospective_cases_and_protocol_before_training(self):
        for missing in ('cases', 'reader_protocol'):
            declaration = copy.deepcopy(self.declaration)
            del declaration['post_closure'][missing]
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, 'post-closure'):
                vector_loop.Backend(self.output, declaration, root=self.source.root, acquire=self.acquire)
        self.assertEqual(self.calls, [])

    def test_post_closure_protocol_cannot_be_the_training_protocol(self):
        declaration = copy.deepcopy(self.declaration)
        declaration['post_closure']['reader_protocol'] = declaration['functional_loop']['reader_protocol']
        with self.assertRaisesRegex(ValueError, 'manifest'):
            vector_loop.Backend(self.output, declaration, root=self.source.root, acquire=self.acquire)
        self.assertEqual(self.calls, [])

    def test_protocol_cohort_mismatch_is_refused_before_native_capture(self):
        protocol_path = self.source.root / self.declaration['functional_loop']['reader_protocol']['record']
        record = json.loads(protocol_path.read_text())
        record['cohort'] = 'another-cohort'
        protocol_path.write_text(json.dumps(record))
        self.declaration['functional_loop']['reader_protocol'] = self.source.binding(protocol_path)
        with self.assertRaisesRegex(ValueError, 'cohort'):
            vector_loop.Backend(self.output, self.declaration, root=self.source.root, acquire=self.acquire)
        self.assertEqual(self.calls, [])

    def test_compact_state_keeps_exact_reconstruction_before_retiring_a_full_copy(self):
        backend = vector_loop.Backend(self.output, self.declaration, root=self.source.root, acquire=self.acquire)
        seed = gap_state.Working.make(self.output / 'seed.gguf', backend.original,
                                     backend.original_binding['sha256'], backend.tensors)
        model = backend._model('cpu', editable=True)
        weights = {name: value.detach().numpy() for name, value in model.leaves.items()}
        first = self.output / 'loop/1/model.gguf'
        installed = functional_install.install(seed, backend.model_sha256, backend.names, weights, first)
        kept = vector_loop.compact_state(first, backend.original, backend.tensors, installed['kept'],
                                        seed.file, seed.kept(), root=self.source.root)
        self.assertFalse(seed.file.exists())
        self.assertTrue(first.exists())
        restored = self.output / 'restored.gguf'
        state_tensors.restore((self.source.root / kept['record']).parent, backend.original, backend.tensors, restored)
        self.assertEqual(digest(restored), installed['model_sha256'])

    def test_external_reading_uses_the_capture_parent_and_the_same_manifest(self):
        plan = vector_loop.capture_commands(self.output, self.declaration, 1,
                                            self.source.root / self.declaration['original_model']['record'],
                                            root=self.source.root)
        self.assertEqual(Path(plan['commands'][0][-1]).name, 'own')
        self.assertEqual(Path(plan['commands'][1][-1]).name, 'capture')
        self.assertEqual(plan['env']['CASES'], str(self.source.root / 'cases.json'))
        self.assertEqual(plan['env']['PASS'], '1')


if __name__ == '__main__':
    unittest.main()
