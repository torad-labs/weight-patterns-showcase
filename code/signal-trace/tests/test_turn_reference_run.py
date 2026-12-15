"""The original compiler connects hash-bound native files to complete turn data."""
import json
from pathlib import Path
import tempfile
import unittest
from typing import Any

import numpy as np

from pipeline.weight_edit import turn_reference_run as compiler
from pipeline.weight_edit.functional_reading import digest, tokens_hash
from tests.test_native_graph import fixture, rounded_trace


class TurnReferenceRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output_run = self.root / 'run'
        self.output_run.mkdir()
        file, tensors = fixture.made(self.root)
        model = fixture.tf.Model(file, tensors, fixture.ARCHITECTURE, 'cpu', cache='float16')
        self.native = rounded_trace(model, fixture.TEXT)
        self.names = ('first', 'second', 'third')
        names = self.names + ('unread-wrong',)
        question = 4
        prompt = fixture.TEXT[:question + 1]
        text = fixture.TEXT[question + 1:] + [0]
        folder = self.root / 'reading'
        folder.mkdir()
        entries, table = [], []
        for index, name in enumerate(names):
            answer = dict(tokens=text, question=question, steps=len(text),
                          prompt_sha256=tokens_hash(prompt), text_sha256=tokens_hash(text),
                          first_step_not_its_own=None, steps_not_its_own=0,
                          ended_with_an_end_token=True)
            at = folder / 'answers' / name / 'answer.json'
            at.parent.mkdir(parents=True)
            at.write_text(json.dumps(answer))
            table.append(dict(id=name, answer_json_sha256=digest(at),
                              the_whole_answer_is_this_models_own=True))
            entries.append(dict(id=name, question=question, steps=len(text),
                                answer_rows_from=index * len(text),
                                question_rows_from=len(names) * len(text) + index * question,
                                prompt_sha256=answer['prompt_sha256'], text_sha256=answer['text_sha256']))
        rows = len(names) * len(fixture.TEXT)
        self.save(folder / 'row-map.json', dict(order='all_answers_then_all_questions',
                                               rows=rows, answers=entries))
        merges = []
        for index, value in enumerate(self.native['merged']):
            array = np.concatenate([value[question:].numpy() for _ in names]
                                   + [value[:question].numpy() for _ in names])
            wrong = entries[-1]
            for start, count in ((wrong['answer_rows_from'], len(text)),
                                 (wrong['question_rows_from'], question)):
                array[start:start + count] = np.nan
            path = folder / f'nodes/{index}/state.npy'
            path.parent.mkdir(parents=True)
            np.save(path, array)
            merges.append(dict(merge=index, file=str(path.relative_to(folder)),
                               sha256=digest(path), shape=list(array.shape), dtype='<f4'))
        self.reading: dict[str, Any] = dict(format='whole-gap-reading/1', model_sha256=digest(file),
                            width=model.width, rows=rows, answers_read=list(names), table=table,
                            row_map=dict(file='row-map.json', sha256=digest(folder / 'row-map.json')),
                            merges=merges)
        self.save(folder / 'reading.json', self.reading)
        self.save(self.root / 'tensors.json', tensors)
        self.save(self.root / 'architecture.json', fixture.ARCHITECTURE)
        self.definition = dict(
            sources=dict(model=self.binding(file), reading=self.binding(folder / 'reading.json'),
                         tensors=self.binding(self.root / 'tensors.json'),
                         architecture=self.binding(self.root / 'architecture.json')),
            members={name: dict(group='wrong' if name == names[-1] else 'correct') for name in names},
            prompts={name: prompt for name in names})
        self.save(self.root / 'definition.json', self.definition)
        forward = self.root / 'bound_forward.py'
        forward.write_text('from tests.test_model_trace_response import fixture\nModel = fixture.tf.Model\n')
        self.declaration = dict(implementation=[self.binding(forward)],
                                source_definition=self.binding(self.root / 'definition.json'),
                                forward=self.binding(forward), original_successes=list(self.names),
                                device='cpu')

    def binding(self, path):
        return dict(record=str(Path(path).relative_to(self.root)), sha256=digest(path))

    def save(self, path, value):
        Path(path).write_text(json.dumps(value))

    def compile(self):
        return compiler.compile_original(self.output_run, self.declaration, root=self.root)

    def test_compiles_only_complete_successes_with_all_native_edges_and_bound_products(self):
        result = self.compile()
        reference = json.loads((self.output_run / 'reference.json').read_text())
        self.assertEqual(result['reference'], 'first')
        self.assertEqual(set(reference['original_turns']), set(self.names))
        self.assertEqual(result['weight_updates'], 0)
        self.assertEqual(result['wrong_trace_evaluations'], 0)
        expected = np.stack([
            (after.double() / after.double().norm(dim=-1, keepdim=True)
             - before.double() / before.double().norm(dim=-1, keepdim=True)).numpy()
            for before, after in zip(self.native['incoming'], self.native['merged'])], axis=1)
        for binding in list(reference['original_turns'].values()) + [
                reference['tolerance'], reference['correspondence']]:
            path = self.root / binding['record']
            self.assertTrue(path.is_relative_to(self.output_run))
            self.assertEqual(digest(path), binding['sha256'])
        actual = np.load(self.root / reference['trace']['record'])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.load(self.root / reference['tolerance']['record']), 0.)
        self.assertEqual(set(reference['scores']), set(self.names))
        coverage = json.loads((self.root / reference['coverage']['record']).read_text())
        self.assertEqual(set(coverage['witnesses']), {'second', 'third'})
        self.assertFalse(coverage['retuned'])
        for witness in coverage['witnesses'].values():
            for kind in ('frozen', 'leave_one_witness_out'):
                self.assertEqual(witness[kind]['outside_current_events'], 0)

    def test_missing_original_is_refused_before_any_turn_product(self):
        self.declaration['original_successes'] = list(self.names[:-1])
        with self.assertRaisesRegex(ValueError, 'complete original'):
            self.compile()
        self.assertFalse((self.output_run / 'original-turns').exists())

    def test_changed_source_is_refused_before_any_turn_product(self):
        with (self.root / 'bound_forward.py').open('a') as file:
            file.write('# changed after declaration\n')
        with self.assertRaisesRegex(ValueError, 'sha256 differs'):
            self.compile()
        self.assertFalse((self.output_run / 'original-turns').exists())

    def test_acquisition_limit_cannot_produce_a_complete_reference(self):
        answer_path = self.root / 'reading/answers/second/answer.json'
        answer = json.loads(answer_path.read_text())
        answer['ended_with_an_end_token'] = False
        self.save(answer_path, answer)
        self.reading['table'][1]['answer_json_sha256'] = digest(answer_path)
        self.save(self.root / 'reading/reading.json', self.reading)
        self.definition['sources']['reading'] = self.binding(self.root / 'reading/reading.json')
        self.save(self.root / 'definition.json', self.definition)
        self.declaration['source_definition'] = self.binding(self.root / 'definition.json')
        with self.assertRaisesRegex(ValueError, 'naturally ended'):
            self.compile()
        self.assertTrue((self.output_run / 'original-turns/first.npy').exists())
        self.assertFalse((self.output_run / 'reference.json').exists())


if __name__ == '__main__':
    unittest.main()
