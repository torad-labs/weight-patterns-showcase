"""Native array order is acquisition layout, not the order of computation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from typing import Any

import numpy as np
import torch

from pipeline.weight_edit import functional_reading
from tests.test_native_graph import fixture, rounded_trace


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tokens_hash(tokens):
    return hashlib.sha256(json.dumps(list(tokens), separators=(',', ':')).encode()).hexdigest()


class FunctionalReadingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp')
        root = Path(self.tmp.name)
        file, tensors = fixture.made(root)
        self.model = fixture.tf.Model(file, tensors, fixture.ARCHITECTURE, 'cpu')
        self.history = fixture.TEXT
        self.native = rounded_trace(self.model, self.history)
        self.folder = root / 'reading'
        self.folder.mkdir()
        self.question = 4
        self.prompt = self.history[:self.question + 1]
        text = self.history[self.question + 1:] + [0]
        answer = dict(id='case', tokens=text, question=self.question, steps=len(text),
                      prompt_sha256=tokens_hash(self.prompt), text_sha256=tokens_hash(text),
                      first_step_not_its_own=None, steps_not_its_own=0, ended_with_an_end_token=True)
        at = self.folder / 'answers/case/answer.json'
        at.parent.mkdir(parents=True)
        at.write_text(json.dumps(answer))
        row_map = dict(order='all_answers_then_all_questions', rows=len(self.history),
                       answers=[dict(id='case', question=self.question, steps=len(text),
                                     answer_rows_from=0, question_rows_from=len(text),
                                     prompt_sha256=answer['prompt_sha256'], text_sha256=answer['text_sha256'])])
        (self.folder / 'row-map.json').write_text(json.dumps(row_map))
        merges = []
        for index, values in enumerate(self.native['merged']):
            path = self.folder / f'nodes/{index}/state.npy'
            path.parent.mkdir(parents=True)
            np.save(path, np.concatenate((values[self.question:].numpy(), values[:self.question].numpy())))
            merges.append(dict(merge=index, file=str(path.relative_to(self.folder)), sha256=digest(path),
                               shape=[len(self.history), self.model.width], dtype='<f4'))
        self.record: dict[str, Any] = dict(format='whole-gap-reading/1', model_sha256=digest(file),
                           width=self.model.width, rows=len(self.history),
                           row_map=dict(file='row-map.json', sha256=digest(self.folder / 'row-map.json')),
                           merges=merges, answers_read=['case'],
                           table=[dict(id='case', answer_json_sha256=digest(at),
                                       the_whole_answer_is_this_models_own=True)])
        self.save_record()

    def save_record(self):
        path = self.folder / 'reading.json'
        path.write_text(json.dumps(self.record))
        self.reading_sha = digest(path)

    def open(self, members=None, model_sha=None):
        return functional_reading.Reading(self.folder, self.model,
            members or {'case': self.prompt},
            expected_reading_sha256=self.reading_sha,
            expected_model_sha256=model_sha or self.record['model_sha256'])

    def tearDown(self):
        self.tmp.cleanup()

    def test_native_arrays_are_restored_to_complete_causal_history(self):
        case = self.open().read('case')
        self.assertEqual(case.history, tuple(self.history))
        self.assertEqual(case.question, self.question)
        self.assertTrue(case.complete)
        self.assertTrue(case.ended)
        for kind in ('incoming', 'merged'):
            for got, expected in zip(case.native[kind], self.native[kind]):
                torch.testing.assert_close(got, expected, atol=0, rtol=0)

    def test_one_merge_loading_preserves_native_inputs_without_a_whole_forward(self):
        reader = self.open()
        history, question, complete, ended = reader.acquisition('case')
        self.assertEqual(history, tuple(self.history))
        self.assertEqual(question, self.question)
        self.assertTrue(complete and ended)
        for index in range(3 * self.model.layers):
            torch.testing.assert_close(reader.incoming('case', index),
                                       self.native['incoming'][index], atol=0, rtol=0)
            torch.testing.assert_close(reader.state('case', index),
                                       self.native['merged'][index], atol=0, rtol=0)

    def test_other_population_or_model_is_refused_before_loading_states(self):
        with self.assertRaisesRegex(ValueError, 'membership'):
            self.open(members={'other': self.prompt})
        with self.assertRaisesRegex(ValueError, 'model'):
            self.open(model_sha='0' * 64)

    def test_same_length_different_prompt_does_not_rebind_a_capture(self):
        reader = self.open(members={'case': list(reversed(self.prompt))})
        with self.assertRaisesRegex(ValueError, 'prompt'):
            reader.read('case')

    def test_changed_native_array_is_refused(self):
        reader = self.open()
        path = self.folder / 'nodes/0/state.npy'
        values = np.load(path)
        values[0, 0] += 1
        np.save(path, values)
        with self.assertRaisesRegex(ValueError, 'sha256'):
            reader.read('case')

    def test_changed_metadata_is_refused(self):
        (self.folder / 'reading.json').write_text(json.dumps({**self.record, 'width': 1}))
        with self.assertRaisesRegex(ValueError, 'sha256'):
            self.open()

    def test_row_ranges_must_partition_the_complete_capture(self):
        path = self.folder / 'row-map.json'
        row_map = json.loads(path.read_text())
        row_map['answers'][0]['question_rows_from'] = 0
        path.write_text(json.dumps(row_map))
        self.record['row_map']['sha256'] = digest(path)
        self.save_record()
        with self.assertRaisesRegex(ValueError, 'partition'):
            self.open()


if __name__ == '__main__':
    unittest.main()
