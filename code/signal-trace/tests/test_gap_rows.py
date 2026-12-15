"""The rows of a sweep: what is checked without a model. The two sources themselves read the original's stored rows and the engine;
they are held to the solver's own row loading on the real rows (records/development/2026-11-14-whole-gap-solver/README.md)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.weight_edit import gap_rows, gap_state


class Standing:
    """A file that holds one state, as far as a source of rows asks."""

    def __init__(self, state):
        self.state = state

    def identity(self):
        return self.state


class TheRowsOfASweep(unittest.TestCase):
    def setUp(self):
        self.members = [dict(id=f'answer-{n}', steps=3 + n, question=2 + n % 2, tokens=list(range(3 + n % 2)), recorded=list(range(10, 13 + n))) for n in range(4)]

    def test_a_matrix_is_known_by_its_tensors_name_and_nothing_else_is_taken_for_one(self):
        self.assertEqual(gap_rows.of_name('blk.7.attn_output.weight'), (7, 'attention'))
        self.assertEqual(gap_rows.of_name('blk.34.ffn_down.weight'), (34, 'feedforward'))
        for other in ('blk.7.proj.weight', 'blk.x.ffn_down.weight', 'blk.7.ffn_down.bias', 'output_norm.weight', 'blk.7.ffn_down.weight.more'):
            with self.assertRaises(ValueError):
                gap_rows.of_name(other)

    def test_the_answers_lie_as_their_rows_do_every_step_first_then_every_question_position(self):
        answers, tokens = gap_rows.lying(self.members)
        steps, questions = [m['steps'] for m in self.members], [m['question'] for m in self.members]
        self.assertEqual([a['answer_rows_from'] for a in answers], np.cumsum([0] + steps)[:-1].tolist())
        self.assertEqual([a['question_rows_from'] for a in answers], (sum(steps) + np.cumsum([0] + questions)[:-1]).tolist())
        covered = sorted(row for a in answers for row in [*range(a['answer_rows_from'], a['answer_rows_from'] + a['steps']), *range(a['question_rows_from'], a['question_rows_from'] + a['question'])])
        self.assertEqual(covered, list(range(sum(steps) + sum(questions))))
        self.assertEqual(tokens['answer-2'], (self.members[2]['tokens'], self.members[2]['recorded']))

    def test_on_its_own_answers_an_answer_keeps_its_question_and_takes_its_own_texts_steps(self):
        own = {m['id']: list(range(50, 52 + 2 * n)) for n, m in enumerate(self.members)}
        answers, tokens = gap_rows.lying(gap_rows.on_own(self.members, own))
        self.assertEqual([a['steps'] for a in answers], [2 + 2 * n for n in range(4)])
        self.assertEqual([a['question'] for a in answers], [m['question'] for m in self.members])
        self.assertEqual([a['question_rows_from'] for a in answers], (sum(2 + 2 * n for n in range(4)) + np.cumsum([0] + [m['question'] for m in self.members])[:-1]).tolist())
        self.assertEqual(tokens['answer-1'], (self.members[1]['tokens'], own['answer-1']))
        self.assertEqual(self.members[1]['recorded'], list(range(10, 14)))   # the recorded answers are left as they were
        for wrong in ({name: own[name] for name in list(own)[:3]}, dict(own, other=[1])):
            with self.assertRaises(ValueError):
                gap_rows.on_own(self.members, wrong)

    def test_a_pass_takes_a_name_no_pass_of_the_run_has_and_no_dot_is_in_it(self):
        with tempfile.TemporaryDirectory() as folder:
            run, state, name = Path(folder), gap_state.identity('a' * 64, {}), 'blk.3.ffn_down.weight'
            first = gap_rows.unused(run, name, state)
            self.assertNotIn('.', first)
            self.assertIn(state['sha256'][:16], first)
            self.assertEqual(Path(first).with_suffix('.stdout.jsonl').name, first + '.stdout.jsonl')   # the recorder's own files keep the whole name
            (run/'passes').mkdir()
            (run/'passes'/f'{first}.stderr.log').write_text('left by a pass that was stopped')
            second = gap_rows.unused(run, name, state)
            (run/'passes'/second).mkdir()
            third, late = gap_rows.unused(run, name, state), gap_rows.unused(run, name, state, '-late')
            self.assertEqual(len({first, second, third, late}), 4)
            self.assertNotEqual(gap_rows.unused(run, 'blk.3.attn_output.weight', state), third)

    def test_the_stored_rows_are_refused_for_a_file_that_holds_another_state_than_the_original(self):
        rows_of = gap_rows.stored(self.members, dict(width={}), np.array([True, False, True, True]), {}, 'residual state', 'a' * 64)
        changed = dict(native_type='bf16', shape=[2, 2, 1, 1], bytes=8, sha256='b' * 64)
        with self.assertRaises(ValueError):
            rows_of('blk.0.attn_output.weight', Standing(gap_state.identity('a' * 64, {'blk.0.attn_output.weight': changed})))
        with self.assertRaises(ValueError):
            rows_of('blk.0.attn_output.weight', Standing(gap_state.identity('c' * 64, {})))


if __name__ == '__main__':
    unittest.main()
