"""A fixed coordinate definition binds its original population and every source."""
import json
from pathlib import Path
import tempfile
import unittest

from pipeline.weight_edit import functional_reference as reference
from pipeline.weight_edit.functional_reading import digest, tokens_hash
from tests.test_functional_layout import fixture_plan


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp')
        self.root = Path(self.tmp.name)
        plan, paths = fixture_plan()
        self.members = dict(plan.members)
        self.sources = {}
        self.bind('model', b'original-model', binary=True)
        self.bind('architecture', dict(layers=4, width=2))
        self.bind('tensors', {})
        self.bind('paths', paths)
        table, entries, offset = [], [], 0
        for name, item in self.members.items():
            prompt = list(range(item['question'] + 1))
            self.bind('prompt:' + name, dict(tokens=prompt))
            entries.append(dict(id=name, **item, prompt_sha256=tokens_hash(prompt)))
            table.append(dict(id=name, group='correct'))
            offset += sum(item.values())
        self.bind('row_map', dict(answers=entries, rows=offset))
        self.bind('reading', dict(format='whole-gap-reading/1', table=table,
            answers_read=list(self.members), model_sha256=self.sources['model']['sha256'],
            width=2, rows=offset, row_map=dict(file='row-map.json', sha256=self.sources['row_map']['sha256']),
            merges=[dict(merge=i) for i in range(12)]))
        self.bind('original_membership', dict(donors=list(self.members),
            original_model_sha256=self.sources['model']['sha256'],
            original_reading=self.sources['reading'],
            paths=dict(file='paths.json', sha256=self.sources['paths']['sha256'])))

    def bind(self, key, content, binary=False):
        file = self.root / (key.replace(':', '-') + '.json')
        file.write_bytes(content if binary else json.dumps(content).encode())
        self.sources[key] = dict(record=file.name, sha256=digest(file))

    def tearDown(self):
        self.tmp.cleanup()

    def test_definition_uses_all_original_success_axes_and_no_numerical_claim(self):
        made = reference.compile_definition(self.root, self.sources)
        self.assertEqual(made['successes'], list(self.members))
        self.assertEqual(made['counts']['axis_events'], sum(sum(x.values()) for x in self.members.values()))
        self.assertEqual(made['counts']['axis_merge_events'], 12 * made['counts']['axis_events'])
        self.assertFalse(made['numerical_functions_materialized'])
        plan = reference.load_definition(self.root, made)
        self.assertEqual(plan.axes, tuple(self.members))

    def test_wrong_recipients_are_not_added_to_the_original_probe_bank(self):
        row = json.loads((self.root / 'reading.json').read_text())
        row['table'][-1]['group'] = 'wrong'
        self.bind('reading', row)
        membership = json.loads((self.root / 'original_membership.json').read_text())
        membership['original_reading'] = self.sources['reading']
        membership['donors'] = list(self.members)[:-1]
        self.bind('original_membership', membership)
        made = reference.compile_definition(self.root, self.sources)
        self.assertEqual(len(made['members']), 4)
        self.assertEqual(made['successes'], list(self.members)[:-1])

    def test_changed_source_or_member_metadata_cannot_rebind_a_reference(self):
        made = reference.compile_definition(self.root, self.sources)
        (self.root / 'paths.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'sha256'):
            reference.load_definition(self.root, made)

    def test_a_rewritten_definition_cannot_hide_incomplete_original_counts(self):
        made = reference.compile_definition(self.root, self.sources)
        made['counts']['axis_events'] -= 1
        with self.assertRaisesRegex(ValueError, 'definition'):
            reference.load_definition(self.root, made)

    def test_membership_must_be_original_successes_not_a_selected_subset(self):
        membership = json.loads((self.root / 'original_membership.json').read_text())
        membership['donors'] = membership['donors'][:-1]
        self.bind('original_membership', membership)
        with self.assertRaisesRegex(ValueError, 'success'):
            reference.compile_definition(self.root, self.sources)

    def test_prompts_bind_acquisition_but_cannot_select_function_support(self):
        self.bind('prompt:a', dict(tokens=[9, 8, 7]))
        with self.assertRaisesRegex(ValueError, 'prompt'):
            reference.compile_definition(self.root, self.sources)


if __name__ == '__main__':
    unittest.main()
