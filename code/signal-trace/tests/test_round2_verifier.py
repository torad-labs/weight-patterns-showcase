import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.native_records import run_declaration
from pipeline.research_guard.verify_round2 import (
    ROOT,
    affected_staged_runs,
    export_changed_run_indexed_refs,
    load_runs,
    verify,
    verify_staged_index,
)
from tests.guard_fixture import copy_method

METHOD = 'studies/04-round-2-overlap/round-2-method.json'


def full_declaration(**extra):
    d = dict(method_step=[1, 2, 3, 4], why_this_direction='w', why_it_might_be_wrong='x',
             repeating_pattern_check='p', hypothesis='h', what_went_wrong_before='b', rule='r',
             prediction='pr', would_weaken_it='ww', inputs=['shared/in.json'],
             outputs=['studies/04-round-2-overlap/runs/overlap/OVERLAP.md'], run_by='astra')
    d.update(extra)
    return d


class Round2Verifier(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp)
        copy_method(self.tmp, read_only_inputs='shared')
        (self.tmp / 'shared').mkdir(); (self.tmp / 'shared/in.json').write_text('{}')
        (self.tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap')
        self.runs = self.tmp / 'studies/04-round-2-overlap/runs'

    def run_folder(self, name, declaration, result=None):
        folder = self.runs / name; folder.mkdir(parents=True)
        (folder / 'declaration.json').write_text(json.dumps(declaration))
        if result is not None:
            (folder / 'result.json').write_text(json.dumps(result))
        return folder

    def test_status_page_exact_run_id(self):
        from pipeline.research_guard.verify_round2 import check_status_page
        page = "studies/04-round-2-overlap/ROUND-2.md"
        for reference, ok in (("overlap-retry",False),("pre-overlap",False),("overlap.v2",False),
                              ("overlap_extra",False),("runs/overlap/declaration.json",True),("overlap.",True)):
            (self.tmp/page).write_text(reference)
            problems = []
            check_status_page(self.tmp, {"status_page":page}, ["overlap"], problems)
            self.assertEqual(not problems,ok,reference)

    def test_complete_overlap_declaration_passes(self):
        self.run_folder('overlap', full_declaration())
        self.assertEqual(verify(self.tmp), [])

    def test_staged_spec_cannot_be_missing_even_with_live_proofs(self):
        from pipeline.research_guard.lean_spec import SPEC
        (self.tmp / SPEC).rename(self.tmp / 'removed.lean')
        self.assertIn(f'{SPEC}: frozen Lean specification is missing',
                      verify_staged_index(self.tmp, data_root=ROOT, changed_runs=[]))

    def test_the_runs_folder_itself_is_not_an_input(self):
        for spelling in ('studies/04-round-2-overlap/runs', 'studies/04-round-2-overlap/runs/'):
            (self.runs / 'overlap').mkdir(parents=True, exist_ok=True)
            (self.runs / 'overlap/declaration.json').write_text(json.dumps(full_declaration(inputs=['shared/in.json', spelling])))
            self.assertEqual(verify(self.tmp), [f'overlap: input {spelling} is the whole runs folder, not a run or a file of one'])

    def test_a_target_or_an_input_that_is_no_path_is_reported_not_raised(self):
        self.run_folder('overlap', full_declaration())
        (self.tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap edit-a')
        for target in ('studies/04-round-2-overlap/runs', 'studies/04-round-2-overlap/runs/.', ['studies/04-round-2-overlap/runs/overlap'], 7):
            folder = self.runs / 'edit-a'; folder.mkdir(exist_ok=True)
            (folder / 'declaration.json').write_text(json.dumps(full_declaration(
                method_step=5, target_source=target, outputs=['studies/04-round-2-overlap/runs/edit-a/x'])))
            self.assertEqual(verify(self.tmp), ['edit-a: edit steps need target_source inside a step-3/4 overlap run'], target)
        (folder / 'declaration.json').write_text(json.dumps(full_declaration(
            inputs=['shared/in.json', ['shared/in.json'], 3, ''], outputs=['studies/04-round-2-overlap/runs/edit-a/x'])))
        self.assertEqual(verify(self.tmp), ["edit-a: input ['shared/in.json'] is not a path", 'edit-a: input 3 is not a path',
                                            "edit-a: input '' is not a path"])

    def test_missing_reasoning_fields_fail(self):
        d = full_declaration(); del d['why_this_direction']; del d['repeating_pattern_check']
        self.run_folder('overlap', d)
        problems = verify(self.tmp)
        self.assertTrue(any('why_this_direction' in p for p in problems))
        self.assertTrue(any('repeating_pattern_check' in p for p in problems))

    def test_bare_or_underived_parameter_fails(self):
        self.run_folder('overlap', full_declaration(parameters=dict(cap=0.072, step=dict(measured_from='shared/in.json'))))
        problems = verify(self.tmp)
        self.assertTrue(any('cap is a bare number' in p for p in problems))
        self.assertTrue(any('step lacks derivation' in p for p in problems))
        self.assertTrue(any('step lacks scales_with' in p for p in problems))

    def test_edit_needs_an_overlap_target(self):
        self.run_folder('edit-a', full_declaration(method_step=5, target_source='studies/04-round-2-overlap/runs/overlap/declaration.json',
                                                   outputs=['studies/04-round-2-overlap/runs/edit-a/x']))
        (self.tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap edit-a')
        self.assertTrue(any('step-3/4 overlap run' in p for p in verify(self.tmp)))
        self.run_folder('overlap', full_declaration())
        self.assertEqual(verify(self.tmp), [])

    def test_first_attempt_reference_and_unlisted_run_fail(self):
        self.run_folder('other', full_declaration(rule='reuse joint-a2 targets', outputs=['studies/04-round-2-overlap/runs/other/x']))
        problems = verify(self.tmp)
        self.assertTrue(any('joint-a2' in p for p in problems))
        self.assertTrue(any('does not mention run other' in p for p in problems))

    def test_original_model_read_needs_declared_hash(self):
        method = json.loads((self.tmp / METHOD).read_text())
        model = self.tmp / method['read_only_model']['path']
        model.parent.mkdir(parents=True)
        model.write_bytes(b'gguf')
        inputs = ['shared/in.json', method['read_only_model']['path']]
        self.run_folder('overlap', full_declaration(inputs=inputs))
        self.assertTrue(any('model_sha256' in p for p in verify(self.tmp)))
        (self.runs / 'overlap/declaration.json').write_text(json.dumps(
            full_declaration(inputs=inputs, model_sha256=method['read_only_model']['sha256'])))
        self.assertEqual(verify(self.tmp), [])

    def test_uncommitted_declaration_and_result_are_valid_records(self):
        method = json.loads((self.tmp / METHOD).read_text())
        result = {field: 'recorded outcome' for field in method['result_fields']}
        self.run_folder('overlap', full_declaration(), result)
        self.assertEqual(verify(self.tmp), [])

    def test_sweep_record_does_not_require_a_separate_step_5_run(self):
        folder = self.run_folder('overlap', full_declaration())
        self.run_folder('sweep', full_declaration(
            method_step=6,
            target_source=str((folder / 'declaration.json').relative_to(self.tmp)),
            outputs=['studies/04-round-2-overlap/runs/sweep/result.json']))
        (self.tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap sweep')
        self.assertEqual(verify(self.tmp), [])

    def test_native_record_can_be_updated_after_outputs_exist(self):
        declaration = full_declaration()
        folder = self.run_folder('overlap', declaration)
        output = folder / 'capture.f32'
        output.write_bytes(b'recorded output')
        os.utime(output, ns=(1, 1))
        with patch.object(run_declaration, 'ROOT', self.tmp):
            self.assertEqual(run_declaration.check_native_run(folder, folder / 'declaration.json'), declaration)

    def test_staged_root_with_data_root_judges_staged_docs_and_allows_untracked_bulk_data(self):
        data_tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, data_tmp)
        (data_tmp / 'shared').mkdir(parents=True)
        (data_tmp / 'shared/bulk.f32').write_bytes(b'bulk')
        (data_tmp / 'studies/04-round-2-overlap').mkdir(parents=True)
        (data_tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap new-run')
        self.run_folder('new-run', full_declaration(inputs=['shared/bulk.f32'], outputs=['studies/04-round-2-overlap/runs/new-run/x']))
        # Staged ROUND-2.md only mentions `overlap`, NOT `new-run`: MUST fail even though data_root's ROUND-2.md mentions it!
        problems = verify(self.tmp, data_root=data_tmp)
        self.assertTrue(any('does not mention run new-run' in p for p in problems), f'Expected missing staged ROUND-2.md entry, got: {problems}')
        # Once staged ROUND-2.md mentions `new-run`, untracked bulk input in data_root passes cleanly!
        (self.tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap new-run')
        self.assertEqual(verify(self.tmp, data_root=data_tmp), [])

        # Also test verify_staged_index directly (staged-root vs data_root):
        # 1) Missing staged ROUND-2.md fails even if data_root mentions the run.
        # 2) Missing staged `records/...` parameter citation fails even if data_root has the file!
        (data_tmp / 'studies/04-round-2-overlap/round-2-method.json').write_text(
            (self.tmp / 'studies/04-round-2-overlap/round-2-method.json').read_text()
        )
        (data_tmp / 'records/dev').mkdir(parents=True)
        (data_tmp / 'records/dev/diag.json').write_text('{}')
        (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
            inputs=['shared/bulk.f32'],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
            parameters=dict(k=dict(measured_from='records/dev/diag.json', derivation='d', scales_with='s')),
        )))
        (self.tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap')
        staged_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run'])
        self.assertTrue(any('does not mention run new-run' in p for p in staged_probs), f'Expected staged status failure: {staged_probs}')
        self.assertTrue(any('cites a missing record records/dev/diag.json' in p for p in staged_probs), f'Expected staged citation failure: {staged_probs}')
        (self.tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap new-run')
        (self.tmp / 'records/dev').mkdir(parents=True)
        (self.tmp / 'records/dev/diag.json').write_text('{}')
        self.assertEqual(verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run']), [])

        # 3) Live-only run declaration metadata inside runs_root MUST NOT satisfy staged measured_from!
        (data_tmp / 'studies/04-round-2-overlap/runs/live-only').mkdir(parents=True)
        (data_tmp / 'studies/04-round-2-overlap/runs/live-only/declaration.json').write_text(json.dumps(full_declaration()))
        (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
            inputs=['shared/bulk.f32'],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
            parameters=dict(k=dict(
                measured_from='studies/04-round-2-overlap/runs/live-only/declaration.json',
                derivation='d', scales_with='s',
            )),
        )))
        meta_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run'])
        self.assertTrue(
            any('cites a missing record studies/04-round-2-overlap/runs/live-only/declaration.json' in p for p in meta_probs),
            f'Expected live-only run declaration citation to fail staged check, got: {meta_probs}',
        )

        # 4) Live-only non-bulk JSON metadata under a STAGED step-3 run MUST fail in BOTH `inputs` and `target_source`,
        #    while live bulk `.npz` / bulk `.f32` subdirs under that staged run MUST pass, and live-only runs MUST fail!
        self.run_folder('overlap', full_declaration())
        (data_tmp / 'studies/04-round-2-overlap/runs/overlap').mkdir(parents=True)
        (data_tmp / 'studies/04-round-2-overlap/runs/overlap/cases.json').write_text('{}')
        (data_tmp / 'studies/04-round-2-overlap/runs/overlap/result.json').write_text('{}')
        (data_tmp / 'studies/04-round-2-overlap/runs/overlap/recurrence.npz').write_bytes(b'npz')
        (data_tmp / 'studies/04-round-2-overlap/runs/overlap/baseline').mkdir(parents=True)
        (data_tmp / 'studies/04-round-2-overlap/runs/overlap/baseline/0a_X.f32').write_bytes(b'\x00\x00\x00\x00')
        (data_tmp / 'studies/04-round-2-overlap/runs/live-only/recurrence.npz').write_bytes(b'npz')
        outside_file = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, outside_file)
        outside_json = outside_file / 'outside.json'
        outside_json.write_text('{}')

        # 4a) Live-only `overlap/cases.json` in `inputs` fails
        (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
            inputs=['studies/04-round-2-overlap/runs/overlap/cases.json'],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
        )))
        in_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run'])
        self.assertTrue(
            any('input studies/04-round-2-overlap/runs/overlap/cases.json does not exist' in p for p in in_probs),
            f'Expected live-only overlap/cases.json input to fail staged check, got: {in_probs}',
        )

        # 4b) Live-only `overlap/result.json` in `target_source` fails
        (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
            method_step=5,
            target_source='studies/04-round-2-overlap/runs/overlap/result.json',
            inputs=['shared/bulk.f32'],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
        )))
        ts_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run'])
        self.assertTrue(
            any('edit steps need target_source inside a step-3/4 overlap run' in p for p in ts_probs),
            f'Expected live-only overlap/result.json target_source to fail staged check, got: {ts_probs}',
        )

        # 4c) Live bulk `.npz` under an UNSTAGED (live-only) step-3 run fails `target_source`
        (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
            method_step=5,
            target_source='studies/04-round-2-overlap/runs/live-only/recurrence.npz',
            inputs=['shared/bulk.f32'],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
        )))
        untracked_run_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run'])
        self.assertTrue(
            any('edit steps need target_source inside a step-3/4 overlap run' in p for p in untracked_run_probs),
            f'Expected live-only source run target_source to fail staged check, got: {untracked_run_probs}',
        )

        # 4d) Absolute or out-of-root `measured_from` MUST fail even when the file exists on disk!
        for bad_cite in (str(outside_json), os.path.relpath(outside_json, self.tmp)):
            (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
                inputs=['shared/bulk.f32'],
                outputs=['studies/04-round-2-overlap/runs/new-run/x'],
                parameters=dict(k=dict(measured_from=bad_cite, derivation='d', scales_with='s')),
            )))
            esc_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run'])
            self.assertTrue(
                any(f'cites a missing record {bad_cite}' in p for p in esc_probs),
                f'Expected out-of-root measured_from {bad_cite!r} to fail staged check, got: {esc_probs}',
            )

        # 4e) Permitted live bulk `.npz` (`target_source` & `inputs`) and bulk `.f32` subdir under STAGED `overlap` pass!
        (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
            method_step=5,
            target_source='studies/04-round-2-overlap/runs/overlap/recurrence.npz',
            inputs=[
                'shared/bulk.f32',
                'studies/04-round-2-overlap/runs/overlap/recurrence.npz',
                'studies/04-round-2-overlap/runs/overlap/baseline',
            ],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
        )))
        self.assertEqual(verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run']), [])

        # 5) Direct live symlink files, intermediate symlink dirs, and reserved-named live files MUST fail
        #    live bulk fallback across inputs, target_source, and measured_from!
        live_overlap = data_tmp / 'studies/04-round-2-overlap/runs/overlap'
        os.symlink(live_overlap / 'recurrence.npz', live_overlap / 'link.npz')
        os.symlink(live_overlap / 'baseline', live_overlap / 'link_dir')
        (live_overlap / 'reserved-test.npz').write_bytes(b'npz')

        # 5a) Direct symlink file in inputs, target_source, measured_from
        (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
            method_step=5,
            target_source='studies/04-round-2-overlap/runs/overlap/link.npz',
            inputs=['studies/04-round-2-overlap/runs/overlap/link.npz'],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
            parameters=dict(k=dict(
                measured_from='studies/04-round-2-overlap/runs/overlap/link.npz',
                derivation='d', scales_with='s',
            )),
        )))
        sym_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run'])
        self.assertTrue(any('input studies/04-round-2-overlap/runs/overlap/link.npz does not exist' in p for p in sym_probs), sym_probs)
        self.assertTrue(any('edit steps need target_source inside a step-3/4 overlap run' in p for p in sym_probs), sym_probs)
        self.assertTrue(any('cites a missing record studies/04-round-2-overlap/runs/overlap/link.npz' in p for p in sym_probs), sym_probs)

        # 5b) Intermediate symlink dir and reserved-named live file in inputs
        (self.runs / 'new-run/declaration.json').write_text(json.dumps(full_declaration(
            inputs=[
                'studies/04-round-2-overlap/runs/overlap/link_dir/0a_X.f32',
                'studies/04-round-2-overlap/runs/overlap/reserved-test.npz',
            ],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
        )))
        sym_dir_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=['new-run'])
        self.assertTrue(any('link_dir/0a_X.f32 does not exist' in p for p in sym_dir_probs), sym_dir_probs)
        self.assertTrue(any('reserved-test.npz does not exist' in p for p in sym_dir_probs), sym_dir_probs)

    def test_staged_export_includes_indexed_non_clean60_inputs_on_real_declaration(self):
        # Positive regression for real tracked run `acquisition-single-card`: its tracked input
        # `studies/04-round-2-overlap/inputs/observation/response-correspondence/index.json` lives outside
        # `clean-60-v2/`, so `export_changed_run_indexed_refs` MUST export it from Git index (without
        # ever exporting any `reserved` path) so `verify_staged_index` accepts the real indexed declaration.
        stage = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, stage)
        base_paths = [
            'STATE.md', 'AGENTS.md', 'README.md',
            'code/signal-trace/pipeline/', 'spec/lean/',
            'studies/04-round-2-overlap/ROUND-2.md',
            'studies/04-round-2-overlap/round-2-method.json',
            'studies/04-round-2-overlap/inputs/clean-60-v2/',
            'studies/04-round-2-overlap/input-archives/',
            'studies/04-round-2-overlap/runs/',
            'records/development/2026-11-28-token-dependence-audit/',
        ]
        indexed = subprocess.check_output(['git', 'ls-files', '-z', '--', *base_paths], cwd=ROOT)
        subprocess.run(['git', 'checkout-index', '-f', '--stdin', '-z', f'--prefix={stage}/'], cwd=ROOT, input=indexed, check=True)
        exported = export_changed_run_indexed_refs(stage, ROOT, ['acquisition-single-card'])
        self.assertIn('studies/04-round-2-overlap/inputs/observation/response-correspondence/index.json', exported)
        self.assertFalse(any('reserved' in p.lower() for p in exported))
        self.assertTrue((stage / 'studies/04-round-2-overlap/inputs/observation/response-correspondence/index.json').is_file())
        self.assertEqual(
            verify_staged_index(stage, data_root=ROOT, changed_runs=['acquisition-single-card']),
            [],
        )

    def test_staged_verifier_reads_indexed_losses_archives_and_rechecks_reference_changes(self):
        # 1) Staged `recorded_losses` is read strictly from `stage_root` (not working-tree `data_root`)
        #    and its problems are NEVER discarded.
        import hashlib
        data_tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, data_tmp)
        (data_tmp / 'shared').mkdir(parents=True)
        (data_tmp / 'shared/bulk.f32').write_bytes(b'bulk')
        (data_tmp / 'studies/04-round-2-overlap').mkdir(parents=True)
        (data_tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap new-run')
        self.run_folder('new-run', full_declaration(
            inputs=['shared/bulk.f32'],
            outputs=['studies/04-round-2-overlap/runs/new-run/x'],
            parameters=dict(k=dict(measured_from='records/dev/diag.json', derivation='d', scales_with='s')),
        ))
        (self.tmp / 'studies/04-round-2-overlap/ROUND-2.md').write_text('overlap new-run')
        (self.tmp / 'records/dev').mkdir(parents=True)
        (self.tmp / 'records/dev/diag.json').write_text('{}')

        # Valid recorded-losses.json exists in live `data_tmp`, but `self.tmp` (staged) has tampered bytes!
        loss_rel = 'records/losses.json'
        valid_loss = json.dumps(dict(
            form='recorded-losses/1',
            paths={
                'studies/04-round-2-overlap/runs/old/lost.f32': dict(
                    sha256='0' * 64, why='lost', declared_by=dict(old='1' * 64), bound_by={},
                )
            },
        )).encode()
        loss_sha = hashlib.sha256(valid_loss).hexdigest()
        (data_tmp / loss_rel).parent.mkdir(parents=True, exist_ok=True)
        (data_tmp / loss_rel).write_bytes(valid_loss)
        (self.tmp / loss_rel).parent.mkdir(parents=True, exist_ok=True)
        (self.tmp / loss_rel).write_bytes(b'{"tampered": true}')
        method_doc = json.loads((self.tmp / METHOD).read_text())
        method_doc['recorded_losses'] = dict(record=loss_rel, sha256=loss_sha, why='test')
        (self.tmp / METHOD).write_text(json.dumps(method_doc))
        loss_probs = verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=[], changed_paths=[])
        self.assertTrue(
            any('recorded losses:' in p and 'not the file the method file hashed' in p for p in loss_probs),
            f'Expected tampered staged recorded-losses.json to fail even with valid data_root, got: {loss_probs}',
        )
        # Fix staged recorded-losses.json -> now passes!
        (self.tmp / loss_rel).write_bytes(valid_loss)
        self.assertEqual(verify_staged_index(self.tmp, data_root=data_tmp, changed_runs=[], changed_paths=[]), [])

        # 2) Staged `input-archives/` is read strictly from `stage_root` (not `data_root`), and
        #    a corrupt staged archive record fails when touched in `changed_paths` even if `data_root` is clean!
        (data_tmp / 'studies/04-round-2-overlap/input-archives').mkdir(parents=True, exist_ok=True)
        (data_tmp / 'studies/04-round-2-overlap/input-archives/excluded.json').write_text(
            json.dumps(dict(sealed_name_prefixes=['reserved'], no_fit_answers=['dummy-nofit']))
        )
        (self.tmp / 'studies/04-round-2-overlap/input-archives').mkdir(parents=True, exist_ok=True)
        (self.tmp / 'studies/04-round-2-overlap/input-archives/excluded.json').write_text(
            json.dumps(dict(sealed_name_prefixes=['reserved'], no_fit_answers=['dummy-nofit']))
        )
        (self.tmp / 'studies/04-round-2-overlap/input-archives/bad.json').write_text('{not-json')
        arch_probs = verify_staged_index(
            self.tmp, data_root=data_tmp, changed_runs=[],
            changed_paths=['studies/04-round-2-overlap/input-archives/bad.json'],
        )
        self.assertTrue(
            any('input archive bad.json' in p for p in arch_probs),
            f'Expected corrupt staged input-archives/bad.json to fail, got: {arch_probs}',
        )
        (self.tmp / 'studies/04-round-2-overlap/input-archives/bad.json').unlink()

        # 3) Reference-driven recheck: deleting `records/dev/diag.json` in `stage_root` (leaving `runs/new-run/`
        #    unchanged!) MUST still trigger checking `new-run` via `changed_paths` and report the missing record!
        (data_tmp / 'records/dev').mkdir(parents=True, exist_ok=True)
        (data_tmp / 'records/dev/diag.json').write_text('{}')
        (self.tmp / 'records/dev/diag.json').unlink()
        ref_probs = verify_staged_index(
            self.tmp, data_root=data_tmp, changed_runs=[],
            changed_paths=['records/dev/diag.json'],
        )
        self.assertTrue(
            any('new-run: parameter k cites a missing record records/dev/diag.json' in p for p in ref_probs),
            f'Expected changed external ref to trigger recheck of unchanged new-run, got: {ref_probs}',
        )

        # 4) Deleted archive record selection MUST come strictly from Git HEAD (never working-tree data_root!):
        #    simulate staged deletion of `70985a4de25b-baseline.json` (absent from BOTH stage and an empty temp
        #    working tree) — `affected_staged_runs(..., repo_root=ROOT)` MUST still find all 25 committed consumers!
        stage_del = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, stage_del)
        empty_worktree = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, empty_worktree)
        base_del = subprocess.check_output(
            ['git', 'ls-files', '-z', '--',
             'studies/04-round-2-overlap/round-2-method.json',
             'studies/04-round-2-overlap/runs/'],
            cwd=ROOT,
        )
        subprocess.run(['git', 'checkout-index', '-f', '--stdin', '-z', f'--prefix={stage_del}/'], cwd=ROOT, input=base_del, check=True)
        method_real = json.loads((stage_del / METHOD).read_text())
        staged_real_runs = load_runs(stage_del, method_real)
        del_rel = 'studies/04-round-2-overlap/input-archives/70985a4de25b-baseline.json'
        # Even with empty_worktree (no .git, no file on disk), passing repo_root=ROOT reads Git HEAD deterministically:
        from_git_head = affected_staged_runs(
            staged_real_runs, [del_rel], method_real, stage_root=stage_del, repo_root=ROOT,
        )
        self.assertEqual(len(from_git_head), 25, f'Expected 25 consumers via Git HEAD, got {len(from_git_head)}')
        # Conversely, a working-tree-only copy in a non-git folder MUST NOT affect selection when HEAD/head_root lacks it!
        (empty_worktree / del_rel).parent.mkdir(parents=True, exist_ok=True)
        (empty_worktree / del_rel).write_bytes((ROOT / del_rel).read_bytes())
        from_worktree_only = affected_staged_runs(
            staged_real_runs, [del_rel], method_real, stage_root=stage_del, repo_root=empty_worktree,
        )
        self.assertEqual(from_worktree_only, [], 'Working-tree-only archive file must never influence Git-based selector')

    def test_staged_state_md_edit_and_deletions_scope_unchanged_runs_honestly(self):
        # 1) Editing STATE.md (present in stage) must NOT falsely fail unchanged historical runs
        #    on unrelated .gitignored / restored untracked bulk/capture JSON files.
        # 2) Deleting STATE.md from stage MUST catch all 4 historical runs citing STATE.md.
        # 3) Deleting 70985a4de25b-baseline.json from stage MUST catch unchanged consumers whose
        #    controlled-bf16-1/baseline input lost its covering archive.
        stage = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, stage)
        base_paths = [
            'STATE.md', 'AGENTS.md', 'README.md',
            'code/signal-trace/pipeline/', 'spec/lean/',
            'studies/04-round-2-overlap/ROUND-2.md',
            'studies/04-round-2-overlap/round-2-method.json',
            'studies/04-round-2-overlap/inputs/clean-60-v2/',
            'studies/04-round-2-overlap/input-archives/',
            'studies/04-round-2-overlap/runs/',
            'records/maintenance-runs/2026-11-19-evening-studies-deletion/recorded-losses.json',
            'records/development/2026-11-28-token-dependence-audit/',
        ]
        indexed = subprocess.check_output(['git', 'ls-files', '-z', '--', *base_paths], cwd=ROOT)
        subprocess.run(['git', 'checkout-index', '-f', '--stdin', '-z', f'--prefix={stage}/'], cwd=ROOT, input=indexed, check=True)

        # (1) STATE.md present -> 0 false positives on unchanged historical runs
        self.assertEqual(
            verify_staged_index(stage, data_root=ROOT, changed_paths=['STATE.md']),
            [],
        )

        # (2) STATE.md deleted from stage -> catches all 4 historical runs citing STATE.md
        state_bytes = (stage / 'STATE.md').read_bytes()
        (stage / 'STATE.md').unlink()
        del_state_probs = verify_staged_index(stage, data_root=ROOT, changed_paths=['STATE.md'])
        for hist_run in (
            'functional-baseline-original',
            'recipient-prefix-target-original',
            'signed-residual-contrast-original',
            'whole-context-targets-original',
        ):
            self.assertTrue(
                any(p.startswith(f'{hist_run}:') and 'cites a missing record STATE.md' in p for p in del_state_probs),
                f'Expected missing STATE.md failure for {hist_run}, got: {del_state_probs}',
            )
        (stage / 'STATE.md').write_bytes(state_bytes)

        # (3) 70985a4de25b-baseline.json deleted from stage -> catches unchanged consumers
        arch_rel = 'studies/04-round-2-overlap/input-archives/70985a4de25b-baseline.json'
        (stage / arch_rel).unlink()
        del_arch_probs = verify_staged_index(stage, data_root=ROOT, changed_paths=[arch_rel])
        self.assertTrue(
            any('recipient-prefix-target-original: input studies/04-round-2-overlap/runs/controlled-bf16-1/baseline does not exist' in p
                for p in del_arch_probs),
            f'Expected deleted archive consumer failure, got: {del_arch_probs}',
        )

    def test_repository_itself_verifies(self):
        self.assertEqual(verify(ROOT), [])


if __name__ == '__main__':
    unittest.main()
