"""A slow archive must not prevent another independent case from progressing."""
import threading
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline.acquisition import run_a_cohort
class CohortScheduling(unittest.TestCase):
    def test_two_cards_cannot_spend_the_same_free_disk_space(self):
        unit = 4096
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            one, two = root/'one', root/'two'
            one.mkdir()
            two.mkdir()
            with patch.object(run_a_cohort, 'RUN', root), patch.object(
                    run_a_cohort.shutil, 'disk_usage') as disk:
                disk.return_value.free = 180*unit
                self.assertTrue(run_a_cohort.reserve_space('gpu0', one, 100*unit))
                self.assertFalse(run_a_cohort.reserve_space('gpu1', two, 100*unit))
                (one/'recording').write_bytes(b'x'*(60*unit))
                disk.return_value.free = 120*unit
                self.assertFalse(run_a_cohort.reserve_space('gpu1', two, 100*unit))
                # An independent archive releases space while card 0 records.
                disk.return_value.free = 160*unit
                self.assertTrue(run_a_cohort.reserve_space('gpu1', two, 100*unit))
                run_a_cohort.release_space('gpu0')
                run_a_cohort.release_space('gpu1')
                self.assertEqual(json.loads((root/'capture-reservations.json').read_text()), {})

    def test_sparse_future_writes_are_still_reserved(self):
        unit = 1024**2
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            one, two = root/'one', root/'two'
            one.mkdir(); two.mkdir()
            with patch.object(run_a_cohort, 'RUN', root), patch.object(
                    run_a_cohort.shutil, 'disk_usage') as disk:
                disk.return_value.free = 20*unit
                self.assertTrue(run_a_cohort.reserve_space('sums', one, 16*unit))
                with (one/'vectors').open('wb') as f:
                    f.truncate(16*unit)
                # Apparent length is not allocation: these writes are still due.
                self.assertFalse(run_a_cohort.reserve_space('restore', two, 8*unit))

    def test_existing_metadata_does_not_redeem_a_new_download_reservation(self):
        unit = 1024**2
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            one, two = root/'one', root/'two'
            one.mkdir(); two.mkdir()
            with (one/'existing-events').open('wb') as f:
                os.posix_fallocate(f.fileno(), 0, 16*unit)
            with patch.object(run_a_cohort, 'RUN', root), patch.object(
                    run_a_cohort.shutil, 'disk_usage') as disk:
                disk.return_value.free = 20*unit
                self.assertTrue(run_a_cohort.reserve_space('restore-1', one, 12*unit))
                self.assertFalse(run_a_cohort.reserve_space('restore-2', two, 10*unit))

    def test_gpu1_uses_its_own_baseline_and_capture_device(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            execution = root/'baseline-execution.json'
            baseline = root/'baseline'/'case'
            job = dict(id='case', gpu=1, baseline=str(baseline),
                       baseline_execution=str(execution))
            execution.write_text(json.dumps(dict(gpu=1, status='complete',
                command=['observe', str(run_a_cohort.MODEL), str(baseline.parent)])))
            env = run_a_cohort.capture_environment(job)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1')
            self.assertEqual(env['GGML_CUDA_DISABLE_FUSION'], '1')
            with self.assertRaisesRegex(ValueError, 'baseline'):
                run_a_cohort.capture_environment(dict(job, gpu=0))
            with self.assertRaisesRegex(ValueError, 'baseline'):
                run_a_cohort.capture_environment(dict(job, baseline=str(root/'other'/'case')))
            execution.write_text(json.dumps(dict(gpu=1, status='running')))
            with self.assertRaisesRegex(ValueError, 'baseline'):
                run_a_cohort.capture_environment(job)

    def test_another_case_runs_during_archive_without_changing_jobs(self):
        jobs = [dict(id=name, input_sha256=name) for name in ['one', 'two', 'three']]
        next_capture = threading.Event()
        seen, overlapped = [], []

        def operation(job, release):
            seen.append((job, release))
            if job['id'] == 'one':
                overlapped.append(next_capture.wait(timeout=1))
            elif job['id'] == 'two':
                next_capture.set()

        with patch.object(run_a_cohort, 'acquire', side_effect=operation):
            run_a_cohort.run_jobs(jobs, True, workers=2)
        self.assertEqual(overlapped, [True])
        self.assertCountEqual([id(x[0]) for x in seen], [id(x) for x in jobs])
        self.assertTrue(all(release for _, release in seen))


if __name__ == '__main__':
    unittest.main()
