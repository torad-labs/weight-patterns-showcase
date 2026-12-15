"""A staged upload never releases a capture before verified read-back."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from pipeline.weight_edit.loop_archive import CaptureArchive


class StagedCaptureArchive(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run_dir = self.root / "studies/run"
        self.bucket = self.root / "bucket"
        self.actions = []
        self.fail_verify = False
        self.archive = CaptureArchive(self.root, self.run_dir, self.invoke)

    def folder(self, name):
        folder = self.run_dir / name
        capture = folder / "capture"
        capture.mkdir(parents=True)
        (capture / "turns.npy").write_bytes(b"native-array-" + name.encode())
        (capture / "own.json").write_text("{}")
        (folder / "score.json").write_text("{}")
        (folder / "reading.json").write_text(json.dumps(
            {"capture": {"folder": str(capture.relative_to(self.root))}}))
        return folder

    def invoke(self, label, arguments, **options):
        action, relative = arguments[2:4]
        local = self.root / "studies" / relative
        remote = self.bucket / relative
        self.actions.append((action, relative))
        if action == "upload":
            shutil.copytree(local, remote, dirs_exist_ok=True)
        elif action == "verify":
            if self.fail_verify:
                raise RuntimeError("remote read-back failed")
            self.assertEqual(
                {str(p.relative_to(local)): p.read_bytes() for p in local.rglob("*") if p.is_file()},
                {str(p.relative_to(remote)): p.read_bytes() for p in remote.rglob("*") if p.is_file()})
        else:
            self.fail(action)

    def test_next_upload_can_finish_while_first_capture_still_awaits_verification(self):
        first, second = self.folder("first"), self.folder("second")
        self.archive.upload(first, "first")
        self.archive.upload(second, "second")
        self.assertEqual([action for action, _ in self.actions], ["upload", "upload"])
        self.assertTrue((first / "capture").exists())
        self.assertTrue((second / "capture").exists())
        self.assertFalse((first / "capture-archive.json").exists())
        for folder in (first, second):
            self.archive.verify(folder, folder.name)
            record = json.loads((folder / "capture-archive.json").read_text())
            self.assertTrue(record["remote_bytes_verified"])
            self.assertTrue(record["local_released"])
            self.assertEqual(len(record["files"]), 2)
            self.assertTrue((folder / "capture/own.json").is_file())
            self.assertFalse((folder / "capture/turns.npy").exists())

    def test_archived_reading_keeps_its_identity_descriptors_in_place(self):
        folder = self.folder("discoverable")
        capture = folder / "capture"
        member = capture / "own/one"
        member.mkdir(parents=True)
        (member / "answer.json").write_text('{"tokens": [1, 2]}')
        (member / "norms.npy").write_bytes(b"native norms")
        original = self.archive.snapshot(capture)
        kept = {name: original[name] for name in ("own.json", "own/one/answer.json")}

        self.archive.upload(folder, "discoverable")
        self.archive.verify(folder, "discoverable")

        self.assertEqual(self.archive.snapshot(capture), kept)
        receipt = folder / "capture-archive.json"
        before = receipt.read_bytes()
        record = json.loads(before)
        self.assertEqual(record["files"], original)
        self.assertEqual(record["retained_files"], kept)
        self.assertTrue(record["remote_bytes_verified"])
        self.assertTrue(record["local_released"])
        remote = self.bucket / record["path"].removeprefix("studies/")
        self.assertEqual(self.archive.snapshot(remote), original)
        self.archive.upload(folder, "discoverable")
        self.archive.verify(folder, "discoverable")
        self.assertEqual(receipt.read_bytes(), before)
        self.assertEqual([action for action, _ in self.actions], ["upload", "verify"])

    def test_released_metadata_cannot_be_changed_or_lost_silently(self):
        for change in ("changed", "missing"):
            with self.subTest(change=change):
                folder = self.folder(change)
                self.archive.upload(folder, change)
                self.archive.verify(folder, change)
                metadata = folder / "capture/own.json"
                self.assertTrue(metadata.is_file())
                if change == "changed":
                    metadata.write_text('{"changed": true}')
                else:
                    metadata.unlink()
                before = list(self.actions)
                with self.assertRaisesRegex(ValueError, "retained|changed"):
                    self.archive.upload(folder, change)
                with self.assertRaisesRegex(ValueError, "retained|changed"):
                    self.archive.verify(folder, change)
                self.assertEqual(self.actions, before)

    @unittest.skipIf(os.geteuid() == 0, "root bypasses directory permissions")
    def test_interrupted_release_resumes_without_repeating_remote_verification(self):
        folder = self.folder("partial")
        capture = folder / "capture"
        (capture / "a.npy").write_bytes(b"first bulk file")
        blocked = capture / "own/one"
        blocked.mkdir(parents=True)
        (blocked / "answer.json").write_text("{}")
        (blocked / "norms.npy").write_bytes(b"blocked bulk file")
        self.archive.upload(folder, "partial")
        blocked.chmod(0o555)
        try:
            with self.assertRaises(PermissionError):
                self.archive.verify(folder, "partial")
        finally:
            blocked.chmod(0o755)
        self.assertFalse((capture / "a.npy").exists())
        self.assertTrue((capture / "own.json").is_file())
        self.assertTrue((blocked / "answer.json").is_file())
        record = json.loads((folder / "capture-archive.json").read_text())
        self.assertTrue(record["remote_bytes_verified"])
        self.assertFalse(record["local_released"])
        self.archive.upload(folder, "partial")
        self.archive.verify(folder, "partial")
        self.assertEqual(set(self.archive.snapshot(capture)), {"own.json", "own/one/answer.json"})
        self.assertEqual([action for action, _ in self.actions], ["upload", "verify"])

    def test_invalid_verified_receipt_never_releases_the_capture(self):
        folder = self.folder("invalid-receipt")
        self.archive.upload(folder, "invalid-receipt")
        record = json.loads((folder / "capture-upload.json").read_text())
        record.update(remote_bytes_verified=True, local_released="not a boolean")
        (folder / "capture-archive.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "verified|receipt"):
            self.archive.verify(folder, "invalid-receipt")
        self.assertTrue((folder / "capture/turns.npy").is_file())
        self.assertEqual([action for action, _ in self.actions], ["upload"])

    def test_legacy_released_capture_remains_a_noop(self):
        folder = self.folder("legacy")
        self.archive.upload(folder, "legacy")
        self.archive.verify(folder, "legacy")
        capture = folder / "capture"
        if capture.exists():
            shutil.rmtree(capture)
        path = folder / "capture-archive.json"
        record = json.loads(path.read_text())
        record.pop("retained_files", None)
        path.write_text(json.dumps(record))
        self.archive.upload(folder, "legacy")
        self.archive.verify(folder, "legacy")
        self.assertEqual([action for action, _ in self.actions], ["upload", "verify"])

    def test_failed_read_back_retains_the_complete_local_capture(self):
        folder = self.folder("failed")
        self.archive.upload(folder, "failed")
        self.fail_verify = True
        with self.assertRaisesRegex(RuntimeError, "read-back"):
            self.archive.verify(folder, "failed")
        self.assertTrue((folder / "capture/turns.npy").exists())
        self.assertFalse((folder / "capture-archive.json").exists())

    def test_changed_capture_after_upload_is_not_released(self):
        folder = self.folder("changed")
        self.archive.upload(folder, "changed")
        (folder / "capture/turns.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.archive.verify(folder, "changed")
        self.assertTrue((folder / "capture/turns.npy").exists())

    def test_resume_reuses_a_completed_upload_but_still_requires_verification(self):
        folder = self.folder("resume")
        self.archive.upload(folder, "resume")
        self.archive.upload(folder, "resume")
        self.assertEqual([action for action, _ in self.actions], ["upload"])
        self.archive.verify(folder, "resume")
        self.archive.upload(folder, "resume")
        self.archive.verify(folder, "resume")
        self.assertEqual([action for action, _ in self.actions], ["upload", "verify"])

    def test_verification_without_upload_and_a_misdirected_capture_are_refused(self):
        folder = self.folder("not-uploaded")
        with self.assertRaisesRegex(ValueError, "upload"):
            self.archive.verify(folder, "not-uploaded")
        (folder / "reading.json").write_text(json.dumps(
            {"capture": {"folder": "studies/some-other-run/capture"}}))
        with self.assertRaisesRegex(ValueError, "capture"):
            self.archive.upload(folder, "not-uploaded")


if __name__ == "__main__":
    unittest.main()
