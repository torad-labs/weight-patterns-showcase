"""Compact dose archives retain a qualified base and release suffixes only with verified parents."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from pipeline.weight_edit.compact_dose_archive import archive_dose


BASE_MODEL = "a" * 64
STAGE_MODEL = "b" * 64
TENSOR = "blk.33.ffn_down.weight"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CompactDoseArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "studies/run"
        self.bucket = self.root / "bucket"
        self.actions = []
        self.fail_verify = False

    def put(self, path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            path.write_text(json.dumps(value, indent=1) + "\n")

    def relative(self, path):
        return str(Path(path).relative_to(self.root))

    def files(self, folder):
        return {
            str(path.relative_to(folder)): path.read_bytes()
            for path in sorted(Path(folder).rglob("*"))
            if path.is_file()
        }

    def invoke(self, label, arguments, **options):
        self.assertEqual(arguments[:2], ["torad-research", "traces"])
        action, relative = arguments[2:4]
        local = self.root / "studies" / relative
        remote = self.bucket / relative
        self.actions.append((label, action, relative))
        if action == "upload":
            shutil.copytree(local, remote, dirs_exist_ok=True)
        elif action == "verify":
            if self.fail_verify:
                raise RuntimeError("remote read-back failed")
            self.assertEqual(self.files(local), self.files(remote))
        else:
            self.fail(action)

    def base(self):
        folder = self.run / "steps/1/dose-readings/none"
        capture = folder / "capture"
        self.put(capture / "own.json", {"model_sha256": BASE_MODEL, "answers_read": ["one"]})
        for name, contents in {
            "turns.npy": b"whole turns",
            "norms.npy": b"whole norms",
            "start.npy": b"whole start",
            "index.json": {"connections": ["the whole trace"]},
            "answer.json": {"tokens": [1, 2]},
            "pairs-axis.npy": b"whole axis",
            "pairs-original.npy": b"whole original",
        }.items():
            self.put(capture / "own/one" / name, contents)
        self.put(folder / "score.json", {})
        self.put(folder / "reading.json", {
            "file_sha256": BASE_MODEL,
            "capture": {"folder": self.relative(capture)},
            "own_text": {"record": "base-text.json", "sha256": "c" * 64},
        })

        compact = folder / "compact"
        self.put(compact / "own.json", {
            "model_sha256": BASE_MODEL,
            "recorder_sha256": "r" * 64,
            "card": "0",
            "answers_read": ["one"],
            "tensor": TENSOR,
        })
        for name, contents in {
            "turns-from.npy": b"suffix turns",
            "norms-from.npy": b"suffix norms",
            "start.npy": b"state start",
            "turned-before.npy": b"prefix turns",
            "index.json": {"merges_kept_from": 100},
            "answer.json": {"given_from": "the base"},
            "pairs-axis.npy": b"filtered axis",
            "pairs-original.npy": b"filtered original",
        }.items():
            self.put(compact / "own/one" / name, contents)
        self.put(compact / "qualification.json", {
            "qualified": True,
            "whole": self.relative(capture),
            "whole_record_sha256": digest(capture / "own.json"),
            "reading": self.relative(compact),
            "reading_record_sha256": digest(compact / "own.json"),
            "model_sha256": BASE_MODEL,
            "tensor": TENSOR,
        })
        return folder

    def stage(self, base, name="3"):
        folder = self.run / "steps/1/dose-readings" / name
        capture = folder / "capture"
        self.put(capture / "own.json", {"model_sha256": STAGE_MODEL, "answers_read": ["one"]})
        for file, contents in {
            "turns-from.npy": b"stage suffix turns",
            "norms-from.npy": b"stage suffix norms",
            "index.json": {"merges_kept_from": 100},
            "answer.json": {"given_from": "the base"},
            "pairs-axis.npy": b"stage axis",
            "pairs-original.npy": b"stage original",
        }.items():
            self.put(capture / "own/one" / file, contents)

        archive = base / "capture-archive.json"
        whole_files = json.loads(archive.read_text())["files"] if archive.exists() else {}
        bound = {
            "folder": self.relative(base / "capture/own/one"),
            "turns_sha256": whole_files.get("own/one/turns.npy"),
            "norms_sha256": whole_files.get("own/one/norms.npy"),
            "start_sha256": whole_files.get("own/one/start.npy"),
            "index_sha256": whole_files.get("own/one/index.json"),
            "merges": 105,
        }
        capture_files = {
            "one": {
                file.name: digest(file)
                for file in sorted((capture / "own/one").iterdir())
            }
        }
        self.put(folder / "reading.json", {
            "form": "compact/1",
            "base": {
                "folder": self.relative(base),
                "reading": self.relative(base / "reading.json"),
                "reading_sha256": digest(base / "reading.json"),
                "file_sha256": BASE_MODEL,
                "whole_capture": self.relative(base / "capture"),
                "whole_capture_archive": (
                    {"record": self.relative(archive), "sha256": digest(archive)}
                    if archive.exists() else None
                ),
                "whole_capture_of_each_answer": {"one": bound},
                "filtered_reading": self.relative(base / "compact"),
                "filtered_reading_record_sha256": digest(base / "compact/own.json"),
                "qualification": self.relative(base / "compact/qualification.json"),
                "qualification_sha256": digest(base / "compact/qualification.json"),
                "qualified": True,
                "own_text": {"record": "base-text.json", "sha256": "c" * 64},
            },
            "capture": {
                "folder": self.relative(capture),
                "record": self.relative(capture / "own.json"),
                "answers": 1,
                "files": capture_files,
                "merges_physically_here": [100, 104],
            },
            "files": {"capture/own.json": digest(capture / "own.json")},
        })
        self.put(folder / "score.json", {})
        return folder

    def archive_base(self, base):
        archive_dose(self.root, self.run, base, "base", self.invoke)

    def test_success_binds_verified_whole_and_filtered_bases_before_release(self):
        base = self.base()
        self.archive_base(base)
        stage = self.stage(base)
        self.actions.clear()

        archive_dose(self.root, self.run, stage, "stage", self.invoke)

        self.assertEqual([action for _, action, _ in self.actions], ["upload", "verify"])
        self.assertEqual(set(self.files(stage / "capture")), {"own.json", "own/one/answer.json"})
        receipt = json.loads((stage / "capture-archive.json").read_text())
        self.assertTrue(receipt["remote_bytes_verified"])
        self.assertTrue(receipt["local_released"])
        self.assertEqual(set(receipt["dependencies"]), {"base", "whole_base", "filtered_base"})
        self.assertEqual(
            receipt["dependencies"]["whole_base"]["record"],
            self.relative(base / "capture-archive.json"),
        )
        self.assertEqual(
            receipt["dependencies"]["filtered_base"]["record"],
            self.relative(base / "compact-archive.json"),
        )
        remote = self.bucket / receipt["path"].removeprefix("studies/")
        self.assertEqual(
            {name: digest(remote / name) for name in receipt["files"]},
            receipt["files"],
        )

    def test_retained_base_and_stage_metadata_stay_bound_after_release(self):
        base = self.base()
        self.archive_base(base)
        stage = self.stage(base)
        archive_dose(self.root, self.run, stage, "stage", self.invoke)
        for folder in (base, stage):
            record = json.loads((folder / "capture-archive.json").read_text())
            self.assertEqual(set(record["retained_files"]), {"own.json", "own/one/answer.json"})
            self.assertEqual({name: digest(folder / "capture" / name)
                              for name in record["retained_files"]}, record["retained_files"])
        before = (stage / "capture-archive.json").read_bytes()
        self.actions.clear()
        archive_dose(self.root, self.run, stage, "stage", self.invoke)
        self.assertEqual(self.actions, [])
        self.assertEqual((stage / "capture-archive.json").read_bytes(), before)
        (stage / "capture/own/one/answer.json").write_text('{"changed": true}')
        with self.assertRaisesRegex(ValueError, "changed"):
            archive_dose(self.root, self.run, stage, "stage", self.invoke)
        self.assertEqual(self.actions, [])

    def test_parent_missing_verification_and_mutation_are_refused(self):
        base = self.base()
        unverified_stage = self.stage(base, "unverified")
        with self.assertRaisesRegex(ValueError, "verified"):
            archive_dose(self.root, self.run, unverified_stage, "unverified", self.invoke)

        self.archive_base(base)
        stage = self.stage(base, "changed-parent")
        (base / "compact/own.json").write_bytes(b"changed after read-back")
        with self.assertRaises(ValueError):
            archive_dose(self.root, self.run, stage, "changed-parent", self.invoke)
        self.assertTrue((stage / "capture").exists())

    def test_failed_child_verification_retains_its_physical_capture(self):
        base = self.base()
        self.archive_base(base)
        stage = self.stage(base)
        self.actions.clear()
        self.fail_verify = True

        with self.assertRaisesRegex(RuntimeError, "read-back"):
            archive_dose(self.root, self.run, stage, "stage", self.invoke)

        self.assertTrue((stage / "capture").exists())
        self.assertFalse((stage / "capture-archive.json").exists())
        self.assertEqual([action for _, action, _ in self.actions], ["upload", "verify"])

    def test_resume_reuses_upload_and_still_requires_read_back(self):
        base = self.base()
        self.archive_base(base)
        stage = self.stage(base)
        self.actions.clear()

        archive_dose(self.root, self.run, stage, "stage", self.invoke, verify=False)
        archive_dose(self.root, self.run, stage, "stage", self.invoke, verify=False)
        self.assertEqual([action for _, action, _ in self.actions], ["upload"])
        self.assertTrue((stage / "capture").exists())

        archive_dose(self.root, self.run, stage, "stage", self.invoke)
        archive_dose(self.root, self.run, stage, "stage", self.invoke)
        self.assertEqual([action for _, action, _ in self.actions], ["upload", "verify"])
        self.assertEqual(set(self.files(stage / "capture")), {"own.json", "own/one/answer.json"})

    def test_full_reading_uses_the_existing_capture_archive_path(self):
        folder = self.run / "ordinary"
        capture = folder / "capture"
        self.put(capture / "turns.npy", b"whole native array")
        self.put(capture / "own.json", {})
        self.put(folder / "score.json", {})
        self.put(folder / "reading.json", {
            "capture": {"folder": self.relative(capture)},
        })

        archive_dose(self.root, self.run, folder, "ordinary", self.invoke)

        self.assertEqual([action for _, action, _ in self.actions], ["upload", "verify"])
        self.assertEqual(set(self.files(capture)), {"own.json"})
        receipt = json.loads((folder / "capture-archive.json").read_text())
        self.assertEqual(set(receipt), {"path", "files", "remote_bytes_verified", "local_released", "retained_files"})
        self.assertEqual(receipt["retained_files"], {"own.json": digest(capture / "own.json")})

    def check_unqualified_base_fallback(self, missing):
        base = self.base()
        quality = base / "compact/qualification.json"
        if missing:
            quality.unlink()
        else:
            record = json.loads(quality.read_text())
            record["qualified"] = False
            self.put(quality, record)
        kept = self.files(base / "compact")
        archive_dose(self.root, self.run, base, "base", self.invoke)
        self.assertEqual([action for _, action, _ in self.actions], ["upload", "verify"])
        self.assertTrue(json.loads((base / "capture-archive.json").read_text())["remote_bytes_verified"])
        self.assertFalse((base / "compact-archive.json").exists())
        self.assertEqual(self.files(base / "compact"), kept)

    def test_missing_compact_qualification_keeps_the_whole_capture_fallback(self):
        self.check_unqualified_base_fallback(missing=True)

    def test_failed_compact_qualification_keeps_the_whole_capture_fallback(self):
        self.check_unqualified_base_fallback(missing=False)

    def test_verified_filtered_base_is_retained_and_its_receipt_is_immutable(self):
        base = self.base()
        self.archive_base(base)
        receipt_path = base / "compact-archive.json"
        before = receipt_path.read_bytes()
        self.actions.clear()

        archive_dose(self.root, self.run, base, "base", self.invoke)

        self.assertEqual(self.actions, [])
        self.assertTrue((base / "compact").exists())
        receipt = json.loads(receipt_path.read_text())
        self.assertTrue(receipt["remote_bytes_verified"])
        self.assertFalse(receipt["local_released"])
        self.assertEqual(before, receipt_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
