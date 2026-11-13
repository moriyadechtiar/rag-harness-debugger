"""Archive integrity and the complete offline demonstration."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from ragharnessdebugger.artifacts import IntegrityError, read_jsonl, sha256, verify_manifest
from ragharnessdebugger.data import import_archives
from ragharnessdebugger.demo import run_demo


def fixture_archive(
    root,
    name="fixture.zip",
    relative="runs/example/input.json",
    data=b"{}\n",
    digest=None,
    extra=False,
):
    path = root / name
    manifest = {
        "schema_version": 1,
        "bundle": name,
        "files": {
            relative: {
                "sha256": digest or hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
        },
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data/" + relative, data)
        archive.writestr("bundle-manifest.json", json.dumps(manifest))
        if extra:
            archive.writestr("unlisted.txt", "unexpected")
    return path, {
        "bundle": name,
        "filename": name,
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size,
        "file_count": 1,
    }


class BundleTests(unittest.TestCase):
    def test_import_checks_archive_and_files_and_refuses_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, entry = fixture_archive(root)
            catalog = {"schema_version": 1, "artifacts": [entry]}
            result = import_archives([path], root / "output", expected=catalog)
            self.assertEqual(result["verified_files"], 1)
            self.assertEqual((root / "output/runs/example/input.json").read_bytes(), b"{}\n")
            with self.assertRaises(FileExistsError):
                import_archives([path], root / "output", expected=catalog)
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaises(IntegrityError):
                import_archives([path], root / "bad", expected=catalog)
            self.assertFalse((root / "bad").exists())

    def test_failed_second_archive_leaves_no_partial_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, a = fixture_archive(root, "first.zip")
            second, b = fixture_archive(
                root, "second.zip", "evaluation/labels.csv", digest="0" * 64
            )
            with self.assertRaises(IntegrityError):
                import_archives(
                    [first, second],
                    root / "output",
                    expected={"schema_version": 1, "artifacts": [a, b]},
                )
            self.assertFalse((root / "output").exists())
            self.assertFalse(list(root.glob(".ragharness-import-*")))

    def test_paths_membership_and_overlap_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in ("../escape", "/absolute", "a/../b", "a\\b", "C:/file"):
                with self.subTest(relative=relative):
                    path, entry = fixture_archive(root, relative=relative)
                    with self.assertRaises(IntegrityError):
                        import_archives(
                            [path],
                            root / "output",
                            expected={"schema_version": 1, "artifacts": [entry]},
                        )
                    self.assertFalse((root / "output").exists())
            path, entry = fixture_archive(root, extra=True)
            with self.assertRaises(IntegrityError):
                import_archives(
                    [path], root / "output", expected={"schema_version": 1, "artifacts": [entry]}
                )
            first, a = fixture_archive(root, "first.zip")
            second, b = fixture_archive(root, "second.zip")
            with self.assertRaises(IntegrityError):
                import_archives(
                    [first, second],
                    root / "output",
                    expected={"schema_version": 1, "artifacts": [a, b]},
                )

    def test_required_companion_and_dangling_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, entry = fixture_archive(root)
            entry["requires"] = ["missing.zip"]
            catalog = {"schema_version": 1, "artifacts": [entry]}
            with self.assertRaises(IntegrityError):
                import_archives([path], root / "output", expected=catalog)
            entry["requires"] = []
            try:
                (root / "output").symlink_to(root / "not-present", target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Symlink creation unavailable")
            with self.assertRaises(FileExistsError):
                import_archives([path], root / "output", expected=catalog)
            self.assertTrue((root / "output").is_symlink())


class DemoTests(unittest.TestCase):
    def test_demo_runs_real_audit_replay_freeze_and_label_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_demo(Path(tmp) / "demo")
            audit = Path(result["audit"])
            self.assertTrue(result["synthetic"])
            self.assertEqual(result["blocked_conclusion_findings"], 1)
            self.assertEqual(result["veto_off_replay"]["status"], "replayed")
            self.assertEqual(result["veto_off_replay"]["answer"], "NotMentioned")
            self.assertEqual(result["repair_metrics"][0]["missed_repairs"], 1)
            self.assertGreaterEqual(result["selftests_passed"], 29)
            self.assertFalse(
                [
                    f
                    for f in read_jsonl(audit / "findings.jsonl")
                    if f["type"] in ("violation", "unverifiable")
                ]
            )
            self.assertEqual(len(read_jsonl(audit / "cases.jsonl")), 2)
            self.assertEqual(len(read_jsonl(audit / "replays.jsonl")), 10)
            self.assertNotIn("gold", read_jsonl(audit / "cases.jsonl")[0])
            with (audit / "findings.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            findings = read_jsonl(audit / "findings.jsonl")
            self.assertEqual([r["finding_id"] for r in rows], [f["finding_id"] for f in findings])
            self.assertEqual(
                [json.loads(r["records"]) for r in rows], [f["records"] for f in findings]
            )
            self.assertIn(
                "findings.csv",
                json.loads((audit / "manifest.json").read_text(encoding="utf-8"))["files"],
            )
            verify_manifest(audit / "manifest.json")
            verify_manifest(Path(result["evaluation"]) / "manifest.json")


if __name__ == "__main__":
    unittest.main()
