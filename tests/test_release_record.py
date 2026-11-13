"""Historical evidence stays interpretable when the working source changes."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "check_snapshot", ROOT / "maintainers/check_snapshot.py"
)
snapshot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snapshot)


class ReleaseRecordTests(unittest.TestCase):
    def test_records_identify_a_snapshot_without_claiming_to_verify_current_source(self):
        paths = list((ROOT / "maintainers/verification").glob("*/release.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(record=path.parent.name):
                record = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(record["record_kind"], "snapshot_verification")
                self.assertTrue(record["package_version"])
                self.assertTrue(record["verified_at"])
                self.assertNotIn("remaining_release_work", record)
                hashes = record["source_tree_sha256"]
                self.assertTrue(hashes)
                for name, value in hashes.items():
                    self.assertTrue(name.startswith("src/ragharnessdebugger/"))
                    self.assertNotIn("..", Path(name).parts)
                    self.assertRegex(value, r"^[0-9a-f]{64}$")
                self.assertRegex(record["pyproject_sha256"], r"^[0-9a-f]{64}$")
                results = record["harness_equivalence"]
                self.assertEqual(
                    results["executions"], sum(r["executions"] for r in results["runs"])
                )
                self.assertEqual(results["matches"], sum(r["matches"] for r in results["runs"]))

    def test_explicit_snapshot_check_detects_source_changes_but_ignores_document_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src/ragharnessdebugger/example.py"
            source.parent.mkdir(parents=True)
            source.write_text("value = 1\n", encoding="utf-8")
            project = root / "pyproject.toml"
            project.write_text("[project]\n", encoding="utf-8")
            record = {
                "source_tree_sha256": {
                    source.relative_to(root).as_posix(): hashlib.sha256(
                        source.read_bytes()
                    ).hexdigest()
                },
                "pyproject_sha256": hashlib.sha256(project.read_bytes()).hexdigest(),
            }
            self.assertTrue(snapshot.compare_snapshot(record, root)["matches_snapshot"])
            (root / "README.md").write_text("An ordinary documentation edit.\n", encoding="utf-8")
            self.assertTrue(snapshot.compare_snapshot(record, root)["matches_snapshot"])
            source.write_text("value = 2\n", encoding="utf-8")
            result = snapshot.compare_snapshot(record, root)
            self.assertFalse(result["matches_snapshot"])
            self.assertEqual(result["differing_files"], ["src/ragharnessdebugger/example.py"])
