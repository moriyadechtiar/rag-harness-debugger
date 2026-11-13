"""Publication refuses missing or changed archives before any upload."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "publish_artifacts", ROOT / "maintainers/publish_artifacts.py"
)
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)


class PublicationTests(unittest.TestCase):
    def test_archive_verification_detects_missing_and_modified_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"a small archive fixture"
            path = root / "fixture.zip"
            catalog = {
                "artifacts": [
                    {
                        "filename": path.name,
                        "size_bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                ]
            }
            with self.assertRaisesRegex(ValueError, "missing"):
                publish.verified_archives(root, catalog)
            path.write_bytes(data)
            self.assertEqual(publish.verified_archives(root, catalog), [path.resolve()])
            path.write_bytes(b"changed" + data[7:])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                publish.verified_archives(root, catalog)
