"""The committed paper example works without the private archives or provider keys."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from ragharnessdebugger.audit import FrozenRun, audit_run

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples/paper_run"


class PaperExampleTests(unittest.TestCase):
    def test_sample_audits_without_external_data(self):
        run = FrozenRun(SAMPLE, project_root=SAMPLE.parent)
        result = audit_run(run)
        self.assertEqual(run.file_issues, [])
        self.assertEqual(len(result["cases"]), 2)
        self.assertEqual(
            [f["code"] for f in result["findings"] if f["type"] in {"violation", "unverifiable"}],
            [],
        )
        self.assertTrue(any(f["code"] == "blocked_conclusion" for f in result["findings"]))

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "Install the harness extra")
    def test_sample_reexecutes_with_identical_requests(self):
        from ragharnessdebugger.harness.runner import run_frozen

        with tempfile.TemporaryDirectory() as tmp:
            result = run_frozen(SAMPLE, SAMPLE.parent, Path(tmp) / "rerun")
            self.assertEqual(result["matches"], 2)
            self.assertEqual(result["cache_boundaries"], 0)
            self.assertEqual(result["new_inference_calls"], 0)
