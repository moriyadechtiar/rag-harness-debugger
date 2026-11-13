"""The paper's replay and triage evaluation also supports arbitrary frozen packets."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Install the paper extra")

from ragharnessdebugger.artifacts import (
    freeze_findings,
    read_csv,
    sha256,
    verify_manifest,
    write_csv,
)
from ragharnessdebugger.audit import FrozenRun, audit_run
from ragharnessdebugger.demo import create_fixture


class FullEvaluationTests(unittest.TestCase):
    def test_cli_scores_multiple_own_data_runs_and_binds_all_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = create_fixture(root)
            results = [
                audit_run(FrozenRun(run, name=name, project_root=root))
                for name in ("original", "comparison")
            ]
            packet = freeze_findings(results, root / "audit", {})
            original_hash = sha256(packet / "manifest.json")
            labels = root / "labels.csv"
            write_csv(
                labels,
                [
                    {
                        "run": c["run"],
                        "case_id": c["case_id"],
                        "family": c["family"],
                        "gold": "NotMentioned" if c["case_id"] == "demo:blocked" else "Entailment",
                    }
                    for r in results
                    for c in r["cases"]
                ],
            )
            command = [
                sys.executable,
                "-m",
                "ragharnessdebugger",
                "evaluate",
                str(packet),
                "--labels",
                str(labels),
                "--output",
                str(root / "evaluation"),
                "--replays",
                "--draws",
                "20",
            ]
            proc = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = Path(json.loads(proc.stdout)["evaluation"])
            self.assertEqual(verify_manifest(out / "manifest.json")["verified_files"], 6)
            self.assertEqual(sha256(packet / "manifest.json"), original_hash)
            replay = [
                r
                for r in read_csv(out / "replay_outcomes.csv")
                if r["policy"] == "terminal_veto_off"
            ]
            self.assertEqual({r["run"] for r in replay}, {"original", "comparison"})
            self.assertTrue(all(r["helpful"] == "1" and r["harmful"] == "0" for r in replay))
            self.assertTrue(read_csv(out / "triage_metrics.csv"))
            self.assertEqual(len(json.loads((out / "summary.json").read_text())), 2)
            rows = read_csv(labels)
            rows.pop()
            write_csv(labels, rows)
            proc = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertIn("match audited executions exactly", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
