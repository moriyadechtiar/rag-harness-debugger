"""Fast tests for integrity, label boundaries, and repair accounting."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ragharnessdebugger.artifacts import (
    IntegrityError,
    contained,
    sha256,
    verify_manifest,
    write_json,
)
from ragharnessdebugger.audit import selftests
from ragharnessdebugger.audit.frozen_run import FrozenRun
from ragharnessdebugger.cli import main
from ragharnessdebugger.evaluation import correctness, labeled_evaluation, repair_metrics


class OfflineTests(unittest.TestCase):
    def test_inherited_clean_controls_and_injected_defects(self):
        result = selftests()
        self.assertGreaterEqual(result["passed"], 20)
        self.assertTrue(all(result["checks"].values()))

    def test_manifest_detects_tampering_and_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "findings.jsonl"
            artifact.write_text("{}\n")
            write_json(root / "manifest.json", {"files": {artifact.name: sha256(artifact)}})
            self.assertEqual(verify_manifest(root / "manifest.json")["verified_files"], 1)
            artifact.write_text('{"tampered":true}\n')
            with self.assertRaises(IntegrityError):
                verify_manifest(root / "manifest.json")
            artifact.unlink()
            with self.assertRaises(IntegrityError):
                verify_manifest(root / "manifest.json")

    def test_manifest_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            for relative in ("../outside", "/etc/passwd"):
                with self.assertRaises(IntegrityError):
                    contained(tmp, relative)

    def test_historical_paths_relocate_without_reading_other_roots(self):
        run = FrozenRun.__new__(FrozenRun)
        with tempfile.TemporaryDirectory() as tmp:
            run.project_root = Path(tmp).resolve()
            self.assertEqual(
                run.resolve_external(
                    "/content/drive/MyDrive/DMAIL2026/clausedebugger-p31/runs/x/raw.json"
                ),
                run.project_root / "runs/x/raw.json",
            )
            with self.assertRaises(ValueError):
                run.resolve_external("/etc/passwd")

    def test_accuracy_can_hide_equal_repairs_and_regressions(self):
        cases = []
        for i, (initial, final, available) in enumerate(
            [(False, True, True), (True, False, False), (True, True, True), (False, False, True)]
        ):
            cases.append(
                {
                    "run": "example",
                    "initial_correct": initial,
                    "final_correct": final,
                    "correct_candidate_available": available,
                    "missed_repair": not initial and not final and available,
                }
            )
        result = repair_metrics(cases)[0]
        self.assertEqual(result["initial_correct"], result["final_correct"])
        self.assertEqual(result["repairs"], 1)
        self.assertEqual(result["regressions"], 1)
        self.assertEqual(result["repair_rate"], 0.5)
        self.assertEqual(result["regression_rate"], 0.5)
        self.assertEqual(result["policy_acceptance_gap"], 0.5)

    def test_invalid_answer_is_not_counted_correct(self):
        case = {
            "a0_valid": False,
            "a0": "Entailment",
            "final_valid": True,
            "final_answer": "NotMentioned",
            "candidate_labels": ["NotMentioned"],
            "blocked_labels": [],
        }
        outcome = correctness(case, "Entailment")
        self.assertFalse(outcome["initial_correct"])
        self.assertFalse(outcome["final_correct"])

    def test_label_join_requires_frozen_audit_and_exact_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = root / "audit"
            audit.mkdir()
            case = {
                "run": "r",
                "case_id": "c",
                "family": "f",
                "a0_valid": True,
                "a0": "Entailment",
                "final_valid": True,
                "final_answer": "NotMentioned",
                "candidate_labels": ["Entailment", "NotMentioned"],
                "blocked_labels": [],
            }
            (audit / "cases.jsonl").write_text(json.dumps(case) + "\n")
            for name in ("findings.jsonl", "replays.jsonl"):
                (audit / name).write_text("")
            write_json(
                audit / "manifest.json", {"files": {p.name: sha256(p) for p in audit.iterdir()}}
            )
            labels = root / "labels.csv"
            labels.write_text("run,case_id,family,gold\nr,c,f,NotMentioned\n")
            result = labeled_evaluation(audit, labels, root / "out")
            self.assertTrue((result / "manifest.json").is_file())
            labels.write_text("run,case_id,family,gold\nr,other,f,NotMentioned\n")
            with self.assertRaises(IntegrityError):
                labeled_evaluation(audit, labels, root / "out")
            (audit / "findings.jsonl").write_text("changed")
            with self.assertRaises(IntegrityError):
                labeled_evaluation(audit, labels, root / "out")

    def test_cli_integrity_failure_has_nonzero_exit(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["verify", "/a/nonexistent/manifest.json"]), 1)


if __name__ == "__main__":
    unittest.main()
