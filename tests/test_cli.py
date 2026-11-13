"""Exercise the process boundary: stdout is one JSON document, stderr is progress/errors."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ragharnessdebugger.artifacts import read_json, write_json
from ragharnessdebugger.audit import FrozenRun, selftests
from ragharnessdebugger.demo import create_fixture


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "ragharnessdebugger", *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


class CLITests(unittest.TestCase):
    def test_demo_audit_and_replay_stdout_are_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo = invoke("demo", "--output", root / "demo")
            self.assertEqual(demo.returncode, 0, demo.stderr)
            result = json.loads(demo.stdout)
            self.assertEqual(result["blocked_conclusion_findings"], 1)
            self.assertIn("prefetched", demo.stderr)
            project = root / "demo/inputs"
            run = project / "runs/synthetic_demo"
            for command in ("audit", "replay"):
                args = [command, run, "--project-root", project, "--output", root / command]
                if command == "replay":
                    args.extend(["--policy", "terminal_veto_off"])
                completed = invoke(*args)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIsInstance(json.loads(completed.stdout), dict)
                self.assertIn("prefetched", completed.stderr)

    def test_selftests_and_audit_handle_absent_paper_fixtures(self):
        for keep in ("blocked", "closed"):
            with self.subTest(keep=keep), tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp)
                run_path = create_fixture(project)
                (
                    run_path / "v5_rows" / ("closed.json" if keep == "blocked" else "blocked.json")
                ).unlink()
                write_json(
                    run_path / "v5_plan.json",
                    [
                        row
                        for row in read_json(run_path / "v5_plan.json")
                        if row["case_id"] == "demo:" + keep
                    ],
                )
                run = FrozenRun(run_path, project_root=project)
                result = selftests(run)
                key = "pregate_records_seen" if keep == "blocked" else "forged_validator_detected"
                self.assertIn(key, result["skipped"])
                self.assertNotIn(key, result["checks"])
                process = invoke(
                    "audit", run_path, "--project-root", project, "--output", project / "audits"
                )
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertIn("audit", json.loads(process.stdout))

    def test_existing_demo_destination_has_actionable_error_and_no_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = invoke("demo", "--output", tmp)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertIn("Output directory must be new:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_missing_label_column_names_the_file_and_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo = json.loads(invoke("demo", "--output", root / "demo").stdout)
            labels = root / "missing-gold.csv"
            labels.write_text(
                "run,case_id,family\nsynthetic_demo,demo:blocked,example_a\n", encoding="utf-8"
            )
            result = invoke(
                "evaluate", demo["audit"], "--labels", labels, "--output", root / "evaluation"
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertIn("missing required columns: gold", result.stderr)
            self.assertIn("missing-gold.csv", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_wrong_data_root_explains_expected_inputs(self):
        from ragharnessdebugger.artifacts import IntegrityError
        from ragharnessdebugger.paper.pins import verify_data

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, message in (
                (root / "missing", "Paper data root is not an existing directory"),
                (root, "Import the released archives with import-data"),
            ):
                with self.subTest(path=path), self.assertRaisesRegex(IntegrityError, message):
                    verify_data(path)

    def test_run_directory_error_has_no_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing-run"
            result = invoke("audit", missing, "--project-root", tmp, "--output", Path(tmp) / "out")
            self.assertEqual(result.returncode, 1)
            self.assertIn("Run directory is not an existing directory", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
