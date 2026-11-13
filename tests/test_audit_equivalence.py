"""Opt-in integration gate against the full, frozen paper data."""

import json
import os
import unittest
from collections import Counter
from pathlib import Path

from ragharnessdebugger.artifacts import read_jsonl
from ragharnessdebugger.audit import FrozenRun, audit_run, selftests
from ragharnessdebugger.paper.pins import pins, verify_data


@unittest.skipUnless(
    os.environ.get("RAGHARNESSDEBUGGER_DATA"),
    "Set RAGHARNESSDEBUGGER_DATA to the frozen project data",
)
class PaperEquivalenceTests(unittest.TestCase):
    def test_all_cases_findings_and_replays_match(self):
        root = Path(os.environ["RAGHARNESSDEBUGGER_DATA"]).resolve()
        self.assertEqual(verify_data(root)["trace_count"], 3096)

        def canonical(x):
            return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

        for cohort in pins()["cohorts"].values():
            historical = {
                kind: read_jsonl(root / cohort["audit"] / (kind + ".jsonl"))
                for kind in ("cases", "findings", "replays")
            }
            for version in ("first", "revised"):
                name = cohort[version]
                with self.subTest(run=name):
                    run = FrozenRun(root / "runs" / name, project_root=root)
                    selftests(run)
                    current = audit_run(run)
                    for kind in historical:
                        expected = [r for r in historical[kind] if r["run"] == name]
                        self.assertEqual(
                            Counter(map(canonical, current[kind])),
                            Counter(map(canonical, expected)),
                            kind,
                        )
