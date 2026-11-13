"""Non-ASCII artifacts must survive a Windows-style default encoding."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragharnessdebugger.artifacts import (
    read_csv,
    read_json,
    read_jsonl,
    sha256,
    write_csv,
    write_json,
    write_jsonl,
)
from ragharnessdebugger.paper.followups import evaluate_followups


def capability_fixture(root):
    frozen, run = root / "audit", root / "run"
    frozen.mkdir()
    run.mkdir()
    row = {
        "case_id": "clause-ﬁ-漢",
        "family": "reader",
        "note": "“conﬁdential” — résumé",
        "initial_label": "Entailment",
        "final_label": "Entailment",
        "labels_before": ["Entailment"],
        "valid_labels_any_stage": ["Entailment"],
        "fixed_menu_flag": True,
        "contract_functions_match": False,
        "complete_records_unchanged": True,
        "branch": "disputed_interpretation",
        "propagated_to_adjudicator": True,
        "new_candidate_ids": [],
        "new_labels": [],
        "evidence_changed": False,
        "answer_changed": False,
        "repair_unresolved": True,
    }
    write_jsonl(frozen / "label_free_followups.jsonl", [row])
    digest = sha256(frozen / "label_free_followups.jsonl")
    write_json(
        frozen / "label_free_manifest.json",
        {
            "cohort": "synthetic",
            "completed_executions": 1,
            "label_free_sha256": digest,
            "files": {"label_free_followups.jsonl": digest},
        },
    )
    labels = [
        {
            "case_id": row["case_id"],
            "family": row["family"],
            "gold": "Entailment",
            "a0": "Entailment",
            "h": "Entailment",
        }
    ]
    write_csv(run / "v5_rows.csv", labels)
    return frozen, run, row, labels


class UnicodeArtifactTests(unittest.TestCase):
    def test_capability_evaluation_roundtrips_unicode_under_cp1252_defaults(self):
        original_open = Path.open

        def legacy_default(path, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
            if "b" not in mode and encoding is None:
                encoding = "cp1252"
            return original_open(path, mode, buffering, encoding, errors, newline)

        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "open", legacy_default):
            root = Path(tmp)
            frozen, run, row, _ = capability_fixture(root)
            before = sha256(frozen / "label_free_followups.jsonl")
            evaluated, _ = evaluate_followups(run, frozen, root / "evaluation")
            self.assertEqual(evaluated[0]["note"], row["note"])
            exported = read_csv(root / "evaluation/followup_labelled_outcomes.csv")
            self.assertEqual(exported[0]["case_id"], row["case_id"])
            self.assertEqual(json.loads(exported[0]["labels_before"]), row["labels_before"])
            self.assertEqual(read_jsonl(frozen / "label_free_followups.jsonl")[0], row)
            self.assertEqual(sha256(frozen / "label_free_followups.jsonl"), before)
            self.assertIn("files", read_json(root / "evaluation/evaluation_manifest.json"))
