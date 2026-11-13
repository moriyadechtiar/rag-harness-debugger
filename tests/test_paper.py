"""Paper reproduction: boundaries, empty inputs and the opt-in full-data gate."""

import ast
import csv
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ragharnessdebugger.artifacts import IntegrityError, read_json, sha256, write_csv, write_json
from ragharnessdebugger.paper.followups import evaluate_followups, historical_ast_dump

REPORT_AVAILABLE = all(
    importlib.util.find_spec(name) for name in ("numpy", "pandas", "matplotlib", "tabulate")
)


class CapabilityBoundaryTests(unittest.TestCase):
    def test_capability_errors_distinguish_label_failures(self):
        from test_portability import capability_fixture

        for kind, expected in (
            ("duplicate", "Duplicate case/family keys"),
            ("count", "label count mismatch"),
            ("missing", "missing follow-up keys"),
            ("invalid", "Invalid capability gold label"),
            ("checksum", "differs from label_free_sha256"),
        ):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                frozen, run, _, labels = capability_fixture(root)
                if kind == "duplicate":
                    labels *= 2
                elif kind == "count":
                    labels.append({**labels[0], "case_id": "extra"})
                elif kind == "missing":
                    labels[0]["case_id"] = "wrong"
                elif kind == "invalid":
                    labels[0]["gold"] = "unsupported-label"
                else:
                    manifest = read_json(frozen / "label_free_manifest.json")
                    manifest["label_free_sha256"] = "0" * 64
                    write_json(frozen / "label_free_manifest.json", manifest)
                write_csv(run / "v5_rows.csv", labels)
                with self.assertRaisesRegex(IntegrityError, expected):
                    evaluate_followups(run, frozen, root / "output")
                self.assertFalse((root / "output").exists())

    def test_input_issue_list_is_reported_with_paths_and_reasons(self):
        from ragharnessdebugger.paper.followups import audit_followups

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "ragharnessdebugger.paper.followups.FrozenRun",
                return_value=SimpleNamespace(
                    file_issues=[{"path": "cache/receipt.json", "reason": "hash_mismatch"}]
                ),
            ),
        ):
            with self.assertRaisesRegex(IntegrityError, "cache/receipt.json: hash_mismatch"):
                audit_followups(tmp, "synthetic", "run", Path(tmp) / "output")

    def test_fingerprint_preserves_historical_empty_field_format(self):
        tree = ast.parse("def f():\n    return 1\n").body[0]
        before = ast.dump(tree, include_attributes=False)
        self.assertEqual(
            historical_ast_dump(tree),
            "FunctionDef(name='f', args=arguments(), body=[Return(value=Constant(value=1))])",
        )
        self.assertEqual(ast.dump(tree, include_attributes=False), before)
        self.assertNotEqual(
            historical_ast_dump(tree),
            historical_ast_dump(ast.parse("def f():\n    return 2\n").body[0]),
        )

    def test_changed_capability_rows_rejected_before_gold_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = root / "label_free_followups.jsonl"
            rows.write_text("{}\n")
            write_json(root / "label_free_manifest.json", {"files": {rows.name: sha256(rows)}})
            rows.write_text('{"changed": true}\n')
            with self.assertRaisesRegex(IntegrityError, "SHA-256 mismatch"):
                evaluate_followups(root / "no-gold-file", root, root / "output")
            self.assertFalse((root / "output").exists())


@unittest.skipUnless(REPORT_AVAILABLE, "Install the paper extra")
class ReportingTests(unittest.TestCase):
    def test_existing_destination_precedes_input_verification(self):
        from ragharnessdebugger.paper.reproduce import reproduce_paper

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ragharnessdebugger.paper.reproduce.verify_reference") as verify,
        ):
            with self.assertRaisesRegex(FileExistsError, "Output directory must be new"):
                reproduce_paper(Path(tmp) / "missing-input", tmp)
            verify.assert_not_called()

    def test_a_differing_printed_number_fails_and_names_both_verdicts(self):
        from ragharnessdebugger.paper.reproduce import require_matching_numbers

        numbers = [
            {"source": "Table I", "quantity": "development: BM25 only, accuracy", "matches": True},
            {"source": "Section V-E", "quantity": "follow-ups, both cohorts", "matches": False},
        ]
        with self.assertRaisesRegex(
            IntegrityError,
            "1 of 2 numbers printed in the paper differ.*Section V-E, follow-ups, both cohorts"
            ".*All 35 frozen references match",
        ):
            require_matching_numbers(numbers, 35, "paper_numbers.json")
        require_matching_numbers(numbers[:1], 35, "paper_numbers.json")

    def test_no_followups_produces_empty_tables_with_columns(self):
        import pandas as pd

        from ragharnessdebugger.paper.tables import followup_tables

        ctx = SimpleNamespace(
            runs={("development", "revised"): "run"},
            states={("development", "revised"): {}},
            findings=pd.DataFrame(columns=["code", "run", "case_id", "family"]),
        )
        tables, predictions, savings = followup_tables(
            ctx, pd.DataFrame(columns=["cohort", "case_id", "family"])
        )
        self.assertEqual(len(tables), 6)
        for frame in [*tables.values(), predictions, savings]:
            self.assertTrue(frame.empty)
            self.assertGreater(len(frame.columns), 0)

    def test_no_initial_errors_and_no_supported_replays_have_defined_outputs(self):
        import pandas as pd

        from ragharnessdebugger.paper.tables import repair_tables

        paired = pd.DataFrame(
            [
                {
                    "cohort": "development",
                    "case_id": "case",
                    "family": "reader",
                    "gold": "Entailment",
                    "initial_correct": 1,
                    "final_correct": 1,
                    "old_final": 1,
                    "guarded": 1,
                    "correct_candidate_available": True,
                    "path": "gate_closed",
                    "repair_unresolved": False,
                    "gate_open": False,
                }
            ]
        )
        ctx = SimpleNamespace(
            runs={("development", "revised"): "run"},
            replay_outcomes=pd.DataFrame(columns=["policy", "run", "cohort"]),
            replays=pd.DataFrame(
                columns=[
                    "policy",
                    "status",
                    "run",
                    "cohort",
                    "case_id",
                    "family",
                    "answer",
                    "answer_valid",
                ]
            ),
        )
        tables = repair_tables(ctx, paired)
        self.assertTrue(tables["initial_error_outcomes"].empty)
        self.assertTrue(tables["veto_replay"].empty)
        rates = tables["repair_regression_rates"]
        self.assertTrue(rates.repair_rate.isna().all())
        self.assertEqual(rates[rates.cohort == "development"].regression_rate.tolist(), [0, 0, 0])

    def test_fig3_handles_zero_denominators(self):
        import pandas as pd

        from ragharnessdebugger.paper.figures import draw_fig3
        from ragharnessdebugger.paper.tables import ORDER

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tables = {
                "initial_error_outcomes": pd.DataFrame(
                    [{"cohort": "synthetic", **dict.fromkeys(ORDER, 0)}]
                ),
            }
            draw_fig3(tables, root)
            self.assertEqual(len(list(root.glob("*.png"))), 1)

    def test_fig4_draws_the_same_budget_markers_and_tolerates_their_absence(self):
        import pandas as pd

        from ragharnessdebugger.paper.figures import draw_fig4, draw_figures
        from ragharnessdebugger.paper.tables import ORDER

        def flag(signal, found, reviewed, interval):
            return {
                "cohort": "development",
                "signal": signal,
                "missed_repairs_found": found,
                "missed_repairs_total": 51,
                "reviewed": reviewed,
                "completed_bundles": 800,
                "review_fraction": reviewed / 800,
                "missed_repair_recall": found / 51,
                "recall_ci95": interval,
            }

        flags = pd.DataFrame(
            [
                flag("audit:blocked_conclusion", 45, 121, "[0.78, 0.96]"),
                flag("gate_open", 51, 205, "[null, null]"),
            ]
        )
        same_budget = pd.DataFrame([flag("gate_open", 30, 121, "[null, null]")])
        tables = {
            "flags_vs_missed_repairs": flags,
            "flags_same_review_budget": same_budget,
            "initial_error_outcomes": pd.DataFrame(
                [{"cohort": "development", **dict(zip(ORDER, (92, 31, 5, 15, 0, 0, 15)))}]
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            draw_figures(tables, Path(tmp) / "figures")
            self.assertEqual(
                sorted(p.stem for p in (Path(tmp) / "figures").glob("*.pdf")),
                ["fig3_initial_error_outcomes", "fig4_flags_vs_missed_repairs"],
            )
            tables["flags_same_review_budget"] = same_budget.iloc[0:0]
            draw_fig4(tables, Path(tmp))
            del tables["flags_same_review_budget"]
            with self.assertRaisesRegex(IntegrityError, "flags_same_review_budget"):
                draw_figures(tables, Path(tmp) / "again")

    def test_contract_cluster_intervals_and_missing_pairs(self):
        from ragharnessdebugger.paper.bootstrap import baseline_interval, paired_interval

        # Two contracts, with unequal numbers of executions. Whole-contract
        # resampling can select only the positive or only the negative contract.
        diff, groups = [1, 1, 1, -1], ["a", "a", "a", "b"]
        self.assertEqual(paired_interval(diff, groups), (50.0, -100.0, 100.0))
        self.assertEqual(
            baseline_interval(diff + [float("nan")], groups + ["c"]), (0.5, -1.0, 1.0, 4, 2)
        )
        self.assertEqual(baseline_interval([], []), (None, None, None, 0, 0))
        with self.assertRaises(ValueError):
            paired_interval([float("nan")], ["a"])

    def test_full_evaluation_is_run_specific_and_does_not_change_audit(self):
        from ragharnessdebugger.demo import run_demo
        from ragharnessdebugger.paper.labeled_evaluation import full_labeled_evaluation

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo = run_demo(root / "demo")
            audit = Path(demo["audit"])
            before = {p.name: sha256(p) for p in audit.iterdir() if p.is_file()}
            labels = root / "demo/labels.csv"
            target, _, _ = full_labeled_evaluation(
                audit, {"synthetic_demo": labels}, root / "evaluation", draws=50
            )
            self.assertEqual(target, root / "evaluation")
            with (target / "case_outcomes.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(r["missed_repair"] == "True" for r in rows), 1)
            self.assertEqual(before, {p.name: sha256(p) for p in audit.iterdir() if p.is_file()})
            with self.assertRaisesRegex(IntegrityError, "match audited executions"):
                full_labeled_evaluation(audit, {"different_run": labels}, root / "wrong-run")
            with labels.open("a") as stream:
                stream.write("synthetic_demo,demo:blocked,example_a,NotMentioned\n")
            with self.assertRaisesRegex(IntegrityError, "Duplicate label key"):
                full_labeled_evaluation(audit, {"synthetic_demo": labels}, root / "duplicate")

    def test_csv_comparison_rejects_changed_counts(self):
        from ragharnessdebugger.paper.verification import compare_csv

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.csv", Path(tmp) / "b.csv"
            a.write_text("count,rate\n5,0.1\n")
            b.write_text("count,rate\n6,0.1\n")
            with self.assertRaises(IntegrityError):
                compare_csv(a, b)


@unittest.skipUnless(
    REPORT_AVAILABLE and os.environ.get("RAGHARNESSDEBUGGER_DATA"),
    "Set RAGHARNESSDEBUGGER_DATA to the imported paper archives and install the paper extra",
)
class ReproducePaperTests(unittest.TestCase):
    def test_frozen_references_and_printed_numbers_match(self):
        from ragharnessdebugger.paper.reproduce import reproduce_paper

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "paper"
            result = reproduce_paper(Path(os.environ["RAGHARNESSDEBUGGER_DATA"]), output)
            self.assertEqual(
                (result["frozen_references_compared"], result["tables"], result["figures"]),
                (35, 19, 2),
            )
            self.assertTrue(result["frozen_references_match"])
            self.assertTrue(result["paper_numbers_match"])
            numbers = read_json(output / "paper_numbers.json")
            self.assertEqual(
                [row["quantity"] for row in numbers["numbers"] if not row["matches"]], []
            )
            for cohort in ("development", "replication"):
                manifest = read_json(
                    output / "followups" / cohort / "audit/label_free_manifest.json"
                )
                self.assertFalse(manifest["contract_functions_match"])
            self.assertEqual(len(list((output / "figures").glob("*"))), 6)
            self.assertEqual(
                json.loads((output / "manifest.json").read_text())["inference_calls"], 0
            )
