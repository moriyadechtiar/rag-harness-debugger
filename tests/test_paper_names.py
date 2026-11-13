"""Names follow the paper: prompts, documented terminology, Table I and the printed numbers."""

import ast
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import ragharnessdebugger

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(ragharnessdebugger.__file__).resolve().parent
PAPER_AVAILABLE = importlib.util.find_spec("pandas") is not None


class ResourceTests(unittest.TestCase):
    def test_prompts_carry_paper_names_and_their_recorded_bytes(self):
        manifest = json.loads(
            (PACKAGE / "resources/resource_manifest.json").read_text(encoding="utf-8")
        )
        prompts = [row for row in manifest["files"] if row["resource"].startswith("prompts/")]
        self.assertEqual(
            sorted(Path(row["resource"]).stem for row in prompts),
            [
                "adjudication",
                "citation_check",
                "counterexample_challenge",
                "focused_reading",
                "inference_check",
                "label_rubric",
                "plain_reading",
                "structured_reading",
                "targeted_retrieval_null_result",
            ],
        )
        for row in manifest["files"]:
            data = (PACKAGE / "resources" / row["resource"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"], row["resource"])
        on_disk = {p.name for p in (PACKAGE / "resources/prompts").iterdir()}
        self.assertEqual(on_disk, {Path(row["resource"]).name for row in prompts})


class TerminologyTests(unittest.TestCase):
    def test_every_recorded_check_type_policy_and_command_is_documented(self):
        from ragharnessdebugger.audit.rules import POLICIES
        from ragharnessdebugger.cli import build_parser

        text = (ROOT / "docs/terminology.md").read_text(encoding="utf-8")
        checks = set()
        for name in ("checks.py", "layer.py"):
            tree = ast.parse((PACKAGE / "audit" / name).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                    continue
                offset = {"add": 0, "finding": 2}.get(node.func.id)
                if offset is None or len(node.args) <= offset:
                    continue
                checks |= {
                    n.value
                    for n in ast.walk(node.args[offset])
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                }
        self.assertGreaterEqual(len(checks), 12)
        types = (
            "violation",
            "structural_limitation",
            "policy_difference",
            "policy_warning",
            "warning",
            "unverifiable",
            "report",
        )
        for name in (*sorted(checks), *types, *POLICIES):
            self.assertIn(f"`{name}`", text, name)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        commands = build_parser()._subparsers._group_actions[0].choices
        self.assertEqual(
            sorted(commands),
            [
                "audit",
                "demo",
                "evaluate",
                "import-data",
                "replay",
                "reproduce-paper",
                "rerun",
                "resolve-pending",
                "run",
                "run-dataset",
                "selftest",
                "verify",
            ],
        )
        for command in commands:
            if command != "selftest":
                self.assertIn(f"ragharnessdebugger {command}", readme, command)


def printed_tables():
    """Tables in the reproduction's own layout, filled with the counts behind the paper.

    These tables test which cell each printed number is read from. They cannot show that
    the paper agrees with the data; only the full-data run of ``reproduce-paper`` does.

    Follow-up totals are the verified ones: 63 executed, 36 on initially incorrect answers
    and 27 of those with the correct label unreachable, of which focused readings account
    for 23, 9 and 9. Their split across cohorts and retrieval branches is illustrative.
    """
    import pandas as pd

    cohorts = {
        "development": {
            "n": 800,
            "correct": {"C0": 622, "J0": 642, "C5": 642},
            "errors": 158,
            "initially_correct": 642,
            "rows": {
                "Guarded re-read": (80.5, 0.25, -0.62, 1.12, 9, 7),
                "Harness, first version": (80.12, -0.12, -2.0, 1.63, 33, 34),
                "Harness, revised": (81.38, 1.12, 0.12, 2.25, 15, 6),
            },
            "revised_minus_first": (1.25, -0.5, 3.25),
            "outcomes": (92, 31, 5, 15, 0, 0, 15),
            "flag": (45, 51, 0.15125),
            "same_budget": 30,
            "veto": (40, 46, 25, 40),
            # branch: (executed, initially wrong, correct label unreachable)
            "followups": {
                "focused reading": (12, 5, 5),
                "retrieval, nothing found": (16, 11, 10),
                "retrieval, new passages": (5, 4, 0),
            },
        },
        "replication": {
            "n": 748,
            "correct": {"C0": 576, "J0": 597, "C5": 586},
            "errors": 151,
            "initially_correct": 597,
            "rows": {
                "Guarded re-read": (80.48, 0.67, -0.53, 1.87, 14, 9),
                "Harness, first version": (79.68, -0.13, -1.74, 1.47, 25, 26),
                "Harness, revised": (80.75, 0.94, 0.0, 2.01, 14, 7),
            },
            "revised_minus_first": (1.07, -0.27, 2.41),
            "outcomes": (93, 32, 5, 7, 0, 0, 14),
            "flag": (38, 44, 0.13235),
            "same_budget": 23,
            "veto": (28, 35, 20, 34),
            "followups": {
                "focused reading": (11, 4, 4),
                "retrieval, nothing found": (14, 9, 8),
                "retrieval, new passages": (5, 3, 0),
            },
        },
    }
    from ragharnessdebugger.paper.tables import ORDER

    accuracy, rates, baselines, outcomes, flags, budget, veto, followups, consequences = (
        [] for _ in range(9)
    )
    for cohort, c in cohorts.items():
        accuracy.append(
            {
                "cohort": cohort,
                "reader": "Pooled",
                "condition": "Initial answer",
                "accuracy_%": round(100 * c["correct"]["J0"] / c["n"], 2),
            }
        )
        for condition, (acc, delta, low, high, repairs, regressions) in c["rows"].items():
            row = {
                "cohort": cohort,
                "reader": "Pooled",
                "condition": condition,
                "accuracy_%": acc,
                "vs_initial_pp": delta,
                "ci_low": low,
                "ci_high": high,
            }
            if condition == "Harness, revised":
                row.update(
                    zip(
                        ("revised_minus_first_pp", "rf_ci_low", "rf_ci_high"),
                        c["revised_minus_first"],
                    )
                )
            accuracy.append(row)
            rates.append(
                {
                    "cohort": cohort,
                    "condition": condition,
                    "repair_rate": 100 * repairs / c["errors"],
                    "regression_rate": 100 * regressions / c["initially_correct"],
                }
            )
        for code, correct in c["correct"].items():
            baselines.append(
                {"cohort": cohort, "condition": code, "accuracy_pct": 100 * correct / c["n"]}
            )
        outcomes.append({"cohort": cohort, **dict(zip(ORDER, c["outcomes"]))})
        found, total, fraction = c["flag"]
        flags.append(
            {
                "cohort": cohort,
                "signal": "audit:blocked_conclusion",
                "missed_repairs_found": found,
                "missed_repairs_total": total,
                "review_fraction": fraction,
            }
        )
        flags.append(
            {
                "cohort": cohort,
                "signal": "gate_open",
                "missed_repairs_found": total,
                "missed_repairs_total": total,
                "review_fraction": 0.3,
            }
        )
        budget.append(
            {"cohort": cohort, "signal": "gate_open", "missed_repairs_found": c["same_budget"]}
        )
        veto.append(
            {
                "cohort": cohort,
                **dict(zip(("prevented", "would_regress", "blocked", "would_repair"), c["veto"])),
            }
        )
        for branch, (executed, initially_wrong, unreachable) in c["followups"].items():
            followups.append(
                {
                    "cohort": cohort,
                    # The executed-follow-up table names the empty retrieval differently.
                    "branch": branch.replace("nothing found", "nothing added"),
                    "executed": executed,
                    "answer_changed": 0,
                }
            )
            consequences.append(
                {
                    "cohort": cohort,
                    "branch": branch,
                    "initially_wrong": initially_wrong,
                    "correct_label_unreachable": unreachable,
                }
            )
    return {
        "accuracy_by_condition": pd.DataFrame(accuracy),
        "repair_regression_rates": pd.DataFrame(rates),
        "baseline_accuracy": pd.DataFrame(baselines),
        "initial_error_outcomes": pd.DataFrame(outcomes),
        "flags_vs_missed_repairs": pd.DataFrame(flags),
        "flags_same_review_budget": pd.DataFrame(budget),
        "veto_replay": pd.DataFrame(veto),
        "followups": pd.DataFrame(followups),
        "followup_consequences": pd.DataFrame(consequences),
        "costs": pd.DataFrame(
            [
                {
                    "cohort": cohort,
                    "version": version,
                    "condition": "H_total",
                    "cases": 1,
                    "usd_per_1000": value,
                }
                for cohort, reduction in (("development", 30.5), ("replication", 32.3))
                for version, value in (("old", 100), ("revised", 100 - reduction))
            ]
        ),
    }


@unittest.skipUnless(PAPER_AVAILABLE, "Install the paper extra")
class PaperNumberTests(unittest.TestCase):
    def test_table1_has_the_rows_of_the_paper(self):
        from ragharnessdebugger.paper.numbers import table1

        view = table1(printed_tables())
        self.assertEqual(
            view[view.cohort == "development"].condition.tolist(),
            [
                "BM25 only",
                "Jev-guided, A0",
                "Guarded rereading",
                "First version",
                "Revised version",
                "Revised - first",
                "Whole contract",
            ],
        )
        row = view[(view.cohort == "replication") & (view.condition == "BM25 only")].iloc[0]
        self.assertAlmostEqual(row.accuracy_pct, 77.01, places=2)
        self.assertAlmostEqual(row.delta_pp, -2.81, places=2)

    def test_counts_behind_the_paper_give_every_printed_number(self):
        from ragharnessdebugger.paper.numbers import paper_numbers

        numbers = paper_numbers(printed_tables())
        self.assertGreater(len(numbers), 100)
        self.assertEqual([row["quantity"] for row in numbers if not row["matches"]], [])
        self.assertEqual(
            {row["source"] for row in numbers} >= {"Table I", "Fig. 3", "Fig. 4"}, True
        )

    def test_followup_numbers_count_every_branch(self):
        from ragharnessdebugger.paper.numbers import paper_numbers

        tables = printed_tables()
        focused = tables["followup_consequences"]
        focused = focused[focused.branch == "focused reading"]
        self.assertEqual(
            (focused.initially_wrong.sum(), focused.correct_label_unreachable.sum()), (9, 9)
        )
        recomputed = {row["quantity"]: row["recomputed"] for row in paper_numbers(tables)}
        self.assertEqual(recomputed["follow-ups on initially incorrect answers"], 36)
        self.assertEqual(
            recomputed[
                "follow-ups on initially incorrect answers "
                "with the correct label outside the reachable set"
            ],
            27,
        )

    def test_a_changed_or_missing_result_is_reported(self):
        from ragharnessdebugger.paper.numbers import paper_numbers

        tables = printed_tables()
        tables["veto_replay"].loc[0, "prevented"] = 39
        tables["followup_consequences"] = tables["followup_consequences"].iloc[0:0]
        failed = {row["quantity"] for row in paper_numbers(tables) if not row["matches"]}
        self.assertIn("development: regressions prevented", failed)
        self.assertIn("follow-ups on initially incorrect answers", failed)


if __name__ == "__main__":
    unittest.main()
