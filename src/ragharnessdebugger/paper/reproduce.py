"""Recompute the paper's tables and figures from the released data.

Two checks decide success, and they are reported separately. Every recomputed output must
equal its frozen reference. Every number printed in the paper must equal its recomputed
value. No model is called.
"""

from __future__ import annotations

import platform
from pathlib import Path

import matplotlib
import numpy
import pandas as pd

from .. import __version__
from ..artifacts import IntegrityError, require_new_output, sha256, verify_manifest, write_json
from .baselines import baseline_tables
from .followups import audit_followups, evaluate_followups
from .inputs import load_inputs, reference_pins, verify_reference
from .labeled_evaluation import full_labeled_evaluation
from .numbers import NOT_CHECKED, paper_numbers, table1
from .pins import pins
from .tables import (
    accuracy_table,
    followup_tables,
    paired_executions,
    repair_tables,
    supplemental_tables,
)
from .verification import compare_csv, compare_jsonl

# Table name in this package -> file stem of its frozen reference table.
REFERENCE_TABLES = {
    "accuracy_by_condition": "table1_versions",
    "initial_error_outcomes": "figB_opportunities",
    "veto_replay": "figC_veto_replay",
    "repair_regression_rates": "figE_rates",
    "flags_vs_missed_repairs": "figA_triage",
    "flags_same_review_budget": "supp_matched_budget",
    "findings_by_check": "table2_findings",
    "replay_coverage": "table2b_replay_coverage",
    "costs": "supp_costs",
    "accuracy_by_label": "supp_by_label",
    "followups": "table_capability",
    "followup_needs": "table_capability_need",
    "followup_reachable_labels": "table_capability_prediction",
    "followup_futility": "table_capability_futility",
    "followup_consequences": "table_capability_consequence",
    "followup_skip_replay": "table_capability_skip_replay",
}
# Table name in this package -> file stem in the frozen baseline comparison.
BASELINE_REFERENCE_TABLES = {
    "baseline_per_execution": "per_execution",
    "baseline_accuracy": "accuracy",
    "baseline_paired_contrasts": "paired_contrasts",
}
LABELED_EVALUATION_TABLES = (
    "case_outcomes",
    "finding_outcomes",
    "triage_metrics",
    "matched_budget",
    "replay_outcomes",
)
NOTES = """# Notes on the recomputed results

Intervals are pointwise 95% contract-cluster bootstrap intervals with 2,000 resamples and
seed 20261011. They are unadjusted for multiplicity. The flag intervals keep the recorded
multinomial cluster weights; the version and baseline comparisons keep their own recorded
resampling of whole contracts.

Costs come from the four recorded cost reports and the usage recorded in each trace. Current
provider prices are never substituted.

The whole-contract reading is a reference condition and no accuracy ceiling. The replication
contracts are disjoint from development, and their initial packages and answers had been
inspected in an earlier evaluation.

Both follow-up audits recorded `contract_functions_match=false`, because the recorded
function fingerprints use a different serialization than the reviewed pins. This package
reproduces the recorded values and keeps the flag false.

Figures are drawn again from the verified tables. They show the same quantities as Fig. 3
and Fig. 4 in the paper and are not pixel copies of them.

`verification.json` reports two things separately: whether every recomputed output equals its
frozen reference, and whether every number printed in the paper equals its recomputed value.
"""


def require_matching_numbers(numbers, references_compared, report):
    """Fail when a number printed in the paper differs from its recomputed value."""
    differing = [row["source"] + ", " + row["quantity"] for row in numbers if not row["matches"]]
    if differing:
        raise IntegrityError(
            f"{len(differing)} of {len(numbers)} numbers printed in the paper differ from their "
            f"recomputed values: {'; '.join(differing)}. All {references_compared} frozen "
            f"references match. See {report}"
        )


def reproduce_paper(root, destination, *, figures=True):
    root, out = Path(root).resolve(), require_new_output(destination)
    verified = verify_reference(root)
    out.mkdir(parents=True, exist_ok=False)
    cohorts = pins()["cohorts"]
    evaluations, comparisons = {}, {}
    # Freeze both label-free follow-up audits before any reference label is read.
    for cohort, pin in cohorts.items():
        audit_followups(
            root / "runs" / pin["revised"],
            cohort,
            pin["revised"],
            out / "followups" / cohort / "audit",
            project_root=root,
        )
    for cohort, pin in cohorts.items():
        audit = root / pin["audit"]
        evaluation = out / "labeled_evaluation" / cohort
        full_labeled_evaluation(
            audit,
            {pin[v]: root / "runs" / pin[v] / "v5_rows.csv" for v in ("first", "revised")},
            evaluation,
        )
        evaluations[cohort] = evaluation
        for name in LABELED_EVALUATION_TABLES:
            comparisons[f"labeled_evaluation/{cohort}/{name}"] = compare_csv(
                evaluation / (name + ".csv"), audit / pin["evaluation"] / (name + ".csv")
            )
        followups = out / "followups" / cohort
        evaluate_followups(
            root / "runs" / pin["revised"], followups / "audit", followups / "evaluation"
        )
        reference = root / reference_pins()["capability_reference"] / cohort
        comparisons[f"followups/{cohort}/label_free"] = compare_jsonl(
            followups / "audit/label_free_followups.jsonl",
            reference / "label_free_followups.jsonl",
        )
        for name in ("summary", "followup_labelled_outcomes"):
            comparisons[f"followups/{cohort}/{name}"] = compare_csv(
                followups / "evaluation" / (name + ".csv"), reference / (name + ".csv")
            )
    inputs = load_inputs(root, evaluations)
    paired = paired_executions(inputs)
    tables = {"accuracy_by_condition": accuracy_table(paired)}
    tables.update(repair_tables(inputs, paired))
    tables.update(supplemental_tables(inputs, paired))
    followup_summaries, reachable_labels, skipped = followup_tables(inputs, paired)
    tables.update(followup_summaries)
    tables.update(baseline_tables(inputs))
    table_dir = out / "tables"
    table_dir.mkdir()
    reference = root / reference_pins()["figure_reference"]
    baseline_reference = root / pins()["baseline_comparison"] / "reports"
    for name, frame in tables.items():
        target = table_dir / (name + ".csv")
        frame.to_csv(target, index=False, encoding="utf-8")
        expected = (
            baseline_reference / (BASELINE_REFERENCE_TABLES[name] + ".csv")
            if name in BASELINE_REFERENCE_TABLES
            else reference / (REFERENCE_TABLES[name] + ".csv")
        )
        comparisons["tables/" + name] = compare_csv(target, expected)
    reachable_labels.to_csv(
        table_dir / "followup_reachable_labels_per_execution.csv", index=False, encoding="utf-8"
    )
    skipped.to_csv(
        table_dir / "followup_skip_replay_per_execution.csv", index=False, encoding="utf-8"
    )

    view = table1(tables)
    view.to_csv(out / "table1.csv", index=False, encoding="utf-8")
    (out / "table1.md").write_text(
        view.to_markdown(index=False, floatfmt=".2f") + "\n", encoding="utf-8", newline="\n"
    )
    numbers = paper_numbers(tables)
    differing = [row["source"] + ", " + row["quantity"] for row in numbers if not row["matches"]]
    write_json(
        out / "paper_numbers.json",
        {
            "checked": len(numbers),
            "matching": len(numbers) - len(differing),
            "differing": differing,
            "numbers": numbers,
            "not_checked": NOT_CHECKED,
        },
    )
    figure_count = 0
    if figures:
        from .figures import draw_figures

        draw_figures(tables, out / "figures")
        figure_count = len(list((out / "figures").glob("*.pdf")))
    (out / "README.md").write_text(NOTES, encoding="utf-8", newline="\n")
    summary = {
        "package_version": __version__,
        "trace_count": verified["trace_count"],
        "frozen_references": {
            "compared": len(comparisons),
            "all_match": True,
            "comparisons": comparisons,
        },
        "paper_numbers": {
            "checked": len(numbers),
            "matching": len(numbers) - len(differing),
            "differing": differing,
            "not_checked": NOT_CHECKED,
        },
        "input_identity": inputs.input_identity,
        "bootstrap": reference_pins()["bootstrap"],
        "environment": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "table_count": len(tables),
        "figure_count": figure_count,
    }
    write_json(out / "verification.json", summary)
    package = Path(__file__).resolve().parent.parent
    write_json(
        out / "manifest.json",
        {
            "package_version": __version__,
            "files": {
                p.relative_to(out).as_posix(): sha256(p)
                for p in sorted(out.rglob("*"))
                if p.is_file()
            },
            "package_source_sha256": {
                p.relative_to(package).as_posix(): sha256(p) for p in sorted(package.rglob("*.py"))
            },
            "input_hashes": {**inputs.input_hashes, **reference_pins()["files"]},
            "paper_pins": pins(),
            "inference_calls": 0,
        },
    )
    verify_manifest(out / "manifest.json")
    require_matching_numbers(numbers, len(comparisons), out / "paper_numbers.json")
    return {
        "output": str(out.resolve()),
        "table1": str((out / "table1.csv").resolve()),
        "frozen_references_compared": len(comparisons),
        "frozen_references_match": True,
        "paper_numbers_checked": len(numbers),
        "paper_numbers_match": True,
        "paper_numbers_not_checked": len(NOT_CHECKED),
        "tables": len(tables),
        "figures": figure_count,
        "inference_calls": 0,
    }
