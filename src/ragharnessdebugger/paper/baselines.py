"""Recompute baseline comparisons from the frozen C0 rows and reference snapshots."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts import IntegrityError, read_json
from ..audit.rules import digest
from .bootstrap import baseline_interval
from .pins import pins

CONDITIONS = ("C0", "J0", "guarded", "first", "revised", "C5")
TITLES = {
    "C0": "BM25",
    "J0": "Jev retrieval",
    "guarded": "Guarded reread",
    "first": "First harness",
    "revised": "Revised harness",
    "C5": "Whole contract",
}


def row_path(out, job):
    return Path(out) / "rows" / (digest([job["case_id"], job["family"], "C0"]) + ".json")


def evaluate_baselines(references, jobs, out, gold):
    if not references:
        raise IntegrityError("Baseline comparison requires at least one reference execution")
    rows = []
    job_map = {(j["case_id"], j["family"]): j for j in jobs}
    for ref in references:
        job = job_map[(ref["case_id"], ref["family"])]
        row = {k: ref[k] for k in ("cohort", "case_id", "family", "doc_hash")}
        row["gold"] = gold[ref["case_id"]]
        for condition in CONDITIONS:
            source = (
                read_json(row_path(out, job))
                if condition == "C0" and row_path(out, job).exists()
                else (None if condition == "C0" else ref[condition])
            )
            observed = source is not None
            answer = source.get("answer") if observed else None
            status = source.get("status") if observed else "not_executed"
            valid = status == "ok" if condition in ("C0", "J0", "C5", "guarded") else True
            row[condition] = float(valid and answer == row["gold"]) if observed else np.nan
            row[condition + "_answer"] = answer
            row[condition + "_status"] = status
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.duplicated(["cohort", "case_id", "family"]).any():
        raise IntegrityError("Duplicate baseline execution keys")
    summaries, contrasts = [], []
    for cohort, g in frame.groupby("cohort", sort=False):
        for condition in CONDITIONS:
            n = int(g[condition].notna().sum())
            planned = len(g)
            summaries.append(
                {
                    "cohort": cohort,
                    "condition": condition,
                    "planned": planned,
                    "observed": n,
                    "missing": planned - n,
                    "correct": int(g[condition].sum()),
                    "accuracy_pct": 100 * g[condition].mean() if n else None,
                    "complete": n == planned,
                    "invalid_observed": int(
                        ((g[condition + "_status"] != "ok") & g[condition].notna()).sum()
                    )
                    if condition in ("C0", "J0", "C5")
                    else None,
                }
            )
            for base in ("C0", "J0"):
                subset = g[g[condition].notna() & g[base].notna()]
                est, lo, hi, n_pairs, n_groups = baseline_interval(
                    subset[condition] - subset[base], subset.doc_hash
                )
                repairs = int(((subset[base] == 0) & (subset[condition] == 1)).sum())
                regressions = int(((subset[base] == 1) & (subset[condition] == 0)).sum())
                initial_errors = int((subset[base] == 0).sum())
                initial_correct = int((subset[base] == 1).sum())
                contrasts.append(
                    {
                        "cohort": cohort,
                        "condition": condition,
                        "baseline": base,
                        "planned": planned,
                        "paired": n_pairs,
                        "contract_groups": n_groups,
                        "comparison_complete": n_pairs == planned,
                        "estimate_pp": None if est is None else 100 * est,
                        "ci_low_pp": None if lo is None else 100 * lo,
                        "ci_high_pp": None if hi is None else 100 * hi,
                        "condition_accuracy_on_pairs_pct": 100 * subset[condition].mean()
                        if len(subset)
                        else None,
                        "baseline_accuracy_on_pairs_pct": 100 * subset[base].mean()
                        if len(subset)
                        else None,
                        "repairs": repairs,
                        "regressions": regressions,
                        "initial_errors": initial_errors,
                        "initial_correct": initial_correct,
                        "repair_rate_pct": 100 * repairs / initial_errors
                        if initial_errors
                        else None,
                        "regression_rate_pct": 100 * regressions / initial_correct
                        if initial_correct
                        else None,
                    }
                )
    return frame, pd.DataFrame(summaries), pd.DataFrame(contrasts)


def baseline_tables(ctx):
    root = ctx.root / pins()["baseline_comparison"]
    gold = {}
    for row in ctx.cases.itertuples():
        if row.case_id in gold and gold[row.case_id] != row.gold:
            raise IntegrityError("Conflicting baseline gold labels")
        gold[row.case_id] = row.gold
    frames = evaluate_baselines(
        read_json(root / "references.json"), read_json(root / "plan.json"), root, gold
    )
    return dict(
        zip(("baseline_per_execution", "baseline_accuracy", "baseline_paired_contrasts"), frames)
    )
