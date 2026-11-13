"""The numbers printed in the paper, next to the values recomputed from the verified tables.

``table1`` rebuilds Table I. ``paper_numbers`` lists each checked number from the abstract,
Table I, Fig. 3, Fig. 4 and Section V with its recomputed value. ``reproduce-paper`` fails
when a printed number differs, separately from its comparison with the frozen references.
"""

from __future__ import annotations

import math

import pandas as pd

COHORTS = ("development", "replication")

# Table I row -> condition label in the verified tables.
HARNESS_ROWS = {
    "Guarded rereading": "Guarded re-read",
    "First version": "Harness, first version",
    "Revised version": "Harness, revised",
}
# Table I row -> condition code in the verified baseline table.
BASELINE_ROWS = {"BM25 only": "C0", "Whole contract": "C5"}
# Fig. 3 legend -> column in the verified table of initial-error outcomes.
OUTCOMES = {
    "No valid correct candidate": "no valid correct candidate",
    "Vetoed": "missed: vetoed",
    "Other label chosen": "missed: another label selected",
    "Unresolved or deferred": "missed: unresolved or deferred",
    "Repaired": "repaired",
}
NOT_CHECKED = []

PRINTED = {
    "development": {
        "table1": {
            "BM25 only": {"accuracy": 77.75, "delta": -2.50},
            "Jev-guided, A0": {"accuracy": 80.25},
            "Guarded rereading": {
                "accuracy": 80.50,
                "delta": 0.25,
                "ci_low": -0.62,
                "ci_high": 1.12,
                "repair": 5.7,
                "regression": 1.1,
            },
            "First version": {
                "accuracy": 80.12,
                "delta": -0.12,
                "ci_low": -2.00,
                "ci_high": 1.63,
                "repair": 20.9,
                "regression": 5.3,
            },
            "Revised version": {
                "accuracy": 81.38,
                "delta": 1.12,
                "ci_low": 0.12,
                "ci_high": 2.25,
                "repair": 9.5,
                "regression": 0.9,
            },
            "Revised - first": {"delta": 1.25, "ci_low": -0.50, "ci_high": 3.25},
            "Whole contract": {"accuracy": 80.25, "delta": 0.00},
        },
        "abstract": {"over_bm25": 3.6, "over_whole_contract": 1.1},
        "fig3": {
            "initial_errors": 158,
            "shares": {
                "No valid correct candidate": 58.2,
                "Vetoed": 19.6,
                "Other label chosen": 3.2,
                "Unresolved or deferred": 9.5,
                "Repaired": 9.5,
            },
            "missed": 51,
            "available": 66,
            "missed_pct": 77,
        },
        "fig4": {
            "captured": 45,
            "missed": 51,
            "recall_pct": 88,
            "review_pct": 15,
            "reading_gate_captured": 51,
            "reading_gate_same_budget": 30,
        },
        "veto": {
            "prevented": 40,
            "would_regress": 46,
            "prevented_pct": 87,
            "blocked": 25,
            "would_repair": 40,
            "blocked_pct": 63,
        },
        "followups": {"executed": 33, "answer_changed": 0},
    },
    "replication": {
        "table1": {
            "BM25 only": {"accuracy": 77.01, "delta": -2.81},
            "Jev-guided, A0": {"accuracy": 79.81},
            "Guarded rereading": {
                "accuracy": 80.48,
                "delta": 0.67,
                "ci_low": -0.53,
                "ci_high": 1.87,
                "repair": 9.3,
                "regression": 1.5,
            },
            "First version": {
                "accuracy": 79.68,
                "delta": -0.13,
                "ci_low": -1.74,
                "ci_high": 1.47,
                "repair": 16.6,
                "regression": 4.4,
            },
            "Revised version": {
                "accuracy": 80.75,
                "delta": 0.94,
                "ci_low": 0.00,
                "ci_high": 2.01,
                "repair": 9.3,
                "regression": 1.2,
            },
            "Revised - first": {"delta": 1.07, "ci_low": -0.27, "ci_high": 2.41},
            "Whole contract": {"accuracy": 78.34, "delta": -1.47},
        },
        "abstract": {"over_bm25": 3.7, "over_whole_contract": 2.4},
        "fig3": {
            "initial_errors": 151,
            "shares": {
                "No valid correct candidate": 61.6,
                "Vetoed": 21.2,
                "Other label chosen": 3.3,
                "Unresolved or deferred": 4.6,
                "Repaired": 9.3,
            },
            "missed": 44,
            "available": 58,
            "missed_pct": 76,
        },
        "fig4": {
            "captured": 38,
            "missed": 44,
            "recall_pct": 86,
            "review_pct": 13,
            "reading_gate_captured": 44,
            "reading_gate_same_budget": 23,
        },
        "veto": {
            "prevented": 28,
            "would_regress": 35,
            "prevented_pct": 80,
            "blocked": 20,
            "would_repair": 34,
            "blocked_pct": 59,
        },
        "followups": {"executed": 30},
    },
    # Counted over every follow-up branch: focused readings and targeted retrievals together.
    "both": {"followups": 63, "initially_wrong": 36, "correct_label_unreachable": 27},
}
PLACES = {
    "accuracy": 2,
    "delta": 2,
    "ci_low": 2,
    "ci_high": 2,
    "repair": 1,
    "regression": 1,
}
TABLE1_COLUMNS = {
    "accuracy": "accuracy_pct",
    "delta": "delta_pp",
    "ci_low": "ci_low",
    "ci_high": "ci_high",
    "repair": "repair_rate_pct",
    "regression": "regression_rate_pct",
}


def _number(value):
    """A finite float, or None for a missing cell."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _cell(frame, row, column):
    if row not in frame.index or column not in frame.columns:
        return None
    return _number(frame.loc[row, column])


def _difference(a, b):
    return None if a is None or b is None else a - b


def _percent(numerator, denominator):
    return None if numerator is None or not denominator else 100 * numerator / denominator


def table1(tables: dict) -> pd.DataFrame:
    """Table I: accuracy by condition and change from A0, both readers pooled."""
    accuracy = tables["accuracy_by_condition"]
    rates = tables["repair_regression_rates"]
    baselines = tables["baseline_accuracy"]
    rows = []
    for cohort in COHORTS:
        pooled = accuracy[(accuracy.cohort == cohort) & (accuracy.reader == "Pooled")]
        pooled = pooled.set_index("condition")
        rate = rates[rates.cohort == cohort].set_index("condition")
        base = baselines[baselines.cohort == cohort].set_index("condition")
        initial = _cell(base, "J0", "accuracy_pct")

        def baseline_row(name, base=base, initial=initial, cohort=cohort):
            value = _cell(base, BASELINE_ROWS[name], "accuracy_pct")
            return {
                "cohort": cohort,
                "condition": name,
                "accuracy_pct": value,
                "delta_pp": _difference(value, initial),
            }

        rows.append(baseline_row("BM25 only"))
        rows.append(
            {
                "cohort": cohort,
                "condition": "Jev-guided, A0",
                "accuracy_pct": _cell(pooled, "Initial answer", "accuracy_%"),
            }
        )
        for name, label in HARNESS_ROWS.items():
            rows.append(
                {
                    "cohort": cohort,
                    "condition": name,
                    "accuracy_pct": _cell(pooled, label, "accuracy_%"),
                    "delta_pp": _cell(pooled, label, "vs_initial_pp"),
                    "ci_low": _cell(pooled, label, "ci_low"),
                    "ci_high": _cell(pooled, label, "ci_high"),
                    "repair_rate_pct": _cell(rate, label, "repair_rate"),
                    "regression_rate_pct": _cell(rate, label, "regression_rate"),
                }
            )
        revised = HARNESS_ROWS["Revised version"]
        rows.append(
            {
                "cohort": cohort,
                "condition": "Revised - first",
                "delta_pp": _cell(pooled, revised, "revised_minus_first_pp"),
                "ci_low": _cell(pooled, revised, "rf_ci_low"),
                "ci_high": _cell(pooled, revised, "rf_ci_high"),
            }
        )
        rows.append(baseline_row("Whole contract"))
    return pd.DataFrame(
        rows,
        columns=[
            "cohort",
            "condition",
            "accuracy_pct",
            "delta_pp",
            "ci_low",
            "ci_high",
            "repair_rate_pct",
            "regression_rate_pct",
        ],
    )


def paper_numbers(tables: dict) -> list[dict]:
    """Each checked number: where the paper prints it, the printed and the recomputed value."""
    rows = []

    def check(source, quantity, printed, recomputed, places=0):
        recomputed = _number(recomputed)
        tolerance = 0.5 * 10**-places + 1e-9
        rows.append(
            {
                "source": source,
                "quantity": quantity,
                "printed": printed,
                "recomputed": None if recomputed is None else round(recomputed, places + 2),
                "matches": recomputed is not None and abs(recomputed - printed) <= tolerance,
            }
        )

    view = table1(tables).set_index(["cohort", "condition"])
    outcomes = tables["initial_error_outcomes"].set_index("cohort")
    flags = tables["flags_vs_missed_repairs"]
    same_budget = tables["flags_same_review_budget"]
    veto = tables["veto_replay"].set_index("cohort")
    followups = tables["followups"]
    consequences = tables["followup_consequences"]

    def flag(frame, cohort, signal, column):
        row = frame[(frame.cohort == cohort) & (frame.signal == signal)]
        return _number(row[column].iloc[0]) if len(row) == 1 and column in row else None

    for cohort in COHORTS:
        printed = PRINTED[cohort]
        costs = tables.get("costs", pd.DataFrame())
        pooled_costs = {}
        if {"cohort", "version", "condition", "cases", "usd_per_1000"} <= set(costs.columns):
            selected = costs[(costs.cohort == cohort) & (costs.condition == "H_total")]
            for version, group in selected.groupby("version"):
                total_cases = group.cases.sum()
                if total_cases:
                    pooled_costs[version] = float(
                        (group.usd_per_1000 * group.cases).sum() / total_cases
                    )
        first_cost, revised_cost = pooled_costs.get("old"), pooled_costs.get("revised")
        check(
            "Section V-A",
            f"{cohort}: cost reduction, percent",
            30.5 if cohort == "development" else 32.3,
            _percent(_difference(first_cost, revised_cost), first_cost),
            1,
        )
        for condition, values in printed["table1"].items():
            for field, value in values.items():
                check(
                    "Table I",
                    f"{cohort}: {condition}, {field}",
                    value,
                    _cell(view, (cohort, condition), TABLE1_COLUMNS[field]),
                    PLACES[field],
                )
        revised = _cell(view, (cohort, "Revised version"), "accuracy_pct")
        for key, condition in (
            ("over_bm25", "BM25 only"),
            ("over_whole_contract", "Whole contract"),
        ):
            check(
                "Abstract",
                f"{cohort}: revised version minus {condition.lower()}, points",
                printed["abstract"][key],
                _difference(revised, _cell(view, (cohort, condition), "accuracy_pct")),
                1,
            )

        counts = {
            name: _cell(outcomes, cohort, column) or 0
            for name, column in OUTCOMES.items()
            if cohort in outcomes.index
        }
        extra = sum(
            _cell(outcomes, cohort, column) or 0
            for column in ("missed: gate closed", "missed: other path")
        )
        errors = sum(counts.values()) + extra if counts else None
        missed = (
            sum(v for k, v in counts.items() if k not in ("No valid correct candidate", "Repaired"))
            + extra
            if counts
            else None
        )
        available = None if missed is None else missed + counts["Repaired"]
        fig3 = printed["fig3"]
        check("Fig. 3", f"{cohort}: initial errors", fig3["initial_errors"], errors)
        for name, share in fig3["shares"].items():
            check(
                "Fig. 3",
                f"{cohort}: {name.lower()}, percent of initial errors",
                share,
                _percent(counts.get(name), errors),
                1,
            )
        check("Fig. 3", f"{cohort}: missed repairs", fig3["missed"], missed)
        check("Fig. 3", f"{cohort}: available repairs", fig3["available"], available)
        check(
            "Fig. 3",
            f"{cohort}: missed share of available repairs, percent",
            fig3["missed_pct"],
            _percent(missed, available),
        )

        fig4 = printed["fig4"]
        captured = flag(flags, cohort, "audit:blocked_conclusion", "missed_repairs_found")
        total = flag(flags, cohort, "audit:blocked_conclusion", "missed_repairs_total")
        review = flag(flags, cohort, "audit:blocked_conclusion", "review_fraction")
        check(
            "Fig. 4", f"{cohort}: missed repairs captured by the flag", fig4["captured"], captured
        )
        check("Fig. 4", f"{cohort}: missed repairs", fig4["missed"], total)
        check(
            "Fig. 4",
            f"{cohort}: flag recall, percent",
            fig4["recall_pct"],
            _percent(captured, total),
        )
        check(
            "Fig. 4",
            f"{cohort}: executions flagged, percent",
            fig4["review_pct"],
            None if review is None else 100 * review,
        )
        check(
            "Fig. 4",
            f"{cohort}: missed repairs captured by the reading gate",
            fig4["reading_gate_captured"],
            flag(flags, cohort, "gate_open", "missed_repairs_found"),
        )
        check(
            "Fig. 4",
            f"{cohort}: missed repairs captured by the reading gate at the same budget",
            fig4["reading_gate_same_budget"],
            flag(same_budget, cohort, "gate_open", "missed_repairs_found"),
        )

        replay = printed["veto"]
        prevented, would_regress = (_cell(veto, cohort, c) for c in ("prevented", "would_regress"))
        blocked, would_repair = (_cell(veto, cohort, c) for c in ("blocked", "would_repair"))
        check("Section V-D", f"{cohort}: regressions prevented", replay["prevented"], prevented)
        check(
            "Section V-D",
            f"{cohort}: potential regressions",
            replay["would_regress"],
            would_regress,
        )
        check(
            "Section V-D",
            f"{cohort}: regressions prevented, percent",
            replay["prevented_pct"],
            _percent(prevented, would_regress),
        )
        check("Section V-D", f"{cohort}: repairs blocked", replay["blocked"], blocked)
        check("Section V-D", f"{cohort}: potential repairs", replay["would_repair"], would_repair)
        check(
            "Section V-D",
            f"{cohort}: repairs blocked, percent",
            replay["blocked_pct"],
            _percent(blocked, would_repair),
        )

        executed = followups[followups.cohort == cohort]
        check(
            "Section V-E",
            f"{cohort}: follow-ups",
            printed["followups"]["executed"],
            executed.executed.sum(),
        )
        if "answer_changed" in printed["followups"]:
            check(
                "Section V-E",
                f"{cohort}: follow-ups that changed the final label",
                printed["followups"]["answer_changed"],
                executed.answer_changed.sum(),
            )

    check(
        "Section V-E",
        "follow-ups, both cohorts",
        PRINTED["both"]["followups"],
        followups.executed.sum(),
    )
    check(
        "Section V-E",
        "follow-ups on initially incorrect answers",
        PRINTED["both"]["initially_wrong"],
        consequences.initially_wrong.sum(),
    )
    check(
        "Section V-E",
        "follow-ups on initially incorrect answers with the correct label outside the reachable set",
        PRINTED["both"]["correct_label_unreachable"],
        consequences.correct_label_unreachable.sum(),
    )
    return rows
