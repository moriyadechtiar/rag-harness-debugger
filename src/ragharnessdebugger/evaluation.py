"""Labeled evaluation: reference labels join only after the findings are frozen."""

from __future__ import annotations

from pathlib import Path

from .artifacts import (
    IntegrityError,
    read_csv,
    read_json,
    read_jsonl,
    sha256,
    verify_manifest,
    write_csv,
    write_json,
)


def correctness(case: dict, gold: str) -> dict:
    initial = bool(case["a0_valid"]) and case["a0"] == gold
    final = bool(case["final_valid"]) and case["final_answer"] == gold
    available = gold in case["candidate_labels"]
    return {
        "initial_correct": initial,
        "final_correct": final,
        "correct_candidate_available": available,
        "gold_label_blocked": gold in case["blocked_labels"],
        "missed_repair": not initial and not final and available,
        "final_error": not final,
    }


def repair_metrics(cases: list[dict]) -> list[dict]:
    """Repairs over initial errors, regressions over initially correct answers, per run."""
    results = []
    for run in sorted({row["run"] for row in cases}):
        rows = [row for row in cases if row["run"] == run]
        initial_correct = sum(row["initial_correct"] for row in rows)
        final_correct = sum(row["final_correct"] for row in rows)
        errors = len(rows) - initial_correct
        repairs = sum(not row["initial_correct"] and row["final_correct"] for row in rows)
        regressions = sum(row["initial_correct"] and not row["final_correct"] for row in rows)
        available = sum(
            not row["initial_correct"] and row["correct_candidate_available"] for row in rows
        )
        missed = sum(row["missed_repair"] for row in rows)
        realised = sum(
            not row["initial_correct"]
            and row["correct_candidate_available"]
            and row["final_correct"]
            for row in rows
        )

        def ratio(n, d):
            return n / d if d else None

        results.append(
            {
                "run": run,
                "executions": len(rows),
                "initial_correct": initial_correct,
                "initial_errors": errors,
                "final_correct": final_correct,
                "accuracy": ratio(final_correct, len(rows)),
                "repairs": repairs,
                "regressions": regressions,
                "repair_rate": ratio(repairs, errors),
                "regression_rate": ratio(regressions, initial_correct),
                "available_repairs": available,
                "realised_repairs": realised,
                "missed_repairs": missed,
                "policy_acceptance_gap": ratio(missed, available),
            }
        )
    return results


def load_gold(cases: list[dict], labels: str | Path) -> dict[tuple, str]:
    """Require one reference label for every run/case/reader key, with no extras."""
    from .audit.rules import LABELS

    def key(row):
        return row["run"], row["case_id"], row["family"]

    rows = read_csv(labels, required=("run", "case_id", "family", "gold"), label="Labels CSV")
    gold = {}
    for row in rows:
        k = key(row)
        if k in gold:
            raise IntegrityError(f"Duplicate label key in {labels}: {k}")
        if row["gold"] not in LABELS:
            raise IntegrityError(
                f"Unknown gold label {row['gold']!r} in {labels}; expected one of {', '.join(LABELS)}"
            )
        gold[k] = row["gold"]
    if len({key(c) for c in cases}) != len(cases):
        raise IntegrityError("Duplicate audited case key")
    if set(gold) != {key(c) for c in cases}:
        raise IntegrityError("Labels must match audited executions exactly")
    return gold


def labeled_evaluation(
    audit: str | Path,
    labels: str | Path,
    destination: str | Path,
    *,
    replays: bool = False,
    draws: int = 2000,
    seed: int = 20261011,
) -> Path:
    """Join labels after manifest verification; optionally score replay and audit triage."""
    from .audit.rules import utc

    audit, labels, destination = Path(audit), Path(labels), Path(destination)
    out = destination / ("evaluation_with_labels_" + utc())
    if replays:
        from .paper.labeled_evaluation import full_labeled_evaluation

        full_labeled_evaluation(audit, {}, out, draws=draws, seed=seed, labels_csv=labels)
        return out
    verified = verify_manifest(audit / "manifest.json")
    required = {"cases.jsonl", "findings.jsonl", "replays.jsonl"}
    if not required.issubset(read_json(audit / "manifest.json")["files"]):
        raise IntegrityError("Audit manifest does not bind all outcome inputs")
    cases = read_jsonl(audit / "cases.jsonl")
    gold = load_gold(cases, labels)

    def key(row):
        return row["run"], row["case_id"], row["family"]

    outcomes = [
        {**case, "gold": gold[key(case)], **correctness(case, gold[key(case)])} for case in cases
    ]
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "case_outcomes.csv", outcomes)
    write_json(out / "summary.json", repair_metrics(outcomes))
    write_json(
        out / "manifest.json",
        {
            "audit_manifest_sha256": verified["manifest_sha256"],
            "gold_inputs": {"labels": {"name": labels.name, "sha256": sha256(labels)}},
            "files": {name: sha256(out / name) for name in ("case_outcomes.csv", "summary.json")},
        },
    )
    verify_manifest(audit / "manifest.json")
    verify_manifest(out / "manifest.json")
    return out
