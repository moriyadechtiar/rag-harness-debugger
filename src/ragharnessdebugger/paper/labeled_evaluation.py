"""Gold-backed evaluation AFTER the annotation-free audit has been exported and frozen."""

from pathlib import Path

import numpy as np

from ..artifacts import (
    IntegrityError,
    read_csv,
    read_json,
    read_jsonl,
    require_new_output,
    sha256,
    verify_manifest,
    write_csv,
    write_json,
)
from ..audit.rules import digest


def full_labeled_evaluation(
    audit_dir: str | Path,
    gold_files: dict[str, str | Path],
    destination: str | Path,
    draws: int = 2000,
    seed: int = 20261011,
    *,
    labels_csv: str | Path | None = None,
) -> tuple[Path, list[dict], list[dict]]:
    """Verify an audit, join labels, and freeze repair, triage and replay measurements."""
    audit_dir = Path(audit_dir)
    destination = require_new_output(destination)
    verify_manifest(audit_dir / "manifest.json")
    if draws < 1 or seed < 0:
        raise ValueError("draws must be positive and seed must be nonnegative")
    if not {"cases.jsonl", "findings.jsonl", "replays.jsonl"}.issubset(
        read_json(audit_dir / "manifest.json")["files"]
    ):
        raise IntegrityError("Audit manifest does not bind all outcome inputs")
    cases = read_jsonl(audit_dir / "cases.jsonl")
    findings = read_jsonl(audit_dir / "findings.jsonl")
    replays = read_jsonl(audit_dir / "replays.jsonl")
    gold, gold_hashes = _load_labels(cases, gold_files, labels_csv)
    by_key = _label_cases(cases, gold)
    finding_rows = _finding_outcomes(findings, by_key)
    summaries, matched, replay_metrics = [], [], []
    for run in sorted({r["run"] for r in cases}):
        run_summaries, run_matched = _triage_metrics(run, cases, findings, draws, seed)
        summaries.extend(run_summaries)
        matched.extend(run_matched)
        if any(r["run"] == run and r["done"] for r in cases):
            replay_metrics.extend(_replay_outcomes(run, replays, by_key))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / "case_outcomes.csv", cases)
    write_csv(destination / "finding_outcomes.csv", finding_rows)
    write_csv(destination / "triage_metrics.csv", summaries)
    write_csv(destination / "matched_budget.csv", matched)
    write_csv(destination / "replay_outcomes.csv", replay_metrics)
    names = [
        "case_outcomes.csv",
        "finding_outcomes.csv",
        "triage_metrics.csv",
        "matched_budget.csv",
        "replay_outcomes.csv",
    ]
    if labels_csv is not None:
        from ..evaluation import repair_metrics

        write_json(destination / "summary.json", repair_metrics(cases))
        names.append("summary.json")
    write_json(
        destination / "manifest.json",
        {
            "audit_manifest_sha256": sha256(audit_dir / "manifest.json"),
            "gold_inputs": gold_hashes,
            "seed": seed,
            "bootstrap_draws": draws,
            "evaluation_code_sha256": sha256(__file__),
            "files": {name: sha256(destination / name) for name in names},
            "interpretation": "gold evaluates triage/consequences; independent process review evaluates whether a rule finding is true",
        },
    )
    verify_manifest(audit_dir / "manifest.json")
    verify_manifest(destination / "manifest.json")
    return destination, summaries, replay_metrics


def _load_labels(cases, gold_files, labels_csv):
    """Load a complete label mapping after the caller verifies the frozen audit."""
    gold = {}
    gold_hashes = {}
    if labels_csv is not None:
        from ..evaluation import load_gold

        if gold_files:
            raise ValueError("Use either labels_csv or per-run gold_files")
        gold = load_gold(cases, labels_csv)
        gold_hashes = {"labels": {"path": str(labels_csv), "sha256": sha256(labels_csv)}}
    for run, path in gold_files.items():
        path = Path(path)
        rows = read_csv(path, required=("case_id", "family", "gold"), label="Labels CSV")
        gold_hashes[run] = {"path": str(path), "sha256": sha256(path)}
        for row in rows:
            if row["gold"] not in ("Entailment", "Contradiction", "NotMentioned"):
                raise ValueError(f"Invalid gold label in {path}: {row['gold']!r}")
            key = (run, row["case_id"], row["family"])
            if key in gold:
                raise IntegrityError("Duplicate label key: " + str(key))
            gold[key] = row["gold"]
    if set(gold) != {(r["run"], r["case_id"], r["family"]) for r in cases}:
        raise IntegrityError("Labels must match audited executions exactly")
    return gold, gold_hashes


def _label_cases(cases, gold):
    """Join correctness and repair outcomes to the in-memory case rows."""
    by_key = {}
    for row in cases:
        key = (row["run"], row["case_id"], row["family"])
        g = gold[key]
        row.update(
            gold=g,
            initial_correct=bool(row["a0_valid"] and row["a0"] == g),
            final_correct=bool(row["final_valid"] and row["final_answer"] == g),
            correct_candidate_available=g in row["candidate_labels"],
            gold_label_blocked=g in row["blocked_labels"],
        )
        row["missed_repair"] = (
            not row["initial_correct"]
            and not row["final_correct"]
            and row["correct_candidate_available"]
        )
        row["final_error"] = not row["final_correct"]
        by_key[(row["run"], row["case_id"], row["family"])] = row
    return by_key


def _finding_outcomes(findings, by_key):
    """Attach observed outcomes to findings with a matching execution."""
    finding_rows = []
    for f in findings:
        r = by_key.get((f["run"], f["case_id"], f["family"]))
        if r is None:
            continue
        blocked = f["records"].get("blocked", [])
        finding_rows.append(
            {
                "finding_id": f["finding_id"],
                "run": f["run"],
                "case_id": f["case_id"],
                "family": f["family"],
                "doc": r["doc"],
                "check": f["check"],
                "code": f["code"],
                "type": f["type"],
                "final_error": r["final_error"],
                "missed_repair": r["missed_repair"],
                "specific_blocked_label_is_gold": r["gold"] in blocked,
                "gold": r["gold"],
            }
        )
    return finding_rows


def _triage_metrics(run, cases, findings, draws, seed):
    """Measure flag capture and common-budget performance with contract-cluster intervals."""
    summaries, matched = [], []
    rows = [r for r in cases if r["run"] == run and r["done"]]
    n = len(rows)
    if not n:
        return [], []
    index = {(r["case_id"], r["family"]): i for i, r in enumerate(rows)}
    signals = {
        "all_completed": set(index),
        "gate_open": {k for k, i in index.items() if rows[i]["gate_open"]},
        "blind_veto": {k for k, i in index.items() if rows[i]["path"] == "veto_blind_objection"},
        "unresolved": {k for k, i in index.items() if rows[i]["repair_unresolved"]},
        "integrity_baseline": {k for k, i in index.items() if rows[i]["baseline_flag"]},
    }
    for f in findings:
        if f["run"] != run or f["type"] == "report" or (f["case_id"], f["family"]) not in index:
            continue
        key = (f["case_id"], f["family"])
        signals.setdefault("audit:" + f["check"], set()).add(key)
        signals.setdefault("audit:any_nonreport", set()).add(key)
        if f["code"] == "blocked_conclusion" and f["type"] == "structural_limitation":
            signals.setdefault("audit:blocked_conclusion", set()).add(key)
    docs = sorted({str(r["doc"]) for r in rows})
    docidx = {d: i for i, d in enumerate(docs)}
    cluster = np.array([docidx[str(r["doc"])] for r in rows])
    missed = np.array([r["missed_repair"] for r in rows], dtype=int)
    errors = np.array([r["final_error"] for r in rows], dtype=int)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(docs), np.ones(len(docs)) / len(docs), size=draws)
    total_cluster = np.bincount(cluster, weights=missed, minlength=len(docs))
    boot_total = weights @ total_cluster

    def stats(name, selected):
        flags = np.array([(r["case_id"], r["family"]) in selected for r in rows])
        selected_n = int(flags.sum())
        hits = int((flags * missed).sum())
        den = weights @ np.bincount(cluster, weights=flags, minlength=len(docs))
        num = weights @ np.bincount(cluster, weights=flags * missed, minlength=len(docs))

        def interval(num, den):
            a = num[den > 0] / den[den > 0]
            return [float(x) for x in np.percentile(a, [2.5, 97.5])] if len(a) else [None, None]

        return {
            "run": run,
            "signal": name,
            "completed_bundles": n,
            "contracts": len(docs),
            "reviewed": selected_n,
            "review_fraction": selected_n / n,
            "missed_repairs_total": int(missed.sum()),
            "missed_repairs_found": hits,
            "missed_repair_precision": hits / selected_n if selected_n else None,
            "missed_repair_recall": hits / int(missed.sum()) if missed.sum() else None,
            "precision_ci95": interval(num, den),
            "recall_ci95": interval(num, boot_total),
            "final_errors_found": int((flags * errors).sum()),
            "specific_gold_blocked": sum(r["gold_label_blocked"] for r, b in zip(rows, flags) if b),
            "analysis": "descriptive retrospective comparison; unadjusted contract-cluster bootstrap",
        }

    for signal, selected in sorted(signals.items()):
        summaries.append(stats(signal, selected))
    budget = len(signals.get("audit:blocked_conclusion", set()))
    if budget:
        # Ordering is fixed without labels. A baseline with too few eligible cases uses fewer, reported explicitly.
        for name in (
            "all_completed",
            "gate_open",
            "blind_veto",
            "unresolved",
            "integrity_baseline",
            "audit:blocked_conclusion",
        ):
            chosen = sorted(signals.get(name, set()), key=lambda k: digest([seed, run, *k]))[
                :budget
            ]
            matched.append(
                {
                    **stats(name, set(chosen)),
                    "requested_review_budget": budget,
                    "ranking": "deterministic hash order; no gold tuning",
                }
            )
    return summaries, matched


def _replay_outcomes(run, replays, by_key):
    """Compare original and counterfactual correctness on supported executions only."""
    replay_metrics = []
    for policy in sorted({r["policy"] for r in replays if r["run"] == run}):
        rr = [r for r in replays if r["run"] == run and r["policy"] == policy]
        supported = [r for r in rr if r["status"] == "replayed"]
        helpful = harmful = orig = alt = 0
        for r in supported:
            original = by_key[(run, r["case_id"], r["family"])]
            a = bool(r["answer_valid"] and r["answer"] == original["gold"])
            b = original["final_correct"]
            helpful += a and not b
            harmful += b and not a
            orig += b
            alt += a
        replay_metrics.append(
            {
                "run": run,
                "policy": policy,
                "total": len(rr),
                "replayed": len(supported),
                "coverage": len(supported) / len(rr) if rr else None,
                "original_correct_on_replayed": orig,
                "alternative_correct_on_replayed": alt,
                "helpful": helpful,
                "harmful": harmful,
                "net_correct": alt - orig,
                "comparison": "paired on replayed subset only; no inferred outcomes for unsupported branches",
            }
        )
    return replay_metrics
