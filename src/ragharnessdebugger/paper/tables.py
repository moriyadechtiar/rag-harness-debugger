"""The paper's table calculations, each checked against its frozen reference table."""

import pandas as pd

from ..artifacts import IntegrityError, sha256
from .bootstrap import paired_interval

READER = {"openai": "OpenAI", "gemini": "Gemini", "pooled": "Pooled"}
# Flag in the verified tables -> legend entry and colour in Fig. 4.
SIG = {
    "audit:blocked_conclusion": ("Blocked conclusion", "#C0392B"),
    "audit:any_nonreport": ("Any finding", "#E59866"),
    "blind_veto": ("Veto applied", "#8357A6"),
    "unresolved": ("Unresolved", "#247C83"),
    "gate_open": ("Reading gate", "#7F8C8D"),
}
ORDER = [
    "no valid correct candidate",
    "missed: vetoed",
    "missed: another label selected",
    "missed: unresolved or deferred",
    "missed: gate closed",
    "missed: other path",
    "repaired",
]


def paired_executions(ctx):
    cases = ctx.cases
    states = ctx.states

    def guarded(s, gold):
        c = s["components"]
        p, v = (c.get("PLAIN_E0") or {}, c.get("VAL_E0") or {})
        ans = (
            p.get("answer")
            if p.get("status") == "ok"
            and v.get("status") == "ok"
            and (p.get("answer") == v.get("answer"))
            else s["A0"].get("answer")
        )
        return int(ans == gold)

    paired = cases[cases.version == "revised"][
        [
            "cohort",
            "run",
            "case_id",
            "family",
            "doc",
            "gold",
            "initial_correct",
            "final_correct",
            "correct_candidate_available",
            "gold_label_blocked",
            "path",
            "repair_unresolved",
            "gate_open",
        ]
    ].copy()
    old = cases[cases.version == "old"][
        ["cohort", "case_id", "family", "final_correct", "initial_correct"]
    ].rename(columns={"final_correct": "old_final", "initial_correct": "old_initial"})
    paired = paired.merge(
        old, on=["cohort", "case_id", "family"], how="inner", validate="one_to_one"
    )
    if not (paired.initial_correct == paired.old_initial).all():
        raise IntegrityError("Paired harness versions disagree on initial-answer correctness")
    paired["guarded"] = [
        guarded(states[r.cohort, "revised"][r.case_id, r.family], r.gold)
        for r in paired.itertuples()
    ]
    paired = paired.astype({"initial_correct": int, "final_correct": int, "old_final": int})
    return paired


def accuracy_table(paired):
    cohorts = ("development", "replication")
    boot = paired_interval
    rows = []

    def rate_text(numerator, denominator):
        if not denominator:
            return f"{numerator}/{denominator} (n/a)"
        return f"{numerator}/{denominator} ({100 * numerator / denominator:.1f}%)"

    for cohort in cohorts:
        for fam in ["openai", "gemini", "pooled"]:
            g = (
                paired[paired.cohort == cohort]
                if fam == "pooled"
                else paired[(paired.cohort == cohort) & (paired.family == fam)]
            )
            if not len(g):
                continue
            for col, lab in (
                ("initial_correct", "Initial answer"),
                ("guarded", "Guarded re-read"),
                ("old_final", "Harness, first version"),
                ("final_correct", "Harness, revised"),
            ):
                row = {
                    "cohort": cohort,
                    "reader": READER[fam],
                    "condition": lab,
                    "correct": int(g[col].sum()),
                    "n": len(g),
                    "accuracy_%": round(100 * g[col].mean(), 2),
                }
                if col != "initial_correct":
                    e, lo, hi = boot(g[col] - g.initial_correct, g.doc)
                    nerr, nok = (
                        int((g.initial_correct == 0).sum()),
                        int((g.initial_correct == 1).sum()),
                    )
                    rp, rg = (
                        int(((g[col] == 1) & (g.initial_correct == 0)).sum()),
                        int(((g[col] == 0) & (g.initial_correct == 1)).sum()),
                    )
                    row.update(
                        {
                            "vs_initial_pp": round(e, 2),
                            "ci_low": round(lo, 2),
                            "ci_high": round(hi, 2),
                            "repairs": rp,
                            "regressions": rg,
                            "repair_rate": rate_text(rp, nerr),
                            "regression_rate": rate_text(rg, nok),
                        }
                    )
                if col == "final_correct":
                    e, lo, hi = boot(g.final_correct - g.old_final, g.doc)
                    row.update(
                        {
                            "revised_minus_first_pp": round(e, 2),
                            "rf_ci_low": round(lo, 2),
                            "rf_ci_high": round(hi, 2),
                        }
                    )
                rows.append(row)
    comparison = pd.DataFrame(rows)
    return comparison


def repair_tables(ctx, paired):
    replay_outcomes = ctx.replay_outcomes
    replays = ctx.replays
    version_of = {name: v for (c, v), name in ctx.runs.items()}
    cohorts = ("development", "replication")

    def ended(r):
        if r.path == "veto_blind_objection":
            return "missed: vetoed"
        if r.repair_unresolved:
            return "missed: unresolved or deferred"
        if r.path == "adjudicated":
            return "missed: another label selected"
        if not r.gate_open:
            return "missed: gate closed"
        return "missed: other path"

    errors = paired[paired.initial_correct == 0].copy()
    errors["outcome"] = [
        "no valid correct candidate"
        if not row.correct_candidate_available
        else "repaired"
        if row.final_correct == 1
        else ended(row)
        for row in errors.itertuples()
    ]
    opportunities = (
        errors.groupby(["cohort", "outcome"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ORDER, fill_value=0)
    )
    veto_summary = replay_outcomes[
        (replay_outcomes.policy == "terminal_veto_off")
        & (replay_outcomes.run.map(version_of) == "revised")
    ].set_index("cohort")
    veto_replays = replays[
        (replays.policy == "terminal_veto_off")
        & (replays.status == "replayed")
        & (replays.run.map(version_of) == "revised")
    ][["cohort", "case_id", "family", "answer", "answer_valid"]]
    veto_replays = veto_replays.merge(
        paired[["cohort", "case_id", "family", "gold", "initial_correct", "final_correct"]],
        on=["cohort", "case_id", "family"],
        how="inner",
        validate="one_to_one",
    )
    veto_replays["off_correct"] = (
        veto_replays.answer_valid.astype(str).str.lower().eq("true")
        & (veto_replays.answer == veto_replays.gold)
    ).astype(int)
    veto_effects = []
    for cohort, g in veto_replays.groupby("cohort"):
        veto_effects.append(
            {
                "cohort": cohort,
                "would_regress": int(((g.initial_correct == 1) & (g.off_correct == 0)).sum()),
                "prevented": int(((g.final_correct == 1) & (g.off_correct == 0)).sum()),
                "would_repair": int(((g.initial_correct == 0) & (g.off_correct == 1)).sum()),
                "blocked": int(((g.final_correct == 0) & (g.off_correct == 1)).sum()),
                "replayed": int(veto_summary.loc[cohort].replayed),
                "total": int(veto_summary.loc[cohort].total),
                "auditor_harmful": int(veto_summary.loc[cohort].harmful),
                "auditor_helpful": int(veto_summary.loc[cohort].helpful),
            }
        )
    veto_effects = pd.DataFrame(
        veto_effects,
        columns=[
            "cohort",
            "would_regress",
            "prevented",
            "would_repair",
            "blocked",
            "replayed",
            "total",
            "auditor_harmful",
            "auditor_helpful",
        ],
    ).set_index("cohort")
    if not (
        (veto_effects.prevented == veto_effects.auditor_harmful).all()
        and (veto_effects.blocked == veto_effects.auditor_helpful).all()
    ):
        raise IntegrityError("Replay counts disagree with the auditor evaluation")
    rates = []
    for cohort in cohorts:
        g = paired[paired.cohort == cohort]
        nerr, nok = (int((g.initial_correct == 0).sum()), int((g.initial_correct == 1).sum()))
        for col, lab in (
            ("guarded", "Guarded re-read"),
            ("old_final", "Harness, first version"),
            ("final_correct", "Harness, revised"),
        ):
            rp, rg = (
                int(((g[col] == 1) & (g.initial_correct == 0)).sum()),
                int(((g[col] == 0) & (g.initial_correct == 1)).sum()),
            )
            rates.append(
                {
                    "cohort": cohort,
                    "condition": lab,
                    "repairs": rp,
                    "errors": nerr,
                    "repair_rate": 100 * rp / nerr if nerr else None,
                    "regressions": rg,
                    "correct": nok,
                    "regression_rate": 100 * rg / nok if nok else None,
                }
            )
    rates = pd.DataFrame(rates)
    return {
        "initial_error_outcomes": opportunities.reset_index(),
        "veto_replay": veto_effects.reset_index(),
        "repair_regression_rates": rates,
    }


def followup_tables(ctx, paired):
    """Assemble capability, reachability and skip-replay tables from the same executions."""
    capability_summary, needs = _followup_capabilities(ctx, paired)
    predictions, prediction_summary, futility, consequences = _followup_reachability(ctx, paired)
    savings, skip_summary = _followup_savings(ctx)
    return (
        {
            "followups": capability_summary,
            "followup_needs": needs,
            "followup_reachable_labels": prediction_summary,
            "followup_futility": futility,
            "followup_consequences": consequences,
            "followup_skip_replay": skip_summary,
        },
        predictions,
        savings,
    )


def _followup_capabilities(ctx, paired):
    """Count candidate changes and repair outcomes for each follow-up branch."""
    states = ctx.states
    runs = ctx.runs
    findings = ctx.findings
    fm_keys = set(
        map(
            tuple,
            findings[findings.code == "fixed_candidate_menu"][
                ["run", "case_id", "family"]
            ].values.tolist(),
        )
    )
    labels = {"Entailment", "Contradiction", "NotMentioned"}

    def valid_labels(recs):
        return {r["answer"] for r in recs if r.get("valid") and r.get("answer") in labels}

    capability_rows = []
    for (cohort, version), name in runs.items():
        if version != "revised":
            continue
        gold = {(r.case_id, r.family): r for r in paired[paired.cohort == cohort].itertuples()}
        for key, s in states[cohort, version].items():
            lo = s.get("loop_outcome") or {}
            if not lo:
                continue
            status = lo.get("status", "")
            branch = (
                "focused reading"
                if lo.get("branch") == "disputed_interpretation"
                else "retrieval, new passages"
                if status.startswith("retrieved")
                else "retrieval, nothing added"
            )
            before = valid_labels(s.get("records_main", []))
            after = valid_labels(s.get("records_main", []) + s.get("records_loop", []))
            g = gold[key]
            a0 = (s.get("A0") or {}).get("answer")
            fin = (s.get("final") or {}).get("answer")
            capability_rows.append(
                {
                    "cohort": cohort,
                    "branch": branch,
                    "could_change": "evidence and candidates"
                    if branch == "retrieval, new passages"
                    else "selection only",
                    "labels_before": len(before),
                    "some_label_absent": int(len(before) < 3),
                    "added_label": int(bool(after - before)),
                    "answer_changed": int(fin != a0),
                    "auditor_fixed_menu": int((name, key[0], key[1]) in fm_keys),
                    "initially_wrong": int(not g.initial_correct),
                    "correct_label_absent_before": int(g.gold not in before),
                    "repaired": int(not g.initial_correct and g.final_correct),
                }
            )
    capabilities = pd.DataFrame(
        capability_rows,
        columns=[
            "cohort",
            "branch",
            "could_change",
            "labels_before",
            "some_label_absent",
            "added_label",
            "answer_changed",
            "auditor_fixed_menu",
            "initially_wrong",
            "correct_label_absent_before",
            "repaired",
        ],
    )
    capability_summary = (
        capabilities.groupby(["cohort", "branch", "could_change"])
        .agg(
            executed=("branch", "size"),
            some_label_absent=("some_label_absent", "sum"),
            added_a_label=("added_label", "sum"),
            answer_changed=("answer_changed", "sum"),
            flagged_fixed_menu=("auditor_fixed_menu", "sum"),
            initially_wrong=("initially_wrong", "sum"),
            wrong_and_correct_label_absent=(
                "correct_label_absent_before",
                lambda x: int(x[capabilities.loc[x.index, "initially_wrong"] == 1].sum()),
            ),
            repaired=("repaired", "sum"),
        )
        .reset_index()
    )
    needs = (
        capabilities[capabilities.initially_wrong == 1]
        .groupby(["cohort", "could_change"])
        .agg(
            initially_wrong=("branch", "size"),
            correct_label_absent=("correct_label_absent_before", "sum"),
            repaired=("repaired", "sum"),
        )
        .reset_index()
    )
    return capability_summary, needs


def _followup_reachability(ctx, paired):
    """Compare final labels with decision-time capability predictions."""
    states, runs = ctx.states, ctx.runs
    labels = {"Entailment", "Contradiction", "NotMentioned"}
    followup_components = ("FINDINGS_LOOP", "LOOP_EDIT", "FOCUS_OWN", "FOCUS_OTHER", "ADJ_loop")

    def followup_cost(c):
        return sum(
            (
                float(((v or {}).get("usage") or {}).get("cost_usd", 0.0))
                for k, v in c.items()
                if isinstance(v, dict) and (k in followup_components or k.endswith("_E2"))
            )
        )

    prediction_rows = []
    for (cohort, version), name in runs.items():
        if version != "revised":
            continue
        gold = {(r.case_id, r.family): r for r in paired[paired.cohort == cohort].itertuples()}
        for key, s in states[cohort, version].items():
            lo = s.get("loop_outcome") or {}
            if not lo:
                continue
            a0 = (s.get("A0") or {}).get("answer")
            fin = (s.get("final") or {}).get("answer")
            g = gold[key]
            reach = {
                r["answer"]
                for r in s.get("records_main", [])
                if r.get("valid")
                and r.get("answer") in labels
                and (r["name"] == "A0" or not r.get("objection"))
            } | {a0}
            focused = lo.get("branch") == "disputed_interpretation"
            retrieved = str(lo.get("status", "")).startswith("retrieved")
            permitted = "selection only" if focused else "evidence and candidates"
            realised = "selection only" if focused or not retrieved else "evidence and candidates"
            pred_set = reach if realised == "selection only" else labels | {a0}
            prediction_rows.append(
                {
                    "cohort": cohort,
                    "branch": "focused reading"
                    if focused
                    else "retrieval, new passages"
                    if retrieved
                    else "retrieval, nothing found",
                    "permitted": permitted,
                    "reachable_labels": len(pred_set & labels),
                    "predicted_no_change": int(realised == "selection only" and pred_set <= {a0}),
                    "left_predicted_set": int(fin not in pred_set),
                    "answer_changed": int(fin != a0),
                    "initially_wrong": int(not g.initial_correct),
                    "correct_label_unreachable": int(g.gold not in pred_set),
                    "repaired": int(not g.initial_correct and g.final_correct),
                    "usd": followup_cost(s["components"]),
                }
            )
    predictions = pd.DataFrame(
        prediction_rows,
        columns=[
            "cohort",
            "branch",
            "permitted",
            "reachable_labels",
            "predicted_no_change",
            "left_predicted_set",
            "answer_changed",
            "initially_wrong",
            "correct_label_unreachable",
            "repaired",
            "usd",
        ],
    )
    if not predictions.left_predicted_set.sum() == 0:
        raise IntegrityError(
            "A final answer left its predicted reachable set: controller or audit defect"
        )
    prediction_summary = (
        predictions.groupby(["cohort", "branch", "permitted"])
        .agg(
            follow_ups=("branch", "size"),
            mean_reachable_labels=("reachable_labels", "mean"),
            predicted_no_change=("predicted_no_change", "sum"),
            answer_changed=("answer_changed", "sum"),
            left_predicted_set=("left_predicted_set", "sum"),
            usd_spent=("usd", "sum"),
        )
        .round(3)
        .reset_index()
    )
    futility = (
        predictions.groupby("cohort")
        .agg(
            follow_ups=("branch", "size"),
            predicted_no_change=("predicted_no_change", "sum"),
            changed_anyway=(
                "answer_changed",
                lambda x: int(x[predictions.loc[x.index, "predicted_no_change"] == 1].sum()),
            ),
            usd_on_predicted_no_change=(
                "usd",
                lambda x: round(x[predictions.loc[x.index, "predicted_no_change"] == 1].sum(), 4),
            ),
            usd_all_follow_ups=("usd", "sum"),
        )
        .reset_index()
    )
    wrong_initial = predictions[predictions.initially_wrong == 1]
    consequences = (
        wrong_initial.groupby(["cohort", "branch"])
        .agg(
            initially_wrong=("branch", "size"),
            correct_label_unreachable=("correct_label_unreachable", "sum"),
            correct_label_reachable=("correct_label_unreachable", lambda x: int((x == 0).sum())),
            repaired=("repaired", "sum"),
        )
        .reset_index()
    )
    return predictions, prediction_summary, futility, consequences


def _followup_savings(ctx):
    """Measure cached cost and calls saved by skipping provably futile follow-ups."""
    states, runs = ctx.states, ctx.runs
    labels = {"Entailment", "Contradiction", "NotMentioned"}
    focus_stages = ("FOCUS_OWN", "FOCUS_OTHER", "ADJ_loop")
    after_empty = ("ADJ_loop",)

    def usage(c, keys):
        return sum(
            (float(((c.get(k) or {}).get("usage") or {}).get("cost_usd", 0.0)) for k in keys)
        )

    def secs(s, keys):
        return sum((float((s.get("component_timing") or {}).get(k, 0.0)) for k in keys))

    savings_rows = []
    for (cohort, version), name in runs.items():
        if version != "revised":
            continue
        for key, s in states[cohort, version].items():
            lo = s.get("loop_outcome") or {}
            if not lo:
                continue
            a0 = (s.get("A0") or {}).get("answer")
            fin = (s.get("final") or {}).get("answer")
            reach = {
                r["answer"]
                for r in s.get("records_main", [])
                if r.get("valid")
                and r.get("answer") in labels
                and (r["name"] == "A0" or not r.get("objection"))
            } | {a0}
            focused = lo.get("branch") == "disputed_interpretation"
            retrieved = str(lo.get("status", "")).startswith("retrieved")
            if not reach <= {a0} or retrieved:
                continue
            keys = focus_stages if focused else after_empty
            c = s["components"]
            savings_rows.append(
                {
                    "cohort": cohort,
                    "branch": "focused reading (decision time)"
                    if focused
                    else "empty retrieval (after it returns)",
                    "skipped": 1,
                    "answer_unchanged": int(fin == a0),
                    "model_calls_saved": sum(
                        (1 for k in keys if (c.get(k) or {}).get("request_key"))
                    ),
                    "usd_saved": usage(c, keys),
                    "seconds_saved": secs(s, keys),
                }
            )
    savings = pd.DataFrame(
        savings_rows,
        columns=[
            "cohort",
            "branch",
            "skipped",
            "answer_unchanged",
            "model_calls_saved",
            "usd_saved",
            "seconds_saved",
        ],
    )
    if not savings.answer_unchanged.all():
        raise IntegrityError(
            "A skipped follow-up changed its answer: the replay would not be exact"
        )
    skip_summary = (
        savings.groupby(["cohort", "branch"])
        .agg(
            follow_ups_skipped=("skipped", "sum"),
            answers_changed=("answer_unchanged", lambda x: int((x == 0).sum())),
            model_calls_saved=("model_calls_saved", "sum"),
            usd_saved=("usd_saved", "sum"),
            seconds_saved=("seconds_saved", "sum"),
        )
        .round(4)
        .reset_index()
    )
    return savings, skip_summary


def supplemental_tables(ctx, paired):
    findings = ctx.findings
    replays = ctx.replays
    runs = ctx.runs
    root = ctx.root
    version_of = {name: v for (c, v), name in runs.items()}
    triage = ctx.triage
    matched = ctx.matched
    triage_summary = triage[
        (triage.run.map(version_of) == "revised") & triage.signal.isin(SIG)
    ].copy()
    matched_summary = matched[matched.run.map(version_of) == "revised"]

    def read_csv(path):
        ctx.input_hashes[path.relative_to(root).as_posix()] = sha256(path)
        return pd.read_csv(path, encoding="utf-8")

    case_findings = findings[findings.case_id.notna()].copy()
    case_findings["version"] = case_findings.run.map(version_of)
    finding_counts = (
        case_findings[["check", "type", "run", "case_id", "family"]]
        .drop_duplicates()
        .groupby(["check", "type", "run"])
        .size()
        .unstack("run", fill_value=0)
    )
    finding_counts = finding_counts.reindex(
        columns=[runs[k] for k in runs if runs[k] in finding_counts.columns]
    )
    coverage = replays.groupby(["run", "policy", "status"]).size().unstack("status", fill_value=0)
    coverage["coverage"] = (coverage.get("replayed", 0) / coverage.sum(axis=1)).round(3)
    cost = []
    for (cohort, version), name in runs.items():
        p = root / "runs" / name / "v5_cost_per_1000.csv"
        if not p.is_file():
            raise IntegrityError(f"Required recorded cost report is missing: {p}")
        cost.append(read_csv(p).assign(cohort=cohort, version=version, run=name))
    if not cost:
        raise IntegrityError("Cost summary requires at least one recorded run")
    costs = pd.concat(cost, ignore_index=True)
    by_label = (
        paired.groupby(["cohort", "gold"])[
            ["initial_correct", "guarded", "old_final", "final_correct"]
        ]
        .mean()
        .mul(100)
        .round(1)
    )
    return {
        "flags_vs_missed_repairs": triage_summary,
        "flags_same_review_budget": matched_summary,
        "findings_by_check": finding_counts.reset_index(),
        "replay_coverage": coverage.reset_index(),
        "costs": costs,
        "accuracy_by_label": by_label.reset_index(),
    }
