"""Ported from the frozen repair-audit-2.0.0 implementation; see docs/provenance.md."""

import copy
import sys

from ..artifacts import write_csv as write_csv
from .checks import audit_case, audit_terminal_acceptance, finding
from .replay import replay_policy
from .rules import (
    BASELINE_CHECKS,
    LABELS,
    POLICIES,
    RULES,
    VERSION,
    all_records,
    declared_decode,
    dependency_keys,
    grounded,
    is_unresolved,
    mechanical,
    reject_labels,
)


def prefetch_responses(run, threads=16):
    """Read and verify every dependency response (and parent trace) with concurrent reads; the same verification, done once up front."""
    import concurrent.futures

    keys = set()
    for s in run.states:
        keys |= (
            dependency_keys(s.get("source", {}))
            | dependency_keys(s.get("A0", {}))
            | dependency_keys(s.get("components", {}))
        )
    parents = [s["parent_run"] for s in run.states if s.get("parent_run")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(run.response, sorted(keys)))
        list(
            ex.map(
                lambda p: run.bytes("v5_parent/v5_rows/" + p.get("state_file", ""), False)
                or (
                    run.resolve_external(p["source_path"]).read_bytes()
                    if p.get("source_path") and run.resolve_external(p["source_path"]).is_file()
                    else None
                ),
                parents,
            )
        )
    print(
        f"prefetched {len(keys)} responses and {len(parents)} parent traces with {threads} threads",
        file=sys.stderr,
    )


def audit_run(run):
    findings = []
    cases = []
    replays = []
    prefetch_responses(run)
    planned = {(r["case_id"], r["family"]) for r in run.plan}
    observed = {(s["case_id"], s["family"]) for s in run.states}
    for case_id, family in sorted(planned - observed):
        s = {"case_id": case_id, "family": family, "version": run.identity.get("version")}
        findings.append(
            finding(
                run,
                s,
                "plan_completion",
                "violation",
                "input",
                "missing_planned_case",
                {},
                "Planned bundle has no trace.",
            )
        )
    for s in run.states:
        fs = audit_case(run, s)
        findings.extend(fs)
        if (s["case_id"], s["family"]) not in planned:
            findings.append(
                finding(
                    run,
                    s,
                    "plan_completion",
                    "warning",
                    "input",
                    "unplanned_case",
                    {},
                    "Trace is absent from the frozen plan; reported explicitly.",
                )
            )
        for policy in POLICIES:
            replays.append(replay_policy(run, s, policy, fs))
        f = s.get("final") or {}
        recs = all_records(s)
        cases.append(
            {
                "run": run.name,
                "case_id": s["case_id"],
                "family": s["family"],
                "doc": s.get("original_document_id"),
                "done": bool(s.get("done")),
                "planned": (s["case_id"], s["family"]) in planned,
                "gate_open": bool(s.get("gate", {}).get("open")),
                "a0": s.get("A0", {}).get("answer"),
                "a0_valid": mechanical(s.get("A0"), s.get("packages", {}).get("E0", [])),
                "final_answer": f.get("answer"),
                "final_valid": mechanical(f, s.get("packages", {}).get(f.get("package", "E0"), [])),
                "repair_unresolved": is_unresolved(f),
                "path": f.get("path"),
                "candidate_labels": sorted(
                    {r["answer"] for r in recs if r.get("valid") and r.get("answer") in LABELS}
                ),
                "blocked_labels": sorted(
                    {
                        label
                        for x in fs
                        if x["code"] == "blocked_conclusion"
                        and x["type"] == "structural_limitation"
                        for label in x["records"]["blocked"]
                    }
                ),
                "finding_ids": [x["finding_id"] for x in fs if x["type"] != "report"],
                "baseline_flag": any(
                    x["check"] in BASELINE_CHECKS
                    and x["type"] in ("violation", "unverifiable", "warning")
                    for x in fs
                ),
                "source_trace": run.state_refs[(s["case_id"], s["family"])],
            }
        )
    # Hash mismatches discovered while resolving requests are included before outputs are frozen.
    for issue in run.file_issues:
        findings.append(
            finding(
                run,
                {"case_id": None, "family": None, "version": run.identity.get("version")},
                "input_integrity",
                "violation" if "mismatch" in issue["reason"] else "unverifiable",
                "input",
                issue["reason"],
                issue,
                "Frozen input integrity issue.",
            )
        )
    if run.file_issues:
        for r in replays:
            r.update(
                status="invalid_run_inputs"
                if any("mismatch" in i["reason"] for i in run.file_issues)
                else "missing_run_inputs",
                answer=None,
                answer_valid=None,
                changed=None,
                first_boundary={
                    "stage": "input",
                    "reason": "run-level frozen inputs failed verification or are missing",
                    "request_key": None,
                },
            )
    return {
        "run": run.name,
        "auditor_version": VERSION,
        "rules": RULES,
        "plan_count": len(planned),
        "observed_count": len(observed),
        "completed_count": sum(s.get("done", False) for s in run.states),
        "findings": findings,
        "cases": cases,
        "replays": replays,
        "input_hashes": dict(sorted(run.inputs.items())),
        "input_scope": "allowlisted trace/code/config/document/response artifacts; annotation reports excluded",
        "validation_scope": "retrospective development audit; no claim of physical filesystem isolation",
    }


def selftests(run=None):
    """Run clean controls and defect injections; report fixtures absent from this run."""
    checks, skipped = {}, {}

    def check(name, condition):
        checks[name] = bool(condition)

    _decoder_controls(check, checks)
    _acceptance_controls(check)
    if run:
        _trace_mutations(run, check, skipped)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError("Auditor tests failed: " + ", ".join(failed))
    return {"version": VERSION, "passed": len(checks), "checks": checks, "skipped": skipped}


def _decoder_controls(check, checks):
    """Exercise action decoding, quotation matching and annotation exclusion."""
    rec = {"name": "N", "answer": "NotMentioned", "valid": True, "package": "E0"}
    raw = {
        k: ""
        for k in (
            "candidate",
            "deciding_unit",
            "deciding_quote",
            "defer_reason",
            "missing_proposition",
            "disputed_proposition",
        )
    }
    raw.update(decision="select", candidate="C1")

    def dec(value):
        return declared_decode(
            value, {"N": "C1"}, [rec], {"E0": ["u1"]}, {"u1": {"text": "alpha and omega"}}
        )

    for action in (None, "bogus", "retain", "SELECT"):
        check(
            "reject_action_" + str(action),
            dec({**raw, "decision": action})["decision"] == "invalid",
        )
    check("neutral_selection", dec(raw)["decision"] == "select")
    check(
        "conflicting_selection",
        dec({**raw, "defer_reason": "missing_information"})["decision"] == "invalid",
    )
    check(
        "malformed_proposition_type",
        dec({**raw, "decision": "defer", "missing_proposition": []})["decision"] == "invalid",
    )
    check(
        "deferral_ignores_unused_selection",
        dec(
            {
                **raw,
                "decision": "defer",
                "defer_reason": "missing_information",
                "missing_proposition": "whether X",
            }
        )["decision"]
        == "defer",
    )
    check(
        "empty_deferral_rejected",
        dec({**raw, "decision": "defer", "defer_reason": "missing_information"})["decision"]
        == "invalid",
    )
    check("bracket_ellipsis", grounded("alpha [...] omega", "alpha and omega"))
    check("ligature", grounded("confidential", "conﬁdential"))
    check("empty_quote", not grounded("...", "alpha"))
    check("unordered_quote", not grounded("omega ... alpha", "alpha and omega"))
    check("invented_quote", not grounded("invented", "alpha"))
    check("malformed_quote_type", not grounded(["alpha"], "alpha"))
    check("invalid_initial_unresolved", is_unresolved({"status": "invalid", "decision": "retain"}))
    check(
        "legacy_invalid_path_unresolved",
        is_unresolved({"status": "ok", "path": "adjudication_invalid", "decision": "retain"}),
    )
    check(
        "valid_veto_resolved",
        not is_unresolved({"status": "ok", "path": "veto_blind_objection", "decision": "retain"}),
    )
    check(
        "nested_dependencies",
        dependency_keys({"x": {"residual": {"_key": "a"}}, "request_key": "b"}) == {"a", "b"},
    )
    try:
        reject_labels({"a": {"gold": "Entailment"}})
        checks["annotation_rejected"] = False
    except ValueError:
        checks["annotation_rejected"] = True


def _acceptance_controls(check):
    """Detect a veto bypass while accepting the first controller’s permitted override."""
    # This control needs no paper-shaped trace or provider response.
    control = {
        "version": "0.4.1-reviewed",
        "done": True,
        "A0": {"status": "ok", "answer": "Entailment", "citations": ["u1"]},
        "packages": {"E0": ["u1"]},
        "records_main": [
            {"name": "PLAIN_E0", "valid": True, "answer": "NotMentioned", "objection": True}
        ],
        "final": {"status": "ok", "decision": "retain", "name": "A0", "answer": "Entailment"},
    }

    def acceptance_codes(state):
        findings = []
        audit_terminal_acceptance(None, state, lambda *args: findings.append(args[3]))
        return findings

    check("acceptance_fallback_clean", not acceptance_codes(control))
    control["final"].update(decision="select", name="PLAIN_E0", answer="NotMentioned")
    check(
        "acceptance_bypass_detected", acceptance_codes(control) == ["terminal_acceptance_violation"]
    )
    control["records_loop"] = control["records_main"]
    check(
        "followup_acceptance_bypass_detected",
        acceptance_codes(control) == ["terminal_acceptance_violation"],
    )
    control["version"] = "0.2.0-reviewed"
    check("first_acceptance_override_clean", not acceptance_codes(control))


def _trace_mutations(run, check, skipped):
    """Inject record defects into eligible copies and check replay boundaries."""
    mutation_names = (
        "forged_validator_detected",
        "missing_validator_key_detected",
        "component_event_tamper_detected",
        "null_final_detected",
        "incomplete_retained",
        "false_resolution_detected",
        "missing_raw_blocks_replay",
    )

    def usable_state(state):
        components = state.get("components", {})
        return (
            isinstance(state.get("final"), dict)
            and isinstance(components.get("PLAIN_E0"), dict)
            and isinstance(components.get("VAL_E0"), dict)
            and components["VAL_E0"].get("status") == "ok"
            and bool(components["VAL_E0"].get("request_key"))
            and any(
                r.get("name") == "PLAIN_E0" and isinstance(r.get("validator"), dict)
                for r in state.get("records_main", [])
                if isinstance(r, dict)
            )
        )

    s = next((state for state in run.states if usable_state(state)), None)

    def codes(t):
        return {f["code"] for f in audit_case(run, t)}

    if s is None:
        skipped.update(
            {
                name: "No main-stage plain candidate with a bound validator and final record."
                for name in mutation_names
            }
        )
    else:
        x = copy.deepcopy(s)
        r = next(
            (
                r
                for r in x["records_main"]
                if r.get("name") == "PLAIN_E0" and isinstance(r.get("validator"), dict)
            ),
            None,
        )
        # usable_state guarantees this record; keep the lookup total as well.
        if r is not None:
            r["validator"]["request_key"] = "wrong"
            r["validator"]["answer"] = "invented"
            check("forged_validator_detected", "validator_record_binding" in codes(x))
        x = copy.deepcopy(s)
        x["components"]["VAL_E0"].pop("request_key", None)
        check("missing_validator_key_detected", "validator_response_missing" in codes(x))
        x = copy.deepcopy(s)
        x["components"]["PLAIN_E0"]["answer"] = "invented"
        check("component_event_tamper_detected", "component_hash" in codes(x))
        x = copy.deepcopy(s)
        x["final"].update(answer=None, status="ok")
        check("null_final_detected", "invalid_answer_reported_ok" in codes(x))
        x = copy.deepcopy(s)
        x["done"] = False
        check("incomplete_retained", "incomplete_execution" in codes(x))
        x = copy.deepcopy(s)
        x["final"].update(path="adjudication_invalid", unresolved=False)
        check("false_resolution_detected", "explicit_false_resolution" in codes(x))
        key = s["components"]["VAL_E0"]["request_key"]
        saved = run._cache.get(key)
        run._cache[key] = {"status": "missing_response", "request_key": key}
        try:
            check(
                "missing_raw_blocks_replay",
                replay_policy(run, s, "terminal_veto_off")["status"] == "missing_historical_data",
            )
        finally:
            if saved is None:
                run._cache.pop(key, None)
            else:
                run._cache[key] = saved
    gate = next((state for state in run.states if not state.get("gate", {}).get("open")), None)
    if gate is None:
        skipped["pregate_records_seen"] = "No gate-closed trace in this run."
    else:
        check("pregate_records_seen", len(all_records(gate)) >= 3)
    invalid_initial = next(
        (
            t
            for t in run.states
            if t.get("A0", {}).get("answer") not in LABELS and t.get("partner_answer") in LABELS
        ),
        None,
    )
    if invalid_initial is not None:
        replay = replay_policy(run, invalid_initial, "agreement_only_gate")
        check(
            "unknown_initial_is_not_label_disagreement",
            replay["status"] != "replayed"
            or replay["answer"] == invalid_initial["A0"].get("answer"),
        )
    else:
        skipped["unknown_initial_is_not_label_disagreement"] = "No invalid-initial-answer fixture."
    invalids = [s for s in run.states if s.get("final", {}).get("path") == "adjudication_invalid"]
    check(
        "missing_optional_flag_not_false_violation",
        all(
            not any(f["code"] == "explicit_false_resolution" for f in audit_case(run, s))
            for s in invalids
        ),
    )
    if run.identity.get("version") == "0.4.1-reviewed":
        for cid in ("test:606:nda-10", "test:289:nda-13"):
            real = next(
                (t for t in run.states if t["case_id"] == cid and t["family"] == "openai"), None
            )
            if real is not None:
                check("real_quote_" + cid, "decoder_difference" in codes(real))
            else:
                skipped["real_quote_" + cid] = "Historical quotation fixture absent from this run."
