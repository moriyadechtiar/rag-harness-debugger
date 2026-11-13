"""Ported from the frozen repair-audit-2.0.0 implementation; see docs/provenance.md."""

from .rules import (
    LABELS,
    POLICIES,
    RULES,
    VERSIONS,
    declared_decode,
    dependency_keys,
    is_unresolved,
    last_stage,
    mechanical,
    records_at,
)


def replay_policy(run, s, policy, findings=()):
    """Execute supported deterministic transformations. Never reuse a response after changing its request."""
    if policy not in POLICIES:
        raise ValueError("Unsupported policy name")
    f = s.get("final") or {}
    a0 = s.get("A0", {})
    comps = s.get("components", {})
    generation = VERSIONS.get(s.get("version"))
    base = {
        "run": run.name,
        "case_id": s["case_id"],
        "family": s["family"],
        "doc": s.get("original_document_id"),
        "policy": policy,
        "scope": RULES["replay_scope"],
        "original_answer": f.get("answer"),
        "status": "replayed",
        "answer": f.get("answer"),
        "answer_valid": mechanical(f, s.get("packages", {}).get(f.get("package", "E0"), [])),
        "repair_unresolved": is_unresolved(f),
        "first_boundary": None,
        "dependencies": [],
        "changed": False,
    }

    def stop(status, stage, reason, request_key=None):
        base.update(
            status=status,
            answer=None,
            answer_valid=None,
            repair_unresolved=None,
            changed=None,
            first_boundary={"stage": stage, "reason": reason, "request_key": request_key},
        )
        return base

    if generation is None:
        return stop("unsupported_version", "input", "No version adapter")
    if not s.get("done"):
        return stop("incomplete_trace", "input", "Execution did not complete")
    fatal = [
        x
        for x in findings
        if x["check"]
        in (
            "input_integrity",
            "provenance",
            "validation_applicability",
            "acceptance_rule_consistency",
        )
        and x["type"] in ("violation", "unverifiable")
    ]
    if fatal:
        return stop("invalid_trace", "input", fatal[0]["code"])
    source = set(s.get("source", {}).get("request_keys", []))
    source.add(a0.get("request_key"))
    source.discard(None)
    needed = set(source)

    def retain():
        base.update(
            answer=a0.get("answer"),
            answer_valid=mechanical(a0, s["packages"]["E0"]),
            repair_unresolved=False,
        )

    def select(rec, veto):
        if veto and rec.get("name") != "A0" and rec.get("objection"):
            retain()
        else:
            base.update(
                answer=rec.get("answer"),
                answer_valid=bool(rec.get("valid")),
                repair_unresolved=False,
            )

    use_observed = True
    if policy == "agreement_only_gate":
        other = s.get("partner_answer")
        opens = other in LABELS and a0.get("answer") in LABELS and other != a0.get("answer")
        if not opens:
            retain()
            use_observed = False
        elif not s.get("gate", {}).get("open"):
            return stop(
                "new_inference_required",
                "gate",
                "Alternative gate opens an unexecuted branch; request construction is not implemented for that branch",
            )
    elif policy == "evidence_gate_off" and "E1" in s.get("packages", {}):
        return stop(
            "unsupported_counterfactual",
            "ADJ_main",
            "Removing E1 changes candidate aliases, history and adjudication input; an exact request builder is required",
        )
    elif policy == "terminal_veto_off":
        selected = f.get("unvetoed_selection")
        if f.get("path") == "veto_blind_objection" and not selected:
            return stop("missing_historical_data", "terminal", "Unvetoed selection not preserved")
        if selected:
            rec = next(
                (r for r in records_at(s, last_stage(s)) if r.get("name") == selected.get("name")),
                None,
            )
            if not rec:
                return stop(
                    "missing_historical_data", "terminal", "Vetoed candidate snapshot missing"
                )
            select(rec, False)
    elif policy == "terminal_veto_on" and f.get("decision") == "select":
        rec = next(
            (r for r in records_at(s, last_stage(s)) if r.get("name") == f.get("name")), None
        )
        if not rec:
            return stop(
                "missing_historical_data", "terminal", "Selected candidate snapshot missing"
            )
        select(rec, True)
    elif policy == "revised_decoder":
        for stage in ("main", "loop"):
            adj = comps.get("ADJ_" + stage)
            if not adj:
                continue
            dec = declared_decode(
                adj.get("raw"),
                adj.get("candidate_aliases"),
                records_at(s, stage),
                s["packages"],
                run.units(s),
            )
            if dec["decision"] == "defer":
                if adj.get("decision") != "defer":
                    return stop(
                        "new_inference_required",
                        "follow_up",
                        "Accepted deferral requires a new retrieval/focused-reading branch",
                        None,
                    )
                # Existing branch is reusable only for the unchanged deferral proposition.
                if stage == "main" and s.get("loop_requested"):
                    lr = s["loop_requested"]
                    prop = lr.get("question") or lr.get("proposition")
                    if (
                        lr.get("branch") != dec["reason"]
                        or str(prop or "").strip() != dec["proposition"]
                    ):
                        return stop(
                            "new_inference_required",
                            "follow_up",
                            "Deferral proposition or branch changed",
                        )
                    continue
                retain()
                base["repair_unresolved"] = True
                break
            if dec["decision"] == "invalid":
                retain()
                base["repair_unresolved"] = True
                break
            rec = next(r for r in records_at(s, stage) if r.get("name") == dec["name"])
            select(rec, generation == "revised")
            break
    if use_observed:
        # Conservative dependency set for the recorded branch. No claim of minimal calls/cost.
        needed.update(dependency_keys(comps))
    for key in sorted(needed):
        response = run.response(key)
        if response["status"] != "verified":
            return stop("missing_historical_data", "response", response["status"], key)
        base["dependencies"].append(
            {
                "request_key": key,
                "raw_sha256": response["raw_hash"],
                "response_status": response["response"].get("status"),
                "verification_scope": response.get("verification_scope"),
            }
        )
    base["changed"] = base["answer"] != base["original_answer"]
    return base
