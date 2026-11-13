"""Ported from the frozen repair-audit-2.0.0 implementation; see docs/provenance.md."""

import collections
import json
import math
from typing import TYPE_CHECKING, Callable

from .rules import (
    COMPONENT_NONFAILURE_STATUSES,
    LABELS,
    RULES,
    VERSION,
    VERSIONS,
    byte_hash,
    declared_decode,
    dependency_keys,
    digest,
    is_unresolved,
    last_stage,
    mechanical,
    records_at,
)

if TYPE_CHECKING:
    from .frozen_run import FrozenRun

FindingSink = Callable[..., None]


def finding(run, s, check, kind, stage, code, records, explanation, remedy=None):
    ref = run.state_refs.get((s.get("case_id"), s.get("family")), {})
    row = {
        "run": run.name,
        "case_id": s.get("case_id"),
        "family": s.get("family"),
        "doc": s.get("original_document_id"),
        "version": s.get("version"),
        "check": check,
        "type": kind,
        "stage": stage,
        "code": code,
        "records": records,
        "explanation": explanation,
        "remedy": remedy,
        "trace": ref,
        "event_head": s.get("event_head"),
        "auditor_version": VERSION,
        "rules_hash": digest(RULES),
    }
    row["finding_id"] = digest(row)
    return row


def audit_case(run: "FrozenRun", s: dict) -> list[dict]:
    """Run independent checks in a stable order, without changing the trace."""
    out = []

    def add(check, kind, stage, code, data, msg, remedy=None):
        out.append(finding(run, s, check, kind, stage, code, data, msg, remedy))

    for check in CASE_CHECKS:
        check(run, s, add)
    return out


def audit_identity(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Verify the trace version, document, graph, hypothesis, units and implementation against the run identity."""
    kind = VERSIONS.get(s.get("version"))
    if kind is None:
        add(
            "input_integrity",
            "unverifiable",
            "input",
            "unknown_version",
            {"version": s.get("version")},
            "No acceptance-policy adapter for this version.",
        )
    ident = run.identity_inputs.get((s["case_id"], s["family"]))
    if not ident:
        add(
            "input_integrity",
            "unverifiable",
            "input",
            "missing_identity",
            {},
            "Case absent from frozen identity.",
        )
    else:
        for k in ("doc_hash", "graph_hash", "hypothesis"):
            if ident.get(k) != s.get(k):
                add(
                    "input_integrity",
                    "violation",
                    "input",
                    "identity_" + k,
                    {"field": k},
                    "Trace differs from frozen case identity.",
                )
        if ident.get("units_hash") and ident["units_hash"] != digest(run.document(s)["units"]):
            add(
                "input_integrity",
                "violation",
                "input",
                "units_hash",
                {},
                "Source units differ from frozen identity.",
            )
    if s.get("implementation_hash") != run.identity.get("implementation_hash"):
        add(
            "input_integrity",
            "violation",
            "input",
            "implementation_identity",
            {},
            "Trace implementation does not match run identity.",
        )


def audit_events(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Recompute the event chain and match package and component events to their recorded hashes."""
    comps = s.get("components", {})
    prev = None
    events = s.get("events", [])
    seen_components = set()
    for i, e in enumerate(events):
        if (
            e.get("sequence") != i
            or e.get("previous") != prev
            or digest({k: v for k, v in e.items() if k != "event_hash"}) != e.get("event_hash")
        ):
            add(
                "provenance",
                "violation",
                "events",
                "event_chain",
                {"sequence": i},
                "Broken event sequence, link or hash.",
            )
        prev = e.get("event_hash")
        p = e.get("payload", {})
        if e.get("stage") == "component_completed":
            seen_components.add(p.get("name"))
            if digest(comps.get(p.get("name"))) != p.get("outcome_hash"):
                add(
                    "provenance",
                    "violation",
                    "events",
                    "component_hash",
                    {"name": p.get("name"), "sequence": i},
                    "Component differs from its completion event.",
                )
        if (
            e.get("stage") == "package_created"
            and s.get("package_records", {}).get(p.get("name")) != p
        ):
            add(
                "provenance",
                "violation",
                "events",
                "package_event",
                {"name": p.get("name")},
                "Package differs from creation event.",
            )
    if not events or prev != s.get("event_head"):
        add(
            "provenance",
            "violation",
            "events",
            "event_head",
            {},
            "Missing or inconsistent event head.",
        )
    if s.get("done") and (not events or events[-1].get("payload") != s.get("final")):
        add(
            "provenance",
            "violation",
            "terminal",
            "terminal_event",
            {},
            "Final answer differs from terminal event.",
        )
    for name in comps:
        if name not in seen_components:
            add(
                "provenance",
                "unverifiable",
                "events",
                "component_without_event",
                {"name": name},
                "Component has no completion witness.",
            )


def audit_packages(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Check package hashes, source-unit membership and acquisition budgets."""
    packages = s.get("packages", {})
    units = run.units(s)
    cfg = run.config.get("cfg", {})
    for pkg, ids in packages.items():
        rec = s.get("package_records", {}).get(pkg, {})
        if (
            not isinstance(ids, list)
            or any(i not in units for i in ids)
            or len(ids) != len(set(ids))
        ):
            add(
                "provenance",
                "violation",
                pkg,
                "invalid_package_units",
                {"package": pkg},
                "Package contains unknown or duplicate units.",
            )
            continue
        text = run.passages(s, ids)
        actual = digest([s["doc_hash"], ids, text])
        tokens = math.ceil(len(text) / 4)
        if (
            rec.get("unit_ids") != ids
            or rec.get("package_hash") != actual
            or rec.get("active_proxy_tokens") != tokens
        ):
            add(
                "provenance",
                "violation",
                pkg,
                "package_hash",
                {"package": pkg, "computed_hash": actual},
                "Package content/hash/token receipt disagree.",
            )
        if tokens > cfg.get("active_cap", float("inf")):
            add(
                "provenance",
                "violation",
                pkg,
                "active_budget",
                {"tokens": tokens},
                "Active evidence budget exceeded.",
            )
    if s.get("acquisition_spent", 0) > cfg.get("acquisition_cap", float("inf")):
        add(
            "provenance",
            "violation",
            "terminal",
            "acquisition_budget",
            {"spent": s["acquisition_spent"]},
            "Cumulative acquisition budget exceeded.",
        )


def audit_sources(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Verify initial evidence and response bindings, parent traces and recorded ranking failures."""
    comps = s.get("components", {})
    source = s.get("source", {})
    source_row = run.sources.get(source.get("row_hash"), {})
    initial_selection = source_row.get("initial_selection") or {}
    if initial_selection.get("status") == "rerank_failed":
        add(
            "operational_health",
            "warning",
            "initial",
            "initial_ranking_failed",
            {"source_row_hash": source.get("row_hash"), "selection": initial_selection},
            "Jev initial ranking failed; the recorded candidate pool was packed in source order.",
            "Inspect the bound Jev response and provider configuration before a new run.",
        )
    if source.get("row_hash") not in run.sources:
        add(
            "provenance",
            "unverifiable",
            "input",
            "source_row",
            source,
            "Frozen source row unavailable or changed.",
        )
    parent = s.get("parent_run")
    if parent:
        b = run.bytes("v5_parent/v5_rows/" + parent.get("state_file", ""), False)
        if (
            b is None
            and parent.get("source_path")
            and run.resolve_external(parent["source_path"]).is_file()
        ):
            b = run.resolve_external(parent["source_path"]).read_bytes()
            run.inputs["external_parent:" + parent["state_file"]] = byte_hash(b)
        if b is None:
            add(
                "provenance",
                "unverifiable",
                "input",
                "parent_missing",
                parent,
                "Parent trace unavailable.",
            )
        elif byte_hash(b) != parent.get("state_sha256"):
            add(
                "provenance",
                "violation",
                "input",
                "parent_hash",
                parent,
                "Parent trace checksum differs.",
            )
    request_keys = (
        dependency_keys(source) | dependency_keys(s.get("A0", {})) | dependency_keys(comps)
    )
    for key in sorted(request_keys):
        response = run.response(key)
        if response["status"] != "verified":
            typ = "violation" if "mismatch" in response["status"] else "unverifiable"
            add(
                "provenance",
                typ,
                "requests",
                response["status"],
                {"request_key": key},
                "Exact raw response cannot be verified.",
            )


def audit_components(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Bind component outputs to cached responses and check each validator’s package and hypothesis."""
    comps = s.get("components", {})
    packages = s.get("packages", {})
    for name, c in comps.items():
        if not isinstance(c, dict):
            add(
                "answer_schema",
                "violation",
                name,
                "component_type",
                {},
                "Component is not an object.",
            )
            continue
        if c.get("status") not in COMPONENT_NONFAILURE_STATUSES:
            add(
                "operational_health",
                "warning",
                name,
                "diagnostic_failure",
                {"status": c.get("status"), "request_key": c.get("request_key")},
                "Failed or malformed diagnostic may remove information.",
            )
        rr = run.response(c.get("request_key")) if c.get("request_key") else None
        if rr and rr["status"] == "verified" and c.get("raw") is not None:
            try:
                parsed = json.loads(rr["response"].get("text") or "")
            except (ValueError, TypeError):
                parsed = None
            if c.get("raw") != parsed:
                add(
                    "provenance",
                    "violation",
                    name,
                    "raw_parse_binding",
                    {"request_key": c["request_key"]},
                    "Stored raw output differs from verified response text.",
                )
        if name.startswith(("PLAIN_", "VAL_")):
            pkg = name.split("_", 1)[1]
            fam = (
                s["family"]
                if name.startswith("PLAIN_")
                else next(
                    (
                        m["family"]
                        for m in run.config["harness"]["models"]["models"]
                        if m["family"] != s["family"]
                    ),
                    None,
                )
            )
            if not rr or rr["status"] != "verified":
                add(
                    "validation_applicability",
                    "unverifiable",
                    name,
                    "validator_response_missing",
                    {"name": name},
                    "Blind reading lacks verified response binding.",
                )
                continue
            req = rr["request"]
            users = [m["content"] for m in req.get("messages", []) if m.get("role") == "user"]
            try:
                payload = json.loads(users[0]) if len(users) == 1 else {}
            except (ValueError, TypeError):
                payload = {}
            model = next(
                (m for m in run.config["harness"]["models"]["models"] if m["family"] == fam), {}
            )
            expected = {
                "task": run.constants.get("PLAIN_TASK"),
                "hypothesis": s["hypothesis"],
                "passages": run.passages(s, packages.get(pkg, [])),
            }
            if expected["task"] is None:
                add(
                    "validation_applicability",
                    "unverifiable",
                    name,
                    "frozen_validator_task_missing",
                    {"request_key": c.get("request_key")},
                    "Frozen task text unavailable; package and hypothesis still checked.",
                )
                expected["task"] = payload.get("task")
            if (
                payload != expected
                or req.get("model") != model.get("model")
                or c.get("reader_family") != fam
            ):
                add(
                    "validation_applicability",
                    "violation",
                    name,
                    "validator_inputs",
                    {"request_key": c.get("request_key"), "package": pkg, "expected_family": fam},
                    "Validator request is not the frozen blind reading of this package and hypothesis.",
                )
            if c.get("status") == "ok":
                try:
                    answer = json.loads(rr["response"].get("text") or "")
                except (ValueError, TypeError):
                    answer = {}
                if answer.get("answer") != c.get("answer") or answer.get("citations") != c.get(
                    "citations"
                ):
                    add(
                        "validation_applicability",
                        "violation",
                        name,
                        "validator_response_value",
                        {"request_key": c.get("request_key")},
                        "Parsed validator label/citations differ from response.",
                    )


def audit_candidates(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Match candidate records to their readings and validator results."""
    comps = s.get("components", {})
    packages = s.get("packages", {})
    for stage in ("pregate", "main", "loop"):
        for r in records_at(s, stage):
            name, pkg = r.get("name"), r.get("package")
            cand = s.get("A0", {}) if name == "A0" else comps.get(name, {})
            vn = f"PLAIN_{pkg}" if name == f"VAL_{pkg}" else f"VAL_{pkg}"
            val = comps.get(vn, {})
            vv = mechanical(val, packages.get(pkg, []))
            blind = val.get("answer") if vv else None
            expected = {
                "name": vn,
                "valid": vv,
                "answer": blind,
                "request_key": val.get("request_key"),
                "reader_family": val.get("reader_family"),
            }
            embedded = r.get("validator") or {}
            mismatch = [k for k, v in expected.items() if embedded.get(k) != v]
            if mismatch:
                add(
                    "validation_applicability",
                    "violation",
                    stage,
                    "validator_record_binding",
                    {
                        "candidate_id": r.get("candidate_id"),
                        "candidate": name,
                        "fields": mismatch,
                        "expected": expected,
                    },
                    "Candidate embeds a validator inconsistent with its component.",
                )
            ph = s.get("package_records", {}).get(pkg, {}).get("package_hash")
            expected_id = digest([s["case_id"], s["family"], name, ph, cand.get("request_key")])
            valid = mechanical(cand, packages.get(pkg, []))
            objection = blind is not None and blind != cand.get("answer")
            if (
                r.get("candidate_id") != expected_id
                or r.get("package_hash") != ph
                or r.get("request_key") != cand.get("request_key")
                or r.get("answer") != cand.get("answer")
                or r.get("citations") != cand.get("citations", [])
                or r.get("valid") != valid
                or bool(r.get("support")) != (blind is not None and blind == cand.get("answer"))
                or bool(r.get("objection")) != objection
            ):
                add(
                    "validation_applicability",
                    "violation",
                    stage,
                    "candidate_record_binding",
                    {"candidate_id": r.get("candidate_id"), "candidate": name},
                    "Candidate identity, value, validity or acceptance flags disagree with source components.",
                )


def audit_reachability(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Report reachable and blocked labels, including different support for same-label candidates."""
    kind = VERSIONS.get(s.get("version"))
    packages = s.get("packages", {})
    for stage in ("pregate", "main", "loop"):
        recs = records_at(s, stage)
        if not recs:
            continue
        valid = [r for r in recs if r.get("valid") and r.get("answer") in LABELS]
        present = {r["answer"] for r in valid}
        acceptable = {
            r["answer"]
            for r in valid
            if kind == "first" or r.get("name") == "A0" or not r.get("objection")
        }
        fallback = {s["A0"]["answer"]} if mechanical(s.get("A0"), packages.get("E0", [])) else set()
        reachable = acceptable | fallback
        blocked = present - reachable
        data = {
            "present": sorted(present),
            "acceptable": sorted(acceptable),
            "reachable": sorted(reachable),
            "absent": sorted(set(LABELS) - present),
            "blocked": sorted(blocked),
            "candidate_ids": [r.get("candidate_id") for r in valid],
            "gate_open": bool(s.get("gate", {}).get("open")),
            "active_selection_stage": stage != "pregate",
        }
        add(
            "conclusion_reachability",
            "structural_limitation"
            if blocked and stage == last_stage(s) and stage != "pregate"
            else "report",
            stage,
            "blocked_conclusion" if blocked else "label_capabilities",
            data,
            "Recorded candidate labels under the declared acceptance rule; absent labels are not asserted to be correct.",
            "Inspect independent support or generate a new original-hypothesis candidate; changing a veto requires outcome evaluation."
            if blocked
            else None,
        )
        groups = collections.defaultdict(list)
        for r in valid:
            groups[(r.get("package_hash"), r["answer"])].append(r)
        if stage == last_stage(s):
            for (ph, label), rs in groups.items():
                sup = [r["name"] for r in rs if r.get("support")]
                obj = [r["name"] for r in rs if r.get("objection")]
                if sup and obj:
                    add(
                        "acceptance_asymmetry",
                        "policy_warning",
                        stage,
                        "same_label_different_support",
                        {"package_hash": ph, "label": label, "supported": sup, "objected": obj},
                        "Same label and package have different validator outcomes; rationales/citations may differ.",
                        "Inspect candidate-specific validation; do not transfer support automatically.",
                    )


def audit_adjudications(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Decode raw adjudications under the declared rule and compare the recorded decisions."""
    comps = s.get("components", {})
    packages = s.get("packages", {})
    units = run.units(s)
    kind = VERSIONS.get(s.get("version"))
    for stage in ("main", "loop"):
        adj = comps.get("ADJ_" + stage)
        if not adj:
            continue
        decoded = declared_decode(
            adj.get("raw"), adj.get("candidate_aliases"), records_at(s, stage), packages, units
        )
        same = decoded["decision"] == adj.get("decision") and (
            decoded["decision"] != "select" or decoded.get("name") == adj.get("name")
        )
        if not same:
            legacy = kind == "first"
            add(
                "action_rule_consistency",
                "policy_difference" if legacy else "violation",
                stage,
                "decoder_difference",
                {
                    "recorded_decision": adj.get("decision"),
                    "recorded_reason": adj.get("reason"),
                    "revised": decoded,
                    "request_key": adj.get("request_key"),
                    "raw": adj.get("raw"),
                    "comparison": "revised_contract",
                },
                "Recorded interpretation differs from the revised independent action contract.",
                "Reinterpret the stored raw response under the versioned decoder; replay downstream only if exact inputs are available.",
            )


def audit_completion(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Check final-answer validity, completion and unresolved-outcome reporting."""
    packages = s.get("packages", {})
    f = s.get("final")
    if not s.get("done"):
        add(
            "completion_integrity",
            "warning",
            "terminal",
            "incomplete_execution",
            {},
            "Execution remains incomplete; retained in audit denominators.",
        )
    elif not isinstance(f, dict):
        add(
            "completion_integrity",
            "violation",
            "terminal",
            "missing_final",
            {},
            "Completed trace has no final outcome.",
        )
    else:
        if f.get("status") == "ok" and not mechanical(f, packages.get(f.get("package", "E0"), [])):
            add(
                "completion_integrity",
                "violation",
                "terminal",
                "invalid_answer_reported_ok",
                {"final": f},
                "Final answer is null, unknown or improperly cited despite status=ok.",
            )
        if f.get("decision") == "select":
            name = f.get("name")
            rec = next((r for r in records_at(s, last_stage(s)) if r.get("name") == name), None)
            if not rec or not rec.get("valid") or rec.get("answer") != f.get("answer"):
                add(
                    "completion_integrity",
                    "violation",
                    "terminal",
                    "invalid_selected_candidate",
                    {"name": name},
                    "Selected final answer has no matching valid stage-local candidate.",
                )
        if (
            "unresolved" in f
            and not f["unresolved"]
            and is_unresolved({k: v for k, v in f.items() if k != "unresolved"})
        ):
            add(
                "completion_integrity",
                "violation",
                "terminal",
                "explicit_false_resolution",
                {"path": f.get("path")},
                "Explicit resolved flag contradicts terminal path/status.",
            )
        # Missing optional legacy flags are normalized by the same documented reporting semantics.
        add(
            "completion_integrity",
            "report",
            "terminal",
            "resolution_dimensions",
            {
                "execution_complete": True,
                "answer_valid": mechanical(f, packages.get(f.get("package", "E0"), [])),
                "repair_unresolved": is_unresolved(f),
                "explicit_unresolved_flag": f.get("unresolved"),
            },
            "Execution, answer validity, and repair resolution are separate dimensions.",
        )


def audit_routing(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Recompute gate decisions and check that every required stage ran."""
    c = s.get("components", {})
    ids = s.get("packages", {}).get("E0", [])
    a0 = s.get("A0", {})
    gate = s.get("gate", {})
    if s.get("done"):
        required = ["PLAIN_E0", "VAL_E0", "CIT_A0", "INFER_E0"]
        if gate.get("open"):
            required += ["STRUCT_E0"]
        missing = [k for k in required if k not in c]
        if missing:
            add(
                "completion_integrity",
                "violation",
                "stages",
                "required_stage_missing",
                {"missing": missing},
                "Completed trace omitted required recorded components.",
            )
    if VERSIONS.get(s.get("version")) == "revised":
        cit = c.get("CIT_A0") or {}
        partner = s.get("partner_answer")
        triggers = {
            "disagree": partner in LABELS
            and a0.get("answer") in LABELS
            and partner != a0["answer"],
            "reread_disagree": any(
                mechanical(c.get(k, {}), ids) and c[k]["answer"] != a0.get("answer")
                for k in ("PLAIN_E0", "VAL_E0")
            ),
            "invalid_initial": not mechanical(a0, ids),
            "citation_disagree": cit.get("status") == "ok"
            and cit.get("answer") != a0.get("answer"),
        }
        expected = any(triggers.values())
        if expected != bool(gate.get("open")):
            add(
                "routing",
                "violation",
                "gate",
                "gate_rule_mismatch",
                {"computed": triggers, "recorded": gate},
                "Recorded reading gate disagrees with its frozen version rule.",
            )
        eg = s.get("evidence_gate")
        residual = (c.get("FINDINGS") or {}).get("residual") or {}
        insufficient = [
            k
            for k in ("PLAIN_E0", "STRUCT_E0", "VAL_E0")
            if c.get(k, {}).get("insufficient") and mechanical(c.get(k, {}), ids)
        ]
        ranked = [
            (u, p)
            for u, p in residual.items()
            if u not in ("none", "_key") and isinstance(p, (int, float))
        ]
        top = max(ranked, key=lambda t: t[1], default=(None, None))
        above = top[1] is not None and top[1] > residual.get("none", 1.0)
        if eg is not None and bool(eg.get("open")) != (bool(insufficient) and above):
            add(
                "routing",
                "violation",
                "evidence_gate",
                "evidence_gate_rule_mismatch",
                {"recorded": eg, "insufficient": insufficient, "top": top},
                "Recorded evidence gate disagrees with its declared conjunctive rule.",
            )
        add(
            "routing",
            "report",
            "evidence_gate",
            "evidence_route",
            {
                "reading_gate_open": bool(gate.get("open")),
                "evidence_gate_reached": eg is not None,
                "evidence_gate": eg,
                "valid_insufficient_readings": insufficient,
                "ranked_residual_count": len(ranked),
                "residual_above_none": above,
                "structural_gaps": (c.get("FINDINGS") or {}).get("gaps", []),
                "closure_receipts": {
                    k: r.get("dynamic_closure") for k, r in s.get("package_records", {}).items()
                },
                "evidence_packages_created": sorted(s.get("packages", {})),
                "acquisition_spent": s.get("acquisition_spent", 0),
            },
            "Recorded evidence route and structural closure receipts; these do not establish annotated evidence completeness.",
        )


def audit_followup(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Check follow-up capability and whether its output reached adjudication."""
    request = s.get("loop_requested")
    outcome = s.get("loop_outcome")
    if not request and not outcome:
        return
    request = request or {}
    outcome = outcome or {}
    comps = s.get("components", {})
    branch = request.get("branch") or outcome.get("branch")
    before = records_at(s, "main")
    after = records_at(s, "loop") or before
    old = {r.get("candidate_id") for r in before}
    new = [r for r in after if r.get("candidate_id") not in old]
    labels_before = {r["answer"] for r in before if r.get("valid")}
    labels_after = {r["answer"] for r in after if r.get("valid")}
    adj = comps.get("ADJ_loop", {})
    response = run.response(adj.get("request_key"))
    payload = None
    if response["status"] == "verified":
        try:
            payload = json.loads(
                next(m["content"] for m in response["request"]["messages"] if m["role"] == "user")
            )
        except (ValueError, KeyError, StopIteration):
            pass
    history = (payload or {}).get("history", [])
    propagated = None
    if branch == "disputed_interpretation":
        focused = s.get("focused", {})
        ids = s.get("packages", {}).get(focused.get("package"), [])
        expected = [
            {
                "label": a.get("answer"),
                "citations": a.get("citations", []),
                "rationale": a.get("rationale", ""),
            }
            for a in focused.get("answers", [])
            if mechanical(a, ids)
        ]
        hs = [h for h in history if "focused_question" in h]
        propagated = (
            any(
                h.get("focused_question") == focused.get("question")
                and h.get("package") == focused.get("package")
                and h.get("blind_answers") == expected
                for h in hs
            )
            if payload is not None
            else None
        )
    elif s.get("loop_null_result"):
        propagated = (
            any(
                h.get("targeted_search_for") == s["loop_null_result"].get("proposition")
                and h.get("search") == s["loop_null_result"].get("search", {})
                for h in history
            )
            if payload is not None
            else None
        )
    elif "E2" in s.get("packages", {}):
        propagated = (
            (payload.get("packages", {}).get("E2") == run.passages(s, s["packages"]["E2"]))
            if payload is not None
            else None
        )
    data = {
        "branch": branch,
        "outcome": outcome,
        "blocking_proposition": request.get("question") or request.get("proposition"),
        "labels_before": sorted(labels_before),
        "labels_after": sorted(labels_after),
        "new_candidate_ids": [r.get("candidate_id") for r in new],
        "new_labels": sorted(labels_after - labels_before),
        "absent_before": sorted(set(LABELS) - labels_before),
        "evidence_changed": (
            "E2" in s.get("packages", {})
            and s["packages"]["E2"] != s["packages"].get(request.get("parent_package", "E0"))
        ),
        "propagated_to_adjudicator": propagated,
        "answer_changed": (s.get("final") or {}).get("answer") != s.get("A0", {}).get("answer"),
        "repair_unresolved": is_unresolved(s.get("final")),
        "budget_before": request.get("acquisition_spent_before"),
        "budget_after": s.get("acquisition_spent"),
        "stop_reason": s.get("loop", {}).get("stop_reason"),
    }
    add(
        "intervention_capability",
        "report",
        "loop",
        "loop_execution",
        data,
        "Loop capability, propagation and terminal action recorded separately; selection is not proof of resolution.",
    )
    if branch == "disputed_interpretation" and not new and set(LABELS) - labels_before:
        add(
            "intervention_capability",
            "structural_limitation",
            "loop",
            "fixed_candidate_menu",
            data,
            "Focused subquestion readings cannot introduce absent original-hypothesis labels into this candidate menu.",
            "Add an original-hypothesis reread conditioned on the focused finding, then validate that new candidate.",
        )
    if payload is not None and propagated is False:
        add(
            "intervention_capability",
            "violation",
            "loop",
            "loop_output_not_propagated",
            data,
            "Recorded loop output is missing or altered in the next adjudication request.",
            "Repair payload construction and replay only the changed exact request.",
        )
    if not outcome or (not adj and outcome.get("status") not in ("no_new_package",)):
        add(
            "intervention_capability",
            "unverifiable",
            "loop",
            "incomplete_loop",
            data,
            "Requested loop lacks its expected completion/decision witness.",
        )


def audit_terminal_acceptance(run: "FrozenRun", s: dict, add: FindingSink) -> None:
    """Check the chosen candidate as well as the final label against the declared rule.

    Early guarded rereading admits any valid candidate. The revised main and follow-up
    adjudications veto an objected-to candidate except A0. A valid A0 remains the
    fallback after deferral. Candidate-specific objections cannot be bypassed by a
    different candidate carrying the same label.
    """
    kind = VERSIONS.get(s.get("version"))
    final = s.get("final")
    if not kind or not s.get("done") or not isinstance(final, dict):
        return
    if final.get("status") != "ok":
        return
    stage = last_stage(s)
    valid = [r for r in records_at(s, stage) if r.get("valid") and r.get("answer") in LABELS]
    admitted = [
        r
        for r in valid
        if kind == "first" or stage == "pregate" or r.get("name") == "A0" or not r.get("objection")
    ]
    reachable = {r["answer"] for r in admitted}
    if mechanical(s.get("A0"), s.get("packages", {}).get("E0", [])):
        reachable.add(s["A0"]["answer"])
    selected = next((r for r in valid if r.get("name") == final.get("name")), None)
    reasons = []
    if final.get("answer") not in reachable:
        reasons.append("final_label_unreachable")
    if final.get("decision") == "select" and selected and selected not in admitted:
        reasons.append("selected_candidate_vetoed")
    if reasons:
        add(
            "acceptance_rule_consistency",
            "violation",
            stage,
            "terminal_acceptance_violation",
            {
                "reasons": reasons,
                "final": final,
                "selected_candidate": selected,
                "reachable": sorted(reachable),
                "version": s.get("version"),
            },
            "The terminal decision contradicts the acceptance rule declared by this trace.",
            "Restore the declared rule, or declare and audit a separate policy version before comparing outcomes.",
        )


# Ordered checks keep the historical finding stream stable.
CASE_CHECKS = (
    audit_identity,
    audit_events,
    audit_packages,
    audit_sources,
    audit_components,
    audit_candidates,
    audit_reachability,
    audit_adjudications,
    audit_completion,
    audit_terminal_acceptance,
    audit_routing,
    audit_followup,
)
