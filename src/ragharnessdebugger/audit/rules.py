"""Ported from the frozen repair-audit-2.0.0 implementation; see docs/provenance.md."""

import ast
import datetime
import hashlib
import json
import re
import unicodedata
from pathlib import Path

VERSION = "repair-audit-2.0.0"

LABELS = ("Entailment", "Contradiction", "NotMentioned")

VERSIONS = {"0.2.0-reviewed": "first", "0.4.1-reviewed": "revised"}

# Shared by the auditor and live summary so intentional no-op outcomes stay quiet.
COMPONENT_NONFAILURE_STATUSES = (
    "ok",
    "not_applicable",
    "keep",
    "edited",
    "no_options",
    "no_feasible_edit",
    "evidence_gate_closed",
    "retrieved",
    "nothing_found",
    "nothing_feasible",
    None,
)

RULES = {
    "quote_contract": "ordered fragments; whitespace, smart quote and NFKC normalization; bracketed ellipses allowed",
    "decoder_comparison": "revised action-specific contract; differences from a legacy decoder are policy differences, not historical violations",
    "acceptance": "final: valid A0 or valid candidate without a blind objection; early: any valid candidate",
    "support_transfer": "no transfer between candidates, even with the same label and package",
    "label_boundary": "no annotation fields accepted by the audit; separate subsequent gold evaluation",
    "replay_scope": "terminal veto changes, narrower agreement gate, unchanged evidence branch, and revised decoding on recorded requests",
}

UNRESOLVED = {
    "adjudication_invalid",
    "no_valid_candidate",
    "loop_no_new_package",
    "loop_deferred_again",
    "defer_missing_information",
    "defer_disputed_interpretation",
}

BASELINE_CHECKS = {
    "input_integrity",
    "provenance",
    "completion_integrity",
    "answer_schema",
    "plan_completion",
}

POLICIES = (
    "terminal_veto_off",
    "terminal_veto_on",
    "agreement_only_gate",
    "evidence_gate_off",
    "revised_decoder",
)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode("utf-8")).hexdigest()


def byte_hash(b):
    return hashlib.sha256(b).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def reject_labels(x, path="input"):
    if isinstance(x, dict):
        for k, v in x.items():
            if k.lower() in {"gold", "gold_label", "gold_answer", "reference_answer", "gold_spans"}:
                raise ValueError(f"Annotation field forbidden: {path}.{k}")
            reject_labels(v, path + "." + k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            reject_labels(v, f"{path}[{i}]")


def normalized(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).translate(
        str.maketrans({"“": '"', "”": '"', "’": "'"})
    )
    return re.sub(r"\s+", " ", text).strip().lower()


def grounded(quote, text):
    if not isinstance(quote, str) or not isinstance(text, str):
        return False
    fragments = [s.strip(' .,;:"') for s in re.split(r"\[\s*\.{3}\s*\]|\.{3}", normalized(quote))]
    fragments = [s for s in fragments if s]
    if not fragments:
        return False
    target, pos = normalized(text), 0
    for fragment in fragments:
        at = target.find(fragment, pos)
        if at < 0:
            return False
        pos = at + len(fragment)
    return True


def mechanical(c, ids):
    if not isinstance(c, dict):
        return False
    cites = c.get("citations", [])
    return (
        c.get("status") == "ok"
        and c.get("answer") in LABELS
        and isinstance(cites, list)
        and all(isinstance(i, str) and i in ids for i in cites)
        and not c.get("invalid_citations")
        and (c["answer"] == "NotMentioned" or bool(cites))
    )


def is_unresolved(f):
    return (
        not isinstance(f, dict)
        or f.get("status", "ok") != "ok"
        or bool(f.get("unresolved"))
        or f.get("decision") == "defer"
        or f.get("path") in UNRESOLVED
        or str(f.get("path", "")).endswith("_no_loop")
    )


def records_at(s, stage):
    return s.get("records_" + stage, [])


def all_records(s):
    return list(
        {
            r.get("candidate_id") or (r.get("name"), r.get("package"), r.get("request_key")): r
            for stage in ("pregate", "main", "loop")
            for r in records_at(s, stage)
        }.values()
    )


def last_stage(s):
    return "loop" if s.get("records_loop") else "main" if s.get("records_main") else "pregate"


def dependency_keys(x):
    """Include nested Jev rankings/receipts as well as top-level reader components."""
    found = set()
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("request_key", "_key") and isinstance(v, str) and v:
                found.add(v)
            elif k in ("request_keys", "execution_request_keys") and isinstance(v, list):
                found.update(k for k in v if isinstance(k, str))
            if isinstance(v, (dict, list)):
                found.update(dependency_keys(v))
    elif isinstance(x, list):
        for v in x:
            found.update(dependency_keys(v))
    return found


def declared_decode(raw, aliases, records, packages, units):
    """Independent revised contract, never production-decoder output as its oracle."""
    fields = {
        "decision",
        "candidate",
        "deciding_unit",
        "deciding_quote",
        "defer_reason",
        "missing_proposition",
        "disputed_proposition",
    }

    def result(decision, reason, **kw):
        return {"decision": decision, "reason": reason, **kw}

    if (
        not isinstance(raw, dict)
        or set(raw) != fields
        or any(not isinstance(raw[k], str) for k in fields)
    ):
        return result("invalid", "schema")
    if raw["decision"] not in ("select", "defer"):
        return result("invalid", "unknown_action")
    if raw["decision"] == "defer":
        field = {
            "missing_information": "missing_proposition",
            "disputed_interpretation": "disputed_proposition",
        }.get(raw["defer_reason"])
        if not field or not raw[field].strip():
            return result("invalid", "missing_deferral_proposition")
        return result("defer", raw["defer_reason"], proposition=raw[field].strip())
    if raw["defer_reason"] or raw["missing_proposition"]:
        return result("invalid", "conflicting_select_fields")
    if not isinstance(aliases, dict) or len(set(aliases.values())) != len(aliases):
        return result("invalid", "ambiguous_aliases")
    name = next((name for name, alias in aliases.items() if alias == raw["candidate"]), None)
    r = next((r for r in records if r.get("name") == name), None)
    if not r or not r.get("valid") or r.get("answer") not in LABELS:
        return result("invalid", "unknown_or_invalid_candidate")
    uid, q = raw["deciding_unit"], raw["deciding_quote"]
    if r["answer"] == "NotMentioned" and not uid and not q:
        return result("select", "neutral_without_quote", name=name, answer=r["answer"])
    if (
        uid not in packages.get(r.get("package"), [])
        or uid not in units
        or not grounded(q, units[uid]["text"])
    ):
        return result("invalid", "quote_not_grounded_in_candidate_package")
    return result("select", "ordered_normalized_fragments", name=name, answer=r["answer"])


def frozen_constants(notebook):
    """Read string constants only; do not execute the frozen notebook or import its gold loader."""
    constants = {}

    def value(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return constants[n.id]
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return value(n.left) + value(n.right)
        raise ValueError("not a constant expression")

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign):
                try:
                    v = value(node.value)
                except (ValueError, KeyError, TypeError):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name) and isinstance(v, str):
                        constants[target.id] = v
    return constants
