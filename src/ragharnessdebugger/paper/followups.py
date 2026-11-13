"""Reference-free fixed-menu audit, followed by a separate gold evaluation.

Uses the packaged port of repair-audit-2.0.0.
No inference clients, model calls, or execution of frozen harness code.
"""

import ast
import hashlib
import json
from pathlib import Path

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
    write_jsonl,
)
from ..audit.checks import audit_followup
from ..audit.frozen_run import FrozenRun
from ..audit.rules import VERSION, all_records, canonical, mechanical, reject_labels

CONTRACT_PINS = {
    "adj_schema": "3f76d44c5b797a666ae916917411fedaf47805461b17a4352860585f01e8add3",
    "v5_focus": "00f45e2b01b40a12d7c56b006704b501455f0ff91e6a46774a22bcf80bfd3bcc",
    "v5_mechanical": "ea2aeb61f4df3ff79d39826b263ed5a41662dc1943263217d58dd51385d89ce5",
    "v5_record": "8f9034d6578feb7bdd89b033f4d7283381b603445f43ec525714cfd6d242fc1d",
    "v5_adj_payload": "dd869b163b2e5c551faab8f537256954a7e1c7bd8476f00bf3f96113e502790e",
    "v5_verify_adj": "0d6be3cf1518d084646bf9cd7981e144d663ff7bcb06242ce325ea5c1a20a638",
    "v5_adjudicate": "3d7f1a8fa1f8a6936d4b5c774ecafed15e54a8aca2df0d9203dd0910e390f1b6",
    "v5_focus_loop": "e11f278e8ed52bb4f43fd288003dca9362897edbbc275c108f25e5943ff26c39",
}


def historical_ast_dump(node):
    """Reproduce the frozen audit's dump format, which omits empty list fields.

    The supplied reviewed pins used an older format that included empty lists.
    Preserve that historical mismatch rather than silently upgrading its claims.
    """
    import copy

    node = copy.deepcopy(node)
    for child in ast.walk(node):
        child._fields = tuple(field for field in child._fields if getattr(child, field, None) != [])
    return ast.dump(node, include_attributes=False)


def function_pins(run):
    """Fingerprint definitions, never execute the frozen harness."""
    found = {}
    for p in sorted((run.root / "v5_inputs/code").glob("*.ipynb")):
        nb = json.loads(run.bytes(p.relative_to(run.root).as_posix()))
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            try:
                tree = ast.parse("".join(cell["source"]))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name in CONTRACT_PINS
                ):
                    h = hashlib.sha256(historical_ast_dump(node).encode()).hexdigest()
                    found.setdefault(node.name, set()).add(h)
    return {k: sorted(v) for k, v in found.items()}


def admissible(records):
    return sorted(
        (
            r["candidate_id"]
            for r in records
            if r.get("valid") and (r.get("name") == "A0" or not r.get("objection"))
        )
    )


def audit_followups(root, cohort, run_name, output, *, project_root=None):
    """This phase is forbidden from loading the labelled v5_rows.csv."""
    output = require_new_output(output)
    run = FrozenRun(root, name=run_name, project_root=project_root)
    if run.file_issues:
        details = "; ".join(
            f"{issue.get('path', 'input')}: {issue.get('reason', 'verification failed')}"
            for issue in run.file_issues
        )
        raise IntegrityError(
            f"Capability audit inputs failed verification for {run_name}: {details}"
        )
    if not all((s.get("done") for s in run.states)):
        incomplete = [(s.get("case_id"), s.get("family")) for s in run.states if not s.get("done")]
        raise IntegrityError(
            f"Capability audit requires completed executions; incomplete keys: {incomplete}"
        )
    pins = function_pins(run)
    reviewed_contract = all((pins.get(k) == [v] for k, v in CONTRACT_PINS.items()))
    rows = []
    all_findings = []
    for s in run.states:
        fs = []

        def add(check, typ, stage, code, data, *description):
            fs.append(
                dict(
                    cohort=cohort,
                    run=run_name,
                    case_id=s["case_id"],
                    family=s["family"],
                    check=check,
                    type=typ,
                    stage=stage,
                    code=code,
                    data=data,
                )
            )

        audit_followup(run, s, add)
        all_findings.extend(fs)
        report = next((f for f in fs if f["code"] == "loop_execution"), None)
        if report is None:
            continue
        d = report["data"]
        before = s.get("records_main", [])
        after = s.get("records_loop")
        focused = s.get("focused") or {}
        answers = focused.get("answers", [])
        focused_valid = sum(
            (mechanical(x, s["packages"].get(focused.get("package"), [])) for x in answers)
        )
        focus_keys = [x.get("request_key") for x in answers]
        receipts = [run.response(k)["status"] for k in focus_keys]
        fixed = any((f["code"] == "fixed_candidate_menu" for f in fs))
        row = dict(
            cohort=cohort,
            run=run_name,
            case_id=s["case_id"],
            family=s["family"],
            doc=s.get("original_document_id"),
            **d,
            fixed_menu_flag=fixed,
            contract_functions_match=reviewed_contract,
            capability_original_hypothesis_generation=False
            if reviewed_contract and d["branch"] == "disputed_interpretation"
            else None,
            capability_evidence_acquisition=False
            if reviewed_contract and d["branch"] == "disputed_interpretation"
            else None,
            capability_validation_change=False
            if reviewed_contract and d["branch"] == "disputed_interpretation"
            else None,
            capability_selection_context_change=True
            if reviewed_contract and d["branch"] == "disputed_interpretation"
            else None,
            initial_label=s["A0"].get("answer"),
            final_label=(s.get("final") or {}).get("answer"),
            final_path=(s.get("final") or {}).get("path"),
            main_candidate_ids=sorted((r["candidate_id"] for r in before)),
            loop_candidate_ids=None
            if after is None
            else sorted((r["candidate_id"] for r in after)),
            complete_records_unchanged=None
            if after is None
            else canonical(before) == canonical(after),
            admissible_candidates_unchanged=None
            if after is None
            else admissible(before) == admissible(after),
            before_admissible_labels=sorted(
                {r["answer"] for r in before if r["candidate_id"] in admissible(before)}
            ),
            focused_answers=len(answers),
            mechanically_valid_focused_answers=focused_valid,
            both_focused_answers_valid=len(answers) == 2 and focused_valid == 2
            if answers
            else None,
            focused_response_receipts=receipts,
            focused_responses_verified=len(receipts) == 2
            and all((x == "verified" for x in receipts))
            if answers
            else None,
            adjudicator_response_verified=run.response(
                (s["components"].get("ADJ_loop") or {}).get("request_key")
            )["status"]
            == "verified",
            valid_labels_any_stage=sorted({r["answer"] for r in all_records(s) if r.get("valid")}),
            trace=run.state_refs[s["case_id"], s["family"]],
        )
        reject_labels(row)
        rows.append(row)
    if not len(rows) == len({(r["case_id"], r["family"]) for r in rows}):
        raise IntegrityError("Duplicate case/family keys in label-free follow-up records")
    output.mkdir(parents=True, exist_ok=False)
    p = output / "label_free_followups.jsonl"
    write_jsonl(p, rows)
    write_json(output / "loop_audit_findings.json", all_findings)
    manifest = {
        "cohort": cohort,
        "run": run_name,
        "completed_executions": len(run.states),
        "followups": len(rows),
        "label_free_sha256": sha256(p),
        "auditor_version": VERSION,
        "contract_functions_match": reviewed_contract,
        "contract_function_pins": pins,
        "reviewed_function_pins": CONTRACT_PINS,
        "input_hashes": run.inputs,
        "scope": "Focused-branch contract instance only. No general capability-requirement matcher; no inference.",
    }
    manifest["files"] = {
        name: sha256(output / name)
        for name in ("label_free_followups.jsonl", "loop_audit_findings.json")
    }
    write_json(output / "label_free_manifest.json", manifest)
    return manifest


def evaluate_followups(root, frozen_output, output):
    """Gold is read only here, after the immutable label-free artifact is checked."""
    output = require_new_output(output)
    frozen_output = Path(frozen_output)
    verify_manifest(frozen_output / "label_free_manifest.json")
    manifest = read_json(frozen_output / "label_free_manifest.json")
    p = frozen_output / "label_free_followups.jsonl"
    if not sha256(p) == manifest["label_free_sha256"]:
        raise IntegrityError(f"Label-free follow-up checksum differs from label_free_sha256: {p}")
    frozen = read_jsonl(p)
    gold_path = Path(root) / "v5_rows.csv"
    gold_rows = read_csv(
        gold_path, required=("case_id", "family", "gold", "a0", "h"), label="Capability labels CSV"
    )
    gold = {(r["case_id"], r["family"]): r for r in gold_rows}
    if len(gold) != len(gold_rows):
        raise IntegrityError(f"Duplicate case/family keys in capability labels: {gold_path}")
    if len(gold_rows) != manifest["completed_executions"]:
        raise IntegrityError(
            f"Capability label count mismatch: expected {manifest['completed_executions']}, got {len(gold_rows)} in {gold_path}"
        )
    missing = {(row["case_id"], row["family"]) for row in frozen} - set(gold)
    if missing:
        raise IntegrityError(f"Capability labels missing follow-up keys: {sorted(missing)}")
    evaluated = []
    for r in frozen:
        g = gold[r["case_id"], r["family"]]
        label = g["gold"]
        if label not in ("Entailment", "Contradiction", "NotMentioned"):
            raise IntegrityError(
                f"Invalid capability gold label {label!r} for {r['case_id']}/{r['family']} in {gold_path}"
            )
        if not ((r["initial_label"] or "") == g["a0"] and (r["final_label"] or "") == g["h"]):
            raise IntegrityError(
                f"Initial/final labels disagree between frozen trace and label CSV for {r['case_id']}/{r['family']}"
            )
        wrong = r["initial_label"] != label
        repaired = wrong and r["final_label"] == label
        absent = label not in r["labels_before"]
        available = label in r["valid_labels_any_stage"]
        evaluated.append(
            {
                **r,
                "gold": label,
                "initial_error": wrong,
                "final_error": r["final_label"] != label,
                "gold_absent_before": absent,
                "repaired": repaired,
                "regressed": not wrong and r["final_label"] != label,
                "missed_available_repair": wrong and available and (not repaired),
                "gold_incompatibility_instance": wrong
                and absent
                and r["fixed_menu_flag"]
                and r["contract_functions_match"]
                and (r["complete_records_unchanged"] is True),
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "followup_labelled_outcomes.csv", evaluated, nested_json="spaced")
    summary = []

    def metric(scope, name, subset, predicate):
        n = len(subset)
        k = sum((bool(predicate(r)) for r in subset))
        summary.append(
            dict(
                cohort=manifest["cohort"],
                scope=scope,
                metric=name,
                numerator=k,
                denominator=n,
                percent=100 * k / n if n else None,
            )
        )

    for scope, rs in [
        ("All Follow-Ups", evaluated),
        ("Focused Follow-Ups", [r for r in evaluated if r["branch"] == "disputed_interpretation"]),
        ("Retrieval Follow-Ups", [r for r in evaluated if r["branch"] == "missing_information"]),
    ]:
        for name, pred in [
            ("Fixed Menu Flag", lambda r: r["fixed_menu_flag"]),
            ("Output Propagated", lambda r: r["propagated_to_adjudicator"] is True),
            ("New Original-Hypothesis Candidates", lambda r: bool(r["new_candidate_ids"])),
            ("New Original-Hypothesis Labels", lambda r: bool(r["new_labels"])),
            ("Evidence Changed", lambda r: r["evidence_changed"]),
            ("Initial Error", lambda r: r["initial_error"]),
            ("Final Label Changed", lambda r: r["answer_changed"]),
            ("Final Error", lambda r: r["final_error"]),
            ("Unresolved", lambda r: r["repair_unresolved"]),
            ("Missed Available Repair", lambda r: r["missed_available_repair"]),
        ]:
            metric(scope, name, rs, pred)
        wrong = [r for r in rs if r["initial_error"]]
        metric(scope, "Gold Absent Among Initial Errors", wrong, lambda r: r["gold_absent_before"])
        metric(scope, "Repaired Among Initial Errors", wrong, lambda r: r["repaired"])
    write_csv(output / "summary.csv", summary, nested_json="spaced")
    write_json(
        output / "evaluation_manifest.json",
        {
            "gold_path": str(gold_path),
            "gold_sha256": sha256(gold_path),
            "frozen_label_free_sha256": sha256(p),
            "output_sha256": sha256(output / "followup_labelled_outcomes.csv"),
            "files": {
                name: sha256(output / name)
                for name in ("followup_labelled_outcomes.csv", "summary.csv")
            },
            "label_free_manifest_sha256": sha256(frozen_output / "label_free_manifest.json"),
        },
    )
    verify_manifest(frozen_output / "label_free_manifest.json")
    verify_manifest(output / "evaluation_manifest.json")
    if not sha256(p) == manifest["label_free_sha256"]:
        raise IntegrityError("Evaluation altered detection")
    return (evaluated, summary)
