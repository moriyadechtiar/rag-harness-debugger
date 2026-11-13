"""Verified inputs and paired executions for the paper's tables."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import pandas as pd

from ..artifacts import IntegrityError, read_json, read_jsonl, sha256, verify_files
from .pins import pins, verify_data


def reference_pins():
    return json.loads(
        files("ragharnessdebugger")
        .joinpath("resources/paper_reference.json")
        .read_text(encoding="utf-8")
    )


def verify_reference(root):
    result = verify_data(root)
    result["reference_files"] = verify_files(root, reference_pins()["files"])
    return result


def initial_request_keys(state):
    keys = set((state.get("source") or {}).get("request_keys") or [])
    for key in (
        (state.get("A0") or {}).get("request_key"),
        ((state.get("A0") or {}).get("draft") or {}).get("request_key"),
    ):
        if key:
            keys.add(key)
    return keys


def verify_pairing(states):
    notes = {
        "source_row_hash_differs": 0,
        "request_keys_verified": 0,
        "request_keys_unavailable": 0,
    }
    for cohort in pins()["cohorts"]:
        new, old = states[(cohort, "revised")], states[(cohort, "old")]
        if set(new) != set(old):
            raise IntegrityError(f"Version execution keys differ: {cohort}")
        for key in new:
            a, b = new[key], old[key]
            same = (
                a["A0"].get("answer") == b["A0"].get("answer")
                and sorted(a["A0"].get("citations") or []) == sorted(b["A0"].get("citations") or [])
                and a["packages"]["E0"] == b["packages"]["E0"]
            )
            if not same:
                raise IntegrityError(
                    f"Initial answer, citations or evidence differ: {cohort}, {key}"
                )
            ka, kb = initial_request_keys(a), initial_request_keys(b)
            if ka and kb:
                if not ka & kb:
                    raise IntegrityError(f"Initial request keys differ: {cohort}, {key}")
                notes["request_keys_verified"] += 1
            else:
                notes["request_keys_unavailable"] += 1
            ra, rb = (
                (a.get("source") or {}).get("row_hash"),
                (b.get("source") or {}).get("row_hash"),
            )
            notes["source_row_hash_differs"] += bool(ra and rb and ra != rb)
    return {
        "checked": [
            "pairing",
            "initial answer",
            "initial citations",
            "E0 package",
            "initial-answer request key where recorded",
        ],
        **notes,
        "note": "source row_hash covers each harness version's derived record, whose format differs between versions; it is reported and is not used as an identity test",
    }


@dataclass
class ReportInputs:
    root: Path
    runs: dict
    states: dict
    cases: pd.DataFrame
    triage: pd.DataFrame
    matched: pd.DataFrame
    replay_outcomes: pd.DataFrame
    findings: pd.DataFrame
    replays: pd.DataFrame
    input_identity: dict
    input_hashes: dict


def load_inputs(root, evaluations):
    """Load newly evaluated tables; verify each trace against its frozen audit."""
    root = Path(root)
    cohorts = pins()["cohorts"]
    runs = {
        (c, v): pin["revised" if v == "revised" else "first"]
        for v in ("revised", "old")
        for c, pin in cohorts.items()
    }
    hashes, states, findings, replays = {}, {}, [], []
    for cohort, pin in cohorts.items():
        audit = root / pin["audit"]
        for name in (
            "cases.jsonl",
            "findings.jsonl",
            "replays.jsonl",
            "manifest.json",
            "inputs.json",
        ):
            hashes[(audit / name).relative_to(root).as_posix()] = sha256(audit / name)
        findings.extend({**row, "cohort": cohort} for row in read_jsonl(audit / "findings.jsonl"))
        replays.extend({**row, "cohort": cohort} for row in read_jsonl(audit / "replays.jsonl"))
        audit_inputs = {row["run"]: row["input_hashes"] for row in read_json(audit / "inputs.json")}
        for version in ("old", "revised"):
            name = runs[(cohort, version)]
            states[(cohort, version)] = {}
            for path in sorted((root / "runs" / name / "v5_rows").glob("*.json")):
                h = sha256(path)
                if audit_inputs[name]["v5_rows/" + path.name] != h:
                    raise IntegrityError(f"Trace changed: {path}")
                hashes[path.relative_to(root).as_posix()] = h
                state = read_json(path)
                if not state.get("done"):
                    raise IntegrityError(f"Incomplete paper execution: {path}")
                key = (state["case_id"], state["family"])
                if key in states[(cohort, version)]:
                    raise IntegrityError(f"Duplicate trace: {name}, {key}")
                states[(cohort, version)][key] = state

    def table(name):
        return pd.concat(
            [
                pd.read_csv(Path(evaluations[c]) / name, encoding="utf-8").assign(cohort=c)
                for c in cohorts
            ],
            ignore_index=True,
        )

    cases = table("case_outcomes.csv")
    for column in (
        "initial_correct",
        "final_correct",
        "correct_candidate_available",
        "gold_label_blocked",
        "repair_unresolved",
        "gate_open",
    ):
        values = cases[column].astype(str).str.lower()
        if not values.isin(["true", "false"]).all():
            raise IntegrityError(f"Invalid boolean outcome: {column}")
        cases[column] = values.eq("true")
    version_of = {name: version for (_, version), name in runs.items()}
    cases["version"] = cases.run.map(version_of)
    for key, name in runs.items():
        rows = cases[cases.run == name]
        keys = set(zip(rows.case_id, rows.family))
        if len(keys) != len(rows) or keys != set(states[key]):
            raise IntegrityError(f"Evaluation and trace keys differ: {name}")
    return ReportInputs(
        root,
        runs,
        states,
        cases,
        table("triage_metrics.csv"),
        table("matched_budget.csv"),
        table("replay_outcomes.csv"),
        pd.DataFrame(findings),
        pd.DataFrame(replays),
        verify_pairing(states),
        hashes,
    )
