"""Two synthetic cases run through the audit layer, the replay engine and the labeled evaluation."""

from __future__ import annotations

import copy
import math
from pathlib import Path

from .artifacts import freeze_findings, read_json, sha256, write_json
from .audit import FrozenRun, audit_run, selftests
from .audit.rules import canonical, digest
from .evaluation import labeled_evaluation

TASK = "Synthetic offline fixture: classify the hypothesis using the passages."


def create_fixture(project: Path) -> Path:
    """Write two deliberately authored cases; these are not paper observations."""
    root = project / "runs/synthetic_demo"
    root.mkdir(parents=True, exist_ok=False)

    def save(relative, value):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, value)

    config = {
        "cfg": {"active_cap": 1400, "acquisition_cap": 600},
        "harness": {
            "protocol": {"passage_separator": "\n"},
            "models": {
                "models": [
                    {"family": "example_a", "model": "synthetic-reader"},
                    {"family": "example_b", "model": "synthetic-validator"},
                ]
            },
        },
    }
    save("v5_config_snapshot.json", config)
    # FrozenRun reads string constants from snapshots by AST, never executing
    # notebook cells. The demo's only snapshot is this literal fixture task.
    save(
        "v5_inputs/code/synthetic_constants.ipynb",
        {"cells": [{"cell_type": "code", "source": ["PLAIN_TASK = " + repr(TASK)]}]},
    )
    source = {
        "synthetic": True,
        "description": "Authored offline demonstration; no provider was called.",
    }
    save("v5_inputs/source_rows/synthetic.json", source)
    document = {
        "units": [
            {"unit_id": "u1", "source_order": 0, "text": "Orion sends weekly status reports."}
        ]
    }
    doc_hash = digest(document)
    save("v5_inputs/documents/" + doc_hash + ".json", document)
    passages = "[u1]" + document["units"][0]["text"] + "\n"
    package_hash = digest([doc_hash, ["u1"], passages])
    implementation = digest("synthetic-offline-demo-v1")
    states = []

    def response(request, answer):
        key = digest(request)
        raw = {
            "request_key": key,
            "request": request,
            "response": {"status": "ok", "text": canonical(answer)},
        }
        save("v5_provenance/raw/" + key + ".json", raw)
        save(
            "v5_provenance/requests/" + key + ".json",
            {
                "request_key": key,
                "raw_record": {"raw_sha256": sha256(root / "v5_provenance/raw" / (key + ".json"))},
            },
        )
        return key

    for blocked in (True, False):
        case_id = "demo:blocked" if blocked else "demo:closed"
        hypothesis = (
            "Orion retains the reports forever."
            if blocked
            else "Orion sends weekly status reports."
        )

        def reader(model, answer, task=TASK):
            value = {"answer": answer, "citations": [] if answer == "NotMentioned" else ["u1"]}
            request = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": canonical(
                            {"task": task, "hypothesis": hypothesis, "passages": passages}
                        ),
                    }
                ],
            }
            return {"status": "ok", **value, "request_key": response(request, value)}

        a0 = reader("synthetic-reader", "Entailment", "Synthetic initial reading")
        plain = reader("synthetic-reader", "NotMentioned" if blocked else "Entailment")
        plain["reader_family"] = "example_a"
        val = reader("synthetic-validator", "Entailment")
        val["reader_family"] = "example_b"
        components = {
            "PLAIN_E0": plain,
            "VAL_E0": val,
            "CIT_A0": {"status": "ok", "answer": "Entailment"},
            "INFER_E0": {"status": "ok"},
        }
        if blocked:
            components["STRUCT_E0"] = reader(
                "synthetic-reader", "NotMentioned", "Synthetic structured reading"
            )
        records = []
        for name, candidate in [("A0", a0)] + [
            (name, components[name])
            for name in ("PLAIN_E0", "VAL_E0", "STRUCT_E0")
            if name in components
        ]:
            vn = "PLAIN_E0" if name == "VAL_E0" else "VAL_E0"
            validator = components[vn]
            records.append(
                {
                    "name": name,
                    "package": "E0",
                    "package_hash": package_hash,
                    "candidate_id": digest(
                        [case_id, "example_a", name, package_hash, candidate["request_key"]]
                    ),
                    "request_key": candidate["request_key"],
                    "answer": candidate["answer"],
                    "citations": candidate["citations"],
                    "valid": True,
                    "support": candidate["answer"] == validator["answer"],
                    "objection": candidate["answer"] != validator["answer"],
                    "validator": {
                        "name": vn,
                        "valid": True,
                        "answer": validator["answer"],
                        "request_key": validator["request_key"],
                        "reader_family": validator["reader_family"],
                    },
                }
            )
        final = {
            **a0,
            "package": "E0",
            "name": "A0",
            "decision": "retain",
            "path": "gate_closed",
            "unresolved": False,
        }
        if blocked:
            raw = {
                key: ""
                for key in (
                    "candidate",
                    "deciding_unit",
                    "deciding_quote",
                    "defer_reason",
                    "missing_proposition",
                    "disputed_proposition",
                )
            }
            raw.update(decision="select", candidate="C1")
            aliases = {record["name"]: "C" + str(i) for i, record in enumerate(records)}
            request = {
                "model": "synthetic-adjudicator",
                "messages": [
                    {
                        "role": "user",
                        "content": canonical(
                            {"hypothesis": hypothesis, "candidates": records, "aliases": aliases}
                        ),
                    }
                ],
            }
            components["ADJ_main"] = {
                "status": "ok",
                "decision": "select",
                "name": "PLAIN_E0",
                "raw": raw,
                "candidate_aliases": aliases,
                "request_key": response(request, raw),
            }
            final.update(path="veto_blind_objection", unvetoed_selection={"name": "PLAIN_E0"})
        package_record = {
            "name": "E0",
            "unit_ids": ["u1"],
            "package_hash": package_hash,
            "active_proxy_tokens": math.ceil(len(passages) / 4),
        }
        state = {
            "synthetic": True,
            "case_id": case_id,
            "family": "example_a",
            "version": "0.4.1-reviewed",
            "doc_hash": doc_hash,
            "graph_hash": digest("synthetic-no-graph"),
            "hypothesis": hypothesis,
            "original_document_id": "synthetic-document",
            "implementation_hash": implementation,
            "source": {"row_hash": digest(source)},
            "A0": a0,
            "partner_answer": "Entailment",
            "components": components,
            "packages": {"E0": ["u1"]},
            "package_records": {"E0": package_record},
            "acquisition_spent": 0,
            "gate": {"open": blocked},
            "records_pregate": copy.deepcopy(records[:3]),
            "done": True,
            "final": final,
        }
        if blocked:
            state["records_main"] = records
        events = []
        for stage, payload in (
            [("package_created", package_record)]
            + [
                ("component_completed", {"name": name, "outcome_hash": digest(value)})
                for name, value in components.items()
            ]
            + [("terminal", final)]
        ):
            event = {
                "sequence": len(events),
                "previous": events[-1]["event_hash"] if events else None,
                "stage": stage,
                "payload": payload,
            }
            event["event_hash"] = digest(event)
            events.append(event)
        state.update(events=events, event_head=events[-1]["event_hash"])
        states.append(state)
        save("v5_rows/" + ("blocked" if blocked else "closed") + ".json", state)
    plan = [{"case_id": state["case_id"], "family": state["family"]} for state in states]
    identity = {
        "synthetic": True,
        "version": "0.4.1-reviewed",
        "implementation_hash": implementation,
        "inputs": [
            {
                **item,
                **{key: state[key] for key in ("doc_hash", "graph_hash", "hypothesis")},
                "units_hash": digest(document["units"]),
            }
            for item, state in zip(plan, states)
        ],
    }
    save("v5_plan.json", plan)
    save("v5_identity.json", identity)
    return root


def run_demo(destination: Path) -> dict:
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory must be new: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    project = destination / "inputs"
    root = create_fixture(project)
    run = FrozenRun(root, project_root=project)
    checks = selftests(run)
    result = audit_run(run)
    audit = freeze_findings([result], destination / "audit", {run.name: checks})
    # Reference answers are introduced only after the audit packet is frozen.
    labels = destination / "labels.csv"
    labels.write_text(
        "run,case_id,family,gold\nsynthetic_demo,demo:blocked,example_a,NotMentioned\nsynthetic_demo,demo:closed,example_a,Entailment\n",
        encoding="utf-8",
    )
    evaluated = labeled_evaluation(audit, labels, destination / "evaluation")
    blocked = [
        finding
        for finding in result["findings"]
        if finding["code"] == "blocked_conclusion" and finding["type"] == "structural_limitation"
    ]
    replays = [
        replay
        for replay in result["replays"]
        if replay["policy"] == "terminal_veto_off" and replay["case_id"] == "demo:blocked"
    ]
    replay_summary = {
        key: replays[0][key] for key in ("status", "original_answer", "answer", "changed")
    }
    replay_summary["verified_requests"] = len(replays[0]["dependencies"])
    summary = {
        "synthetic": True,
        "description": "Two authored cases, not paper results; no model calls.",
        "audit": str(audit),
        "evaluation": str(evaluated),
        "selftests_passed": checks["passed"],
        "blocked_conclusion_findings": len(blocked),
        "veto_off_replay": replay_summary,
        "repair_metrics": read_json(evaluated / "summary.json"),
    }
    write_json(destination / "demo_summary.json", summary)
    return summary
