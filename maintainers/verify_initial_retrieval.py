"""Check deterministic initial retrieval against the recorded source rows, offline."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ragharnessdebugger.artifacts import require_new_output, write_json
from ragharnessdebugger.audit import FrozenRun
from ragharnessdebugger.harness.core import render_initial, request_key
from ragharnessdebugger.harness.evidence import bounded_initial_pool, pack_initial_evidence
from ragharnessdebugger.harness.jev import JevSpec
from ragharnessdebugger.harness.runner import configuration, context
from ragharnessdebugger.paper.pins import pins


def compare_initial_row(ctx, config, spec, row):
    """Compare recorded ordered pools and packing; do not re-evaluate Jev's ranking."""
    selection = row.get("initial_selection") or {}
    if "candidate_ids" not in selection:
        return {"status": "unverifiable", "reason": "initial_candidate_pool_not_recorded"}
    pool, omitted = bounded_initial_pool(ctx, spec)
    computed = {"candidate_ids": [u.unit_id for u in pool], "context_omitted_ids": omitted}
    expected = {key: selection.get(key) for key in computed}
    if selection.get("status") in {"single_candidate", "rerank_failed"}:
        ranked = list(pool)
    elif selection.get("status") == "ok":
        scores = dict(selection.get("probabilities", []))
        if set(scores) != {u.unit_id for u in pool}:
            return {"status": "mismatch", "differing_fields": ["ranking_option_set"]}
        ranked = sorted(
            pool,
            key=lambda u: (u.unit_id != selection["choice"], -scores[u.unit_id], u.source_order),
        )
    else:
        return {"status": "unverifiable", "reason": "initial_ranking_not_recorded"}
    receipt = pack_initial_evidence(ctx, ranked, config)
    units = {u.unit_id: u for u in ctx.units}
    request = render_initial(
        ctx.hypothesis, [units[i] for i in receipt.final_unit_ids], config, ctx.family
    )
    computed.update(
        ranked_ids=[u.unit_id for u in ranked],
        unit_ids=list(receipt.final_unit_ids),
        initial_request_key=request_key(request),
    )
    expected.update(
        ranked_ids=selection.get("ranked_ids"),
        unit_ids=row["unit_ids"],
        initial_request_key=(row.get("draft") or {}).get("request_key"),
    )
    differing = [key for key in computed if computed[key] != expected[key]]
    return {"status": "mismatch" if differing else "match", "differing_fields": differing}


def verify_initial_run(run):
    config = configuration(run.config)
    spec = JevSpec(**run.identity["jev_spec"])
    rows = []
    for state in run.states:
        key = (state["case_id"], state["family"])
        row = run.sources[run.identity_inputs[key]["row_hash"]]
        rows.append(
            {
                "case_id": key[0],
                "family": key[1],
                **compare_initial_row(context(run, state), config, spec, row),
            }
        )
    counts = Counter(row["status"] for row in rows)
    return {
        "run": run.name,
        "executions": len(rows),
        "matches": counts["match"],
        "mismatches": counts["mismatch"],
        "unverifiable": counts["unverifiable"],
        "new_inference_calls": 0,
        "comparisons": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = require_new_output(args.output)
    output.mkdir(parents=True)
    runs = []
    for cohort in pins()["cohorts"].values():
        for version in ("first", "revised"):
            name = cohort[version]
            result = verify_initial_run(
                FrozenRun(args.data_root / "runs" / name, project_root=args.data_root)
            )
            write_json(output / (name + ".json"), result)
            runs.append({key: value for key, value in result.items() if key != "comparisons"})
    report = {
        "scope": "Ordered BM25/diversity/exploration pool, context bound, packing from recorded Jev scores, and initial-reader request identity; no new Jev or reader inference.",
        "runs": runs,
        "new_inference_calls": 0,
    }
    write_json(output / "initial_retrieval.json", report)
    print(json.dumps(report, indent=2))
    return 1 if any(r["mismatches"] for r in runs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
