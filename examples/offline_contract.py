"""A new-contract run with stand-in responses: no keys, no calls, no semantic evaluation.

python examples/offline_contract.py examples/contract.txt "The recipient may retain an archival copy." outputs/offline-contract
ragharnessdebugger audit outputs/offline-contract --project-root outputs --output outputs/audits
"""

import asyncio
import json
import re
import sys
from pathlib import Path

from ragharnessdebugger.harness.config import case_contexts, paper_config
from ragharnessdebugger.harness.core import AdapterResponse, UsageRecord, canonical_json
from ragharnessdebugger.harness.pipeline import run_cases


def smallest_answer(schema, passage_ids):
    """Stand-in only: the smallest value the request's JSON schema accepts."""
    kind = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if kind == "object":
        return {k: smallest_answer(v, passage_ids) for k, v in schema["properties"].items()}
    if kind == "array":
        return passage_ids[:1] if schema.get("items", {}).get("pattern") else []
    if kind == "string":
        return passage_ids[0] if schema.get("pattern") and passage_ids else ""
    return False if kind == "boolean" else 0


async def reader(request):
    """Stand-in reader. Replace with one chat-completions call per request."""
    passage_ids = re.findall(r"\bu[0-9]{4,}\b", request.messages[-1].content)
    text = canonical_json(smallest_answer(request.schema(), passage_ids))
    return AdapterResponse(
        "ok", text, text, None, UsageRecord(), request.model, request.model, 0.0, "stand-in"
    )


async def jev(request):
    """Stand-in Jev. Replace with one POST of request.wire_body() to request.endpoint."""
    choice = "none" if "none" in request.option_keys else request.option_keys[0]
    answer = {
        "choice": choice,
        "probabilities": {key: float(key == choice) for key in request.option_keys},
    }
    raw = canonical_json({"answers": {request.question_id: answer}})
    return AdapterResponse(
        "ok", raw, choice, None, UsageRecord(), request.model, request.model, 0.0, "stand-in"
    )


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            'Usage: python examples/offline_contract.py CONTRACT.txt "HYPOTHESIS" OUTPUT'
        )
    contract, hypothesis, output = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    config = paper_config()
    contexts = case_contexts(
        contract.read_text(encoding="utf-8"), hypothesis, config, filename=contract.name
    )
    states = asyncio.run(run_cases(contexts, config, output, reader=reader, jev=jev))
    print(
        json.dumps(
            {
                "run": output,
                "stand_in_responses": True,
                "executions": len(states),
                "results": [{"family": s["family"], **s["final"]} for s in states],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
