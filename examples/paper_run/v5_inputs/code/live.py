"""Run one contract through the live clients and summarize the recorded results."""

import json
from pathlib import Path

from .config import case_contexts, paper_config
from .pipeline import run_cases


async def run_contract(
    contract, hypothesis, output, *, models_path=None, version="revised", resume=False
):
    from .providers import LiveClients

    path = Path(contract)
    config = paper_config(models_path)
    contexts = case_contexts(
        path.read_text(encoding="utf-8"), hypothesis, config, filename=path.name
    )
    async with LiveClients(config) as clients:
        states = await run_cases(
            contexts,
            config,
            output,
            reader=clients.reader,
            jev=clients.jev,
            version=version,
            resume=resume,
        )
    metadata = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (Path(output) / "v5_provenance/requests").glob("*.json")
    ]
    return {
        "run": str(output),
        "executions": len(states),
        "results": [{"case_id": s["case_id"], "family": s["family"], **s["final"]} for s in states],
        "recorded_requests": len(metadata),
        "cost_usd": sum(m["usage"].get("cost_usd", 0) for m in metadata),
        "cost_basis": "provider_reported"
        if all(m["usage"].get("confirmed", False) for m in metadata)
        else "includes_estimates_at_configured_prices",
        "resumed": resume,
    }
