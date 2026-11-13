"""Run one contract through the live clients and summarize the recorded results."""

import json
import sys
from pathlib import Path

from ..audit.rules import COMPONENT_NONFAILURE_STATUSES
from .config import case_contexts, paper_config
from .pipeline import run_cases


async def run_contract(
    contract: str | Path,
    hypothesis: str,
    output: str | Path,
    *,
    models_path: str | Path | None = None,
    version: str = "revised",
    resume: bool = False,
) -> dict:
    """Run both readers on one contract and return the recorded decisions and warnings."""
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
    return summarize_run(output, states, resume=resume)


async def run_dataset(
    dataset: str | Path,
    output: str | Path,
    *,
    models_path: str | Path | None = None,
    version: str = "revised",
    resume: bool = False,
    concurrency: int = 1,
) -> dict:
    """Run all contract–hypothesis pairs; reference labels stay in a sibling CSV."""
    from ..artifacts import require_directory, require_new_output
    from .dataset import load_dataset, save_dataset_labels
    from .providers import LiveClients

    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    output = (
        require_directory(output, label="Run directory") if resume else require_new_output(output)
    )
    config = paper_config(models_path)
    contexts, labels = load_dataset(dataset, config, output.name)
    async with LiveClients(config) as clients:
        labels_path = save_dataset_labels(output, labels, resume=resume)
        states = await run_cases(
            contexts,
            config,
            output,
            reader=clients.reader,
            jev=clients.jev,
            version=version,
            resume=resume,
            concurrency=concurrency,
        )
    return {
        **summarize_run(output, states, resume=resume),
        "labels": str(labels_path) if labels_path else None,
    }


def summarize_run(output: str | Path, states: list[dict], *, resume: bool = False) -> dict:
    """Report decisions, diagnostic failures, ranking fallbacks and recorded costs."""
    metadata = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (Path(output) / "v5_provenance/requests").glob("*.json")
    ]
    rows = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((Path(output) / "v5_inputs/source_rows").glob("*.json"))
    ]
    rankings = [
        {"case_id": r["case_id"], "family": r["family"], **r["initial_selection"]} for r in rows
    ]
    warnings = [
        {"code": "initial_ranking_failed", **r} for r in rankings if r["status"] == "rerank_failed"
    ]
    for warning in warnings:
        print(
            f"warning: {warning['case_id']} ({warning['family']}): Jev initial ranking failed; "
            "used the candidate pool in source order. See initial_ranking in the JSON result.",
            file=sys.stderr,
        )
    for state in states:
        for stage, component in sorted(state.get("components", {}).items()):
            if not isinstance(component, dict):
                continue
            if component.get("status") in COMPONENT_NONFAILURE_STATUSES:
                continue
            warning = {
                "code": "diagnostic_failure",
                "case_id": state["case_id"],
                "family": state["family"],
                "stage": stage,
                "status": component["status"],
                "request_key": component.get("request_key"),
            }
            warnings.append(warning)
            print(
                f"warning: {warning['case_id']} ({warning['family']}): "
                f"diagnostic {stage} failed ({warning['status']}); see warnings in the JSON result.",
                file=sys.stderr,
            )
    unpriced = sum(
        not m.get("provider_cost_reported", False)
        and (m["kind"] == "jev" or not m["usage"].get("confirmed", False))
        for m in metadata
    )
    return {
        "run": str(output),
        "executions": len(states),
        "results": [{"case_id": s["case_id"], "family": s["family"], **s["final"]} for s in states],
        "recorded_requests": len(metadata),
        "cost_usd": sum(m["usage"].get("cost_usd", 0) for m in metadata),
        "cost_basis": "provider_reported"
        if all(m.get("provider_cost_reported", False) for m in metadata)
        else "includes_unknown_usage"
        if unpriced
        else "includes_estimates_at_configured_prices",
        "unpriced_requests": unpriced,
        "initial_ranking": rankings,
        "warnings": warnings,
        "resumed": resume,
    }
