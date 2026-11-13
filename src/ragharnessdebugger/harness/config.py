"""Build the paper configuration and paired contexts for a new contract."""

import json
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

from .core import (
    CaseContext,
    ConfigError,
    FreezeConfig,
    HarnessConfig,
    ProtocolConfig,
    build_graph,
    default_prompts_config,
    parse_models_config,
    segment_source,
    sha256_text,
)


def paper_config(models_path: str | Path | None = None) -> HarnessConfig:
    """Load the paper's reader settings and fixed prompts, seeds and evidence budgets."""
    resource = (
        Path(models_path)
        if models_path is not None
        else files("ragharnessdebugger").joinpath("resources/configs/models.json")
    )
    try:
        models = parse_models_config(json.loads(resource.read_text(encoding="utf-8")))
    except (TypeError, AttributeError, KeyError, ValueError) as exc:
        raise ConfigError(f"Invalid reader model configuration: {exc}") from exc
    if len(models.models) != 2:
        raise ConfigError("The harness requires exactly two reader models with distinct families")
    protocol = ProtocolConfig()
    return HarnessConfig(
        protocol,
        models,
        default_prompts_config(),
        FreezeConfig(
            protocol.protocol_version,
            protocol.tier,
            protocol.replay_a_enabled,
            protocol.budget_usd_total,
            protocol.forecast_fraction,
        ),
        root=".",
    ).validate()


def case_contexts(
    contract_text: str, hypothesis: str, config: HarnessConfig, *, filename: str = "contract.txt"
) -> list[CaseContext]:
    """Segment one UTF-8 contract and create a context for each configured reader."""
    if not isinstance(contract_text, str) or not contract_text.strip():
        raise ValueError("The contract has no text; supply a nonempty UTF-8 text file")
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ValueError("The hypothesis must contain text")
    config.validate()
    if len(config.models.models) != 2:
        raise ValueError("The harness requires exactly two reader models with distinct families")
    units = tuple(segment_source(contract_text, config))
    graph = build_graph(contract_text, units, config)
    document_id = graph.doc_hash[:16]
    context = CaseContext(
        "user",
        document_id,
        Path(filename).name,
        contract_text,
        "h-" + sha256_text(hypothesis)[:16],
        hypothesis,
        f"user:{document_id}:h-{sha256_text(hypothesis)[:16]}",
        graph.doc_hash,
        config.models.models[0].family,
        units,
        graph,
    )
    return [replace(context, family=model.family) for model in config.models.models]
