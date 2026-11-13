"""Run initial retrieval and repair on supplied source-only case contexts."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TypeVar, cast

from ..artifacts import require_directory, require_new_output
from ..audit.rules import byte_hash, reject_labels
from .clients import RecordingRequests
from .core import (
    AdapterResponse,
    CaseContext,
    HarnessConfig,
    ModelRequest,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    graph_hash,
    hash_json,
    request_affecting_hashes,
    sha256_text,
    validate_graph,
    validate_source_partition,
)
from .evidence import other_reader_family, retrieve_and_read
from .first import FirstHarness
from .jev import JevRequest
from .revised import RevisedHarness
from .runtime import source_hashes

Item = TypeVar("Item")
Result = TypeVar("Result")


async def run_cases(
    contexts: Iterable[CaseContext],
    config: HarnessConfig,
    output: str | Path,
    *,
    reader: Callable[[ModelRequest], Awaitable[AdapterResponse]],
    jev: Callable[[JevRequest], Awaitable[AdapterResponse]],
    version: str = "revised",
    resume: bool = False,
    concurrency: int = 1,
) -> list[dict]:
    """Execute both readers from source through final repair and persist auditable inputs.

    Completed identical requests are reused on resume. The declaration must match the
    source contexts, full configuration and implementation. Unknown pending calls stay
    blocked until explicitly reconciled. Use one writer per run directory.
    """
    if version not in {"first", "revised"}:
        raise ValueError("version must be first or revised")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    output = (
        require_directory(output, label="Run directory") if resume else require_new_output(output)
    )
    contexts = list(contexts)
    if not contexts:
        raise ValueError("At least one paired case is required")
    config.validate()
    families = [m.family for m in config.models.models]
    if len(families) != 2:
        raise ValueError(
            "The harness needs two reader models; configured families: " + ", ".join(families)
        )
    by_key = {(c.case_id, c.family): c for c in contexts}
    if len(by_key) != len(contexts):
        raise ValueError("Duplicate case/family")
    for ctx in contexts:
        if not ctx.literal_text.strip():
            raise ValueError("The contract has no text")
        if ctx.family not in families:
            raise ValueError(f"Unconfigured reader family: {ctx.family}")
        reject_labels(ctx.to_dict())
        validate_source_partition(ctx.literal_text, ctx.units)
        validate_graph(ctx.graph, ctx.units, ctx.literal_text)
        if ctx.doc_hash != ctx.graph.doc_hash or ctx.doc_hash != sha256_text(ctx.literal_text):
            raise ValueError("Context and graph document identities differ")
        partner = by_key.get((ctx.case_id, other_reader_family(ctx, config)))
        if partner is None:
            raise ValueError(
                f"The harness needs both reader contexts ({', '.join(families)}) for {ctx.case_id}"
            )
        if (ctx.hypothesis, ctx.literal_text, ctx.units, ctx.graph) != (
            partner.hypothesis,
            partner.literal_text,
            partner.units,
            partner.graph,
        ):
            raise ValueError(f"Readers have different inputs for {ctx.case_id}")
    cls = FirstHarness if version == "first" else RevisedHarness
    engine = cls(source_run="initial")
    hashes = source_hashes()
    plan = [
        {"case_id": c.case_id, "family": c.family, "input_status": "available"} for c in contexts
    ]
    snapshot = {"cfg": asdict(engine.cfg), "harness": asdict(config)}
    declaration = {
        "version": version,
        "implementation_sha256": hashes,
        "request_settings": request_affecting_hashes(config),
        "contexts_hash": hash_json([c.to_dict() for c in contexts]),
        "configuration_hash": hash_json(snapshot),
        "plan": plan,
    }
    if resume:
        saved = json.loads((output / "declaration.json").read_text(encoding="utf-8"))
        if saved != declaration:
            raise ValueError(
                "Resume declaration mismatch: use the same contract, hypothesis, configuration and code"
            )
    else:
        output.mkdir(parents=True)
    with run_lock(output):
        if resume:
            for name, expected in hashes.items():
                if byte_hash((output / "v5_inputs/code" / name).read_bytes()) != expected:
                    raise ValueError(
                        "Saved implementation differs from the run declaration: " + name
                    )
            if json.loads(
                (output / "v5_config_snapshot.json").read_text(encoding="utf-8")
            ) != json.loads(canonical_json(snapshot)):
                raise ValueError("Saved configuration differs from the run declaration")
            if json.loads((output / "v5_plan.json").read_text(encoding="utf-8")) != plan:
                raise ValueError("Saved plan differs from the run declaration")
        else:
            atomic_write_json(output / "declaration.json", declaration)
            for name in hashes:
                atomic_write_bytes(
                    output / "v5_inputs/code" / name, (Path(__file__).parent / name).read_bytes()
                )
            atomic_write_json(output / "v5_plan.json", plan)
            atomic_write_json(output / "v5_config_snapshot.json", snapshot)
        limits = {}
        for model in config.models.models:
            key = (model.provider, model.model)
            limits[key] = min(limits.get(key, model.max_concurrency), model.max_concurrency)
        requests = RecordingRequests(output, engine, reader=reader, jev=jev, model_limits=limits)
        return await _execute(
            contexts, config, output, engine, requests, hashes, plan, version, concurrency
        )


@contextmanager
def run_lock(output):
    lock = output / ".writer.lock"
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError:
        raise ValueError(
            "The run has an active or interrupted writer; see docs/harness.md#resume"
        ) from None
    try:
        with handle:
            handle.write(
                "One writer per run; remove only after confirming the previous process stopped.\n"
            )
        yield
    finally:
        lock.unlink(missing_ok=True)


async def bounded_map(
    function: Callable[[Item], Awaitable[Result]], items: Sequence[Item], concurrency: int
) -> list[Result]:
    """Preserve input order; on error, finish in-flight calls and stop scheduling work."""
    iterator = iter(enumerate(items))
    results: list[Result | None] = [None] * len(items)
    errors = []

    async def worker():
        while not errors:
            entry = next(iterator, None)
            if entry is None:
                return
            index, item = entry
            try:
                results[index] = await function(item)
            except Exception as exc:
                # Collect worker failures so in-flight work can finish before re-raising.
                errors.append(exc)

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(items)))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    if errors:
        raise errors[0]
    return cast(list[Result], results)


async def _execute(contexts, config, output, engine, requests, hashes, plan, version, concurrency):
    identity = {
        "version": "0.2.0-reviewed" if version == "first" else "0.4.1-reviewed",
        "implementation_hash": engine.code_hash(),
        "dependency_sha256": hashes,
        "harness_module": version + ".py",
        "cfg": asdict(engine.cfg),
        "jev_spec": asdict(engine.spec),
        "source_run": "initial",
        "threshold": engine.edit_threshold,
        "edit_rule": engine.edit_rule,
        "residual_options": engine.residual_options,
        "max_edits": engine.max_edits,
        "jev_advisory": engine.jev_advisory,
        "request_settings": request_affecting_hashes(config),
        "plan": plan,
        "inputs": [],
    }
    atomic_write_json(output / "v5_identity.json", identity)
    rows = {}

    async def initial(ctx):
        document = {
            "document": {
                k: getattr(ctx, k)
                for k in ("split", "original_document_id", "filename", "literal_text", "doc_hash")
            },
            "units": [u.to_dict() for u in ctx.units],
            "graph": ctx.graph.to_dict(),
        }
        atomic_write_json(output / "v5_inputs/documents" / (ctx.doc_hash + ".json"), document)
        draft, receipt, keys, selection = await retrieve_and_read(
            ctx, config, engine.spec, requests
        )
        row = {
            "case_id": ctx.case_id,
            "family": ctx.family,
            "doc_hash": ctx.doc_hash,
            "answer": draft.answer,
            "status": draft.status,
            "draft": draft.to_dict(),
            "unit_ids": list(receipt.final_unit_ids),
            "request_keys": keys,
            "initial_selection": selection,
            "initial_receipt": receipt.to_dict(),
        }
        rows[(ctx.case_id, ctx.family)] = row
        row_hash = hash_json(row)
        atomic_write_json(output / "v5_inputs/source_rows" / (row_hash + ".json"), row)
        return {
            "case_id": ctx.case_id,
            "family": ctx.family,
            "doc_hash": ctx.doc_hash,
            "graph_hash": graph_hash(ctx.graph),
            "hypothesis": ctx.hypothesis,
            "hypothesis_id": ctx.hypothesis_id,
            "split": ctx.split,
            "original_document_id": ctx.original_document_id,
            "filename": ctx.filename,
            "row_hash": row_hash,
            "units_hash": hash_json(document["units"]),
        }

    identity["inputs"] = await bounded_map(initial, contexts, concurrency)
    atomic_write_json(output / "v5_identity.json", identity)

    async def repair(ctx):
        partner = rows[(ctx.case_id, other_reader_family(ctx, config))]["answer"]
        return await engine.run_repair(
            ctx, rows[(ctx.case_id, ctx.family)], partner, config, requests, output
        )

    return await bounded_map(repair, contexts, concurrency)
