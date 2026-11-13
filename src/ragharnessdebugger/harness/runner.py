"""Run the reference controllers from frozen, label-free starting inputs."""

import asyncio
from collections import Counter
from pathlib import Path

from ..artifacts import require_new_output
from ..audit import FrozenRun
from ..audit.rules import byte_hash, digest, reject_labels
from .core import (
    CaseContext,
    ConfigError,
    ContractGraph,
    HarnessConfig,
    SourceUnit,
    atomic_write_bytes,
    atomic_write_json,
    graph_hash,
    parse_freeze_config,
    parse_models_config,
    parse_prompts_config,
    parse_protocol_config,
)
from .first import FirstHarness
from .revised import RevisedHarness
from .runtime import source_hashes
from .transport import CacheBoundary, FrozenRequests


def configuration(snapshot):
    """Validate the external configuration boundary before constructing a run."""
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("harness"), dict):
        raise ConfigError("v5_config_snapshot.json: harness must be a configuration object")
    h = snapshot["harness"]
    parsed = {}
    for section, parser in (
        ("protocol", parse_protocol_config),
        ("models", parse_models_config),
        ("prompts", parse_prompts_config),
        ("freeze", parse_freeze_config),
    ):
        if not isinstance(h.get(section), dict):
            raise ConfigError(f"v5_config_snapshot.json: harness.{section} must be an object")
        try:
            parsed[section] = parser(h[section])
        except (TypeError, AttributeError, KeyError, ValueError) as exc:
            raise ConfigError(f"v5_config_snapshot.json: invalid harness.{section}: {exc}") from exc
    if not isinstance(h.get("root"), str):
        raise ConfigError("v5_config_snapshot.json: harness.root must be a string")
    return HarnessConfig(**parsed, root=h["root"]).validate()


def context(run, state):
    """Reconstruct only source text, graph, units and hypothesis; never load annotations."""
    doc = run.document(state)
    item = run.identity_inputs[(state["case_id"], state["family"])]
    d = doc["document"]
    ctx = CaseContext(
        item.get("split", d["split"]),
        item.get("original_document_id", d["original_document_id"]),
        item.get("filename", d["filename"]),
        d["literal_text"],
        item.get("hypothesis_id", state["case_id"].rsplit(":", 1)[-1]),
        item["hypothesis"],
        state["case_id"],
        d["doc_hash"],
        state["family"],
        tuple(SourceUnit.from_dict(u) for u in doc["units"]),
        ContractGraph.from_dict(doc["graph"]),
    )
    if byte_hash(ctx.literal_text.encode("utf-8")) != ctx.doc_hash:
        raise ValueError(f"Document hash mismatch: {ctx.case_id}")
    if graph_hash(ctx.graph) != item["graph_hash"] or digest(doc["units"]) != item["units_hash"]:
        raise ValueError(f"Graph or units mismatch: {ctx.case_id}")
    return ctx


# These are transport/provenance fields. All computation fields, including input hashes,
# components, candidates, evidence packages and terminal decisions, remain in the comparison.
EXECUTION_METADATA = {
    "implementation_hash",
    "created_utc",
    "completed_utc",
    "last_segment_seconds",
    "component_timing",
    "events",
    "event_head",
}


def decision_state(state):
    return {k: v for k, v in state.items() if k not in EXECUTION_METADATA}


def snapshot_dependencies(run, output, states):
    """Keep initial-answer receipts and parent traces available to the next audit."""
    keys = set()
    for state in states:
        keys.update(state.get("source", {}).get("request_keys", []))
        key = state.get("A0", {}).get("request_key")
        if key:
            keys.add(key)
        parent = state.get("parent_run")
        if parent:
            relative = "v5_parent/v5_rows/" + parent["state_file"]
            data = run.bytes(relative, False)
            if data is None and parent.get("source_path"):
                path = run.resolve_external(parent["source_path"])
                if path.is_file():
                    data = path.read_bytes()
            if data is not None:
                if byte_hash(data) != parent["state_sha256"]:
                    raise ValueError("Parent trace hash mismatch: " + parent["state_file"])
                atomic_write_bytes(output / relative, data)
    upstream = {}
    for key in sorted(keys):
        record = run.response(key)
        if record["status"] != "verified":
            # Missing historical provenance remains missing; do not synthesize a receipt.
            continue
        raw_hash = atomic_write_json(
            output / "v5_provenance/upstream_raw" / (key + ".json"),
            {"request_key": key, "request": record["request"], "response": record["response"]},
        )
        upstream[key] = {
            "request_key": key,
            "raw_record": {"sha256": raw_hash},
            "source_raw_hash": record["raw_hash"],
            "source_verification_scope": record["verification_scope"],
        }
        payload = run.load("v5_provenance/payloads/" + key + ".json", False)
        if payload is not None:
            atomic_write_json(output / "v5_provenance/payloads" / (key + ".json"), payload)
    atomic_write_json(output / "v5_provenance/upstream_requests.json", upstream)


async def execute_frozen(run, output, states):
    """Recompute control flow and requests; use final source states only for comparison."""
    version = run.identity["version"]
    if version not in {"0.2.0-reviewed", "0.4.1-reviewed"}:
        raise ValueError(f"Unsupported reference harness version: {version}")
    cls = FirstHarness if version == "0.2.0-reviewed" else RevisedHarness
    parents = {(s["case_id"], s["family"]): s["parent_run"] for s in states if s.get("parent_run")}
    engine = cls.from_identity(run.identity, parents=parents)
    config = configuration(run.config)
    requests = FrozenRequests(run, output, engine)
    comparisons = []
    for old in states:
        ctx = context(run, old)
        identity = run.identity_inputs[(ctx.case_id, ctx.family)]
        row = run.sources.get(identity["row_hash"])
        if row is None:
            raise ValueError(f"Source row missing for {ctx.case_id} / {ctx.family}")
        reject_labels(row)
        atomic_write_json(output / "v5_inputs/source_rows" / (identity["row_hash"] + ".json"), row)
        atomic_write_json(
            output / "v5_inputs/documents" / (ctx.doc_hash + ".json"), run.document(old)
        )
        result = {"case_id": ctx.case_id, "family": ctx.family}
        try:
            new = await engine.run_repair(ctx, row, old["partner_answer"], config, requests, output)
        except CacheBoundary as exc:
            result.update(status="cache_boundary", request_key=exc.request_key, reason=exc.reason)
        else:
            expected, actual = decision_state(old), decision_state(new)
            differing = sorted(
                k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)
            )
            result.update(
                status="match" if expected == actual else "mismatch",
                differing_fields=differing,
                expected_hash=digest(expected),
                actual_hash=digest(actual),
            )
        comparisons.append(result)
    counts = Counter(r["status"] for r in comparisons)
    return {
        "source_run": run.name,
        "version": version,
        "start": "frozen E0 and A0 (initial retrieval is not re-executed)",
        "executions": len(states),
        "matches": counts["match"],
        "mismatches": counts["mismatch"],
        "cache_boundaries": counts["cache_boundary"],
        "verified_request_uses": requests.calls,
        "unique_requests": len(requests.used),
        "new_inference_calls": 0,
        "implementation_sha256": source_hashes(),
        "comparison_exclusions": sorted(EXECUTION_METADATA),
        "comparisons": comparisons,
    }


def run_frozen(path, project_root, output, *, limit=None, case_id=None, family=None):
    """Create a fresh offline execution; existing output directories are never overwritten."""
    output = require_new_output(output)
    # Validate before FrozenRun inspects any trace fields or creates an output.
    from ..artifacts import read_json, require_directory

    source = require_directory(path, label="Run directory")
    configuration(read_json(source / "v5_config_snapshot.json"))
    run = FrozenRun(path, project_root=project_root)
    if run.file_issues:
        raise ValueError(f"Frozen input integrity failed: {run.file_issues[:3]}")
    states = [
        s
        for s in run.states
        if (case_id is None or s["case_id"] == case_id)
        and (family is None or s["family"] == family)
    ]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        states = states[:limit]
    if not states:
        raise ValueError("No executions match the requested case/family")
    # Reject invalid configuration before creating a destination or copying data.
    configuration(run.config)
    if run.identity["version"] not in {"0.2.0-reviewed", "0.4.1-reviewed"}:
        raise ValueError("Unsupported reference harness version: " + run.identity["version"])
    output.mkdir(parents=True)
    selected = {(s["case_id"], s["family"]) for s in states}
    hashes = source_hashes()
    # Freeze the actual Python implementation, not the notebooks it was ported from.
    for name in hashes:
        atomic_write_bytes(
            output / "v5_inputs/code" / name, (Path(__file__).parent / name).read_bytes()
        )
    retained = {
        key: run.identity[key]
        for key in (
            "version",
            "cfg",
            "jev_spec",
            "source_run",
            "threshold",
            "edit_rule",
            "max_edits",
            "residual_options",
            "jev_advisory",
            "request_settings",
            "task_hash",
            "decoder_version",
            "mode",
            "families",
        )
        if key in run.identity
    }
    identity = {
        **retained,
        "implementation_hash": digest(hashes),
        "dependency_sha256": hashes,
        "inputs": [x for x in run.identity["inputs"] if (x["case_id"], x["family"]) in selected],
        "plan": [x for x in run.plan if (x["case_id"], x["family"]) in selected],
        "port_source_identity_sha256": digest(run.identity),
        "harness_module": "first.py"
        if run.identity["version"] == "0.2.0-reviewed"
        else "revised.py",
    }
    atomic_write_json(
        output / "declaration.json",
        {
            "mode": "verified_cache_only",
            "source_run": run.name,
            "source_identity_sha256": digest(run.identity),
            "implementation_sha256": hashes,
            "plan": identity["plan"],
            "request_settings": identity["request_settings"],
        },
    )
    atomic_write_json(output / "v5_config_snapshot.json", run.config)
    atomic_write_json(output / "v5_identity.json", identity)
    atomic_write_json(output / "v5_plan.json", identity["plan"])
    snapshot_dependencies(run, output, states)
    result = asyncio.run(execute_frozen(run, output, states))
    if run.file_issues:
        raise ValueError(f"Frozen input integrity failed: {run.file_issues[:3]}")
    atomic_write_json(output / "execution_comparison.json", result)
    return {k: v for k, v in result.items() if k not in {"comparisons", "implementation_sha256"}}
