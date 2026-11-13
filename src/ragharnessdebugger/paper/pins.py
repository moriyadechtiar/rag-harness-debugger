"""Pinned locations and hashes of the paper's frozen runs, audit packets and evaluations."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

from ..artifacts import (
    IntegrityError,
    contained,
    read_json,
    require_directory,
    sha256,
    verify_files,
    verify_manifest,
)


def pins() -> dict:
    return json.loads(
        files("ragharnessdebugger").joinpath("resources/paper.json").read_text(encoding="utf-8")
    )


def verify_data(root: str | Path) -> dict:
    """Verify frozen audit packets, labelled evaluations, and all four trace sets."""
    root = require_directory(root, label="Paper data root")
    required = [root / pin["audit"] / "manifest.json" for pin in pins()["cohorts"].values()]
    if any(not path.is_file() for path in required):
        raise IntegrityError(
            f"Paper data root is missing the frozen audit packets: {root}. Import the released archives with import-data and use its output directory."
        )
    report = {"cohorts": {}, "trace_count": 0}
    for cohort, pin in pins()["cohorts"].items():
        audit = contained(root, pin["audit"])
        evaluation = contained(audit, pin["evaluation"])
        for directory, field in (
            (audit, "audit_manifest_sha256"),
            (evaluation, "evaluation_manifest_sha256"),
        ):
            if sha256(directory / "manifest.json") != pin[field]:
                raise IntegrityError(f"Pinned {field} changed: {cohort}")
        a = verify_manifest(audit / "manifest.json")
        e = verify_manifest(evaluation / "manifest.json")
        em = read_json(evaluation / "manifest.json")
        if em["audit_manifest_sha256"] != a["manifest_sha256"]:
            raise IntegrityError("Labelled evaluation names a different audit")
        for run, binding in em["gold_inputs"].items():
            if run not in (pin["first"], pin["revised"]):
                raise IntegrityError("Unexpected run in gold binding")
            if sha256(root / "runs" / run / "v5_rows.csv") != binding["sha256"]:
                raise IntegrityError(f"Gold input changed: {run}")
        trace_counts = {}
        inputs = read_json(audit / "inputs.json")
        if {r["run"] for r in inputs} != {pin["first"], pin["revised"]}:
            raise IntegrityError("Frozen audit run set changed")
        for run in inputs:
            traces = {
                k: v
                for k, v in run["input_hashes"].items()
                if k.startswith("v5_rows/") and k.endswith(".json")
            }
            actual_paths = {
                p.relative_to(root / "runs" / run["run"]).as_posix()
                for p in (root / "runs" / run["run"] / "v5_rows").glob("*.json")
            }
            if set(traces) != actual_paths or len(traces) != pin["executions_per_version"]:
                raise IntegrityError(f"Trace count or membership changed: {run['run']}")
            trace_counts[run["run"]] = verify_files(root / "runs" / run["run"], traces)
            report["trace_count"] += len(traces)
        report["cohorts"][cohort] = {"audit": a, "evaluation": e, "traces": trace_counts}
    baseline = contained(root, pins()["baseline_comparison"])
    if sha256(baseline / "reports/manifest.json") != pins()["baseline_manifest_sha256"]:
        raise IntegrityError("Pinned baseline manifest changed")
    report["baseline_comparison"] = verify_manifest(
        baseline / "reports/manifest.json", root=baseline
    )
    return report
