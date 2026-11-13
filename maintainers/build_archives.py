"""Build the three data archives from the original project tree.

A maintainer tool, kept outside the installed package. The recorded auditor input hashes
define which files the audit archive needs. Reference labels, labeled evaluations and the
baseline comparison go into a separate archive.

    python maintainers/build_archives.py --data-root PROJECT_TREE --output NEW_DIRECTORY
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from importlib.resources import files
from pathlib import Path

from ragharnessdebugger.artifacts import (
    IntegrityError,
    read_json,
    require_new_output,
    sha256,
    verify_files,
    write_json,
)
from ragharnessdebugger.data import catalog, safe_name
from ragharnessdebugger.paper.pins import pins, verify_data

PREFIX = "/content/drive/MyDrive/DMAIL2026/clausedebugger-p31/"


def _relative(source: str) -> str:
    if not source.startswith(PREFIX):
        raise IntegrityError(f"Unsupported historical path: {source}")
    return safe_name(source[len(PREFIX) :])


def build_paper_bundles(root: Path, destination: Path) -> dict:
    root, destination = Path(root).resolve(), Path(destination)
    verify_data(root)
    audit, evaluation = {}, {}

    def add(group, relative, expected=None):
        relative = safe_name(relative)
        path = root / relative
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise IntegrityError(f"Missing or escaping dependency: {relative}")
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise IntegrityError(f"Dependency hash mismatch: {relative}")
        group[relative] = path

    def packet(group, relative):
        manifest = read_json(root / relative / "manifest.json")
        add(group, relative + "/manifest.json")
        for path, digest in manifest["files"].items():
            add(group, relative + "/" + path, digest)

    for cohort in pins()["cohorts"].values():
        packet(audit, cohort["audit"])
        eval_dir = cohort["audit"] + "/" + cohort["evaluation"]
        packet(evaluation, eval_dir)
        with (root / eval_dir / "case_outcomes.csv").open(encoding="utf-8", newline="") as stream:
            outcomes = list(csv.DictReader(stream))
        for run_input in read_json(root / cohort["audit"] / "inputs.json"):
            name = run_input["run"]
            run_dir = "runs/" + name
            upstream_path = root / run_dir / "v5_provenance/upstream_requests.json"
            upstream = read_json(upstream_path) if upstream_path.exists() else {}
            states = [
                read_json(path) for path in sorted((root / run_dir / "v5_rows").glob("*.json"))
            ]
            parents = {
                state["parent_run"]["state_file"]: state["parent_run"]
                for state in states
                if state.get("parent_run")
            }
            for relative, digest in run_input["input_hashes"].items():
                if relative.startswith("external_raw:"):
                    key = relative.split(":", 1)[1]
                    meta_path = root / run_dir / "v5_provenance/requests" / (key + ".json")
                    meta = read_json(meta_path) if meta_path.exists() else upstream[key]
                    record = meta.get("raw_record", meta)
                    add(audit, _relative(record.get("source_path") or record["path"]), digest)
                elif relative.startswith("external_parent:"):
                    parent = parents[relative.split(":", 1)[1]]
                    add(audit, _relative(parent["source_path"]), digest)
                else:
                    add(audit, run_dir + "/" + relative, digest)
            # Preserve declarations/parent bindings if present, without pulling
            # unrelated results, labelled summaries or duplicate review ZIPs.
            for filename in (
                "declaration.json",
                "v5_parent/v5_identity.json",
                "v5_parent/v5_plan.json",
                "v5_parent/state_links.json",
            ):
                if (root / run_dir / filename).is_file():
                    binding = (
                        read_json(root / run_dir / "v5_identity.json").get("declaration_sha256")
                        if filename == "declaration.json"
                        else None
                    )
                    add(audit, run_dir + "/" + filename, binding)
            add(evaluation, run_dir + "/v5_rows.csv")
            labels = io.StringIO(newline="")
            writer = csv.DictWriter(
                labels, fieldnames=["run", "case_id", "family", "gold"], lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(
                {key: row[key] for key in writer.fieldnames}
                for row in outcomes
                if row["run"] == name
            )
            evaluation["evaluation/labels/" + name + ".csv"] = labels.getvalue().encode("utf-8")

    baseline = pins()["baseline_comparison"]
    manifest = read_json(root / baseline / "reports/manifest.json")
    add(evaluation, baseline + "/reports/manifest.json")
    for path, digest in manifest["files"].items():
        add(evaluation, baseline + "/" + path, digest)
    for name in ("cache_links.json", "preflight.json"):
        add(evaluation, baseline + "/" + name)

    def follow(value):
        if isinstance(value, dict):
            if (
                isinstance(value.get("path"), str)
                and value["path"].startswith(PREFIX)
                and value.get("sha256")
            ):
                relative = _relative(value["path"])
                add(evaluation, relative, value["sha256"])
            for child in value.values():
                follow(child)
        elif isinstance(value, list):
            for child in value:
                follow(child)

    for name in ("cache_links.json", "references.json", "gold_source.json"):
        follow(read_json(root / baseline / name))
    # Shared dependencies are stored once, in the audit archive. Importing the
    # evaluation bundle therefore requires its audit companion.
    for relative in set(evaluation) & set(audit):
        del evaluation[relative]
    destination.mkdir(parents=True, exist_ok=False)
    result = {
        "schema_version": 1,
        "release_id": "paper-inputs-v1",
        "publication_status": "unpublished",
        "scope": pins()["scope"],
        "artifacts": [],
    }
    for name, members in (("audit-inputs", audit), ("evaluation-inputs", evaluation)):
        filename = "harnessdebugger-paper-" + name + "-v1.zip"
        hashes = {}
        with zipfile.ZipFile(
            destination / filename, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for relative, source in sorted(members.items()):
                data = source.read_bytes() if isinstance(source, Path) else source
                hashes[relative] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size_bytes": len(data),
                }
                info = zipfile.ZipInfo("data/" + relative, date_time=(2026, 10, 12, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data, compresslevel=6)
            payload = {"schema_version": 1, "bundle": name, "files": hashes}
            info = zipfile.ZipInfo("bundle-manifest.json", date_time=(2026, 10, 12, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(
                info,
                json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                + "\n",
                compresslevel=6,
            )
        result["artifacts"].append(
            {
                "bundle": name,
                "filename": filename,
                "sha256": sha256(destination / filename),
                "size_bytes": (destination / filename).stat().st_size,
                "file_count": len(members),
                "uncompressed_bytes": sum(h["size_bytes"] for h in hashes.values()),
                "requires": [] if name == "audit-inputs" else [result["artifacts"][0]["filename"]],
            }
        )
    write_json(destination / "data_catalog.json", result)
    return result


def build_reporting_bundle(root: Path, destination: Path) -> dict:
    """Package only the additional checksum-pinned reporting dependencies."""
    root, destination = Path(root).resolve(), Path(destination)
    expected = json.loads(
        files("ragharnessdebugger")
        .joinpath("resources/paper_reference.json")
        .read_text(encoding="utf-8")
    )
    verify_files(root, expected["files"])
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory must be new: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    filename = "harnessdebugger-paper-reporting-inputs-v1.zip"
    hashes = {}
    with zipfile.ZipFile(
        destination / filename, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:

        def write(name, data):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 12, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compresslevel=6)

        for relative, digest in sorted(expected["files"].items()):
            data = (root / relative).read_bytes()
            hashes[relative] = {"sha256": digest, "size_bytes": len(data)}
            write("data/" + relative, data)
        write(
            "bundle-manifest.json",
            json.dumps(
                {"schema_version": 1, "bundle": "reporting-inputs", "files": hashes},
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n",
        )
    result = catalog()
    result["artifacts"] = [a for a in result["artifacts"] if a["bundle"] != "reporting-inputs"]
    result["artifacts"].append(
        {
            "bundle": "reporting-inputs",
            "filename": filename,
            "sha256": sha256(destination / filename),
            "size_bytes": (destination / filename).stat().st_size,
            "file_count": len(hashes),
            "uncompressed_bytes": sum(h["size_bytes"] for h in hashes.values()),
            "requires": [a["filename"] for a in result["artifacts"]],
        }
    )
    write_json(destination / "data_catalog.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        output = require_new_output(args.output)
        paper = build_paper_bundles(args.data_root, output / "paper")
        reference = build_reporting_bundle(args.data_root, output / "reference")
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"paper": paper, "reference": reference}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
