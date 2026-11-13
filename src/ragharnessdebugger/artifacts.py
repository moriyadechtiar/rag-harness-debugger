"""Read and freeze auditable artifacts without changing historical input files."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


class IntegrityError(ValueError):
    """An artifact is missing, changed, or outside its declared directory."""


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contained(root: str | Path, relative: str) -> Path:
    root = Path(root).resolve()
    if Path(relative).is_absolute():
        raise IntegrityError(f"Expected a relative artifact path: {relative}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise IntegrityError(f"Artifact path escapes its directory: {relative}")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: str | Path, value: Any) -> None:
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            )


def read_csv(path: str | Path, *, required=(), label="CSV") -> list[dict]:
    """Read UTF-8 rows and identify header/row defects before a keyed lookup."""
    path = Path(path)
    if not path.is_file():
        raise IntegrityError(f"{label} file not found: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = sorted(set(required) - set(fields))
        if missing:
            raise IntegrityError(f"{label} {path}: missing required columns: {', '.join(missing)}")
        if len(fields) != len(set(fields)):
            raise IntegrityError(f"{label} {path}: duplicate column names")
        rows = []
        for line, row in enumerate(reader, 2):
            if None in row or any(row[field] is None for field in required):
                raise IntegrityError(f"{label} {path}: row {line} does not match its header")
            rows.append(row)
    return rows


def write_csv(path: str | Path, rows: list[dict], *, nested_json="canonical") -> None:
    """Write UTF-8 CSV, preserving the declared historical nested-JSON format.

    Core audit tables use canonical JSON cells. Supplementary capability tables
    used spaced JSON cells; retaining that option preserves their frozen values.
    """
    if nested_json not in ("canonical", "spaced"):
        raise ValueError(f"Unknown nested JSON format: {nested_json}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: json.dumps(
                            value,
                            ensure_ascii=False,
                            sort_keys=nested_json == "canonical",
                            separators=(",", ":") if nested_json == "canonical" else None,
                            allow_nan=False,
                        )
                        if isinstance(value, (dict, list))
                        else value
                        for key, value in row.items()
                    }
                )


def require_new_output(path: str | Path) -> Path:
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output directory must be new: {path}")
    return path


def require_directory(path: str | Path, *, label="Data root") -> Path:
    path = Path(path).resolve()
    if not path.is_dir():
        raise IntegrityError(f"{label} is not an existing directory: {path}")
    return path


def verify_files(root: str | Path, hashes: dict[str, str]) -> int:
    if not hashes:
        raise IntegrityError("Refusing an empty file manifest")
    for relative, expected in hashes.items():
        path = contained(root, relative)
        if not path.is_file():
            raise IntegrityError(f"Missing artifact: {relative}")
        if sha256(path) != expected:
            raise IntegrityError(f"SHA-256 mismatch: {relative}")
    return len(hashes)


def verify_manifest(path: str | Path, *, root: str | Path | None = None) -> dict:
    path = Path(path)
    manifest = read_json(path)
    hashes = manifest.get("files")
    if isinstance(hashes, list):
        names = [row["path"] for row in hashes]
        if len(names) != len(set(names)):
            raise IntegrityError("Duplicate manifest paths")
        hashes = {row["path"]: row["sha256"] for row in hashes}
    if not isinstance(hashes, dict):
        raise IntegrityError("Manifest must contain a files mapping or list")
    count = verify_files(root or path.parent, hashes)
    return {"manifest": str(path), "manifest_sha256": sha256(path), "verified_files": count}


def freeze_findings(results: list[dict], destination: str | Path, tests: dict) -> Path:
    """Freeze findings, cases and replays in a new packet under a SHA-256 manifest."""
    import collections
    import platform

    from . import __version__
    from .audit.rules import RULES, VERSION, canonical, digest, utc

    if not results:
        raise ValueError("No audited runs")
    out = Path(destination) / (utc() + "_" + digest([r["input_hashes"] for r in results])[:12])
    out.mkdir(parents=True, exist_ok=False)
    for name in ("findings", "cases", "replays"):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for result in results:
                for row in result[name]:
                    stream.write(canonical(row) + "\n")
    findings = [f for r in results for f in r["findings"]]
    write_csv(out / "findings.csv", findings)
    counts = collections.Counter((f["run"], f["check"], f["type"], f["code"]) for f in findings)
    write_csv(
        out / "finding_counts.csv",
        [
            dict(run=k[0], check=k[1], type=k[2], code=k[3], findings=n)
            for k, n in sorted(counts.items())
        ],
    )
    coverage = collections.Counter(
        (x["run"], x["policy"], x["status"]) for r in results for x in r["replays"]
    )
    write_csv(
        out / "replay_coverage.csv",
        [dict(run=k[0], policy=k[1], status=k[2], n=n) for k, n in sorted(coverage.items())],
    )
    write_json(
        out / "inputs.json",
        [
            {k: v for k, v in r.items() if k not in {"findings", "cases", "replays"}}
            for r in results
        ],
    )
    write_json(out / "tests.json", tests)
    write_json(out / "rules.json", RULES)
    package = Path(__file__).parent
    for source in package.rglob("*.py"):
        target = out / "package_sources" / source.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    files = {
        p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()
    }
    write_json(
        out / "manifest.json",
        {
            "auditor_version": VERSION,
            "package_version": __version__,
            "python": platform.python_version(),
            "rules_hash": digest(RULES),
            "label_access": "no reference labels supplied to audit",
            "files": files,
        },
    )
    verify_manifest(out / "manifest.json")
    return out
