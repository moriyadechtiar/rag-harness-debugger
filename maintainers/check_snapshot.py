"""Compare a dated verification record with a source checkout, without paper data."""

import argparse
import hashlib
import json
from pathlib import Path


def compare_snapshot(record, root):
    root = Path(root)
    actual = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root / "src/ragharnessdebugger").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }
    expected = record["source_tree_sha256"]
    different = sorted(
        path for path in expected.keys() | actual.keys() if expected.get(path) != actual.get(path)
    )
    project = root / "pyproject.toml"
    if (
        not project.is_file()
        or hashlib.sha256(project.read_bytes()).hexdigest() != record["pyproject_sha256"]
    ):
        different.append("pyproject.toml")
    return {"matches_snapshot": not different, "differing_files": different}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = compare_snapshot(json.loads(args.record.read_text(encoding="utf-8")), args.source_root)
    print(json.dumps(result, indent=2))
    return 0 if result["matches_snapshot"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
