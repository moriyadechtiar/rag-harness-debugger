"""Verify the three original archives and optionally attach them to a draft GitHub Release."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "dechtiar/harnessDebuggerPreFlight"


def verified_archives(directory, catalog):
    paths = []
    for artifact in catalog["artifacts"]:
        path = Path(directory) / artifact["filename"]
        if not path.is_file():
            raise ValueError(f"Archive is missing: {path.name}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if (
            path.stat().st_size != artifact["size_bytes"]
            or digest.hexdigest() != artifact["sha256"]
        ):
            raise ValueError(f"Archive size or SHA-256 differs from the catalog: {path.name}")
        paths.append(path.resolve())
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory", type=Path)
    parser.add_argument("--tag", default="paper-inputs-v1")
    parser.add_argument("--target", help="Exact commit SHA to associate with a new draft release")
    parser.add_argument(
        "--create-draft", action="store_true", help="Requires gh auth login; otherwise only verify"
    )
    args = parser.parse_args()
    catalog = json.loads(
        (ROOT / "src/ragharnessdebugger/resources/data_catalog.json").read_text(encoding="utf-8")
    )
    try:
        paths = verified_archives(args.archive_directory, catalog)
        if args.create_draft:
            if not args.target or not re.fullmatch(r"[0-9a-f]{40}", args.target):
                raise ValueError(
                    "--create-draft requires --target with the exact verified commit SHA"
                )
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.tag):
                raise ValueError("Invalid release tag")
            subprocess.run(["gh", "auth", "status"], check=True, capture_output=True)
            existing = subprocess.run(
                ["gh", "release", "view", args.tag, "--repo", REPOSITORY], capture_output=True
            )
            if existing.returncode == 0:
                raise ValueError(
                    "This release tag already exists; inspect it before uploading any files"
                )
            notes = (
                "Original RagHarnessDebugger paper artifacts: 3,096 execution traces, frozen audits, "
                "reference labels and reporting inputs.\n\n"
                "Import with `ragharnessdebugger import-data *.zip --output paper-data`. "
                "The importer verifies the pinned archive and member hashes.\n\n"
                "Contracts and reference labels: ContractNLI, Yuta Koreeda and Christopher D. Manning, "
                "CC BY 4.0. Retain the notices inside the archives. "
                "Software: Apache-2.0. Recorded model outputs are identified in the archives.\n\n"
                "SHA-256:\n"
                + "\n".join(f"- `{a['filename']}`: `{a['sha256']}`" for a in catalog["artifacts"])
            )
            with tempfile.TemporaryDirectory() as tmp:
                note_path = Path(tmp) / "release-notes.md"
                note_path.write_text(notes, encoding="utf-8")
                subprocess.run(
                    [
                        "gh",
                        "release",
                        "create",
                        args.tag,
                        *map(str, paths),
                        "--repo",
                        REPOSITORY,
                        "--draft",
                        "--target",
                        args.target,
                        "--title",
                        "RagHarnessDebugger paper artifacts",
                        "--notes-file",
                        str(note_path),
                    ],
                    check=True,
                    capture_output=True,
                )
        print(
            json.dumps(
                {"verified_archives": [p.name for p in paths], "draft_created": args.create_draft},
                indent=2,
            )
        )
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        message = (
            "GitHub CLI failed; check gh authentication and inspect any partially created draft"
            if isinstance(exc, subprocess.CalledProcessError)
            else str(exc)
        )
        parser.exit(1, "error: " + message + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
