"""Checksummed, transactional import of the released paper archives."""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from importlib.resources import files
from pathlib import Path, PurePosixPath

from .artifacts import IntegrityError, sha256


def catalog() -> dict:
    return json.loads(
        files("ragharnessdebugger")
        .joinpath("resources/data_catalog.json")
        .read_text(encoding="utf-8")
    )


def safe_name(name: str) -> str:
    """Require one canonical relative POSIX path on every supported OS."""
    p = PurePosixPath(name)
    if (
        not name
        or p.is_absolute()
        or any(x in name for x in ("\\", ":", "\x00"))
        or any(x in ("", ".", "..") for x in name.split("/"))
    ):
        raise IntegrityError(f"Unsafe archive path: {name!r}")
    return name


def import_archives(
    archives: list[Path], destination: Path, *, expected: dict | None = None
) -> dict:
    """Verify trusted archive hashes, then extract all inputs into a new directory.

    No files become visible at destination until the entire import succeeds.
    Existing destinations are never changed, even if their contents match.
    """
    expected = expected if expected is not None else catalog()
    if expected.get("schema_version") != 1:
        raise IntegrityError("Unsupported artifact catalog")
    entries = expected["artifacts"]
    indexed = {entry["filename"]: entry for entry in entries}
    if len(indexed) != len(entries) or not archives:
        raise IntegrityError("Empty import or duplicate catalog entries")
    selected = [Path(path) for path in archives]
    names = [path.name for path in selected]
    if len(names) != len(set(names)):
        raise IntegrityError("An archive was supplied more than once")
    for path in selected:
        if path.name not in indexed:
            raise IntegrityError(f"Archive is not in the pinned catalog: {path.name}")
        entry = indexed[path.name]
        if path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
            raise IntegrityError(f"Archive checksum or size mismatch: {path.name}")
        if not set(entry.get("requires", [])).issubset(names):
            raise IntegrityError(f"Required companion archive missing: {path.name}")
    # Resolve the parent, not the final component: a dangling symlink must also
    # count as an existing destination and must never be followed or replaced.
    destination = Path(destination)
    destination = destination.parent.resolve() / destination.name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory must be new: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".ragharness-import-", dir=destination.parent))
    imported, total_bytes = {}, 0
    try:
        for path in selected:
            entry = indexed[path.name]
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
                members = [info.filename for info in infos]
                if len(members) != len(set(members)):
                    raise IntegrityError("Duplicate archive members")
                if any(
                    info.is_dir() or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)
                    for info in infos
                ):
                    raise IntegrityError("Only regular files are allowed in archives")
                for name in members:
                    safe_name(name)
                manifest = json.loads(archive.read("bundle-manifest.json"))
                if manifest.get("schema_version") != 1 or manifest.get("bundle") != entry["bundle"]:
                    raise IntegrityError("Archive manifest identity mismatch")
                hashes = manifest["files"]
                if len(hashes) != entry["file_count"] or set(members) != {
                    "bundle-manifest.json"
                } | {"data/" + name for name in hashes}:
                    raise IntegrityError("Archive membership differs from its manifest")
                for relative, binding in hashes.items():
                    safe_name(relative)
                    if relative in imported:
                        raise IntegrityError(f"Overlapping archives: {relative}")
                    info = archive.getinfo("data/" + relative)
                    if info.file_size != binding["size_bytes"]:
                        raise IntegrityError(f"Uncompressed size mismatch: {relative}")
                    target = staging / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256()
                    with archive.open(info) as source, target.open("xb") as output:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            output.write(block)
                            digest.update(block)
                    if digest.hexdigest() != binding["sha256"]:
                        raise IntegrityError(f"File checksum mismatch: {relative}")
                    imported[relative] = binding
                    total_bytes += info.file_size
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Output directory appeared during import: {destination}")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {
        "output": str(destination),
        "archives": names,
        "verified_files": len(imported),
        "uncompressed_bytes": total_bytes,
    }
