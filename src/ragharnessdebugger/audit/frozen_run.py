"""Ported from the frozen repair-audit-2.0.0 implementation; see docs/provenance.md."""

import json
from pathlib import Path

from ..artifacts import require_directory
from .rules import (
    byte_hash,
    digest,
    frozen_constants,
    read_json,
    reject_labels,
)


class FrozenRun:
    """Read-only, allowlisted input adapter for live run folders or unpacked review packets."""

    def __init__(self, root, name=None, *, project_root=None):
        self.root = require_directory(root, label="Run directory")
        self.name = name or self.root.name
        self.project_root = (
            Path(project_root).resolve() if project_root else self.root.parent.parent
        )
        self.inputs = {}
        self.file_issues = []
        self._cache = {}
        self._documents = {}
        manifest = self.root / "review_packet_manifest.json"
        self.expected = (
            {x["path"]: x["sha256"] for x in read_json(manifest).get("files", [])}
            if manifest.exists()
            else {}
        )
        self.config = self.load("v5_config_snapshot.json")
        self.identity = self.load("v5_identity.json")
        self.plan = self.load("v5_plan.json", required=False) or self.identity.get("plan", [])
        self.states = []
        self.state_refs = {}
        for p in sorted((self.root / "v5_rows").glob("*.json")):
            rel = p.relative_to(self.root).as_posix()
            s = self.load(rel)
            reject_labels(s)
            key = (s.get("case_id"), s.get("family"))
            if key in self.state_refs:
                raise ValueError(f"Duplicate execution trace {key}")
            self.states.append(s)
            self.state_refs[key] = {"path": rel, "sha256": self.inputs[rel]}
        if not self.states:
            raise ValueError(f"No states under {self.root}/v5_rows")
        self.constants = {}
        self.code_hashes = {}
        for p in sorted((self.root / "v5_inputs/code").glob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.root).as_posix()
            b = self.bytes(rel)
            self.code_hashes[p.name] = byte_hash(b)
            if p.suffix == ".ipynb":
                self.constants.update(frozen_constants(json.loads(b)))
            elif p.name == self.identity.get("harness_module") and p.suffix == ".py":
                # Parse literal prompt constants from the port's declared controller.
                # This uses the same allowlisted AST reader; it never imports source code.
                self.constants.update(
                    frozen_constants(
                        {"cells": [{"cell_type": "code", "source": [b.decode("utf-8")]}]}
                    )
                )
        if "PLAIN_TASK" not in self.constants:
            self.file_issues.append(
                {"path": "v5_inputs/code", "reason": "frozen_plain_task_missing"}
            )
        self.upstream = self.load("v5_provenance/upstream_requests.json", required=False) or {}
        self.sources = {}
        for p in sorted((self.root / "v5_inputs/source_rows").glob("*.json")):
            obj = self.load(p.relative_to(self.root).as_posix())
            reject_labels(obj)
            self.sources[digest(obj)] = obj
        self.identity_inputs = {
            (r["case_id"], r["family"]): r for r in self.identity.get("inputs", [])
        }
        for filename, expected in self.identity.get("dependency_sha256", {}).items():
            if filename not in self.code_hashes:
                self.file_issues.append({"path": filename, "reason": "frozen_dependency_missing"})
            elif self.code_hashes[filename] != expected:
                self.file_issues.append(
                    {"path": filename, "reason": "frozen_dependency_hash_mismatch"}
                )

    def bytes(self, rel, required=True):
        p = (self.root / rel).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("Input path escapes run")
        if not p.exists():
            if required:
                raise FileNotFoundError(p)
            return None
        b = p.read_bytes()
        h = byte_hash(b)
        self.inputs[rel] = h
        if rel in self.expected and self.expected[rel] != h:
            issue = {"path": rel, "reason": "manifest_hash_mismatch"}
            if issue not in self.file_issues:
                self.file_issues.append(issue)
        return b

    def load(self, rel, required=True):
        b = self.bytes(rel, required)
        return json.loads(b) if b is not None else None

    def document(self, s):
        h = s["doc_hash"]
        if h not in self._documents:
            self._documents[h] = self.load("v5_inputs/documents/" + h + ".json")
            reject_labels(self._documents[h])
        return self._documents[h]

    def units(self, s):
        return {u["unit_id"]: u for u in self.document(s)["units"]}

    def passages(self, s, ids):
        units = self.units(s)
        sep = self.config["harness"]["protocol"]["passage_separator"]
        return "".join(
            "[" + u["unit_id"] + "]" + u["text"] + sep
            for u in sorted((units[i] for i in ids), key=lambda u: u["source_order"])
        )

    def response(self, key):
        if not key:
            return {"status": "missing_key"}
        if key in self._cache:
            return self._cache[key]
        meta = self.load("v5_provenance/requests/" + key + ".json", False)
        upstream = False
        if meta is None:
            meta = self.upstream.get(key)
            upstream = True
        if not meta:
            return {"status": "missing_metadata", "request_key": key}
        rr = meta.get("raw_record", meta)
        expected = rr.get("source_raw_hash") or rr.get("raw_sha256") or rr.get("sha256")
        rel = "v5_provenance/" + ("upstream_raw/" if upstream else "raw/") + key + ".json"
        b = self.bytes(rel, False)
        source = rr.get("source_path") or rr.get("path")
        if b is None and source and self.resolve_external(source).is_file():
            b = self.resolve_external(source).read_bytes()
            self.inputs["external_raw:" + key] = byte_hash(b)
        if b is None:
            result = {"status": "missing_response", "request_key": key}
        elif not expected:
            result = {"status": "unverified_response_hash", "request_key": key}
        elif byte_hash(b) != expected:
            result = {"status": "response_hash_mismatch", "request_key": key}
        else:
            try:
                raw = json.loads(b)
                req = raw["request"]
                resp = raw["response"]
                identity_verified = True
                wire_matches = True
                if "messages" in req:
                    request_hash = digest(req)
                else:
                    payload = self.load("v5_provenance/payloads/" + key + ".json", False)
                    if payload is not None:
                        request_hash = digest(
                            {
                                "jev_decision_request_v1": {
                                    k: v for k, v in payload.items() if k != "timeout_seconds"
                                }
                            }
                        )
                        wire = {
                            "endpoint": payload["endpoint"],
                            "body": {
                                "model": payload["model"],
                                "state": {"text": payload["state_text"]},
                                "questions": {
                                    payload["question_id"]: {
                                        "type": "choice",
                                        "instructions": payload["instructions"],
                                        "criteria": dict(
                                            zip(
                                                payload["option_keys"],
                                                payload["option_descriptions"],
                                            )
                                        ),
                                    }
                                },
                            },
                        }
                        wire_matches = wire == req
                    elif upstream:
                        # Legacy upstream receipts bind raw bytes and the recorded key, but omit option order.
                        # Do not pretend the original Jev request key can be independently recomputed.
                        request_hash = key
                        identity_verified = False
                    else:
                        request_hash = None
                result = {
                    "status": "verified",
                    "request_key": key,
                    "raw_hash": expected,
                    "request": req,
                    "response": resp,
                    "metadata": meta,
                    "source": rel,
                    "request_identity_recomputed": identity_verified,
                    "verification_scope": "request_and_raw_hash"
                    if identity_verified
                    else "legacy_upstream_raw_hash_and_embedded_key",
                }
                if raw.get("request_key") != key or request_hash != key or not wire_matches:
                    result["status"] = "request_binding_mismatch"
                # Requests and cache values are evidence, not executable content.
                reject_labels(req)
            except (ValueError, KeyError, TypeError) as e:
                result = {"status": "invalid_raw_record", "request_key": key, "reason": str(e)}
        self._cache[key] = result
        return result

    def resolve_external(self, source):
        """Relocate historical Drive paths without modifying hashed trace bytes.

        Only the frozen project prefix is remapped. Other paths must remain
        beneath the explicit local project root; no arbitrary file is read.
        """
        prefix = "/content/drive/MyDrive/DMAIL2026/clausedebugger-p31/"
        source = str(source)
        path = (
            self.project_root / source[len(prefix) :] if source.startswith(prefix) else Path(source)
        )
        if not path.is_absolute():
            path = self.project_root / path
        path = path.resolve()
        if not path.is_relative_to(self.project_root):
            raise ValueError("Historical dependency escapes the declared project root")
        return path
