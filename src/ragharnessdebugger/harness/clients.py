"""Record responses from explicitly supplied asynchronous inference functions."""

import asyncio
import json
import re
from pathlib import Path

from ..audit.rules import byte_hash
from .core import (
    AdapterResponse,
    atomic_write_json,
    canonical_json,
    hash_json,
    provider_request_payload,
    request_key,
)
from .evidence import ModelOutputError
from .jev import jev_request_key, parse_jev_decision


class RequestNotAccepted(ValueError):
    """The provider rejected the request or no connection was established."""


class RequestOutcomeUnknown(ValueError):
    """The transport ended without establishing whether inference completed."""


def retry_pending(output, key, reason):
    """Record an operator's decision to retry one uncertain call; send nothing here."""
    from .pipeline import run_lock

    root = Path(output)
    if not root.is_dir():
        raise ValueError("Run directory does not exist")
    with run_lock(root):
        return _retry_pending(root, key, reason)


def _retry_pending(root, key, reason):
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("Request key must be a SHA-256 value")
    if not reason.strip():
        raise ValueError("Record why this request can be retried")
    provenance = root / "v5_provenance"
    pending = provenance / "pending" / (key + ".json")
    if not pending.is_file():
        raise ValueError("No pending request with this key")
    if (provenance / "requests" / (key + ".json")).exists() or (
        provenance / "raw" / (key + ".json")
    ).exists():
        raise ValueError("A response is already recorded; resume to recover it instead of retrying")
    record = {
        "action": "operator_authorized_retry",
        "reason": reason,
        "pending": json.loads(pending.read_text(encoding="utf-8")),
    }
    atomic_write_json(provenance / "resolutions" / (hash_json(record) + ".json"), record)
    pending.unlink()
    return {"request_key": key, "action": "retry_on_resume", "new_inference_calls": 0}


class RecordingRequests:
    """Durable request bindings around caller-owned reader and Jev adapters.

    Each callback accepts one request and returns an AdapterResponse. A pending call
    after interruption has an unknown outcome and requires operator reconciliation;
    it is never automatically resubmitted. Use one writer per output directory.
    """

    def __init__(self, output, controller, *, reader, jev, model_limits=None):
        self.output = Path(output)
        self.controller = controller
        self.reader = reader
        self.decide = jev
        self._request_locks = {}
        self._model_limits = {
            key: asyncio.Semaphore(limit) for key, limit in (model_limits or {}).items()
        }

    async def _call(self, request, ctx, stage, arm, *, jev=False):
        key = jev_request_key(request) if jev else request_key(request)
        # Concurrent executions may share an identical request. Only its first user
        # dispatches it; subsequent users verify and reuse the durable response.
        async with self._request_locks.setdefault(key, asyncio.Lock()):
            return await self._call_once(request, ctx, stage, arm, jev=jev)

    async def _dispatch(self, request, *, jev=False):
        if jev:
            return await self.decide(request)
        limit = self._model_limits.get((request.provider, request.model))
        if limit is None:
            return await self.reader(request)
        async with limit:
            return await self.reader(request)

    async def _call_once(self, request, ctx, stage, arm, *, jev=False):
        key = jev_request_key(request) if jev else request_key(request)
        payload = (
            {"endpoint": request.endpoint, "body": request.wire_body()}
            if jev
            else provider_request_payload(request)
        )
        root = self.output / "v5_provenance"
        raw_path = root / "raw" / (key + ".json")
        meta_path = root / "requests" / (key + ".json")
        pending = root / "pending" / (key + ".json")
        use = {
            **self.controller.call_context.get(),
            "case_id": ctx.case_id,
            "reader_family": ctx.family,
            "role": arm,
            "stage": stage,
            "request_key": key,
        }
        use.setdefault("pipeline_family", ctx.family)
        use["use_id"] = hash_json(use)
        use_path = root / "uses" / (use["use_id"] + ".json")
        atomic_write_json(use_path, {**use, "phase": "pending"})
        atomic_write_json(root / "payloads" / (key + ".json"), request.to_dict())
        try:
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                data = raw_path.read_bytes()
                if byte_hash(data) != meta["raw_record"]["sha256"]:
                    raise ValueError("Cached response hash mismatch: " + key)
                raw = json.loads(data)
                if raw["request_key"] != key or canonical_json(raw["request"]) != canonical_json(
                    payload
                ):
                    raise ValueError("Cached request identity mismatch: " + key)
                response = AdapterResponse.from_dict(raw["response"])
            else:
                if raw_path.exists():
                    # Recover a completed response if the process stopped before its metadata write.
                    data = raw_path.read_bytes()
                    raw = json.loads(data)
                    if raw.get("request_key") != key or canonical_json(
                        raw.get("request")
                    ) != canonical_json(payload):
                        raise ValueError("Interrupted response identity mismatch: " + key)
                    response = AdapterResponse.from_dict(raw["response"])
                    raw_hash = byte_hash(data)
                else:
                    if pending.exists():
                        raise RequestOutcomeUnknown(
                            "Request outcome unknown; use resolve-pending after reconciliation: "
                            + key
                        )
                    atomic_write_json(pending, {"request_key": key, "request": payload})
                    try:
                        response = await self._dispatch(request, jev=jev)
                    except RequestNotAccepted as exc:
                        atomic_write_json(
                            root / "rejections" / (key + ".json"),
                            {"request_key": key, "reason": str(exc)},
                        )
                        pending.unlink()
                        raise
                    if not isinstance(response, AdapterResponse):
                        raise TypeError("Inference callback must return AdapterResponse")
                    raw_hash = atomic_write_json(
                        raw_path,
                        {"request_key": key, "request": payload, "response": response.to_dict()},
                    )
                atomic_write_json(
                    meta_path,
                    {
                        "request_key": key,
                        "kind": "jev" if jev else "reader",
                        "status": response.status,
                        "usage": response.usage.to_dict(),
                        "provider_cost_reported": provider_cost_reported(response),
                        "requested_model": response.requested_model,
                        "returned_model": response.returned_model,
                        "raw_record": {"sha256": raw_hash},
                    },
                )
                pending.unlink(missing_ok=True)
        except Exception as exc:
            # Persist any adapter or I/O failure, then propagate it to the caller.
            atomic_write_json(use_path, {**use, "phase": "finished", "error": str(exc)})
            raise
        atomic_write_json(use_path, {**use, "phase": "finished", "error": None})
        return response

    async def model(self, request, ctx, stage, arm):
        return await self._call(request, ctx, stage, arm)

    async def jev(self, request, ctx, arm):
        response = await self._call(request, ctx, "jev", arm, jev=True)
        result = parse_jev_decision(response, request)
        if result.status != "ok":
            raise ModelOutputError("Jev decision failed: " + result.status)
        return result, jev_request_key(request)


def provider_cost_reported(response):
    """Cost provenance is separate from UsageRecord.confirmed (reported token counts)."""
    try:
        raw = json.loads(response.raw_json)
        cost = (raw.get("usage") or {}).get("cost")
        return isinstance(cost, (int, float)) and not isinstance(cost, bool)
    except (AttributeError, TypeError, ValueError):
        return False
