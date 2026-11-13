"""Exact-request execution from a verified frozen cache. There is no network fallback."""

import time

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


class CacheBoundary(ValueError):
    """The next request cannot be answered from verified recorded bytes."""

    def __init__(self, key, reason):
        self.request_key = key
        self.reason = reason
        super().__init__(f"Cache boundary for {key}: {reason}; new inference is required")


class FrozenRequests:
    """Execute reader/Jev calls only when the complete canonical request matches.

    Legacy Jev records lacking request identity are deliberately insufficient. Every
    reused response gets a new local binding and use record; the source remains read-only.
    """

    def __init__(self, run, output, controller):
        self.run = run
        self.provenance = output / "v5_provenance"
        self.controller = controller
        self.used = {}
        self.calls = 0

    def _response(self, request, ctx, stage, arm, *, jev=False):
        started = time.monotonic()
        key = jev_request_key(request) if jev else request_key(request)
        expected = (
            {"endpoint": request.endpoint, "body": request.wire_body()}
            if jev
            else provider_request_payload(request)
        )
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
        target = self.provenance / "uses" / (use["use_id"] + ".json")
        atomic_write_json(target, {**use, "phase": "pending"})
        try:
            record = self.run.response(key)
            if record["status"] != "verified":
                raise CacheBoundary(key, record["status"])
            if not record.get("request_identity_recomputed"):
                raise CacheBoundary(key, "legacy_request_identity_not_recomputable")
            if canonical_json(record["request"]) != canonical_json(expected):
                raise CacheBoundary(key, "request_payload_mismatch")
            response = AdapterResponse.from_dict(record["response"])
            if key not in self.used:
                raw = {"request_key": key, "request": expected, "response": record["response"]}
                raw_hash = atomic_write_json(self.provenance / "raw" / (key + ".json"), raw)
                atomic_write_json(self.provenance / "payloads" / (key + ".json"), request.to_dict())
                metadata = {
                    "request_key": key,
                    "kind": "jev" if jev else "reader",
                    "status": response.status,
                    "requested_model": response.requested_model,
                    "returned_model": response.returned_model,
                    "usage": response.usage.to_dict(),
                    "source_run": self.run.name,
                    "source_raw_hash": record["raw_hash"],
                    "reused_from_original_run": True,
                    "raw_record": {"sha256": raw_hash},
                }
                atomic_write_json(self.provenance / "requests" / (key + ".json"), metadata)
                self.used[key] = metadata
            self.calls += 1
        except Exception as exc:
            # Preserve the failed cache-use record before propagating the original error.
            atomic_write_json(target, {**use, "phase": "finished", "error": str(exc)})
            raise
        atomic_write_json(
            target,
            {
                **use,
                "phase": "finished",
                "error": None,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        return response

    async def model(self, request, ctx, stage, arm):
        return self._response(request, ctx, stage, arm)

    async def jev(self, request, ctx, arm):
        response = self._response(request, ctx, "jev", arm, jev=True)
        result = parse_jev_decision(response, request)
        if result.status != "ok":
            raise ModelOutputError("Jev decision failed: " + result.status)
        return result, jev_request_key(request)
