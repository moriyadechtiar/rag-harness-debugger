"""Jev request identity, wire format and Choice response parsing."""

import json
from dataclasses import dataclass
from typing import Any, Optional

from .core import AdapterResponse, JsonRecord, hash_json

JEV_DECISIONS_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"


@dataclass(frozen=True)
class JevSpec:
    """Pinned Jev model, route, price and request limits."""

    model: str = "typesafe/jev-1.13"
    endpoint: str = JEV_DECISIONS_ENDPOINT
    price_per_million_input_usd: float = 0.042
    context_tokens: int = 32000
    timeout_seconds: float = 60.0
    max_concurrency: int = 4


@dataclass(frozen=True)
class JevRequest(JsonRecord):
    """One Jev Decisions request with a single Choice question (its canonical payload is its identity)."""

    model: str
    endpoint: str
    question_id: str
    instructions: str
    state_text: str
    option_keys: tuple[str, ...]
    option_descriptions: tuple[str, ...]
    timeout_seconds: float

    def wire_body(self) -> dict[str, Any]:
        """The exact JSON body sent to the Decisions API (option order preserved)."""
        criteria = {key: text for key, text in zip(self.option_keys, self.option_descriptions)}
        return {
            "model": self.model,
            "state": {"text": self.state_text},
            "questions": {
                self.question_id: {
                    "type": "choice",
                    "instructions": self.instructions,
                    "criteria": criteria,
                }
            },
        }


@dataclass(frozen=True)
class JevDecision(JsonRecord):
    """Parsed Choice answer; status 'ok', 'invalid_args' or the response's failure status."""

    status: str
    choice: Optional[str]
    probabilities: tuple[tuple[str, float], ...] = ()
    confidence: Optional[float] = None
    message: str = ""


def jev_request_key(request: JevRequest) -> str:
    """Request identity over the complete canonical payload (the timeout does not affect the decision)."""
    payload = {key: value for key, value in request.to_dict().items() if key != "timeout_seconds"}
    return hash_json({"jev_decision_request_v1": payload})


def parse_jev_decision(response: AdapterResponse, request: JevRequest) -> JevDecision:
    """Parse the Choice; a missing, unknown or malformed answer is 'invalid_args', never an exception."""
    if response.status != "ok":
        return JevDecision(response.status, None, message=response.error_message or "")
    try:
        answer = json.loads(response.raw_json)["answers"][request.question_id]
        choice = answer["choice"]
        raw = answer.get("probabilities") or {}
        probabilities = tuple(((key, float(raw[key])) for key in request.option_keys if key in raw))
        confidence = float(answer["confidence"]) if answer.get("confidence") is not None else None
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
        return JevDecision(
            "invalid_args", None, message=f"malformed answer: {type(error).__name__}"
        )
    if not isinstance(choice, str) or choice not in set(request.option_keys):
        return JevDecision(
            "invalid_args", None, probabilities, confidence, f"unknown option {str(choice)[:80]!r}"
        )
    return JevDecision("ok", choice, probabilities, confidence)
