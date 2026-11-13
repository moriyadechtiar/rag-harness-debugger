"""Shared evidence, reading and validation mechanics for the two paper controllers."""

from __future__ import annotations

from pathlib import Path

from .core import (
    LABELS,
    ChatMessage,
    _model_request,
    _unit_map,
    canonical_json,
    hash_json,
    model_spec_for,
    render_passages,
    request_key,
)
from .evidence import (
    ModelOutputError,
    check_evidence_structure,
    evidence_closure,
    evidence_tokens,
    make_jev_request,
    order_evidence,
    other_reader_family,
)
from .jev import jev_request_key
from .runtime import HarnessRuntime


class RepairMechanics(HarnessRuntime):
    def record_evidence_package(self, ctx, state, label, ids, parent, P, path, edit=None):
        ids = order_evidence(ctx, ids)
        old = state.setdefault("package_records", {}).get(label)
        record = {
            "name": label,
            "parent": parent,
            "unit_ids": ids,
            "package_hash": hash_json([ctx.doc_hash, ids, self.render_evidence(ctx, ids, P)]),
            "active_proxy_tokens": evidence_tokens(ctx, ids, P),
            "dynamic_closure": evidence_closure(ctx, ids, P),
            "edit": edit,
            "created_after_component": list(state["components"])[-1:],
        }
        if old:
            if not (old["package_hash"] == record["package_hash"]):
                raise ValueError("Resume would change a saved package")
            return
        state["packages"][label] = ids
        state["package_records"][label] = record
        self.record_event(state, path, "package_created", record)

    def adjudication_schema(self, candidate_ids):
        """The adjudicator's strict output schema for one call."""
        return {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "disputed_proposition",
                "decision",
                "candidate",
                "deciding_unit",
                "deciding_quote",
                "defer_reason",
                "missing_proposition",
            ],
            "properties": {
                "disputed_proposition": {"type": "string"},
                "decision": {"type": "string", "enum": ["select", "defer"]},
                "candidate": {"type": "string", "enum": list(candidate_ids) + [""]},
                "deciding_unit": {"type": "string"},
                "deciding_quote": {"type": "string"},
                "defer_reason": {
                    "type": "string",
                    "enum": ["", "missing_information", "disputed_interpretation"],
                },
                "missing_proposition": {"type": "string"},
            },
        }

    def render_evidence(self, ctx, ids, P):
        """Rendered passages in source order."""
        return render_passages([_unit_map(ctx)[i] for i in order_evidence(ctx, ids)], P)

    def is_assertive(self, outcome):
        """A valid Entailment or Contradiction answer with citations."""
        return (
            bool(outcome)
            and outcome.get("status") == "ok"
            and (outcome.get("answer") in ("Entailment", "Contradiction"))
            and bool(outcome.get("citations"))
        )

    async def check_citations(self, ctx, cand, P, requests):
        """Citation check: the other family decides from the candidate's cited passages only (diagnostic)."""
        cited = [i for i in cand.get("citations", []) if i in _unit_map(ctx)]
        if cand.get("invalid_citations"):
            return {"status": "not_applicable", "reason": "invalid_candidate_citations"}
        if not (self.is_assertive(cand) and cited):
            return {"status": "not_applicable"}
        return await self.read_hypothesis(
            ctx, other_reader_family(ctx, P), self.CIT_TASK, cited, P, requests, "CIT"
        )

    async def challenge_candidate(self, ctx, cand, ids, P, requests):
        """Counterexample challenge by the other family (diagnostic)."""
        if not self.is_assertive(cand):
            return {"status": "not_applicable"}
        return await self.read_hypothesis(
            ctx,
            other_reader_family(ctx, P),
            self.COUNTER_TASK,
            ids,
            P,
            requests,
            "COUNTER",
            {"concluded_label": cand["answer"]},
        )

    def infer_element_label(self, elements):
        """Historical heuristic, not a logically sufficient entailment procedure."""
        applicable = [e for e in elements if e["status"] != "not_applicable"]
        if any((e["status"] == "contradicted" for e in applicable)):
            return "Contradiction"
        if any((e["status"] == "unresolved" for e in applicable)) or not applicable:
            return "NotMentioned"
        return "Entailment"

    async def check_inference(self, ctx, ids, P, requests):
        user = canonical_json(
            {
                "task": self.INFER_TASK,
                "hypothesis": ctx.hypothesis,
                "passages": self.render_evidence(ctx, ids, P),
            }
        )
        messages = (
            ChatMessage("system", P.prompts.common_answering_system),
            ChatMessage("user", user),
        )
        req = _model_request(
            model_spec_for(P, ctx.family), messages, "inference_check", self.INFER_SCHEMA, None, 600
        )
        response = await requests.model(req, ctx, "revision", "INFER")
        return {
            **self.parse_inference(ctx, ids, response),
            "request_key": request_key(req),
            "reader_family": ctx.family,
            "usage": response.usage.to_dict(),
        }

    async def read_and_check_initial(self, ctx, state, P, requests, path):
        ids = state["packages"]["E0"]
        other = other_reader_family(ctx, P)
        await self.run_component(
            state,
            "PLAIN_E0",
            lambda: self.read_hypothesis(
                ctx, ctx.family, self.PLAIN_TASK, ids, P, requests, "PLAIN"
            ),
            path,
        )
        await self.run_component(
            state,
            "VAL_E0",
            lambda: self.read_hypothesis(ctx, other, self.PLAIN_TASK, ids, P, requests, "VAL"),
            path,
        )
        await self.run_component(
            state, "CIT_A0", lambda: self.check_citations(ctx, state["A0"], P, requests), path
        )
        await self.run_component(
            state, "INFER_E0", lambda: self.check_inference(ctx, ids, P, requests), path
        )

    def validate_candidate_format(self, cand, ids):
        reasons = []
        if cand.get("status") != "ok":
            reasons.append("response_or_parse_failed")
        if cand.get("answer") not in LABELS:
            reasons.append("invalid_label")
        cites = cand.get("citations", [])
        if not isinstance(cites, (list, tuple)) or any((not isinstance(x, str) for x in cites)):
            reasons.append("invalid_citation_shape")
            cites = []
        if not set(cites) <= set(ids):
            reasons.append("citation_outside_package")
        if cand.get("invalid_citations"):
            reasons.append("invalid_citations")
        if cand.get("answer") in ("Entailment", "Contradiction") and (not cites):
            reasons.append("assertion_without_citation")
        return (not reasons, sorted(set(reasons)))

    def structural_gaps(self, ctx, ids, P):
        """Structural gaps deduplicated by (source, target)."""
        seen, gaps = (set(), [])
        for g in check_evidence_structure(ctx, ids, P)["gaps"]:
            key = (g.get("source_id"), g.get("target_id"))
            if g.get("target_id") and key not in seen and (g["target_id"] not in ids):
                seen.add(key)
                gaps.append(g)
        return gaps

    async def generate_candidates(self, ctx, state, pkg, P, requests, path):
        """Full-package readings are candidates; subset/challenge/inference outputs are diagnostics."""
        ids = state["packages"][pkg]
        other = other_reader_family(ctx, P)
        await self.run_component(
            state,
            f"PLAIN_{pkg}",
            lambda: self.read_hypothesis(
                ctx, ctx.family, self.PLAIN_TASK, ids, P, requests, "PLAIN"
            ),
            path,
        )
        await self.run_component(
            state,
            f"STRUCT_{pkg}",
            lambda: self.read_hypothesis(
                ctx, ctx.family, self.STRUCT_TASK, ids, P, requests, "STRUCT"
            ),
            path,
        )
        await self.run_component(
            state,
            f"VAL_{pkg}",
            lambda: self.read_hypothesis(ctx, other, self.PLAIN_TASK, ids, P, requests, "VAL"),
            path,
        )
        await self.run_component(
            state, f"INFER_{pkg}", lambda: self.check_inference(ctx, ids, P, requests), path
        )
        names = [f"PLAIN_{pkg}", f"STRUCT_{pkg}"] + (["A0"] if pkg == "E0" else [])
        for name in names:
            cand = state["A0"] if name == "A0" else state["components"][name]
            await self.run_component(
                state, f"CIT_{name}", lambda c=cand: self.check_citations(ctx, c, P, requests), path
            )
            await self.run_component(
                state,
                f"COUNTER_{name}",
                lambda c=cand: self.challenge_candidate(ctx, c, ids, P, requests),
                path,
            )
            if self.jev_advisory:
                await self.run_component(
                    state,
                    f"JEV_{name}",
                    lambda c=cand: self.jev_candidate_check(ctx, c, ids, P, requests),
                    path,
                )
        return names + [f"VAL_{pkg}"]

    async def jev_candidate_check(self, ctx, cand, ids, P, requests):
        if not cand or not self.validate_candidate_format(cand, ids)[0]:
            return {"status": "not_applicable"}
        req = make_jev_request(
            self.spec,
            "candidate_check",
            "Test the candidate answer against the passages, seeking the opposite label.",
            {
                "hypothesis": ctx.hypothesis,
                "evidence": self.render_evidence(ctx, ids, P),
                "answer": cand["answer"],
                "citations": cand.get("citations", []),
            },
            {
                "accept": "Supported by these passages.",
                "reject": "Not supported or contradicted.",
                "review": "Cannot be settled from these passages.",
            },
        )
        try:
            d, key = await requests.jev(req, ctx, "JEVADV")
            return {
                "status": "ok",
                "choice": d.choice,
                "request_key": key,
                "probabilities": dict(d.probabilities),
            }
        except ModelOutputError as exc:
            return {
                "status": "failed",
                "message": str(exc)[:500],
                "request_key": jev_request_key(req),
            }

    def candidate_record(self, state, name, pkg):
        c = state["components"]
        cand = state["A0"] if name == "A0" else c[name]
        ids = state["packages"][pkg]
        valid, reasons = self.validate_candidate_format(cand, ids)
        validator_name = f"PLAIN_{pkg}" if name == f"VAL_{pkg}" else f"VAL_{pkg}"
        val = c.get(validator_name) or {}
        val_valid = self.validate_candidate_format(val, ids)[0]
        blind = val.get("answer") if val_valid else None
        cit, counter, infer, jev = (
            c.get(f"CIT_{name}") or {},
            c.get(f"COUNTER_{name}") or {},
            c.get(f"INFER_{pkg}") or {},
            c.get(f"JEV_{name}") or {},
        )
        objections = []
        if blind is not None and blind != cand.get("answer"):
            objections.append(
                {
                    "kind": "blind_disagreement",
                    "answer": blind,
                    "rationale": val.get("rationale", ""),
                    "request_key": val.get("request_key"),
                }
            )
        if cit.get("status") == "ok" and cit.get("answer") != cand.get("answer"):
            objections.append(
                {
                    "kind": "citation_check_disagreement",
                    "answer": cit["answer"],
                    "rationale": cit.get("rationale", ""),
                    "request_key": cit.get("request_key"),
                }
            )
        if counter.get("status") == "ok" and counter.get("answer") != cand.get("answer"):
            objections.append(
                {
                    "kind": "counterexample_disagreement",
                    "answer": counter["answer"],
                    "rationale": counter.get("rationale", ""),
                    "request_key": counter.get("request_key"),
                }
            )
        if infer.get("status") == "ok" and any(
            (
                infer.get(k)
                for k in ("flag_unresolved", "flag_inconsistent", "flag_unverified_quote")
            )
        ):
            objections.append({"kind": "inference_check", "request_key": infer.get("request_key")})
        if jev.get("choice") in ("reject", "review"):
            objections.append(
                {
                    "kind": "jev_advisory",
                    "choice": jev["choice"],
                    "request_key": jev.get("request_key"),
                }
            )
        if cand.get("insufficient"):
            objections.append({"kind": "reader_insufficient_package"})
        package_hash = state.get("package_records", {}).get(pkg, {}).get("package_hash")
        return {
            "candidate_id": hash_json(
                [state["case_id"], state["family"], name, package_hash, cand.get("request_key")]
            ),
            "name": name,
            "package": pkg,
            "package_hash": package_hash,
            "answer": cand.get("answer"),
            "citations": cand.get("citations", []),
            "rationale": cand.get("rationale", ""),
            "request_key": cand.get("request_key"),
            "reader_family": cand.get("reader_family", state["family"]),
            "valid": valid,
            "invalid_reasons": reasons,
            "validator": {
                "name": validator_name,
                "valid": val_valid,
                "answer": blind,
                "rationale": val.get("rationale", ""),
                "request_key": val.get("request_key"),
                "reader_family": val.get("reader_family"),
            },
            "support": blind is not None and blind == cand.get("answer"),
            "objection": next((o for o in objections if o["kind"] == "blind_disagreement"), None),
            "objections": objections,
            "citation_check": cit,
            "counterexample": counter,
            "inference": infer,
            "jev_advice": jev,
            "insufficient": bool(cand.get("insufficient")),
        }

    def trace_path(self, out, ctx):
        return Path(out) / "v5_rows" / f"{hash_json([ctx.case_id, ctx.family])[:24]}.json"
