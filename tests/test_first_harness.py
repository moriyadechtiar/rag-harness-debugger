"""Exercise the first paper controller, including its historical acceptance defects."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from test_harness import ScriptedRequests, fixture

from ragharnessdebugger.harness import FirstHarness
from ragharnessdebugger.harness.core import canonical_json
from ragharnessdebugger.harness.evidence import ModelOutputError
from ragharnessdebugger.harness.jev import JevDecision, jev_request_key


class FirstRequests(ScriptedRequests):
    def __init__(self, uid, *, decision="select", add=None, edit=False, objecting=False):
        super().__init__(uid)
        self.decision, self.add, self.edit, self.objecting = decision, add, edit, objecting

    async def model(self, request, ctx, stage, arm):
        response = await super().model(request, ctx, stage, arm)
        value = json.loads(response.text)
        if request.schema_name == "inference_check":
            for element in value["elements"]:
                element.update(
                    status="supported", unit_id=self.uid, quote="keep the information secret"
                )
        elif request.schema_name == "adjudication":
            if self.decision == "invalid":
                value = {}
            elif self.decision == "defer" and self.adjudications == 1:
                value.update(
                    defer_reason="missing_information",
                    missing_proposition="Must copies be destroyed?",
                )
            else:
                candidates = json.loads(request.messages[-1].content)["candidates"]
                selected = next(c for c in candidates if c["label"] == "Entailment")
                value.update(
                    decision="select",
                    candidate=selected["id"],
                    deciding_unit=self.uid,
                    deciding_quote="keep the information secret",
                    defer_reason="",
                    missing_proposition="",
                    # The first controller requires this even for a selection.
                    disputed_proposition="Must information remain secret?",
                )
        elif self.objecting and arm == "VAL":
            value.update(answer="Contradiction")
        raw = canonical_json(value)
        return replace(response, raw_json=raw, text=raw)

    async def jev(self, request, ctx, arm):
        self.calls.append((request, arm))
        if arm == "SELECT":
            choice = "add_" + self.add if self.edit else "keep"
        elif arm == "RESIDUAL" and self.add:
            choice = self.add if self.add in request.option_keys else "none"
        else:
            choice = "none" if "none" in request.option_keys else request.option_keys[0]
        return JevDecision(
            "ok", choice, tuple((k, float(k == choice)) for k in request.option_keys)
        ), jev_request_key(request)


def initial_row(uid, answer="NotMentioned"):
    return {
        "answer": answer,
        "status": "ok",
        "unit_ids": [uid],
        "draft": {
            "answer": answer,
            "status": "ok",
            "citations": [uid] if answer != "NotMentioned" else [],
            "rationale": "Initial reading.",
        },
    }


class FirstHarnessTests(unittest.TestCase):
    def execute(self, requests, *, answer="NotMentioned", engine=None):
        config, ctx, uid = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            engine = engine or FirstHarness(jev_advisory=False)
            result = asyncio.run(
                engine.run_repair(
                    ctx, initial_row(uid, answer), "Entailment", config, requests, Path(tmp)
                )
            )
            calls = len(requests.calls)
            resumed = asyncio.run(
                engine.run_repair(
                    ctx, initial_row(uid, answer), "Entailment", config, requests, Path(tmp)
                )
            )
            self.assertEqual(result, resumed)
            self.assertEqual(len(requests.calls), calls)
            return result

    def test_agreeing_readings_close_gate_without_adjudication(self):
        _, _, uid = fixture()
        requests = FirstRequests(uid)
        result = self.execute(requests, answer="Entailment")
        self.assertFalse(result["gate"]["open"])
        self.assertEqual(result["final"]["path"], "gate_closed")
        self.assertEqual(requests.adjudications, 0)
        self.assertNotIn("SELECT", result["components"])

    def test_first_controller_can_accept_a_candidate_despite_blind_reader_objection(self):
        _, _, uid = fixture()
        result = self.execute(FirstRequests(uid, objecting=True))
        self.assertEqual(result["final"]["answer"], "Entailment")
        self.assertEqual(result["final"]["path"], "adjudicated")
        self.assertTrue(result["final"]["overrode_objection"])
        self.assertEqual(result["final"]["package"], "E0")

    def test_invalid_adjudication_retains_initial_answer(self):
        _, _, uid = fixture()
        result = self.execute(FirstRequests(uid, decision="invalid"))
        self.assertEqual(result["final"]["answer"], "NotMentioned")
        self.assertEqual(result["final"]["path"], "adjudication_invalid")
        self.assertEqual(result["components"]["ADJ_main"]["reason"], "invalid output schema")

    def test_evidence_edit_creates_e1_and_validated_candidates(self):
        _, ctx, uid = fixture()
        added = next(u.unit_id for u in ctx.units if "must be destroyed" in u.text)
        result = self.execute(FirstRequests(uid, add=added, edit=True))
        self.assertIn(added, result["packages"]["E1"])
        self.assertEqual(result["components"]["SELECT"]["status"], "edited")
        self.assertGreater(result["acquisition_spent"], 0)
        self.assertLessEqual(result["acquisition_spent"], 600)
        self.assertTrue(any(r["package"] == "E1" and r["valid"] for r in result["records_main"]))

    def test_missing_information_retrieves_e2_then_readjudicates(self):
        _, ctx, uid = fixture()
        added = next(u.unit_id for u in ctx.units if "must be destroyed" in u.text)
        requests = FirstRequests(uid, decision="defer", add=added)
        result = self.execute(requests)
        self.assertEqual(result["decision_main"]["path"], "defer_missing_information")
        self.assertEqual(result["loop"]["status"], "retrieved")
        self.assertEqual(result["loop"]["parent"], "E0")
        self.assertIn(added, result["packages"]["E2"])
        self.assertEqual(result["final"]["answer"], "Entailment")
        self.assertEqual(requests.adjudications, 2)

    def test_empty_retrieval_keeps_deferral_and_does_not_readjudicate(self):
        _, _, uid = fixture()
        requests = FirstRequests(uid, decision="defer")
        result = self.execute(requests)
        self.assertEqual(result["loop"]["status"], "nothing_feasible")
        self.assertNotIn("E2", result["packages"])
        self.assertEqual(result["final"]["answer"], "NotMentioned")
        self.assertEqual(requests.adjudications, 1)

    def test_evidence_selector_failure_and_no_options_are_explicit(self):
        config, ctx, uid = fixture()
        engine = FirstHarness()
        empty = {"gaps": [], "residual": {}, "distraction": {}}
        requests = FirstRequests(uid)
        result = asyncio.run(engine.repair_evidence(ctx, [uid], empty, config, requests))
        self.assertEqual(result["status"], "no_options")
        self.assertEqual(requests.calls, [])
        added = next(u.unit_id for u in ctx.units if "must be destroyed" in u.text)

        class FailedRanking:
            async def jev(self, *args):
                raise ModelOutputError("Malformed ranking")

        result = asyncio.run(
            engine.repair_evidence(
                ctx, [uid], {**empty, "residual": {added: 1}}, config, FailedRanking()
            )
        )
        self.assertEqual(result["status"], "selector_failed")
        self.assertIsNone(result["ids"])
        self.assertEqual(result["acquisition_spent"], 0)

    def test_first_decoder_preserves_unused_field_and_quote_checks(self):
        _, ctx, uid = fixture()
        engine = FirstHarness()
        state = {"packages": {"E0": [uid]}}
        records = [{"name": "plain", "valid": True, "answer": "Entailment", "package": "E0"}]
        value = {
            "decision": "select",
            "candidate": "C1",
            "deciding_unit": uid,
            "deciding_quote": "keep the information secret",
            "defer_reason": "",
            "missing_proposition": "",
            "disputed_proposition": "",
        }

        def decode(raw):
            return engine.decode_adjudication(ctx, state, raw, {"plain": "C1"}, records)

        self.assertEqual(decode(value)["reason"], "missing disputed proposition")
        value["disputed_proposition"] = "Unused for a selection."
        self.assertEqual(decode(value)["decision"], "select")
        self.assertEqual(
            decode({**value, "deciding_quote": "text absent from the contract"})["decision"],
            "invalid",
        )
        self.assertEqual(
            decode({**value, "candidate": "C99"})["reason"], "unknown or invalid candidate"
        )
