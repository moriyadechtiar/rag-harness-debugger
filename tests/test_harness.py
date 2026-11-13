"""Exercise actual controller branches without notebooks, paper data or network calls."""

import asyncio
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

try:
    from ragharnessdebugger.audit.rules import digest
    from ragharnessdebugger.harness import FirstHarness, RevisedHarness
    from ragharnessdebugger.harness.core import (
        AdapterResponse,
        CaseContext,
        FreezeConfig,
        HarnessConfig,
        ModelsConfig,
        ModelSpec,
        ProtocolConfig,
        UsageRecord,
        _answer_request,
        build_graph,
        canonical_json,
        default_prompts_config,
        provider_request_payload,
        request_key,
        segment_source,
    )
    from ragharnessdebugger.harness.evidence import retrieve_and_read
    from ragharnessdebugger.harness.jev import JevDecision, jev_request_key
    from ragharnessdebugger.harness.transport import CacheBoundary, FrozenRequests
except ModuleNotFoundError as error:
    if error.name == "numpy":
        raise unittest.SkipTest("Install the harness extra") from error
    raise


def fixture():
    models = tuple(
        ModelSpec(
            family,
            family,
            "synthetic-" + family,
            "chat.completions",
            "synthetic",
            "2026-01-01",
            0,
            0,
            0,
        )
        for family in ("openai", "gemini")
    )
    config = HarnessConfig(
        ProtocolConfig(),
        ModelsConfig(models),
        default_prompts_config(),
        FreezeConfig("3.1", "full", True, 500, 0.8),
    )
    text = "1. Confidentiality\nThe recipient must keep the information secret.\n\n2. Copies\nCopies must be destroyed.\n"
    units = tuple(segment_source(text, config))
    graph = build_graph(text, units, config)
    ctx = CaseContext(
        "synthetic",
        "1",
        "synthetic.txt",
        text,
        "h1",
        "The recipient must keep information secret.",
        "synthetic:1:h1",
        graph.doc_hash,
        "openai",
        units,
        graph,
    )
    uid = next(u.unit_id for u in units if "recipient" in u.text)
    return config, ctx, uid


class ScriptedRequests:
    def __init__(self, uid, *, defer=False):
        self.uid, self.defer = uid, defer
        self.calls = []
        self.adjudications = 0

    async def model(self, request, ctx, stage, arm):
        self.calls.append((request, arm))
        if request.schema_name == "inference_check":
            value = {
                "label": "Entailment",
                "elements": [
                    {"element": e, "status": "not_applicable", "unit_id": "", "quote": ""}
                    for e in ("actor", "action", "object", "modality", "quantifier", "condition")
                ],
            }
        elif request.schema_name == "adjudication":
            self.adjudications += 1
            value = {
                "decision": "defer",
                "candidate": "",
                "deciding_unit": "",
                "deciding_quote": "",
                "defer_reason": "disputed_interpretation",
                "missing_proposition": "",
                "disputed_proposition": "Must information remain secret?",
            }
        else:
            value = {
                "answer": "Entailment",
                "citations": [self.uid],
                "rationale": "The recipient must keep the information secret.",
            }
            if request.schema_name == "initial":
                value["followup_query"] = ""
                value.pop("rationale")
        return AdapterResponse(
            "ok",
            canonical_json(value),
            canonical_json(value),
            None,
            UsageRecord(),
            request.model,
            request.model,
            0,
            "synthetic",
        )

    async def jev(self, request, ctx, arm):
        self.calls.append((request, arm))
        choice = "none" if "none" in request.option_keys else request.option_keys[0]
        return JevDecision(
            "ok", choice, tuple((k, float(k == choice)) for k in request.option_keys)
        ), jev_request_key(request)


class HarnessTests(unittest.TestCase):
    def test_runtime_guards_remain_enabled_under_optimization(self):
        script = r"""import asyncio
import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from test_harness import FirstHarness, RevisedHarness, ScriptedRequests, fixture
from test_first_harness import initial_row
from ragharnessdebugger.harness.evidence import order_evidence
from ragharnessdebugger.harness.jev import JevRequest, parse_jev_decision

check = unittest.TestCase()
config, ctx, uid = fixture()
request = type("Request", (), {"schema_name": "inference_check", "model": "synthetic"})()
response = asyncio.run(ScriptedRequests(uid).model(request, ctx, "test", "test"))
valid = json.loads(response.text)
invalid = []
for field, value in (("label", "unknown"), ("extra", True), ("elements", [])):
    invalid.append({**valid, field: value})
for field, value in (("element", "unknown"), ("status", "unknown"), ("quote", 42), ("unit_id", [])):
    value_with_bad_element = copy.deepcopy(valid)
    value_with_bad_element["elements"][0][field] = value
    invalid.append(value_with_bad_element)

for controller in (FirstHarness, RevisedHarness):
    engine = controller()
    check.assertEqual(engine.parse_inference(ctx, [uid], response)["status"], "ok")
    for value in invalid:
        bad = replace(response, text=json.dumps(value))
        check.assertEqual(engine.parse_inference(ctx, [uid], bad)["status"], "invalid_schema")
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)
        row = initial_row(uid, answer="Entailment")
        requests = ScriptedRequests(uid)
        state = asyncio.run(engine.run_repair(ctx, row, "Entailment", config, requests, output))
        call_count = len(requests.calls)
        path = engine.trace_path(output, ctx)
        for field, message in (("input_hash", "input/version"), ("version", "input/version"), ("implementation_hash", "implementation")):
            path.write_text(json.dumps({**state, field: "tampered"}), encoding="utf-8")
            with check.assertRaisesRegex(ValueError, "Resume " + message + " mismatch"):
                asyncio.run(engine.run_repair(ctx, row, "Entailment", config, requests, output))
        check.assertEqual(len(requests.calls), call_count)
        broken = {"components": {}, "package_records": {"E0": {"package_hash": "wrong"}}}
        with check.assertRaisesRegex(ValueError, "saved package"):
            engine.record_evidence_package(ctx, broken, "E0", [uid], None, config, path)
with check.assertRaisesRegex(ValueError, "Non-source ID"):
    order_evidence(ctx, ["not-a-source-unit"])
jev = JevRequest("synthetic", "synthetic", "q", "choose", "state", ("a",), ("A",), 1)
malformed = replace(response, raw_json=json.dumps({"answers": {"q": {"choice": []}}}))
check.assertEqual(parse_jev_decision(malformed, jev).status, "invalid_args")
print("runtime guards passed")
"""
        for flags in ([], ["-O"]):
            with self.subTest(flags=flags):
                result = subprocess.run(
                    [sys.executable, *flags, "-c", script],
                    cwd=Path(__file__).parent,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "runtime guards passed")

    def test_run_rejects_unexpected_configuration_without_traceback_or_output_directory(self):
        config, _, _ = fixture()
        valid = json.loads(json.dumps(asdict(config)))
        cases = [
            ({}, "harness"),
            ({"harness": []}, "harness"),
            ({"harness": {**valid, "protocol": []}}, "harness.protocol"),
            ({"harness": {**valid, "models": {"models": [{}]}}}, "harness.models"),
            ({"harness": {**valid, "prompts": {}}}, "harness.prompts"),
            ({"harness": {**valid, "freeze": {"manifest_hashes": None}}}, "harness.freeze"),
            ({"harness": {**valid, "root": None}}, "harness.root"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "run"
            source.mkdir()
            output = Path(tmp) / "output"
            for value, section in cases:
                with self.subTest(section=section, value=value):
                    (source / "v5_config_snapshot.json").write_text(
                        json.dumps(value), encoding="utf-8"
                    )
                    process = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "ragharnessdebugger",
                            "rerun",
                            str(source),
                            "--project-root",
                            tmp,
                            "--output",
                            str(output),
                        ],
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(process.returncode, 1, process.stderr)
                    self.assertIn(section, process.stderr)
                    self.assertNotIn("Traceback", process.stderr)
                    self.assertEqual(process.stdout, "")
                    self.assertFalse(output.exists())

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "Install the harness extra")
    def test_initial_retrieval_verifier_detects_pool_and_request_drift(self):
        path = Path(__file__).resolve().parents[1] / "maintainers/verify_initial_retrieval.py"
        spec = importlib.util.spec_from_file_location("verify_initial_retrieval", path)
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        config, ctx, uid = fixture()
        engine = FirstHarness()
        draft, receipt, _, selection = asyncio.run(
            retrieve_and_read(ctx, config, engine.spec, ScriptedRequests(uid))
        )
        row = {
            "initial_selection": selection,
            "unit_ids": list(receipt.final_unit_ids),
            "draft": asdict(draft),
        }
        self.assertEqual(
            verifier.compare_initial_row(ctx, config, engine.spec, row)["status"], "match"
        )
        wrong_pool = {**row, "initial_selection": {**selection, "candidate_ids": []}}
        result = verifier.compare_initial_row(ctx, config, engine.spec, wrong_pool)
        self.assertEqual(result["differing_fields"], ["candidate_ids"])
        wrong_request = {**row, "draft": {**row["draft"], "request_key": "0" * 64}}
        result = verifier.compare_initial_row(ctx, config, engine.spec, wrong_request)
        self.assertEqual(result["differing_fields"], ["initial_request_key"])
        result = verifier.compare_initial_row(ctx, config, engine.spec, {})
        self.assertEqual(
            result, {"status": "unverifiable", "reason": "initial_candidate_pool_not_recorded"}
        )

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "Install the harness extra")
    def test_new_pipeline_is_auditable_and_cli_reexecutes_it_without_inference(self):
        from ragharnessdebugger.audit import FrozenRun, audit_run
        from ragharnessdebugger.harness.pipeline import run_cases

        config, ctx, uid = fixture()
        scripted = ScriptedRequests(uid)

        async def reader(request):
            return await scripted.model(request, ctx, "initial", "synthetic")

        async def jev(request):
            choice = next(
                (key for key in request.option_keys if key == uid), request.option_keys[0]
            )
            payload = {
                "answers": {
                    request.question_id: {
                        "choice": choice,
                        "probabilities": {key: float(key == choice) for key in request.option_keys},
                    }
                }
            }
            return AdapterResponse(
                "ok",
                canonical_json(payload),
                choice,
                None,
                UsageRecord(),
                request.model,
                request.model,
                0,
                "synthetic-jev",
            )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "new"
            states = asyncio.run(
                run_cases(
                    [ctx, replace(ctx, family="gemini")], config, output, reader=reader, jev=jev
                )
            )
            self.assertEqual(len(states), 2)
            self.assertTrue(all(s["done"] for s in states))
            run = FrozenRun(output, project_root=tmp)
            self.assertEqual(run.file_issues, [])
            audited = audit_run(run)
            self.assertEqual(
                [
                    f["code"]
                    for f in audited["findings"]
                    if f["type"] in {"violation", "unverifiable"}
                ],
                [],
            )
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ragharnessdebugger",
                    "rerun",
                    str(output),
                    "--project-root",
                    tmp,
                    "--output",
                    str(Path(tmp) / "rerun"),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads(process.stdout)
            self.assertEqual(result["matches"], 2)
            self.assertEqual(result["new_inference_calls"], 0)
            missing_key = states[0]["components"]["PLAIN_E0"]["request_key"]
            (output / "v5_provenance/requests" / (missing_key + ".json")).unlink()
            boundary = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ragharnessdebugger",
                    "rerun",
                    str(output),
                    "--project-root",
                    tmp,
                    "--output",
                    str(Path(tmp) / "boundary"),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(boundary.returncode, 2, boundary.stderr)
            self.assertGreater(json.loads(boundary.stdout)["cache_boundaries"], 0)
            self.assertNotIn("Traceback", boundary.stderr)

    def test_interrupted_inference_is_not_silently_resubmitted(self):
        from ragharnessdebugger.harness.clients import RecordingRequests

        config, ctx, _ = fixture()
        count = 0

        async def fail(request):
            nonlocal count
            count += 1
            raise TimeoutError("synthetic transport interruption")

        request = _answer_request(config, ctx.family, "revision", "test")
        with tempfile.TemporaryDirectory() as tmp:
            client = RecordingRequests(tmp, RevisedHarness(), reader=fail, jev=fail)
            with self.assertRaises(TimeoutError):
                asyncio.run(client.model(request, ctx, "revision", "PLAIN"))
            with self.assertRaisesRegex(ValueError, "outcome unknown"):
                asyncio.run(client.model(request, ctx, "revision", "PLAIN"))
            self.assertEqual(count, 1)

    def test_first_decoder_defect_and_revised_behavior_are_preserved(self):
        _, ctx, uid = fixture()
        raw = {
            "decision": "defer",
            "candidate": "",
            "deciding_unit": "",
            "deciding_quote": "",
            "defer_reason": "disputed_interpretation",
            "missing_proposition": "",
            "disputed_proposition": "Must information remain secret?",
        }
        state = {"packages": {"E0": [uid]}}
        first = FirstHarness().decode_adjudication(ctx, state, raw, {}, [])
        revised = RevisedHarness().decode_adjudication(ctx, state, raw, {}, [])
        raw["candidate"] = "unused"
        first = FirstHarness().decode_adjudication(ctx, state, raw, {}, [])
        revised = RevisedHarness().decode_adjudication(ctx, state, raw, {}, [])
        self.assertEqual(first["decision"], "invalid")
        self.assertEqual(revised["decision"], "defer")

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "Install the harness extra")
    def test_focused_branch_does_not_create_candidates_and_resume_makes_no_calls(self):
        config, ctx, uid = fixture()
        requests = ScriptedRequests(uid, defer=True)
        row = {
            "answer": "NotMentioned",
            "status": "ok",
            "unit_ids": [uid],
            "draft": {
                "answer": "NotMentioned",
                "citations": [],
                "rationale": "No obligation identified.",
                "status": "ok",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            engine = RevisedHarness(jev_advisory=False)
            result = asyncio.run(
                engine.run_repair(ctx, row, "Entailment", config, requests, Path(tmp))
            )
            self.assertEqual(result["loop_requested"]["branch"], "disputed_interpretation")
            self.assertEqual(requests.adjudications, 2)
            self.assertEqual(result["records_main"], result["records_loop"])
            self.assertIn("FOCUS_OWN", result["components"])
            self.assertIn("FOCUS_OTHER", result["components"])
            self.assertTrue(result["final"]["unresolved"])
            calls = len(requests.calls)
            resumed = asyncio.run(
                engine.run_repair(ctx, row, "Entailment", config, requests, Path(tmp))
            )
            self.assertEqual(result, resumed)
            self.assertEqual(calls, len(requests.calls))
            # Hash-linked events must describe the actual new execution.
            previous = None
            for event in result["events"]:
                self.assertEqual(event["previous"], previous)
                self.assertEqual(
                    event["event_hash"],
                    digest({k: v for k, v in event.items() if k != "event_hash"}),
                )
                previous = event["event_hash"]

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "Install the harness extra")
    def test_initial_retrieval_and_reader_execute_from_source_text(self):
        config, ctx, uid = fixture()
        requests = ScriptedRequests(uid)
        draft, receipt, keys, selection = asyncio.run(
            retrieve_and_read(ctx, config, RevisedHarness().spec, requests)
        )
        self.assertEqual(draft.status, "ok")
        self.assertEqual(draft.answer, "Entailment")
        self.assertIn(uid, receipt.final_unit_ids)
        self.assertLessEqual(receipt.initial_proxy_tokens, 800)
        self.assertTrue(keys)
        self.assertTrue(selection["candidate_ids"])

    def test_cache_rejects_unverified_or_different_requests(self):
        config, ctx, _ = fixture()
        request = _answer_request(config, ctx.family, "revision", "test")
        key = request_key(request)
        fake = Mock(name="source")
        fake.name = "synthetic"
        with tempfile.TemporaryDirectory() as tmp:
            requests = FrozenRequests(fake, Path(tmp), RevisedHarness())
            for record in (
                {"status": "missing_metadata"},
                {"status": "verified", "request_identity_recomputed": False},
                {
                    "status": "verified",
                    "request_identity_recomputed": True,
                    "request": {"different": True},
                },
            ):
                fake.response.return_value = record
                with self.subTest(record=record), self.assertRaises(CacheBoundary) as error:
                    asyncio.run(requests.model(request, ctx, "revision", "PLAIN"))
                self.assertEqual(error.exception.request_key, key)
            self.assertEqual(requests.calls, 0)

    def test_cache_archives_verified_unicode_response(self):
        config, ctx, uid = fixture()
        request = _answer_request(config, ctx.family, "revision", "curly “quotes”")
        response = asyncio.run(ScriptedRequests(uid).model(request, ctx, "revision", "PLAIN"))
        fake = Mock()
        fake.name = "synthetic"
        fake.response.return_value = {
            "status": "verified",
            "request_identity_recomputed": True,
            "request": provider_request_payload(request),
            "response": response.to_dict(),
            "raw_hash": "f" * 64,
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            requests = FrozenRequests(fake, output, RevisedHarness())
            got = asyncio.run(requests.model(request, ctx, "revision", "PLAIN"))
            self.assertEqual(got, response)
            raw = output / "v5_provenance/raw" / (request_key(request) + ".json")
            self.assertEqual(
                json.loads(raw.read_text(encoding="utf-8"))["request"],
                provider_request_payload(request),
            )
            changed = replace(request, output_token_cap=request.output_token_cap + 1)
            with self.assertRaises(CacheBoundary):
                asyncio.run(requests.model(changed, ctx, "revision", "PLAIN"))
