"""Live wire contracts and resume behavior with an in-memory HTTP transport."""

import asyncio
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if not importlib.util.find_spec("openai") or not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Install the live extra")

import httpx

from ragharnessdebugger.audit import FrozenRun, audit_run
from ragharnessdebugger.cli import main
from ragharnessdebugger.harness.clients import (
    RequestNotAccepted,
    RequestOutcomeUnknown,
    retry_pending,
)
from ragharnessdebugger.harness.config import case_contexts, paper_config
from ragharnessdebugger.harness.core import _answer_request
from ragharnessdebugger.harness.live import run_contract
from ragharnessdebugger.harness.pipeline import run_cases
from ragharnessdebugger.harness.providers import LiveClients, normalized_usage

ENV = {key: "test-secret" for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY")}
TEXT = "1. Information\nInformation is confidential.\n\n2. Retention\nOne archival copy may be retained."
HYPOTHESIS = "The recipient may retain an archival copy."


async def no_sleep(seconds):
    pass


class Server:
    def __init__(self, failure=None):
        self.calls = []
        self.failure = failure
        self.rejections = 0

    def __call__(self, request):
        body = json.loads(request.content)
        self.calls.append((str(request.url), body))
        if self.failure == "rate_limit" and 4 <= len(self.calls) <= 6:
            self.rejections += 1
            return httpx.Response(
                429, json={"error": {"message": "slow down"}}, headers={"retry-after": "0"}
            )
        if self.failure == "unknown" and len(self.calls) == 4:
            raise httpx.ReadTimeout("response lost", request=request)
        if "questions" in body:
            answers = {}
            for key, question in body["questions"].items():
                options = question["criteria"]
                choice = "none" if "none" in options else next(iter(options))
                answers[key] = {
                    "choice": choice,
                    "probabilities": {k: float(k == choice) for k in options},
                }
            return httpx.Response(
                200,
                json={
                    "id": "jev-call",
                    "model": body["model"],
                    "answers": answers,
                    "usage": {"input_tokens": 20, "output_tokens": 4, "cost": 0.001},
                },
            )
        name = body["response_format"]["json_schema"]["name"]
        if name == "inference_check":
            answer = {
                "label": "NotMentioned",
                "elements": [
                    {"element": e, "status": "not_applicable", "unit_id": "", "quote": ""}
                    for e in ("actor", "action", "object", "modality", "quantifier", "condition")
                ],
            }
        else:
            answer = {"answer": "NotMentioned", "citations": []}
            answer["followup_query" if name == "initial" else "rationale"] = ""
        return httpx.Response(
            200,
            json={
                "id": "reader-call",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(answer)},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 40},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            },
        )


class LiveTests(unittest.TestCase):
    def test_diagnostic_failures_are_visible_in_cli_audit_and_cached_resume(self):
        from ragharnessdebugger.harness import providers

        actual = providers.LiveClients
        for command in ("run", "run-dataset"):
            for finish_reason, expected_status in (
                ("length", "truncated"),
                ("stop", "invalid_schema"),
            ):
                with (
                    self.subTest(command=command, status=expected_status),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    server = Server()

                    def respond(request):
                        response = server(request)
                        body = json.loads(request.content)
                        if (
                            "gemini" in body["model"]
                            and body.get("response_format", {}).get("json_schema", {}).get("name")
                            == "inference_check"
                        ):
                            raw = response.json()
                            raw["choices"][0]["finish_reason"] = finish_reason
                            raw["choices"][0]["message"]["content"] = '{"elements":['
                            return httpx.Response(200, json=raw)
                        return response

                    def factory(config):
                        return actual(config, environ=ENV, transport=httpx.MockTransport(respond))

                    root = Path(tmp)
                    contract = root / "contract.txt"
                    contract.write_text(TEXT, encoding="utf-8")
                    dataset = root / "dataset.json"
                    dataset.write_text(
                        json.dumps(
                            {
                                "hypotheses": {"h1": HYPOTHESIS},
                                "documents": [{"id": "example", "text": TEXT}],
                            }
                        ),
                        encoding="utf-8",
                    )
                    output = root / "run"
                    args = (
                        ["run", "--contract", str(contract), "--hypothesis", HYPOTHESIS]
                        if command == "run"
                        else ["run-dataset", str(dataset)]
                    ) + ["--output", str(output)]
                    results = []
                    with patch.object(providers, "LiveClients", factory):
                        for extra in ([], ["--resume"]):
                            stdout, stderr = io.StringIO(), io.StringIO()
                            with (
                                contextlib.redirect_stdout(stdout),
                                contextlib.redirect_stderr(stderr),
                            ):
                                self.assertEqual(main(args + extra), 0)
                            results.append(json.loads(stdout.getvalue()))
                            self.assertIn(
                                f"diagnostic INFER_E0 failed ({expected_status})", stderr.getvalue()
                            )
                            if not extra:
                                first_call_count = len(server.calls)
                    self.assertEqual(len(server.calls), first_call_count)
                    self.assertEqual(results[0]["results"], results[1]["results"])
                    self.assertEqual(results[0]["warnings"], results[1]["warnings"])
                    (warning,) = results[0]["warnings"]
                    self.assertEqual(warning["code"], "diagnostic_failure")
                    self.assertEqual(warning["family"], "gemini")
                    self.assertEqual(warning["stage"], "INFER_E0")
                    self.assertEqual(warning["status"], expected_status)
                    self.assertTrue(
                        (
                            output / "v5_provenance/requests" / (warning["request_key"] + ".json")
                        ).is_file()
                    )
                    audited = audit_run(FrozenRun(output, project_root=root))
                    failures = [f for f in audited["findings"] if f["code"] == "diagnostic_failure"]
                    self.assertEqual(len(failures), 1)
                    self.assertEqual(failures[0]["records"]["request_key"], warning["request_key"])
                    self.assertEqual(failures[0]["records"]["status"], expected_status)
                    self.assertFalse(
                        [
                            f
                            for f in audited["findings"]
                            if f["type"] in {"violation", "unverifiable"}
                        ]
                    )

    def test_dataset_cli_uses_live_clients_and_resumes_without_calls(self):
        from ragharnessdebugger.harness import providers

        server = Server()
        actual = providers.LiveClients
        dataset = Path(__file__).resolve().parents[1] / "examples/dataset.json"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "dataset-run"
            command = ["run-dataset", str(dataset), "--output", str(output), "--concurrency", "4"]
            with patch.object(
                providers,
                "LiveClients",
                side_effect=lambda cfg: actual(
                    cfg, environ=ENV, transport=httpx.MockTransport(server), sleep=no_sleep
                ),
            ):
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    code = main(command)
                self.assertEqual(code, 0, stderr.getvalue())
                result = json.loads(stdout.getvalue())
                self.assertEqual(result["executions"], 8)
                self.assertTrue(Path(result["labels"]).is_file())
                count = len(server.calls)
                self.assertEqual(count, result["recorded_requests"])
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    self.assertEqual(main(command + ["--resume"]), 0)
                self.assertEqual(len(server.calls), count)
            audited = audit_run(FrozenRun(output, project_root=tmp))
            self.assertEqual(len(audited["cases"]), 8)
            self.assertFalse(
                [f for f in audited["findings"] if f["type"] in {"violation", "unverifiable"}]
            )

    def test_live_clients_send_pinned_models_schemas_caps_and_jev_body(self):
        config = paper_config()
        server = Server()

        async def exercise():
            async with LiveClients(
                config, environ=ENV, transport=httpx.MockTransport(server), sleep=no_sleep
            ) as clients:
                for family in ("openai", "gemini"):
                    request = _answer_request(config, family, "revision", "Test")
                    response = await clients.reader(request)
                    self.assertEqual(response.status, "ok")
                    self.assertEqual(response.usage.input_tokens, 100)
                    self.assertEqual(response.usage.cached_input_tokens, 40)
                    self.assertTrue(response.usage.confirmed)
                    spec = next(m for m in config.models.models if m.family == family)
                    self.assertAlmostEqual(
                        response.usage.cost_usd,
                        (
                            60 * spec.input_per_million_usd
                            + 40 * spec.cached_input_per_million_usd
                            + 20 * spec.output_per_million_usd
                        )
                        / 1e6,
                    )
            self.assertEqual(server.calls[0][1]["max_completion_tokens"], 300)
            self.assertEqual(server.calls[1][1]["max_completion_tokens"], 300)
            self.assertTrue(all("max_tokens" not in body for _, body in server.calls))
            self.assertEqual(server.calls[0][1]["reasoning_effort"], "none")
            self.assertEqual(server.calls[1][1]["reasoning_effort"], "minimal")
            self.assertTrue(
                all(body["response_format"]["json_schema"]["strict"] for _, body in server.calls)
            )

        asyncio.run(exercise())

    def test_usage_counts_total_only_reasoning_and_separates_reported_cost(self):
        spec = next(m for m in paper_config().models.models if m.family == "gemini")
        usage = {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1400}
        result = normalized_usage({"usage": usage}, spec)
        self.assertEqual(result.output_tokens, 400)
        self.assertEqual(result.reasoning_tokens, 350)
        self.assertTrue(result.confirmed)
        self.assertAlmostEqual(result.cost_usd, 0.0013)
        # Itemized reasoning already inside the output count is not charged twice.
        usage = {
            "input_tokens": 1000,
            "output_tokens": 400,
            "total_tokens": 1400,
            "output_tokens_details": {"reasoning_tokens": 350},
        }
        self.assertEqual(normalized_usage({"usage": usage}, spec), result)
        priced = normalized_usage({"usage": {"cost": 0.12}}, spec)
        self.assertFalse(priced.confirmed)
        self.assertEqual(priced.cost_usd, 0.12)
        self.assertFalse(normalized_usage({}, spec).confirmed)

    def test_failed_jev_ranking_is_visible_in_result_audit_and_resume(self):
        from ragharnessdebugger.harness import providers

        server = Server()
        actual = providers.LiveClients

        def respond(request):
            body = json.loads(request.content)
            if "initial_evidence" in body.get("questions", {}):
                server.calls.append((str(request.url), body))
                return httpx.Response(
                    200,
                    json={
                        "answers": {},
                        "usage": {"input_tokens": 20, "output_tokens": 4},
                    },
                )
            return server(request)

        def factory(config):
            return actual(
                config, environ=ENV, transport=httpx.MockTransport(respond), sleep=no_sleep
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = root / "contract.txt"
            contract.write_text(TEXT, encoding="utf-8")
            output = root / "run"
            stderr = io.StringIO()
            with (
                patch.object(providers, "LiveClients", factory),
                contextlib.redirect_stderr(stderr),
            ):
                result = asyncio.run(run_contract(contract, HYPOTHESIS, output))
                count = len(server.calls)
                resumed = asyncio.run(run_contract(contract, HYPOTHESIS, output, resume=True))
            self.assertEqual(len(server.calls), count)
            self.assertEqual(result["warnings"], resumed["warnings"])
            self.assertEqual(len(result["warnings"]), 2)
            self.assertIn("Jev initial ranking failed", stderr.getvalue())
            self.assertEqual(result["cost_basis"], "includes_unknown_usage")
            self.assertGreater(result["unpriced_requests"], 0)
            audited = audit_run(FrozenRun(output, project_root=root))
            failures = [f for f in audited["findings"] if f["code"] == "initial_ranking_failed"]
            self.assertEqual(len(failures), 2)
            self.assertTrue(all(f["type"] == "warning" for f in failures))
            self.assertEqual(
                [
                    f["code"]
                    for f in audited["findings"]
                    if f["type"] in {"violation", "unverifiable"}
                ],
                [],
            )
            for finding in failures:
                key = finding["records"]["selection"]["request_key"]
                self.assertTrue((output / "v5_provenance/requests" / (key + ".json")).is_file())

    def test_non_json_reader_reply_is_a_cli_error_with_a_pending_record(self):
        from ragharnessdebugger.harness import providers

        server = Server()
        actual = providers.LiveClients

        def respond(request):
            if "questions" not in json.loads(request.content):
                return httpx.Response(200, text="<html>Gateway error</html>")
            return server(request)

        def factory(config):
            return actual(config, environ=ENV, transport=httpx.MockTransport(respond))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = root / "contract.txt"
            contract.write_text(TEXT, encoding="utf-8")
            output = root / "run"
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                patch.object(providers, "LiveClients", factory),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                status = main(
                    [
                        "run",
                        "--contract",
                        str(contract),
                        "--hypothesis",
                        HYPOTHESIS,
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(status, 1)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("expected a JSON chat completion", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertEqual(len(list((output / "v5_provenance/pending").glob("*.json"))), 1)

    def test_sdk_decode_error_is_normalized_without_exposing_response_text(self):
        from openai import APIError

        config = paper_config()

        async def exercise():
            async with LiveClients(
                config, environ=ENV, transport=httpx.MockTransport(Server())
            ) as clients:

                async def fail():
                    raise APIError(
                        "private gateway body",
                        httpx.Request("POST", "https://example.org"),
                        body=None,
                    )

                with self.assertRaisesRegex(
                    RequestOutcomeUnknown, "could not be decoded"
                ) as caught:
                    await clients._retry(fail, "openai")
                self.assertNotIn("private gateway body", str(caught.exception))

        asyncio.run(exercise())

    def test_live_command_audits_and_completed_resume_makes_no_calls(self):
        import contextlib
        import io

        from ragharnessdebugger.harness import providers

        server = Server()
        actual = providers.LiveClients

        def factory(config):
            return actual(
                config, environ=ENV, transport=httpx.MockTransport(server), sleep=no_sleep
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = root / "contract.txt"
            contract.write_text(TEXT, encoding="utf-8")
            output = root / "run"
            args = [
                "run",
                "--contract",
                str(contract),
                "--hypothesis",
                HYPOTHESIS,
                "--output",
                str(output),
            ]
            stdout = io.StringIO()
            with (
                patch.object(providers, "LiveClients", factory),
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(main(args), 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["executions"], 2)
            self.assertEqual(result["warnings"], [])
            self.assertEqual(result["unpriced_requests"], 0)
            self.assertEqual(result["cost_basis"], "includes_estimates_at_configured_prices")
            metadata = [
                json.loads(p.read_text(encoding="utf-8"))
                for p in (output / "v5_provenance/requests").glob("*.json")
            ]
            self.assertTrue(all(m["usage"]["confirmed"] for m in metadata))
            self.assertTrue(
                all(m["provider_cost_reported"] == (m["kind"] == "jev") for m in metadata)
            )
            count = len(server.calls)
            self.assertGreater(count, 3)
            with patch.object(providers, "LiveClients", factory):
                resumed = asyncio.run(run_contract(contract, HYPOTHESIS, output, resume=True))
            self.assertEqual(len(server.calls), count)
            self.assertEqual(result["results"], resumed["results"])
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(
                    main(
                        [
                            "audit",
                            str(output),
                            "--project-root",
                            tmp,
                            "--output",
                            str(root / "audits"),
                        ]
                    ),
                    0,
                )
            audit = json.loads(stdout.getvalue())
            self.assertEqual(audit["executions"], 2)
            self.assertEqual(audit["findings"], sum(audit["findings_by_type"].values()))
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(
                    main(
                        [
                            "rerun",
                            str(output),
                            "--project-root",
                            tmp,
                            "--output",
                            str(root / "rerun"),
                        ]
                    ),
                    0,
                )
            self.assertEqual(json.loads(stdout.getvalue())["matches"], 2)
            for path in output.rglob("*.json"):
                self.assertNotIn("test-secret", path.read_text(encoding="utf-8"))
            jev_bodies = [body for _, body in server.calls if "questions" in body]
            self.assertEqual(jev_bodies[0]["model"], "typesafe/jev-1.13")

    def test_rate_limit_exhaustion_resumes_without_repeating_completed_requests(self):
        self.exercise_resume("rate_limit")

    def test_unknown_outcome_blocks_resume_until_one_request_is_reconciled(self):
        self.exercise_resume("unknown")

    def exercise_resume(self, failure):
        config = paper_config()
        contexts = case_contexts(TEXT, HYPOTHESIS, config)
        server = Server(failure)

        async def execute(output, resume=False):
            async with LiveClients(
                config, environ=ENV, transport=httpx.MockTransport(server), sleep=no_sleep
            ) as clients:
                return await run_cases(
                    contexts, config, output, reader=clients.reader, jev=clients.jev, resume=resume
                )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with self.assertRaises(
                RequestNotAccepted if failure == "rate_limit" else RequestOutcomeUnknown
            ):
                asyncio.run(execute(output))
            first_calls = server.calls[:3]
            self.assertFalse((output / ".writer.lock").exists())
            pending = list((output / "v5_provenance/pending").glob("*.json"))
            if failure == "unknown":
                self.assertEqual(len(pending), 1)
                count = len(server.calls)
                with self.assertRaisesRegex(RequestOutcomeUnknown, "resolve-pending"):
                    asyncio.run(execute(output, resume=True))
                self.assertEqual(len(server.calls), count)
                retry_pending(
                    output, pending[0].stem, "Provider confirmed this request did not complete"
                )
                self.assertEqual(
                    len(list((output / "v5_provenance/resolutions").glob("*.json"))), 1
                )
            else:
                self.assertEqual(pending, [])
                self.assertEqual(server.rejections, 3)
            result = asyncio.run(execute(output, resume=True))
            self.assertEqual(len(result), 2)
            for call in first_calls:
                self.assertEqual(server.calls.count(call), 1)
            audited = audit_run(FrozenRun(output, project_root=tmp))
            self.assertEqual(
                [
                    f["code"]
                    for f in audited["findings"]
                    if f["type"] in {"violation", "unverifiable"}
                ],
                [],
            )

    def test_validation_fails_before_output_or_calls(self):
        with self.assertRaisesRegex(ValueError, "no text"):
            case_contexts(" ", HYPOTHESIS, paper_config())
        with self.assertRaisesRegex(ValueError, "hypothesis"):
            case_contexts(TEXT, "", paper_config())
        with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
            LiveClients(paper_config(), environ={})

    def test_resume_rejects_changed_hypothesis_or_missing_reader_without_calls(self):
        config = paper_config()
        contexts = case_contexts(TEXT, HYPOTHESIS, config)
        server = Server()

        async def execute(output, supplied, resume=False):
            async with LiveClients(
                config, environ=ENV, transport=httpx.MockTransport(server), sleep=no_sleep
            ) as clients:
                return await run_cases(
                    supplied, config, output, reader=clients.reader, jev=clients.jev, resume=resume
                )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with self.assertRaisesRegex(ValueError, "both reader contexts.*openai.*gemini"):
                asyncio.run(execute(output, contexts[:1]))
            self.assertFalse(output.exists())
            asyncio.run(execute(output, contexts))
            count = len(server.calls)
            declaration = (output / "declaration.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "Resume declaration mismatch"):
                asyncio.run(
                    execute(output, case_contexts(TEXT, "A different hypothesis", config), True)
                )
            self.assertEqual(len(server.calls), count)
            self.assertEqual(declaration, (output / "declaration.json").read_bytes())

    def test_server_error_is_not_automatically_retried(self):
        calls = []

        def server(request):
            calls.append(request)
            return httpx.Response(503, json={"error": {"message": "unknown server outcome"}})

        async def exercise():
            config = paper_config()
            async with LiveClients(
                config, environ=ENV, transport=httpx.MockTransport(server), sleep=no_sleep
            ) as clients:
                with self.assertRaisesRegex(RequestOutcomeUnknown, "HTTP 503"):
                    await clients.reader(_answer_request(config, "openai", "revision", "test"))

        asyncio.run(exercise())
        self.assertEqual(len(calls), 1)

    def test_response_survives_interruption_before_metadata_write(self):
        from ragharnessdebugger.harness import RevisedHarness
        from ragharnessdebugger.harness import clients as recording

        config = paper_config()
        ctx = case_contexts(TEXT, HYPOTHESIS, config)[0]
        request = _answer_request(config, ctx.family, "revision", "test")
        server = Server()
        original = recording.atomic_write_json
        interrupted = False

        def write(path, value):
            nonlocal interrupted
            if path.parent.name == "requests" and not interrupted:
                interrupted = True
                raise OSError("simulated metadata write interruption")
            return original(path, value)

        async def exercise(output):
            async with LiveClients(
                config, environ=ENV, transport=httpx.MockTransport(server), sleep=no_sleep
            ) as live:
                client = recording.RecordingRequests(
                    output, RevisedHarness(), reader=live.reader, jev=live.jev
                )
                with (
                    patch.object(recording, "atomic_write_json", write),
                    self.assertRaises(OSError),
                ):
                    await client.model(request, ctx, "revision", "test")
                recovered = await client.model(request, ctx, "revision", "test")
                self.assertEqual(recovered.status, "ok")

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(exercise(Path(tmp)))
            self.assertEqual(len(server.calls), 1)
            self.assertEqual(list((Path(tmp) / "v5_provenance/pending").glob("*.json")), [])
