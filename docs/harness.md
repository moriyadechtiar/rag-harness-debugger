# Reference harness

The harness retrieves contract passages, obtains readings from two models, and applies
candidate validation, adjudication and acceptance rules. It includes both controller
versions evaluated in the paper, with the same evidence budgets and prompts.

| Component | Python implementation |
|---|---|
| Source segmentation, graph records, BM25, passage packing, request schemas | `harness/core.py` |
| Jev request identity and response parsing | `harness/jev.py` |
| Initial Jev-guided retrieval, evidence edits, closure and budgets | `harness/evidence.py` |
| First reading gate, candidate generation, validation, adjudication and retrieval follow-up | `harness/first.py` |
| Revised gates, veto, targeted retrieval and focused reading | `harness/revised.py` |
| Shared reading, candidate generation, validation and package recording | `harness/mechanics.py` |
| Full initial-reading and repair orchestration | `harness/pipeline.py` |
| Durable bindings for supplied inference functions | `harness/clients.py` |
| Live provider transport, retries and usage accounting | `harness/providers.py` |
| Paper settings, new-contract contexts and live-run summary | `harness/config.py`, `harness/live.py` |
| Verified cache transport and offline execution comparison | `harness/transport.py`, `harness/runner.py` |

The first controller retains the defects studied in the paper. The revised controller
retains the selection-only focused-reading branch.
Original component names inside the trace remain unchanged so the auditor can read both
historical and newly generated records.

## Execute recorded repair inputs

After importing the data archives, run:

```bash
python -m pip install '.[harness]'
ragharnessdebugger rerun ../paper-data/runs/v6_dev_reviewed_001 \
  --project-root ../paper-data --output outputs/revised-execution
```

Use `--limit 10`, `--case-id test:400:nda-12`, or `--family openai` for a subset.
The destination must be new. The command starts with the recorded initial package E0
and answer A0, reconstructs source-only contexts, and runs the repair code. It does not
rerun initial retrieval. Each next request is recomputed and matched against the complete
canonical recorded request. Response hashes and request bindings must verify. A missing
or insufficiently recorded request stops that execution at a named cache boundary;
other selected executions continue. There is no inference fallback.

`execution_comparison.json` includes one result per execution. It compares all computation
fields, including input hashes, component outputs, package records, candidates, gates,
follow-ups and final decisions. Only the new implementation identity, wall-clock fields
and timestamp-dependent event chain are excluded. The new event chain is independently
auditable. Exit code 0 means every selected execution matched; exit code 2 means a
mismatch or cache boundary; exit code 1 means an input or execution error.

The generated run includes source inputs, Python implementation snapshots, cached
response bindings and parent traces. Audit it with:

```bash
ragharnessdebugger audit outputs/revised-execution \
  --project-root ../paper-data --output outputs/execution-audit
```

Historical provenance gaps remain visible. Newly recorded bindings establish the port's
execution; they do not retrospectively repair the provenance of the original experiment.

## Run new cases in Python

```python
import asyncio
from ragharnessdebugger.harness.live import run_contract

result = asyncio.run(run_contract(
    "contract.txt", "The recipient may retain an archival copy.", "outputs/new-run"
))
```

For custom clients, `paper_config()` loads the shipped reader settings, prompts and
experimental constants; `case_contexts()` segments the contract and returns both reader
contexts:

```python
from ragharnessdebugger.harness.config import paper_config, case_contexts
from ragharnessdebugger.harness.pipeline import run_cases

config = paper_config()
contexts = case_contexts(contract_text, hypothesis, config)
states = await run_cases(
    contexts, config, "outputs/new-run", reader=reader, jev=jev, resume=False
)
```

Each asynchronous callback receives a complete request and returns `AdapterResponse`.
The included [offline script](../examples/offline_contract.py) demonstrates these callbacks
with stand-in outputs. For paper data, use the corrected structural graphs included
with the experiment data. The automatic graph builder for new contracts does not reproduce manual corrections.

## Live providers

Install `.[live]` from the checkout. It pins `openai==2.54.0`, the SDK recorded in the
paper's settings. The same compatible chat client serves both reader providers:

| Environment variable | Provider route | Default model |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI Chat Completions | `gpt-5.6-terra` |
| `GEMINI_API_KEY` | Google's OpenAI-compatible endpoint | `gemini-3.5-flash-lite` |
| `OPENROUTER_API_KEY` | `https://openrouter.ai/api/alpha/decisions` | `typesafe/jev-1.13` |

On PowerShell, set variables with `$env:OPENAI_API_KEY = '...'` and similarly for the
other two keys. Credentials are read from the environment and are never saved in traces.

[Jev on OpenRouter](https://openrouter.ai/docs/guides/community/jev) uses an OpenRouter
key without a separate Jev account. The [Decisions API](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request)
is an alpha endpoint; its availability and model versions may change. This package keeps
the paper's Jev 1.13 setting. It does not silently switch models.
Google documents the [compatible chat route](https://ai.google.dev/gemini-api/docs/openai).

To choose different readers, copy `resources/configs/models.json` from the installed
package (or `src/ragharnessdebugger/resources/configs/models.json` in the checkout), edit
the two model entries and pass `--models PATH`. Retain distinct `family` names and set
`provider` to `openai` or `gemini`. Update decoding support and dated prices with the model.
Model availability requires an account with the relevant provider.

The helpers retain the paper's 800-token initial package and 600-token acquisition budget.
The configuration's $500 and 0.8 fields describe the original experiment; they are not a
billing limit on your new run. Use your providers' spending controls. Usage is recorded
for every completed request; costs calculated from configured prices are marked as estimates.

Both reader routes send `max_completion_tokens`, matching the paper adapter. When
`total_tokens` exceeds the sum of prompt and completion tokens, the difference is counted
as output-rate reasoning, as in the original adapter. `usage.confirmed` means the provider
reported both input and output counts. Request metadata separately records
`provider_cost_reported`. The run result distinguishes provider-reported costs, estimates
at configured prices, and unpriced requests (`unpriced_requests`, including Jev replies
without a reported cost); an unpriced call does not
make the printed sum a complete bill.

If Jev cannot rank the initial evidence, the paper controller uses the candidate pool in
source order. New runs record the failed request, print a warning to stderr, include
`initial_ranking` and `warnings` in the JSON result, and receive an
`operational_health/initial_ranking_failed` audit warning. Resume reuses that recorded
reply and repeats the same fallback.

Failed or malformed components also appear in the `warnings` list as `diagnostic_failure`,
with `case_id`, `family`, `stage`, `status` and `request_key`. Both `run` and `run-dataset`
print a corresponding warning to stderr. The auditor uses the same status classification;
intentional outcomes such as `not_applicable` or `nothing_found` are not failures.
Resume reports warnings from the saved components without requesting replacement responses.
A completed run can return exit code zero while carrying diagnostic warnings: completion
does not mean every diagnostic succeeded. The declared gates still determine the answer.

## Resume

Repeat the same `run` command and output path with `--resume`. The contract, hypothesis,
model settings and implementation must match the saved declaration. Completed requests
are reused from their hash-bound responses, including those from initial retrieval.
The controller resumes from its saved components. Only one process may write a run.

Explicit rate-limit rejections and connection-establishment failures receive up to the
configured three transport attempts with bounded backoff. After exhaustion the run stops,
but these calls can be retried on resume. Authentication or invalid-model rejections stop
immediately; fix the account issue and resume with unchanged inputs.

Read/write timeouts, HTTP 408 and server errors may have completed at the provider. They
remain pending and are not automatically resent. Inspect the provider request logs and list
pending keys:

```bash
ragharnessdebugger resolve-pending outputs/my-run
```

If the provider confirms no completion, authorize that specific request to be retried:

```bash
ragharnessdebugger resolve-pending outputs/my-run --request-key REQUEST_KEY \
  --reason "Provider confirmed that this request did not complete"
```

Then run again with `--resume`. If the outcome cannot be established, authorizing a retry
can incur a duplicate charge; state the reason accurately in `--reason`. The resolution
is saved before the pending marker is cleared. If a completed response survived but its
metadata write was interrupted, resume recovers it without another provider call.

A hard process termination may leave `.writer.lock` in the run directory. Confirm that
no process is still writing the run, then remove that lock file before resuming. Keep the
cached responses and pending records.

A malformed or non-JSON reader response also leaves a pending request and a concise CLI
error. A known truncated output is instead recorded with status `truncated`; a completion
with neither text nor a tool call is `empty_response`. See [terminology](terminology.md#live-response-statuses).

## Paper stages and code

| Paper component | Entry points |
|---|---|
| Initial retrieval and answer | `retrieve_and_read`, `initial_candidate_pool`, `bounded_initial_pool`, `pack_initial_evidence` |
| Reading checks and gate | `read_and_check_initial`, `reading_gate` |
| Evidence checks and repair | `inspect_evidence`, `repair_evidence`, `apply_evidence_edit` |
| Candidate generation and validation | `generate_candidates`, `candidate_record`, `validate_candidate_format` |
| Adjudication and acceptance | `adjudicate`, `decode_adjudication` |
| Follow-up | `targeted_retrieval_followup`, revised `focused_reading_followup` |
| Repair orchestration | `run_repair` |

Shared mechanics live in `RepairMechanics`; each controller keeps its own prompts and
version-specific routing, decoding and acceptance decisions. The source map also records
the old-to-new function names for comparison with the frozen notebooks.

## Initial-stage verification

`maintainers/verify_initial_retrieval.py` checks the ordered BM25/diversity/exploration
candidate pool, its context bound, packing from recorded Jev scores, and the initial-reader
request identity. All 1,600 development executions match (800 initial inputs shared across
the two versions). The 1,496 replication executions lack the recorded candidate pools and
are reported as unverifiable for this check. This check uses recorded rankings; it neither
re-runs Jev nor validates initial answer generation through a new provider call.

## Compatibility with recorded runs

The original configuration includes fields from the wider experiment plan that these
controllers do not use, including some seeds, limits and prompt templates. The seven
legacy tool schemas are also retained even though paper-controller requests carry no
tools. Full configuration, prompt and schema objects are hashed into recorded request
identities. Removing unused entries would prevent exact cached reruns.

These are compatibility data, not additional supported execution modes. The controllers
were ported from the experiment notebooks: `16_final_harness.ipynb` for the first version
(`0.2.0-reviewed`) and `18_final_harness.ipynb` for the revised version (`0.4.1-reviewed`).
`harness/source_map.json` records their hashes and function names. Runtime code is Python;
notebooks are not loaded, and new traces identify the installed implementation.
