# Instrumentation contract

Section III-D of the paper names four kinds of record that make a repair harness auditable. This page says where each one lives in a run folder. `create_fixture` in [`demo.py`](../src/ragharnessdebugger/demo.py) writes a complete run folder that passes every check, and is the shortest working example.

The `v5_` prefix on file names is part of the recorded format.

## The four records

**1. Every model request, keyed by a hash of its exact payload and bound to its cached response.**

- `v5_provenance/raw/<request_key>.json` holds `request_key`, `request` and `response`.
- `v5_provenance/requests/<request_key>.json` holds the SHA-256 of that raw file.
- For a chat request, `request_key` is the SHA-256 of the canonical JSON of `request`. The auditor recomputes it.

**2. Every candidate, with its evidence package, citations, mechanical validity and the readings counted for it.**

- Each trace lists its candidates per stage in `records_pregate`, `records_main` and `records_loop`.
- A candidate record has `name`, `package`, `package_hash`, `request_key`, `answer`, `citations`, `valid`, `support`, `objection`, `candidate_id` and the `validator` reading it was counted with.
- `packages` maps each evidence package to its unit ids, and `package_records` holds the package hash and its proxy-token count.

**3. The adjudicator's selection, recorded before any gated action.**

- Component `ADJ_main` holds the raw adjudicator output, the candidate aliases it saw, and the decoded decision.
- When the veto overrides a selection, `final.unvetoed_selection` keeps it.

**4. A hash-linked event chain from initial retrieval to final answer.**

- `events` is a list of `sequence`, `previous`, `stage`, `payload` and `event_hash`.
- Each `event_hash` covers the event without its own hash, and `previous` is the hash before it. `event_head` is the last hash.
- Each component has a `component_completed` event with the hash of its outcome. The last event's payload is the final answer.

## Run folder

| Path | Content |
|---|---|
| `v5_rows/*.json` | One trace per execution: `case_id`, `family`, `version`, `hypothesis`, `doc_hash`, `A0`, `components`, `packages`, `gate`, the records above, `done` and `final` |
| `v5_identity.json` | Harness version, implementation hash, and the frozen identity of each planned case |
| `v5_plan.json` | The planned `case_id` and `family` pairs |
| `v5_config_snapshot.json` | Budgets, the passage separator and the reader models |
| `v5_inputs/documents/<doc_hash>.json` | The contract's passages: `unit_id`, `text`, `source_order` |
| `v5_inputs/code/` | The harness code that ran. The auditor reads string constants from it and never executes it |
| `v5_inputs/source_rows/` | The source row of each case |
| `v5_provenance/` | Requests and raw responses, as described above |

A trace must not contain a reference label. The auditor stops on any field named `gold`, `gold_label`, `gold_answer`, `reference_answer` or `gold_spans`.
