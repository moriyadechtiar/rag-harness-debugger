# Terminology: paper, code, recorded names

Python names, commands and output files follow the paper. Names stored inside the released traces and frozen findings are different in places, and they have to stay: each trace is a hash-linked event chain, each request is keyed by a hash of its payload, and each finding carries a hash of its own content. Renaming a recorded field would invalidate every one of those hashes.

This page maps each paper term to the code and to the recorded name.

## Harness versions and cohorts

| Paper | Recorded version | Run folder, development | Run folder, replication |
|---|---|---|---|
| First version | `0.2.0-reviewed` | `v5_reviewed_001` | `v5_replication_020_001` |
| Revised version | `0.4.1-reviewed` | `v6_dev_reviewed_001` | `v6_replication_reviewed_001` |

The frozen reference tables label the first version `old`.

## Harness, Fig. 1

| Paper | Recorded name in a trace |
|---|---|
| Initial answer A0 | `A0` |
| Evidence packages E0 and E1 | `packages["E0"]`, `packages["E1"]`; a targeted retrieval adds `E2` |
| Blind reading by the same reader | component `PLAIN_E0`, in general `PLAIN_<package>` |
| Blind reading by the other provider | component `VAL_E0`, in general `VAL_<package>` |
| Citation check | component `CIT_A0` |
| Structured reading | component `STRUCT_E0` |
| Inference check | component `INFER_E0` |
| Jev residual ranking and structural gaps | component `FINDINGS`, fields `residual` and `gaps` |
| Reading gate | `gate` |
| Evidence gate | `evidence_gate` |
| Candidates at each stage | `records_pregate`, `records_main`, `records_loop` |
| Adjudication | component `ADJ_main`; after a follow-up, `ADJ_loop` |
| Veto | `final.path == "veto_blind_objection"`; the selection it overrode is `final.unvetoed_selection` |
| Follow-up | `loop_requested`, `loop_outcome` |
| Follow-up A, missing information, targeted retrieval | branch `missing_information` |
| Follow-up B, disputed reading, focused blind readings | branch `disputed_interpretation`, components `FOCUS_OWN` and `FOCUS_OTHER` |
| Unresolved | `final.unresolved`, or a deferral path |

## Audit layer, Fig. 2

| Paper | Code | Recorded name |
|---|---|---|
| Frozen run records | `audit.FrozenRun` | the run folder, see [instrumentation-contract.md](instrumentation-contract.md) |
| Provenance verification | `audit.audit_case` | checks `input_integrity`, `provenance`, `plan_completion` |
| Validation applicability | `audit.audit_case` | check `validation_applicability` |
| Conclusion reachability | `audit.audit_case` | check `conclusion_reachability`; the blocked-conclusion flag is code `blocked_conclusion` with type `structural_limitation` |
| Intervention capability | `audit.checks.audit_followup` | check `intervention_capability`; a fixed candidate menu is code `fixed_candidate_menu` |
| Action–rule consistency | `audit.audit_case`, `audit.checks.audit_routing` | checks `action_rule_consistency` and `routing` |
| Terminal acceptance consistency (release extension) | `audit.checks.audit_terminal_acceptance` | check `acceptance_rule_consistency`, code `terminal_acceptance_violation` |
| Terminal outcomes and completion integrity | `audit.audit_case` | checks `completion_integrity` and `answer_schema` |
| Replay boundary | `audit.replay_policy` | replay fields `status` and `first_boundary` |
| Typed findings | `audit.audit_run` | field `type`, see below |
| Freeze findings under a SHA-256 manifest | `artifacts.freeze_findings`, command `verify` | `manifest.json` in each packet |
| Labeled evaluation | `evaluation.labeled_evaluation`, command `evaluate` | `case_outcomes.csv`, `summary.json` |

Two further check names appear in the records: `acceptance_asymmetry`, for candidates with the same label and package but different validator outcomes, and `operational_health`, for a failed diagnostic.

New live runs also use `operational_health` with code `initial_ranking_failed` when Jev's
initial ranking is unusable. The source row witnesses the fallback; this warning was
added after the paper and leaves the frozen paper findings unchanged.

The `run-dataset` command executes multiple contracts and hypotheses with stable IDs.
`evaluate --replays` adds the paper's label-joined replay and triage evaluation to any
compatible audit packet. See the [dataset guide](datasets.md) for formats and commands.

### Live response statuses

| Status | Meaning |
|---|---|
| `ok` | The adapter received text or one supported tool call; downstream schema validation still applies |
| `refusal` | The reader explicitly refused |
| `truncated` | The reader reported `finish_reason: length` |
| `empty_response` | The completion contained neither usable text nor a supported tool call |
| `invalid_response` | Jev returned no usable Decisions response envelope |

Transport failures and undecodable reader responses remain pending until reconciliation;
they are not recorded as successful completions.

### Finding types

| Paper | Recorded `type` |
|---|---|
| Rule violation | `violation` |
| Structural limitation | `structural_limitation` |
| Policy difference | `policy_difference` |
| Unverifiable | `unverifiable` |
| Report | `report` |

The records also carry two advisory types, `policy_warning` and `warning`. "Any finding" in Fig. 4 counts every type except `report`.

## Replay

| Paper | Recorded `policy` |
|---|---|
| Veto disabled, Section V-D | `terminal_veto_off` |
| Veto applied to a recorded selection | `terminal_veto_on` |
| Reading gate opened by reader disagreement only | `agreement_only_gate` |
| Evidence gate closed | `evidence_gate_off` |
| Revised action decoding | `revised_decoder` |

A replay is supported when its `status` is `replayed`. The other statuses name the boundary: `new_inference_required`, `unsupported_counterfactual`, `missing_historical_data`, `invalid_trace`, `incomplete_trace`, `unsupported_version`, `invalid_run_inputs`, `missing_run_inputs`.

The CLI returns the frozen packet path as `replay_audit`. In its `replays.jsonl`:

| Field | Meaning |
|---|---|
| `policy` | Alternative rule applied |
| `status` | `replayed` when the recorded inputs support the result |
| `original_answer`, `answer` | Observed and counterfactual labels |
| `changed` | Whether the labels differ; `null` at an unsupported boundary |
| `first_boundary` | Where replay stopped and why; `null` when supported |
| `dependencies` | Verified request keys, response hashes and verification scope |

A changed label is not necessarily an improvement. Evaluate replay outcomes with
separate reference labels and report coverage alongside benefits and harms.

## Flags, Fig. 4

| Paper | Recorded `signal` |
|---|---|
| Blocked conclusion | `audit:blocked_conclusion` |
| Any finding | `audit:any_nonreport` |
| Veto applied | `blind_veto` |
| Unresolved | `unresolved` |
| Reading gate | `gate_open` |

## Repair measures

| Paper | Field |
|---|---|
| Repair rate | `repair_rate`, repairs over initial errors |
| Regression rate | `regression_rate`, regressions over initially correct answers |
| Available repair | `correct_candidate_available` on an initial error; counted as `available_repairs` |
| Missed repair | `missed_repair`; counted as `missed_repairs` |
| Share of available repairs that were missed, 77% and 76% | `policy_acceptance_gap` |

## Table I conditions

| Paper | Code in the reference tables |
|---|---|
| BM25 only | `C0` |
| Jev-guided, A0 | `J0`, or `Initial answer` |
| Guarded rereading | `guarded`, or `Guarded re-read` |
| First version | `first`, or `Harness, first version` |
| Revised version | `revised`, or `Harness, revised` |
| Whole contract | `C5` |

## Prompts

| Paper | File in `resources/prompts/` |
|---|---|
| Label rubric | `label_rubric.txt` |
| Plain reading, used for A0 and the blind readings | `plain_reading.txt` |
| Structured reading | `structured_reading.txt` |
| Citation check | `citation_check.txt` |
| Counterexample challenge | `counterexample_challenge.txt` |
| Inference check | `inference_check.txt` |
| Adjudication | `adjudication.txt` |
| Focused blind reading | `focused_reading.txt` |
| Note passed on when a targeted retrieval finds nothing | `targeted_retrieval_null_result.txt` |

Each file holds the exact bytes of the prompt the harness sent. `resources/resource_manifest.json` records its SHA-256 and the harness versions that used it.
