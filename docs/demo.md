# A blocked repair, end to end

Run after installation:

```bash
ragharnessdebugger demo --output outputs/demo
```

The directory must be new. The demo creates two **synthetic** traces with hashed events, evidence packages, candidate/validator bindings and request/response records. No provider is called and no paper archive is needed. The authored records follow the revised harness's rules. They are examples, and they say nothing about whether the veto should be removed.

The document says: “Orion sends weekly status reports.” The disputed hypothesis is: “Orion retains the reports forever.”

| Step | Recorded state | What the debugger establishes |
|---|---|---|
| Initial answer | `Entailment`, citing the document unit | The answer is mechanically valid; correctness is not inferred from that check. |
| Rereading | Plain and structured readings return `NotMentioned`; the independent validator returns `Entailment` | The reading gate opens. Each validator is bound to the correct hypothesis and evidence package. |
| Selection and veto | The adjudicator selects the plain reading; the validator objects, so the harness retains the initial answer | `NotMentioned` exists among valid candidates but is outside the reachable set. A `blocked_conclusion` structural finding records this without reference labels. |
| Counterfactual replay | Turn the terminal veto off, retaining the recorded selection | The answer becomes `NotMentioned`; all required request/response bindings verify. |
| Freeze, then evaluate | Freeze the audit manifest; separately join the synthetic reference label | The labeled evaluation records one available but missed repair. |

The second case asks whether Orion sends weekly reports. Its readers agree on `Entailment`, the reading gate stays closed, and the answer remains correct. This provides a gate-closed control for the self-tests.

Expected outputs are **two case records**, **eight findings**, **ten replay records**, and **29 passing self-tests**. Tests whose paper fixtures are absent are listed under `skipped`. The complete finding counts are:

| Finding code | Type | Count |
|---|---|---:|
| `blocked_conclusion` | `report` | 1 |
| `blocked_conclusion` | `structural_limitation` | 1 |
| `same_label_different_support` | `policy_warning` | 1 |
| `label_capabilities` | `report` | 1 |
| `resolution_dimensions` | `report` | 2 |
| `evidence_route` | `report` | 2 |

The acceptance-asymmetry warning records that candidates with the same label and package receive different validator outcomes. The pregate blocked-conclusion record is a report; the active main-stage instance is the structural finding.

| Replay policy | Status | Count |
|---|---|---:|
| `terminal_veto_off` | `replayed` | 2 |
| `terminal_veto_on` | `replayed` | 2 |
| `agreement_only_gate` | `replayed` | 2 |
| `evidence_gate_off` | `replayed` | 2 |
| `revised_decoder` | `replayed` | 2 |

There are no integrity violations or unverifiable findings in these authored records. The two-case evaluation has one initial error, one available repair, zero realised repairs, and zero regressions. Command stdout is one JSON document; progress is written to stderr.

| Location under `outputs/demo/` | Purpose |
|---|---|
| `inputs/runs/synthetic_demo/` | Inspect the authored trace, evidence and raw response records. |
| `audit/<packet>/findings.jsonl` | Inspect the blocked label, witness candidates and affected stage. |
| `audit/<packet>/replays.jsonl` | Inspect each policy result and verified dependencies. |
| `audit/<packet>/manifest.json` | Verify the frozen audit and package source snapshot. |
| `labels.csv` | Reference labels created after the audit is frozen. |
| `evaluation/<packet>/summary.json` | Separate correctness and repair accounting. |
| `demo_summary.json` | Short result summary with the actual output paths. |

The demo uses the same Python functions as the paper workflow: `FrozenRun`, `selftests`, `audit_run`, `freeze_findings` and `labeled_evaluation`. Its implementation is in [`demo.py`](../src/ragharnessdebugger/demo.py).
