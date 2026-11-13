# Extending the harness and auditor

The reference controllers implement the two paper policies. Shared reading, validation
and candidate mechanics live in `harness/mechanics.py`; routing and acceptance live in
`harness/first.py` and `harness/revised.py`. Configuration is local to each controller.

An experiment that changes an acceptance rule needs its own declared policy version and
an audit adapter for that rule. Keep the reference implementations and prompts available
for reproduction. Write the proposed rule down, add tests for its allowed and rejected
decisions, and register its routing, reachability, acceptance and replay semantics together.
The built-in CLI currently selects the two reference versions; it is not a general policy
plugin interface. Unsupported versions are reported as unverifiable and cannot be replayed.

An altered controller still claiming the revised policy is checked against that declaration.
For example, selecting an objected-to main-stage candidate other than A0 produces
`acceptance_rule_consistency/terminal_acceptance_violation`. This also applies after a
follow-up. Another candidate with the same label does not cancel a candidate-specific veto.
Such an inconsistent trace has replay status `invalid_trace`.

## Adding an audit check

`audit/checks.py` contains separate checks for identity, events, evidence packages, source
and request bindings, components, candidate validation, reachability, adjudication,
completion, terminal acceptance, routing and follow-ups. `audit_case` coordinates their
ordered `CASE_CHECKS` registry. Each check reads `(run, state)` and emits findings through
`add(check, type, stage, code, records, explanation, remedy)`; it does not edit the inputs.

For a new check, add a clean control and a defect injection. If it affects the validity
of a counterfactual claim, define its replay boundary too. Then run:

```bash
python -m pip install '.[dev,harness,paper]'
ruff check src tests maintainers examples
ruff format --check src tests maintainers examples
python -m unittest discover -s tests -v
RAGHARNESSDEBUGGER_DATA=/path/to/paper-data python -m unittest discover -s tests -p test_audit_equivalence.py -v
```

The last command compares complete records with the frozen paper packets. A deliberate
change to a historical finding requires documenting the new rule and version; changing
the expected records silently would erase the evidence being compared.

## Supplying model adapters

`run_cases` accepts asynchronous `reader` and `jev` callbacks. Both return an
`AdapterResponse`; the request object contains the complete request to send. The
`examples/offline_contract.py` callbacks illustrate the interface with stand-in responses.
The shipped live reader adapters support OpenAI and Gemini; custom endpoints need a
caller-supplied adapter and request identity that accurately describes the new route.
Endpoint configuration is not currently a CLI feature.

The labels, prompts and validation rules implement contract NLI. Applying the method to a
different task or harness needs an explicit trace/policy adapter and separate validation;
the current release makes no empirical claim about those extensions.
