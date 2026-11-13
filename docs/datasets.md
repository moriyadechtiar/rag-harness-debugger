# Running and evaluating your own dataset

The runner executes both reader families for every contract–hypothesis pair. It retains
the paper's three labels, prompts, evidence budgets and two controller implementations.
New input data lets you study your own repair failures; it does not extend the paper's
empirical findings to another task automatically.

## Input format

```json
{
  "hypotheses": {"retention": "The recipient may retain an archival copy."},
  "documents": [
    {
      "id": "contract-001",
      "text": "One archival copy may be retained.",
      "labels": {"retention": "Entailment"}
    }
  ]
}
```

IDs must be unique. The runner forms `user:document-id:hypothesis-id` and escapes reserved
characters in each part. Each case has one execution per configured reader. Optional
labels must cover every pair, using `Entailment`, `Contradiction` or `NotMentioned`; omit
all `labels` objects for an unlabeled dataset. Text must already be extracted from PDFs.

Native ContractNLI JSON is also accepted: the top-level `labels` contains hypothesis
definitions, and documents contain `id`, `text` and optionally one `annotation_sets` entry.
Multiple annotation sets require an explicit choice of reference annotations before import.
Evidence annotations and reference labels are excluded from every execution context and
model request.
The loader exports labels to a sibling CSV for later evaluation.

## Try the complete workflow without keys

```bash
python -m pip install '.[harness,paper]'
python examples/run_dataset_example.py examples/dataset.json outputs/offline-dataset
ragharnessdebugger audit outputs/offline-dataset --project-root outputs --output outputs/audits
```

The example uses stand-in responses. Its eight executions demonstrate plumbing, including
diagnostic warnings from those responses; their accuracy has no research interpretation.
Copy the `audit` path from the command's JSON output into the following command:

```bash
ragharnessdebugger evaluate outputs/audits/PACKET \
  --labels outputs/offline-dataset.labels.csv --output outputs/evaluations --replays
```

The evaluator verifies the frozen audit manifest before opening labels. All label keys
must match the packet exactly. The output is another manifest-bound packet:

| File | Contents |
|---|---|
| `summary.json` | Accuracy, repairs, regressions, available and missed repairs per run |
| `case_outcomes.csv` | Labeled outcomes for every audited execution |
| `finding_outcomes.csv` | Findings joined to those outcomes |
| `replay_outcomes.csv` | Coverage and helpful/harmful changes for each replay policy |
| `triage_metrics.csv` | Review volume, precision, recall and contract-bootstrap intervals |
| `matched_budget.csv` | Deterministic common-budget comparisons of triage signals |

`--draws` and `--seed` control the full evaluator's bootstrap (defaults: 2,000 and 20261011).
Small datasets have limited independent contracts; intervals describe the supplied sample.
Without `--replays`, `evaluate` needs only the base package and produces the observed-outcome
summary and case table.

## Live runs and resume

After installing `.[live]` and setting the three keys described in the [harness guide](harness.md):

```bash
ragharnessdebugger run-dataset my-dataset.json --output outputs/my-dataset --concurrency 4
```

`--concurrency` bounds in-flight executions, while each reader model's `max_concurrency`
bounds its requests. The default is sequential. Initial readings finish before repairs
start, so each execution has its partner's initial answer. Identical requests share one
verified response even when several executions need them concurrently. Results and the
execution plan retain input order.

On a normal failure, the runner stops scheduling work, lets in-flight executions finish,
and retains their responses. Repeat the same command with `--resume`; the worker count may
change, while inputs, model configuration and implementation must match. Uncertain calls
still require [reconciliation](harness.md#resume). This is bounded local scheduling;
distributed execution and large-scale throughput have not been evaluated.

## An improvement loop

1. Audit a completed run and inspect a flagged case's evidence, candidate and validation.
2. Replay a supported alternative rule before paying for new inference. Inspect coverage
   and score its benefits and harms with `evaluate --replays`.
3. Run a supported controller on the same source dataset in a new output directory.
   `--harness first` and `--harness revised` select the paper versions.
4. Audit both run folders in one command. Combine their sibling label CSVs, preserving one
   header and the `run` column, then evaluate that packet to obtain per-run comparisons.

For example, a combined audit is:

```bash
ragharnessdebugger audit outputs/first outputs/revised --project-root outputs --output outputs/comparison
```

Live reruns may generate different responses. A measured difference between them is not
an exact policy-only counterfactual; replay provides that narrower comparison where the
recorded requests support it. For changes beyond the two supported controllers, follow
the [extension guide](extending.md).
