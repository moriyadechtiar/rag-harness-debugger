# RagHarnessDebugger: Jev-Guided Agentic RAG in Contract Inference Repair Auditing

**Make the judgments inside agentic RAG visible, traceable and auditable.**

Agentic systems decide which evidence to gather, when to challenge an answer and
whether to accept a correction. Professionals need to understand those decisions
to review outcomes, investigate failures and improve the systems they rely on.

RagHarnessDebugger connects recorded judgments and interventions to their evidence,
signals and governing rules. It helps professionals locate where a useful candidate
was lost, identify interventions that could not change the outcome, and examine the
consequences of a policy before changing the harness. Auditing checks the recorded
process; replay compares supported alternatives using the same recorded responses.

This repository includes a Python contract-inference harness, its auditor and replay
engine, prompts, examples and research artifacts. The practical workflow is
**run, inspect, audit, replay, then revise**.

Drawing on Kahneman's work, the harness checks for missing evidence (**“what you see
is all there is”**), makes diagnostic proxies explicit (**attribute substitution**),
assesses elements separately (**mediating assessments**), limits **anchoring** through
blind rereadings, gathers **independent judgments**, and **considers the opposite**
through counterexample challenges. These operations are recorded so their influence
on decisions can be audited.

Research details: [paper guide](docs/paper.md),
[DMAIL 2026 acceptance listing](https://dmail-workshop.github.io/DMAIL2026/accepted-papers/)
and [citation](CITATION.cff).

## Contributions

- **Debugging framework:** an instrumentation contract, reference harness, label-free
  audit layer and provenance-bounded policy replay.
- **Repair-mechanics measures:** candidate reachability, repair realisation,
  intervention capability, policy trade-offs and replay coverage, alongside separate
  repair and regression rates.
- **Evaluation protocol:** frozen audits scored afterwards with reference labels,
  and harness versions compared on verified identical inputs.
- **Empirical evidence:** two harness versions evaluated on development and disjoint
  replication contracts, exposing where repairs are lost and policies trade repairs
  against regressions.
- **Reusable resources:** Python code, prompts, 3,096 execution traces, frozen audit
  packets and reproduction tools. See [artifact availability](docs/data.md).

## Try it without keys

Python 3.10–3.13 is supported. Clone this repository or extract its source ZIP and
run from the repository root:

```bash
python -m pip install .
ragharnessdebugger demo --output outputs/demo
```

The [walkthrough](docs/demo.md) explains the synthetic example's traces and findings.
To execute the [bundled paper example](examples/paper_run/README.md) from cached
responses, without model calls:

```bash
python -m pip install '.[harness]'
ragharnessdebugger rerun examples/paper_run --project-root examples --output outputs/paper-rerun
```

## Run your own contracts

Provide a UTF-8 contract text file and a hypothesis. Extract text from PDFs first.

```bash
python -m pip install '.[live]'
export OPENAI_API_KEY='your-openai-key'
export GEMINI_API_KEY='your-gemini-key'
export OPENROUTER_API_KEY='your-openrouter-key'
ragharnessdebugger run --contract examples/contract.txt \
  --hypothesis "The recipient may retain an archival copy." --output outputs/my-run
```

This sends passages to the configured providers and makes paid calls. Output includes
each reader's answer, decision path, diagnostic warnings and recorded cost. See
[provider configuration](docs/harness.md#live-providers) for model settings and
PowerShell instructions.

For multiple contracts and hypotheses:

```bash
ragharnessdebugger run-dataset examples/dataset.json --output outputs/my-dataset --concurrency 4
```

The [dataset guide](docs/datasets.md) covers input formats, ContractNLI and evaluation.
Repeat an interrupted command with `--resume` to reuse completed calls. For uncertain
requests, use `ragharnessdebugger resolve-pending` following the
[reconciliation procedure](docs/harness.md#resume).

## Audit and compare policies

```bash
ragharnessdebugger audit outputs/my-run --project-root outputs --output outputs/audits
ragharnessdebugger replay outputs/my-run --project-root outputs \
  --policy terminal_veto_off --output outputs/replays
```

Open the printed audit packet's `findings.csv` or `findings.jsonl`. Each finding points
to the affected decision and supporting records. Auditing needs no reference answers.

`replay` evaluates a supported policy change; `rerun` repeats the original repair
trajectory. Both use recorded responses without model calls. Replay reports where
new inference would be required. See [policies and replay boundaries](docs/terminology.md#replay).

## Evaluate with reference answers

Replace `PACKET` with the path printed by `audit`. Supply a labels CSV with columns
`run,case_id,family,gold`:

```bash
python -m pip install '.[paper]'
ragharnessdebugger evaluate outputs/audits/PACKET --labels labels.csv \
  --output outputs/evaluations --replays
ragharnessdebugger verify outputs/audits/PACKET/manifest.json
```

Labels join after the audit is frozen. Evaluation measures repairs, regressions,
missed repairs, flag performance and replay outcomes.

## Research data and reproduction

The [data guide](docs/data.md) describes the original traces, frozen audits, labels,
corrected graphs and reporting inputs. **Full archive downloads are pending.**
The bundled example works immediately; full reproduction requires the three archives.

```bash
ragharnessdebugger import-data /path/to/archives/*.zip --output ../paper-data
ragharnessdebugger reproduce-paper ../paper-data --output outputs/paper
```

See the [reproduction guide](docs/reproduce.md) for installation and output details.

## Extend and contribute

Use the [extension guide](docs/extending.md) to change a controller or add an audit
check. Other harnesses need the documented [trace contract](docs/instrumentation-contract.md)
and policy adapters. Questions and contributions are welcome through
[issues](https://github.com/dechtiar/harnessDebuggerPreFlight/issues).

Code is under the [Apache License 2.0](LICENSE). Contract data and labels retain ContractNLI's
attribution and CC BY 4.0 terms.

## Citation

The paper is accepted and forthcoming. Citation metadata is also available in
[CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{dechtiar2026ragharnessdebugger,
  author    = {Dechtiar, Moriya and Katz, Daniel Martin and Bommarito, Michael
               and Jaume, Sylvain and Wang, Hongming},
  title     = {{RagHarnessDebugger}: {Jev}-Guided Agentic {RAG} in Contract Inference Repair Auditing},
  booktitle = {Second International Workshop on Data Mining and AI for Law (DMAIL 2026), IEEE BigData 2026},
  year      = {2026},
  note      = {Accepted; forthcoming},
  url       = {https://dmail-workshop.github.io/DMAIL2026/accepted-papers/}
}
```
