# A paired execution from the paper

This folder contains both reader executions of `test:47:nda-12`, from the revised
harness's development run (`v6_dev_reviewed_001`). It was re-executed offline from the
original evidence and initial answers. Both trajectories matched using only verified,
identical cached requests. The comparison is in `execution_comparison.json`.

The source contract, structural graph, initial rows, cached responses and required parent
traces are included. The new event chain and implementation snapshot describe this Python
execution; the original response contents and decision fields are retained. This is a
recorded paper example, not a new live-provider validation.

From the repository root:

```bash
python -m pip install '.[harness]'
ragharnessdebugger audit examples/paper_run --project-root examples --output outputs/paper-audit
ragharnessdebugger rerun examples/paper_run --project-root examples --output outputs/paper-rerun
ragharnessdebugger replay examples/paper_run --project-root examples \
  --policy terminal_veto_off --output outputs/paper-replay
```

Expected audit summary: two executions, ten findings (eight reports and two structural
limitations), and no violations or unverifiable findings. The checks are conclusion
reachability (five), completion integrity (two), routing (two) and intervention capability
(one). These describe the mechanism without loading labels.

The Gemini execution starts and ends at `NotMentioned`; its veto blocks an adjudicated
`Contradiction`. The OpenAI execution starts and ends at `Contradiction` after another
deferral. The separate reference-label file assigns `NotMentioned` to both executions.
To evaluate, substitute the packet path printed by `audit`:

```bash
ragharnessdebugger evaluate outputs/paper-audit/PACKET \
  --labels examples/paper_labels.csv --output outputs/paper-evaluation
```

Contract and reference labels: Yuta Koreeda and Christopher D. Manning,
[ContractNLI](https://github.com/stanfordnlp/contract-nli), CC BY 4.0. The structural graph
was prepared for this study. The other recorded outputs were produced by the paper's reader
models and Jev. Python source snapshots are under this repository's Apache License 2.0.
