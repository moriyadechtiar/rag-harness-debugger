# The paper and its artifacts

*RagHarnessDebugger: Jev-Guided Agentic RAG in Contract Inference Repair Auditing*
studies how an agentic RAG controller revises an initial answer. The central question is
where an available repair is lost between generation and the terminal decision.
The paper is accepted at DMAIL 2026, the Second International Workshop on Data Mining
and AI for Law at IEEE BigData 2026, and is forthcoming. See the
[official acceptance listing](https://dmail-workshop.github.io/DMAIL2026/accepted-papers/).

Aggregate accuracy can hide both repairs and regressions, and successful execution of a
follow-up does not establish that it could return a different answer.

## Contributions

- **Instrumentation and debugging software.** A reference harness records evidence
  packages, candidate readings, validators, gates and selections, with request/response
  bindings and an event chain. The auditor inspects the frozen record without labels.
- **Measures of repair mechanics.** Reachability identifies which candidate labels the
  acceptance rule admits. Repair realisation measures whether an available correct
  candidate is used. Intervention capability asks whether a follow-up's permitted
  changes can make an alternative answer reachable.
- **A bounded evaluation protocol.** Audit outputs are frozen under a manifest before
  labels are joined. Counterfactual replay uses recorded decisions and identifies the
  boundary at which a changed request would need new inference.
- **Evidence and reusable resources.** Two harness versions, development and disjoint
  replication contracts, exact prompts, recorded traces, frozen audit/evaluation packets,
  corrected source graphs and code to reproduce the tables and figures.

Jev guides evidence ranking and repair decisions. The two reader models answer the
contract hypothesis. The debugger's contribution is visibility into their repair process;
it can expose both controller defects and intended policies that block useful candidates.

## Findings and denominators

| Result | Development | Replication | Evidence |
|---|---:|---:|---|
| Executions per harness version | 800 | 748 | Run plans; 3,096 across both versions |
| First → revised regression rate | 5.3% → 0.9% | 4.4% → 1.2% | Table I; denominator is initially correct answers |
| Revised cost reduction against first | 30.5% | 32.3% | Section V-A; recorded experiment cost |
| Available repairs missed by revised harness | 51/66 (77%) | 44/58 (76%) | Fig. 3; denominator is initial errors with a valid correct candidate |
| Missed repairs captured by blocked-conclusion flag | 45/51 (88%) | 38/44 (86%) | Fig. 4; labels used only after the flags were frozen |
| Executions flagged | 15.12% | 13.24% | Fig. 4; denominator is all revised executions |
| Would-be regressions prevented by the veto | 40/46 | 28/35 | Section V-D; replay of recorded selections |
| Would-be repairs blocked by the veto | 25/40 | 20/34 | Section V-D; same replay and recorded candidates |

The first development harness made 33 repairs and 34 regressions, leaving accuracy
almost unchanged. The revised harness reduced regressions but also realised fewer
repairs. Replay makes that trade-off explicit: removing a veto would recover some repairs
and also allow more regressions. These are consequences of recorded selections, not a
new experiment in which models respond to a different prompt.

Across both revised cohorts, 63 executions took a follow-up. Of the 36 that started with
an incorrect answer, 27 had the correct label outside the predicted reachable set
(Section V-E). The capability calculation distinguishes a selection-only follow-up from
one that can produce new candidates. The evaluated focused-reading branch informs
selection; it does not generate a new candidate for the original hypothesis.

## Read a real execution

The [bundled example](../examples/paper_run/README.md) contains the two reader executions
for `test:47:nda-12` from the revised development run. It includes the source contract,
evidence packages, model responses, candidate records, decisions and request bindings.
Audit it without labels, then join [the separate label CSV](../examples/paper_labels.csv).
Its README describes the concrete blocked repair and expected finding counts.

## Find and reproduce the evidence

| Paper component | Source or output |
|---|---|
| Fig. 1, harness stages | [Harness guide](harness.md#paper-stages-and-code); `harness/first.py`, `harness/revised.py` |
| Fig. 2, audit layer | [Instrumentation contract](instrumentation-contract.md); `audit/checks.py`, `audit/layer.py` |
| Reachability and acceptance policies | `audit/rules.py`; [recorded terminology](terminology.md) |
| Counterfactual policies and replay boundaries | `audit/replay.py` |
| Frozen audit followed by labels | `artifacts.py`, `evaluation.py` |
| Table I | `table1.csv` and `table1.md` from `reproduce-paper` |
| Fig. 3, missed repairs | `figures/fig3_initial_error_outcomes.*` |
| Fig. 4, flag concentration | `figures/fig4_flags_vs_missed_repairs.*` |
| Section V and printed quantities | `paper_numbers.json`; 106 checked quantities |
| Full comparison against frozen reports | `verification.json`; 35 comparisons |

The [reproduction guide](reproduce.md) gives the commands. The [data guide](data.md)
lists the three required archives and their availability. The frozen first-version traces
have provenance limits; the release preserves those limits rather than treating new
Python execution records as proof of missing historical provenance.

This evaluation covers ContractNLI contract inference with the recorded model settings.
It demonstrates how the audit locates repair failures in these controllers; it does not
establish performance for every RAG pipeline or certify the correctness of a new legal
answer. Replication contracts are disjoint from development, but their initial packages
and answers had been inspected in an earlier evaluation.
