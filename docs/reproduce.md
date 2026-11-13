# Reproduce the paper


Import the data archives, then recompute:

```bash
python -m pip install '.[paper]'
ragharnessdebugger import-data AUDIT_ZIP EVALUATION_ZIP REFERENCE_ZIP --output ../paper-data
ragharnessdebugger reproduce-paper ../paper-data --output outputs/paper
```

| In the paper | Output |
|---|---|
| Table I | `table1.csv`, `table1.md` |
| Fig. 3 | `figures/fig3_initial_error_outcomes.pdf`, numbers in `tables/initial_error_outcomes.csv` |
| Fig. 4 | `figures/fig4_flags_vs_missed_repairs.pdf`, numbers in `tables/flags_vs_missed_repairs.csv` and `tables/flags_same_review_budget.csv` |
| Section V-A, repair and regression rates | `tables/repair_regression_rates.csv` |
| Section V-A, cost per 1,000 executions | `tables/costs.csv` |
| Section V-D, veto replay | `tables/veto_replay.csv` |
| Section V-E, follow-ups | `tables/followups.csv`, `tables/followup_consequences.csv` |
| Each printed number next to its recomputed value | `paper_numbers.json` |

The command recomputes the labeled evaluation, the contract-cluster bootstrap intervals, the baseline comparison and the follow-up analysis. It calls no model. It succeeds only when both of these hold, and it reports them separately:

- each of the 35 recomputed outputs equals its frozen reference;
- each number printed in the paper equals its recomputed value.

The figures are drawn again from the verified tables and show the same quantities as the paper's figures.

To rerun the four audits and compare all 3,096 cases, 17,635 findings and 15,480 replay records with the frozen audit packets:

```bash
RAGHARNESSDEBUGGER_DATA=../paper-data python -m unittest discover -s tests -v
```
