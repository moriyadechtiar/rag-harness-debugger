# Data

The paper's reusable resources are three archives. Their names, sizes and SHA-256 values are pinned in [`data_catalog.json`](../src/ragharnessdebugger/resources/data_catalog.json), which ships with the package.

| Archive | Files | Size | Content |
|---|---:|---:|---|
| `harnessdebugger-paper-audit-inputs-v1.zip` | 52,595 | 133 MB | The 3,096 execution traces of the four runs, with their documents, cached model responses, parent traces and harness code snapshots, and both frozen audit packets |
| `harnessdebugger-paper-evaluation-inputs-v1.zip` | 4,569 | 12 MB | Reference labels, the frozen labeled evaluations, one label file per run, and the BM25-only and whole-contract comparison |
| `harnessdebugger-paper-reporting-inputs-v1.zip` | 50 | 0.5 MB | The recorded cost reports and the frozen reference tables that `reproduce-paper` compares against |

The checkout includes a [self-contained paired paper example](../examples/paper_run/README.md)
with recorded evidence and responses. **The three full archives are not yet available
for download.** The included example can be audited and rerun immediately; full paper
reproduction requires the archives listed above. Download links will appear here when
the artifact release is published.

## Import

```bash
ragharnessdebugger import-data \
  harnessdebugger-paper-audit-inputs-v1.zip \
  harnessdebugger-paper-evaluation-inputs-v1.zip \
  harnessdebugger-paper-reporting-inputs-v1.zip \
  --output ../paper-data
```

The importer checks each archive against the catalog, then checks every file against the archive's own manifest. It writes into a new directory and leaves nothing behind if a check fails. The output directory is the `DATA_ROOT` that the other commands expect.

The audit archive can be imported alone to audit and replay without labels. The evaluation archive needs the audit archive, and the reporting archive needs both.

## Locate the original records

Paths below are relative to the imported data root:

| Resource | Path |
|---|---|
| Per-execution states, evidence, candidates and decisions | `runs/RUN/v5_rows/*.json` |
| Contract text, segmented units and corrected structural graphs | `runs/RUN/v5_inputs/documents/*.json` (`document`, `units`, `graph` fields) |
| Initial evidence and answers supplied to repair | `runs/RUN/v5_inputs/source_rows/*.json` |
| Run identity, configuration and planned executions | `runs/RUN/v5_identity.json`, `v5_config_snapshot.json`, `v5_plan.json` |
| Pre-run declarations, where recorded | `runs/RUN/declaration.json` |
| Cached requests/responses, bindings and parent inputs | Run provenance and cache paths pinned by the frozen audit's `inputs.json` |
| Frozen audit findings and replay records | `reports/repair_audit/PACKET/` |
| Frozen label-joined evaluations | `reports/repair_audit/PACKET/evaluation_with_labels_*/` |
| Decision-time capability audit and evaluation | `reports/intervention_capability/` |

[Provenance](provenance.md) gives the exact packet paths. Historical omissions remain
visible: the first-version records do not provide the revised version's replay guarantees.

## Label files

After import, `evaluation/labels/` holds one CSV per run with `run,case_id,family,gold` columns.

| Run | Paper | Executions |
|---|---|---:|
| `v5_reviewed_001` | First version, development | 800 |
| `v6_dev_reviewed_001` | Revised version, development | 800 |
| `v5_replication_020_001` | First version, replication | 748 |
| `v6_replication_reviewed_001` | Revised version, replication | 748 |

## Terms

The contracts and reference labels come from ContractNLI by Koreeda and Manning, released under CC BY 4.0. Cite it when you use the data. The traces also contain model outputs from the reader models and from Jev.
