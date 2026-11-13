# Provenance

## Frozen runs and audit packets

| Cohort | First version | Revised version | Frozen audit packet |
|---|---|---|---|
| Development | `runs/v5_reviewed_001` | `runs/v6_dev_reviewed_001` | `reports/repair_audit/20261011T170514453445Z_e040695ccdc2` |
| Replication | `runs/v5_replication_020_001` | `runs/v6_replication_reviewed_001` | `reports/repair_audit/20261011T175336609678Z_34e2e33c8c2a` |

`resources/paper.json` pins these locations and the SHA-256 of each packet's manifest. `import-data` checks every imported file against its archive manifest, and `reproduce-paper` checks the pins again before it computes anything.

## Where the audit code comes from

The audit modules are a port of the auditor that produced the frozen audit packets, rules version `repair-audit-2.0.0`. The original is `repair_auditor.py` inside the replication packet, SHA-256 `f1cca91980c5190ea8d0c0e0c0caf64cef8c497dede8be8023ffc489ffef103f`.

The port splits that file into modules, maps the recorded absolute paths onto a local data root, and rejects any path outside it. The paper's checks are preserved. Rerunning the port on the four runs reproduces all 3,096 cases, 17,635 findings and 15,480 replay records of the frozen packets, compared as multisets. `tests/test_audit_equivalence.py` repeats that comparison whenever `RAGHARNESSDEBUGGER_DATA` is set.

For new Python-generated runs, the same non-executing constant reader accepts the declared
controller `.py` file. The identity pins every shipped harness module copied into the run.
The historical notebook input path is unchanged.
New source rows with a failed initial Jev ranking receive an additional operational-health
warning. This extension does not change the paper's frozen findings. Audit packets also
include a CSV rendering of findings alongside the canonical JSONL records.

The 0.2.0a5 release also checks actual terminal decisions against the declared acceptance
rule. A veto bypass is a violation even when the selected candidate is mechanically valid;
replay stops at that inconsistent trace. The audit coordinator is split into independent
checks in a stable order. These changes reproduce the historical packets exactly. Their
package version and source bytes are bound in each newly frozen audit manifest; the
historical `repair-audit-2.0.0` identifier continues to identify the paper's rule set.

## Executable harness

`harness/source_map.json` pins the notebooks from which the reference controllers and their
dependencies were ported. `maintainers/verify_harness.py` recomputes the repair trajectories
from the original E0/A0 inputs using verified identical requests. Its comparison retains
all computation fields and excludes only the implementation identity, timing fields and
timestamp-dependent event chain. See [the execution guide](harness.md) for the precise
boundary and the API that also executes initial retrieval on new inputs.

## Prompts

Each file in `resources/prompts/` holds the exact UTF-8 bytes of the prompt constant in the harness code, with no added newline. `resources/resource_manifest.json` records the SHA-256 of each prompt and of the harness notebook it was read from.

## What the hashes establish

- SHA-256 checks establish consistency with the frozen records. They are no digital signature and no independent certification of the experiment.
- Some early Jev receipts bind the response bytes and an embedded request key without the information needed to recompute the request identity. The auditor keeps their narrower verification scope.
- Provenance that the first harness version did not record stays missing. Packaging the files does not restore it.
- Harness version 0.4.2 is outside the paper and outside this release.

Maintainer resources, including the archive builder, are in [`maintainers/`](../maintainers/README.md).

## Verification snapshots

The dated record in `maintainers/verification/` describes the exact source hashes tested
on its recorded date. Earlier records remain in Git history. Neither a date nor a package
version certifies a later source tree.
Normal CI exercises current behavior and checks record consistency; the explicit
`maintainers/check_snapshot.py` command compares a checkout with a selected record without
requiring the paper data. Full-data results for changed code belong in a new dated record.
