# Maintainer tools

These scripts build and verify research artifacts. They are not part of the installed API.

## Verify a source snapshot

The [dated verification record](verification/2026-11-12-cleanup/release.json) identifies
its tested source bytes and results. Earlier records remain in Git history.

```bash
python -m pip install '.[dev,live,paper]'
ruff check src tests maintainers examples
ruff format --check src tests maintainers examples
RAGHARNESSDEBUGGER_DATA=/path/to/paper-data python -m unittest discover -s tests -v
python maintainers/verify_harness.py /path/to/paper-data --output /path/to/new-executions
ragharnessdebugger reproduce-paper /path/to/paper-data --output /path/to/new-report
```

The harness verifier recomputes both controllers on both cohorts from frozen initial
evidence and answers. Every request must match a verified cached response; it makes no
new inference calls. The paper command checks the reference tables and printed numbers.

Keep one compact `release.json` under `verification/<date>/`, with the package version,
timestamp, complete `source_tree_sha256`, `pyproject_sha256` and observed check results.
Detailed output packets belong with the release artifacts or CI results. They need not
be copied into the source repository. Replace a superseded record only after rerunning
its checks; retain earlier evidence in Git history.

```bash
python maintainers/check_snapshot.py maintainers/verification/2026-11-12-cleanup/release.json --source-root .
```

This explicit comparison reports source differences without paper data. Normal CI
checks current behavior and record consistency; it does not treat an older snapshot
as verification of later edits.

## Check initial retrieval

```bash
python maintainers/verify_initial_retrieval.py /path/to/paper-data --output /path/to/new-initial-check
```

This checks candidate pools, context omissions, recorded Jev ranking order, packed
evidence and initial-reader request identities. Development has 1,600 verifiable
executions; the 1,496 replication executions lack candidate-pool records and are
reported as unverifiable. It uses recorded rankings and makes no model calls.

## Build and publish the original archives

```bash
python maintainers/build_archives.py --data-root /path/to/project-tree --output /path/to/new-archives
python maintainers/publish_artifacts.py /path/to/new-archives
python maintainers/publish_artifacts.py /path/to/new-archives --create-draft --target COMMIT_SHA
```

The builder follows verified dependencies from the frozen packets and writes three
archives with deterministic member order, timestamps and permissions. Compressed bytes
also depend on the compression library. The publisher verifies the pinned sizes and
hashes before uploading to a draft `paper-inputs-v1` release through an authenticated
GitHub CLI. It refuses to overwrite an existing release.

The ZIPs belong in release assets. Once published, their actual download URLs go in
`resources/data_catalog.json` and `docs/data.md`. Software tags and archived research
data have separate versions; citation metadata should identify the artifact being used.
