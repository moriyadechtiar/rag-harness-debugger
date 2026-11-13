"""Run a contract with live models, or audit, replay and evaluate recorded decisions.

Only `run` and `run-dataset` make inference calls. Results are one JSON document on stdout;
progress and errors go to stderr.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    from .audit.rules import POLICIES

    parser = argparse.ArgumentParser(prog="ragharnessdebugger", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Audit, replay and evaluate two synthetic cases")
    demo.add_argument("--output", required=True, type=Path)

    live = commands.add_parser(
        "run", help="Run one contract and hypothesis with live reader models and Jev"
    )
    live.add_argument("--contract", type=Path, required=True)
    live.add_argument("--hypothesis", required=True)
    live.add_argument("--output", type=Path, required=True)
    live.add_argument(
        "--models", type=Path, help="Reader settings JSON; defaults to the paper models"
    )
    live.add_argument("--harness", choices=("first", "revised"), default="revised")
    live.add_argument("--resume", action="store_true", help="Reuse completed calls in this run")

    dataset = commands.add_parser(
        "run-dataset", help="Run a JSON contract dataset with paired live readers"
    )
    dataset.add_argument("dataset", type=Path)
    dataset.add_argument("--output", required=True, type=Path)
    dataset.add_argument("--models", type=Path)
    dataset.add_argument("--harness", choices=("first", "revised"), default="revised")
    dataset.add_argument("--resume", action="store_true")
    dataset.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Concurrent executions; reader model limits also apply",
    )

    resolve = commands.add_parser(
        "resolve-pending", help="List uncertain calls or authorize one retry after reconciliation"
    )
    resolve.add_argument("run", type=Path)
    resolve.add_argument(
        "--request-key", help="Authorize a retry of this request; may incur a duplicate charge"
    )
    resolve.add_argument("--reason", help="Why this uncertain request can be retried")

    execute = commands.add_parser(
        "rerun", help="Execute a reference harness using verified cached responses"
    )
    execute.add_argument("run", type=Path)
    execute.add_argument("--project-root", required=True, type=Path)
    execute.add_argument("--output", required=True, type=Path)
    execute.add_argument("--limit", type=int)
    execute.add_argument("--case-id")
    execute.add_argument("--family")

    audit = commands.add_parser(
        "audit", help="Run the audit layer on frozen run records and freeze the findings"
    )
    audit.add_argument("runs", nargs="+", type=Path)
    audit.add_argument("--project-root", required=True, type=Path)
    audit.add_argument("--output", required=True, type=Path)

    replay = commands.add_parser("replay", help="Replay one policy from recorded outputs")
    replay.add_argument("run", type=Path)
    replay.add_argument("--project-root", required=True, type=Path)
    replay.add_argument("--policy", choices=POLICIES, required=True)
    replay.add_argument("--output", required=True, type=Path)

    evaluate = commands.add_parser(
        "evaluate", help="Labeled evaluation: join reference labels to frozen findings"
    )
    evaluate.add_argument("audit", type=Path)
    evaluate.add_argument("--labels", required=True, type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument(
        "--replays",
        action="store_true",
        help="Also score replay outcomes and audit triage (requires paper extra)",
    )
    evaluate.add_argument(
        "--draws", type=int, default=2000, help="Contract bootstrap draws with --replays"
    )
    evaluate.add_argument(
        "--seed", type=int, default=20261011, help="Bootstrap seed with --replays"
    )

    verify = commands.add_parser(
        "verify", help="Verify a frozen packet against its SHA-256 manifest"
    )
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--root", type=Path)

    selftest = commands.add_parser(
        "selftest", help="Run the auditor's clean controls and injected defects"
    )
    selftest.add_argument("--run", type=Path)
    selftest.add_argument("--project-root", type=Path)

    import_data = commands.add_parser(
        "import-data", help="Verify the released paper archives and import them into a new folder"
    )
    import_data.add_argument("archives", nargs="+", type=Path)
    import_data.add_argument("--output", required=True, type=Path)

    reproduce = commands.add_parser(
        "reproduce-paper", help="Recompute Table I, Fig. 3, Fig. 4 and the Section V numbers"
    )
    reproduce.add_argument("data_root", type=Path)
    reproduce.add_argument("--output", required=True, type=Path)
    reproduce.add_argument("--no-figures", action="store_true")
    return parser


def run_command(args: argparse.Namespace) -> dict:
    if args.command == "run-dataset":
        from .harness.live import run_dataset

        return asyncio.run(
            run_dataset(
                args.dataset,
                args.output,
                models_path=args.models,
                version=args.harness,
                resume=args.resume,
                concurrency=args.concurrency,
            )
        )
    if args.command == "run":
        from .harness.live import run_contract

        return asyncio.run(
            run_contract(
                args.contract,
                args.hypothesis,
                args.output,
                models_path=args.models,
                version=args.harness,
                resume=args.resume,
            )
        )
    if args.command == "resolve-pending":
        from .artifacts import require_directory

        root = require_directory(args.run, label="Run directory")
        if args.request_key:
            from .harness.clients import retry_pending

            return retry_pending(root, args.request_key, args.reason or "")
        if args.reason:
            raise ValueError("--reason requires --request-key")
        return {
            "run": str(root),
            "pending_request_keys": sorted(
                p.stem for p in (root / "v5_provenance/pending").glob("*.json")
            ),
        }
    if args.command == "rerun":
        from .harness.runner import run_frozen

        return run_frozen(
            args.run,
            args.project_root,
            args.output,
            limit=args.limit,
            case_id=args.case_id,
            family=args.family,
        )
    if args.command == "demo":
        from .demo import run_demo

        return run_demo(args.output)
    if args.command == "verify":
        from .artifacts import verify_manifest

        return verify_manifest(args.manifest, root=args.root)
    if args.command == "evaluate":
        from .evaluation import labeled_evaluation

        return {
            "evaluation": str(
                labeled_evaluation(
                    args.audit,
                    args.labels,
                    args.output,
                    replays=args.replays,
                    draws=args.draws,
                    seed=args.seed,
                )
            )
        }
    if args.command == "import-data":
        from .data import import_archives

        return import_archives(args.archives, args.output)
    if args.command == "reproduce-paper":
        from .paper.reproduce import reproduce_paper

        return reproduce_paper(args.data_root, args.output, figures=not args.no_figures)

    from .artifacts import freeze_findings
    from .audit import FrozenRun, audit_run, selftests

    if args.command == "selftest":
        run = FrozenRun(args.run, project_root=args.project_root) if args.run else None
        return selftests(run)
    if args.command == "audit":
        runs = [FrozenRun(path, project_root=args.project_root) for path in args.runs]
        if len({run.name for run in runs}) != len(runs):
            raise ValueError("Run names must be unique within an audit packet")
        tests = {run.name: selftests(run) for run in runs}
        results = [audit_run(run) for run in runs]
        findings = [f for result in results for f in result["findings"]]
        return {
            "audit": str(freeze_findings(results, args.output, tests)),
            "executions": sum(len(result["cases"]) for result in results),
            "findings": len(findings),
            "findings_by_check": dict(sorted(Counter(f["check"] for f in findings).items())),
            "findings_by_type": dict(sorted(Counter(f["type"] for f in findings).items())),
        }
    run = FrozenRun(args.run, project_root=args.project_root)
    tests = selftests(run)
    audited = audit_run(run)
    audited["replays"] = [r for r in audited["replays"] if r["policy"] == args.policy]
    return {"replay_audit": str(freeze_findings([audited], args.output, {run.name: tests}))}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_command(args)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if args.command == "rerun" and (result["mismatches"] or result["cache_boundaries"]):
            return 2
        return 0
    except ImportError as exc:
        extra = (
            "live"
            if args.command in {"run", "run-dataset"}
            else "harness"
            if args.command in {"rerun", "resolve-pending"}
            else "paper"
        )
        print(
            f"error: {exc}. From the repository checkout, install: python -m pip install '.[{extra}]'",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
