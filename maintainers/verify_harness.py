"""Re-execute every paper repair trajectory using only verified cached responses."""

import argparse
import json
from pathlib import Path

from ragharnessdebugger.artifacts import require_new_output, write_json
from ragharnessdebugger.harness.runner import run_frozen
from ragharnessdebugger.paper.pins import pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = require_new_output(args.output)
    output.mkdir(parents=True)
    results = []
    for cohort in pins()["cohorts"].values():
        for version in ("first", "revised"):
            name = cohort[version]
            result = run_frozen(args.data_root / "runs" / name, args.data_root, output / name)
            results.append(result)
    passed = all(r["executions"] == r["matches"] for r in results)
    report = {"passed": passed, "runs": results, "new_inference_calls": 0}
    write_json(output / "harness_verification.json", report)
    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
