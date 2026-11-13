"""Exercise the dataset workflow with stand-in responses and no provider calls.

python examples/run_dataset_example.py examples/dataset.json outputs/offline-dataset
"""

import argparse
import asyncio
import json
from pathlib import Path

from offline_contract import jev, reader

from ragharnessdebugger.harness.config import paper_config
from ragharnessdebugger.harness.dataset import load_dataset, save_dataset_labels
from ragharnessdebugger.harness.live import summarize_run
from ragharnessdebugger.harness.pipeline import run_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    config = paper_config()
    contexts, labels = load_dataset(args.dataset, config, args.output.name)
    label_path = save_dataset_labels(args.output, labels, resume=args.resume)
    states = asyncio.run(
        run_cases(
            contexts,
            config,
            args.output,
            reader=reader,
            jev=jev,
            resume=args.resume,
            concurrency=args.concurrency,
        )
    )
    print(
        json.dumps(
            {
                **summarize_run(args.output, states, resume=args.resume),
                "stand_in_responses": True,
                "labels": str(label_path) if label_path else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
