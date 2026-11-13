"""Own-data identities, bounded scheduling, resume, and label-free audit boundaries."""

import asyncio
import copy
import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Install the harness extra")

from ragharnessdebugger.audit import FrozenRun, audit_run
from ragharnessdebugger.harness.clients import RequestNotAccepted
from ragharnessdebugger.harness.config import case_contexts, paper_config
from ragharnessdebugger.harness.dataset import dataset_contexts, save_dataset_labels
from ragharnessdebugger.harness.pipeline import run_cases

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "offline_contract", ROOT / "examples/offline_contract.py"
)
standin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(standin)
DATA = json.loads((ROOT / "examples/dataset.json").read_text(encoding="utf-8"))


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.config = paper_config()

    def test_multiple_hypotheses_get_distinct_stable_ids_and_labels_stay_separate(self):
        contexts, labels = dataset_contexts(DATA, self.config, "run")
        self.assertEqual(len(contexts), 8)
        self.assertEqual(len({(c.case_id, c.family) for c in contexts}), 8)
        self.assertEqual({r["case_id"] for r in labels}, {c.case_id for c in contexts})
        unlabelled = copy.deepcopy(DATA)
        for d in unlabelled["documents"]:
            d.pop("labels")
        self.assertEqual(dataset_contexts(unlabelled, self.config, "run"), (contexts, []))
        pairs = [
            case_contexts(DATA["documents"][0]["text"], h, self.config)
            for h in DATA["hypotheses"].values()
        ]
        self.assertNotEqual(pairs[0][0].case_id, pairs[1][0].case_id)
        self.assertEqual(
            pairs[0],
            case_contexts(
                DATA["documents"][0]["text"], next(iter(DATA["hypotheses"].values())), self.config
            ),
        )

    def test_native_contractnli_preserves_ids_and_strips_annotations(self):
        native = {
            "labels": {k: {"hypothesis": h} for k, h in DATA["hypotheses"].items()},
            "documents": [
                {
                    "id": d["id"],
                    "text": d["text"],
                    "spans": [[0, 5]],
                    "annotation_sets": [
                        {
                            "annotations": {
                                k: {"choice": g, "spans": [0]} for k, g in d["labels"].items()
                            }
                        }
                    ],
                }
                for d in DATA["documents"]
            ],
        }
        self.assertEqual(
            dataset_contexts(native, self.config, "run"), dataset_contexts(DATA, self.config, "run")
        )
        native["documents"][0]["annotation_sets"] *= 2
        with self.assertRaisesRegex(ValueError, "annotation set"):
            dataset_contexts(native, self.config, "run")

    def test_bad_ids_and_partial_labels_fail_before_execution(self):
        for mutation, message in (
            ("duplicate", "duplicate document"),
            ("partial", "every hypothesis"),
            ("unknown", "supported label"),
        ):
            data = copy.deepcopy(DATA)
            if mutation == "duplicate":
                data["documents"][1]["id"] = data["documents"][0]["id"]
            elif mutation == "partial":
                data["documents"][0]["labels"].pop("h1")
            else:
                data["documents"][0]["labels"]["h1"] = "maybe"
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, message):
                dataset_contexts(data, self.config, "run")

    def test_parallel_run_deduplicates_requests_honors_limits_and_resumes(self):
        models = replace(
            self.config.models,
            models=tuple(replace(m, max_concurrency=1) for m in self.config.models.models),
        )
        config = replace(self.config, models=models)
        contexts, labels = dataset_contexts(DATA, config, "parallel")
        active, maximum, calls = Counter(), Counter(), Counter()

        async def reader(request):
            key = request.provider
            active[key] += 1
            maximum[key] = max(maximum[key], active[key])
            calls["reader"] += 1
            await asyncio.sleep(0.001)
            active[key] -= 1
            return await standin.reader(request)

        async def jev(request):
            calls["jev"] += 1
            await asyncio.sleep(0.001)
            return await standin.jev(request)

        async def unexpected(request):
            self.fail("Resume must reuse every completed response")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "parallel"
            path = save_dataset_labels(output, labels)
            self.assertEqual(path.parent, output.parent)
            states = asyncio.run(
                run_cases(contexts, config, output, reader=reader, jev=jev, concurrency=4)
            )
            self.assertEqual(len(states), 8)
            self.assertTrue(all(n == 1 for n in maximum.values()))
            self.assertEqual(
                sum(calls.values()), len(list((output / "v5_provenance/requests").glob("*.json")))
            )
            self.assertFalse(list((output / "v5_provenance/pending").glob("*.json")))
            resumed = asyncio.run(
                run_cases(
                    contexts,
                    config,
                    output,
                    reader=unexpected,
                    jev=unexpected,
                    concurrency=2,
                    resume=True,
                )
            )
            self.assertEqual([s["final"] for s in states], [s["final"] for s in resumed])
            self.assertEqual(save_dataset_labels(output, labels, resume=True), path)
            audited = audit_run(FrozenRun(output, project_root=tmp))
            self.assertEqual(len(audited["cases"]), 8)
            self.assertFalse(
                [f for f in audited["findings"] if f["type"] in {"violation", "unverifiable"}]
            )

    def test_parallel_failure_keeps_finished_calls_and_resumes_without_duplicate_work(self):
        contexts, _ = dataset_contexts(DATA, self.config, "run")
        count = 0

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"

            # Reject deterministically before the first await permits another call.
            async def reader(request):
                nonlocal count
                count += 1
                if count == 1:
                    raise RequestNotAccepted("synthetic rate limit")
                await asyncio.sleep(0.001)
                return await standin.reader(request)

            with self.assertRaisesRegex(RequestNotAccepted, "rate limit"):
                asyncio.run(
                    run_cases(
                        contexts, self.config, output, reader=reader, jev=standin.jev, concurrency=4
                    )
                )
            completed = {
                p.name: p.read_bytes() for p in (output / "v5_provenance/raw").glob("*.json")
            }
            self.assertTrue(completed)
            self.assertFalse((output / ".writer.lock").exists())
            self.assertFalse(list((output / "v5_provenance/pending").glob("*.json")))
            states = asyncio.run(
                run_cases(
                    contexts,
                    self.config,
                    output,
                    reader=reader,
                    jev=standin.jev,
                    concurrency=4,
                    resume=True,
                )
            )
            self.assertEqual(len(states), 8)
            for name, data in completed.items():
                self.assertEqual((output / "v5_provenance/raw" / name).read_bytes(), data)
