"""Prepare source-only contexts and a separate label table from contract datasets."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

from ..artifacts import read_csv, write_csv
from ..audit.rules import LABELS
from .config import case_contexts
from .core import CaseContext, HarnessConfig


def dataset_contexts(
    dataset: dict, config: HarnessConfig, run_name: str, *, split: str = "user"
) -> tuple[list[CaseContext], list[dict]]:
    """Read the documented JSON format or ContractNLI; annotations never enter contexts.

    Labels are optional, but when supplied they must cover every hypothesis of every
    document. ContractNLI imports require one annotation set per document; conflicting
    annotators need an explicit adjudication before import.
    """
    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be a JSON object")
    hypotheses = dataset.get("hypotheses")
    native = hypotheses is None and isinstance(dataset.get("labels"), dict)
    if native:
        definitions = dataset["labels"]
        if not all(isinstance(v, dict) for v in definitions.values()):
            raise ValueError("ContractNLI labels must contain hypothesis definitions")
        hypotheses = {k: v.get("hypothesis") for k, v in definitions.items()}
    if (
        not isinstance(hypotheses, dict)
        or not hypotheses
        or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not v.strip()
            for k, v in hypotheses.items()
        )
    ):
        raise ValueError("Dataset needs a nonempty hypotheses mapping from IDs to text")
    documents = dataset.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Dataset needs a nonempty documents list")
    contexts, labels, seen = [], [], set()
    labeled = []
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Every document must be an object with id and text")
        identifier = document.get("id")
        if isinstance(identifier, bool) or not isinstance(identifier, (str, int)):
            raise ValueError("Every document needs a string or integer id")
        identifier = str(identifier)
        if not identifier.strip() or identifier in seen:
            raise ValueError("Empty or duplicate document id: " + identifier)
        seen.add(identifier)
        gold = document.get("labels")
        if native:
            sets = document.get("annotation_sets", [])
            if not isinstance(sets, list) or len(sets) > 1:
                raise ValueError(
                    "ContractNLI import requires at most one annotation set per document"
                )
            if sets:
                annotations = sets[0].get("annotations") if isinstance(sets[0], dict) else None
                if not isinstance(annotations, dict) or not all(
                    isinstance(v, dict) for v in annotations.values()
                ):
                    raise ValueError("Invalid ContractNLI annotations for document " + identifier)
                gold = {k: v.get("choice") for k, v in annotations.items()}
        labeled.append(gold is not None)
        if gold is not None and (
            not isinstance(gold, dict)
            or set(gold) != set(hypotheses)
            or any(not isinstance(v, str) or v not in LABELS for v in gold.values())
        ):
            raise ValueError(
                "Labels must cover every hypothesis with a supported label: " + identifier
            )
        # Segment each document once, then vary only the hypothesis and reader identity.
        first_hypothesis = next(iter(hypotheses.values()))
        base = case_contexts(
            document.get("text"),
            first_hypothesis,
            config,
            filename=str(document.get("file_name", identifier + ".txt")),
        )
        for hypothesis_id, hypothesis in hypotheses.items():
            case_id = ":".join(quote(str(p), safe="") for p in (split, identifier, hypothesis_id))
            for context in base:
                contexts.append(
                    replace(
                        context,
                        split=split,
                        original_document_id=identifier,
                        hypothesis_id=hypothesis_id,
                        hypothesis=hypothesis,
                        case_id=case_id,
                    )
                )
                if gold is not None:
                    labels.append(
                        {
                            "run": run_name,
                            "case_id": case_id,
                            "family": context.family,
                            "gold": gold[hypothesis_id],
                        }
                    )
    if any(labeled) and not all(labeled):
        raise ValueError("Supply labels for all documents or omit them entirely")
    return contexts, labels


def load_dataset(
    path: str | Path, config: HarnessConfig, run_name: str
) -> tuple[list[CaseContext], list[dict]]:
    """Validate the whole dataset before starting any paid request."""
    return dataset_contexts(json.loads(Path(path).read_text(encoding="utf-8")), config, run_name)


def save_dataset_labels(
    output: str | Path, labels: list[dict], *, resume: bool = False
) -> Path | None:
    """Keep optional labels alongside the run, outside its auditable input directory."""
    output = Path(output)
    path = output.with_name(output.name + ".labels.csv")
    if path.exists():
        if not resume or read_csv(path, required=("run", "case_id", "family", "gold")) != labels:
            raise ValueError(
                "Labels output already exists or differs from the resumed dataset: " + str(path)
            )
    elif labels:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(path, labels)
    return path if labels else None
