"""Compare regenerated tables and printed results with the paper's frozen outputs."""

import json

import pandas as pd
from pandas.testing import assert_frame_equal

from ..artifacts import IntegrityError, read_jsonl


def compare_csv(actual, expected):
    left, right = pd.read_csv(actual, encoding="utf-8"), pd.read_csv(expected, encoding="utf-8")
    try:
        assert_frame_equal(
            left, right, check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12
        )
    except AssertionError as exc:
        raise IntegrityError(
            f"Table differs from frozen reference: {expected.name}: {exc}"
        ) from exc
    return {
        "rows": len(left),
        "columns": len(left.columns),
        "equal": True,
        "numeric_tolerance": 1e-12,
    }


def compare_jsonl(actual, expected):
    from collections import Counter

    def rows(path):
        return Counter(
            json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            for row in read_jsonl(path)
        )

    if rows(actual) != rows(expected):
        raise IntegrityError(f"Records differ from frozen reference: {expected.name}")
    return {"rows": sum(rows(actual).values()), "equal": True}
