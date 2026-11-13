"""The two recorded contract-cluster bootstrap algorithms, kept distinct."""

import numpy as np


def paired_interval(diff, docs, draws=2000, seed=20261011):
    """Version comparisons: resample whole contracts; return percentage points."""
    diff, docs = np.asarray(diff, float), np.asarray(docs)
    if len(diff) != len(docs) or draws < 1:
        raise ValueError("Aligned values/groups and positive draws are required")
    if not len(diff):
        return None, None, None
    if not np.isfinite(diff).all():
        raise ValueError("Paired differences must be finite")
    unique = np.unique(docs)
    indices = {doc: np.where(docs == doc)[0] for doc in unique}
    rng = np.random.default_rng(seed)
    means = [
        diff[np.concatenate([indices[doc] for doc in rng.choice(unique, len(unique))])].mean()
        for _ in range(draws)
    ]
    return 100 * diff.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)


def baseline_interval(diff, groups, draws=2000, seed=20261011):
    """Baseline comparisons: paired observed rows; return proportions and counts."""
    values, groups = np.asarray(diff, float), np.asarray(groups, str)
    if len(values) != len(groups) or draws < 1:
        raise ValueError("Aligned values/groups and positive draws are required")
    good = np.isfinite(values)
    values, groups = values[good], groups[good]
    if not len(values):
        return None, None, None, 0, 0
    unique = np.unique(groups)
    idx = {group: i for i, group in enumerate(unique)}
    membership = np.array([idx[group] for group in groups])
    sums = np.bincount(membership, weights=values, minlength=len(unique))
    counts = np.bincount(membership, minlength=len(unique))
    sample = np.random.default_rng(seed).integers(0, len(unique), size=(draws, len(unique)))
    means = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi), len(values), len(unique)
