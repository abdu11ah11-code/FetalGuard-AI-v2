"""Class-conditional (Mondrian) split conformal prediction.

For a calibration set of (probability vector, true class) pairs, the non-conformity score of a case for
class c is 1 - p_c. The prediction set of a new case holds every class whose score is not larger than the
ceil((n_c + 1)(1 - alpha)) / n_c empirical quantile of the calibration scores of class c. If calibration
and new cases are exchangeable within each class, each class is covered with probability >= 1 - alpha.
Here cases are grouped (exams, pregnancies) and the calibration scores come from cross-validation
models, so the guarantee is approximate and the empirical coverage is always reported next to it.

A set with one class is a confident answer. A set with several classes means "not sure, refer".
"""
from __future__ import annotations

import numpy as np


def fit(proba, y, alpha=0.1):
    """Per-class thresholds on 1 - p_c. A class with too few calibration cases gets inf (always included)."""
    proba, y = np.asarray(proba, float), np.asarray(y).astype(int)
    q = np.full(proba.shape[1], np.inf)
    for c in range(proba.shape[1]):
        s = np.sort(1 - proba[y == c, c])
        k = int(np.ceil((len(s) + 1) * (1 - alpha)))
        if 1 <= k <= len(s):
            q[c] = s[k - 1]
    return q


def predict_sets(proba, q):
    """Boolean (n, k) matrix: which classes are in each prediction set."""
    return (1 - np.asarray(proba, float)) <= q


def summarise(sets, y):
    """Coverage overall and per class, and how often the answer is one class, several or none."""
    y = np.asarray(y).astype(int)
    hit = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    one = size == 1
    return {"coverage": float(hit.mean()),
            "coverage_per_class": [float(hit[y == c].mean()) if (y == c).any() else None for c in range(sets.shape[1])],
            "n_per_class": [int((y == c).sum()) for c in range(sets.shape[1])],
            "single": float(one.mean()), "multiple": float((size > 1).mean()), "empty": float((size == 0).mean()),
            "accuracy_when_single": float(hit[one].mean()) if one.any() else None}
