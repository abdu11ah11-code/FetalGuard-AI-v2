"""Statistical tests and calibration measures used by the robustness analyses.

delong_test      paired DeLong test for two ROC-AUCs on the same cases (Sun & Xu 2014 fast algorithm)
calibration      Brier score, expected calibration error (equal-count bins) and reliability-curve points
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1  # 1-based average rank of the tie block
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _delong_components(y, scores):
    """AUCs and DeLong covariance for k score vectors (k, n) on the same binary labels."""
    y = np.asarray(y).astype(int)
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01)) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.atleast_2d(np.cov(v10)) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    return aucs, sx / m + sy / n


def delong_test(y, s1, s2):
    """Two-sided paired DeLong test. Returns dict(auc1, auc2, diff, ci_lo, ci_hi, z, p)."""
    aucs, cov = _delong_components(y, np.vstack([s1, s2]).astype(float))
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = float(np.sqrt(max(var, 1e-300)))
    z = diff / se if var > 0 else 0.0
    p = float(2 * stats.norm.sf(abs(z))) if var > 0 else 1.0
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": float(diff),
            "ci_lo": float(diff - 1.96 * se), "ci_hi": float(diff + 1.96 * se), "z": float(z), "p": p}


def delong_ci(y, s, alpha=0.05):
    """ROC-AUC with a DeLong confidence interval (clipped to [0, 1])."""
    aucs, cov = _delong_components(y, np.atleast_2d(np.asarray(s, float)))
    se = float(np.sqrt(cov[0, 0]))
    zq = stats.norm.ppf(1 - alpha / 2)
    return float(aucs[0]), max(0.0, float(aucs[0] - zq * se)), min(1.0, float(aucs[0] + zq * se))


def calibration(y, p, n_bins=10):
    """Brier score, ECE over equal-count bins, and (mean predicted, observed rate, count) per bin."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="mergesort")
    bins = [b for b in np.array_split(order, n_bins) if len(b)]
    curve = [(float(p[b].mean()), float(y[b].mean()), int(len(b))) for b in bins]
    ece = sum(c * abs(mp - obs) for mp, obs, c in curve) / len(y)
    return {"brier": float(np.mean((p - y) ** 2)), "ece": float(ece),
            "mean_predicted": float(p.mean()), "observed_rate": float(y.mean()), "curve": curve}
