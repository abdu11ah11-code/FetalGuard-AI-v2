"""Evaluation metrics with grouped bootstrap confidence intervals.

Binary:   ROC-AUC, PR-AUC, balanced accuracy, sensitivity, specificity, F1, and sensitivity at a
          fixed 15 % false-positive rate (the operating point Petrozziello et al. 2019 report).
3-class:  balanced accuracy, macro-F1, per-class recall, macro one-vs-rest ROC-AUC.
CIs: 95 % percentile intervals from a bootstrap that resamples *groups* (exams / pregnancies), so
correlated recordings of one group move together.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score, roc_curve)


def sens_at_fpr(y, s, fpr_target=0.15):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def binary_metrics(y, p1, threshold=0.5):
    pred = (p1 >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p1),
        "pr_auc": average_precision_score(y, p1),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "sensitivity": recall_score(y, pred, pos_label=1, zero_division=0),
        "specificity": recall_score(y, pred, pos_label=0, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "sens_at_15fpr": sens_at_fpr(y, p1, 0.15),
    }


def multiclass_metrics(y, proba):
    pred = proba.argmax(axis=1)
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "accuracy": float((pred == y).mean()),
        "recall_normal": rec[0], "recall_suspect": rec[1], "recall_pathological": rec[2],
        "roc_auc_ovr": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
    }


def compute(y, proba):
    return multiclass_metrics(y, proba) if proba.shape[1] > 2 else binary_metrics(y, proba[:, 1])


def grouped_bootstrap(y, proba, groups, n=1000, seed=0):
    """{metric: (point, lo, hi)} with a group-level percentile bootstrap."""
    rng = np.random.default_rng(seed)
    point = compute(y, proba)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ug))]
    samples = {k: [] for k in point}
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[i] for i in pick])
        if len(np.unique(y[idx])) < len(np.unique(y)):
            continue
        try:
            m = compute(y[idx], proba[idx])
        except ValueError:
            continue
        for k, v in m.items():
            samples[k].append(v)
    return {k: (float(point[k]), float(np.percentile(samples[k], 2.5)), float(np.percentile(samples[k], 97.5)))
            for k in point}
