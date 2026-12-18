"""Phase 2 results table and graphs for the term paper (AI372 guideline metrics), from saved test predictions.

For every task the same held-out test set is used for all algorithms. Metrics: accuracy,
precision, recall, F1 (macro for UCI 3-class, positive class for binary tasks), plus balanced
accuracy, Pathological recall / ROC-AUC / PR-AUC, with 95 % grouped-bootstrap CIs.

    python scripts/v2/phase2_results_table.py
Writes reports/v2/phase2/results_table.md, results_table.csv and results_*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, precision_recall_curve,  # noqa: E402
                             precision_score, recall_score)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import metrics  # noqa: E402
from fetalguard.models import classical as C  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, SPLITS  # noqa: E402

OUT = REPORTS / "phase2"
PRED = PROCESSED / "preds"
TITLES = {"uci": "UCI, 3-class NSP", "jnu": "JNU-CTG, expert Normal vs Abnormal", "ctu": "CTU-UHB, pH < 7.05"}


def guideline_metrics(y, proba):
    k = proba.shape[1]
    pred = proba.argmax(1) if k > 2 else (proba[:, 1] >= 0.5).astype(int)
    avg = "macro" if k > 2 else "binary"
    m = {"accuracy": accuracy_score(y, pred),
         "precision": precision_score(y, pred, average=avg, zero_division=0),
         "recall": recall_score(y, pred, average=avg, zero_division=0),
         "f1": f1_score(y, pred, average=avg, zero_division=0)}
    m.update(metrics.compute(y, proba))
    return m


def boot(y, proba, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    point = guideline_metrics(y, proba)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ug))]
    s = {k: [] for k in point}
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[idx])) < len(np.unique(y)):
            continue
        for k, v in guideline_metrics(y[idx], proba[idx]).items():
            s[k].append(v)
    return {k: (point[k], np.percentile(s[k], 2.5), np.percentile(s[k], 97.5)) for k in point}


COLS = {
    "uci": ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "recall_pathological", "roc_auc_ovr"],
    "jnu": ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc"],
    "ctu": ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc", "sens_at_15fpr"],
}


def main():
    res = json.loads((OUT / "step1_results.json").read_text())
    rows, md = [], ["# Phase 2 results: classical models on the held-out test sets", "",
                    "Every algorithm in a table is scored on the same test set. Values are point estimates with 95 % "
                    "grouped-bootstrap CIs (exams / pregnancies resampled). CV = mean grouped 5-fold score on the "
                    "development set (balanced accuracy for UCI, ROC-AUC otherwise), used for tuning and model choice.", ""]
    curves = {}
    for task in ("uci", "jnu", "ctu"):
        if task not in res:
            continue
        split = pd.read_csv(SPLITS / C.TASKS[task]["split"])[["record_id", "group_id"]]
        md += [f"## {TITLES[task]} (test n = {res[task]['n_test']:,}, classes {res[task]['test_class_counts']})", ""]
        hdr = ["Model", "CV"] + COLS[task]
        md += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for name, info in res[task]["models"].items():
            d = pd.read_csv(PRED / f"{task}_{name}_test.csv").merge(split, on="record_id")
            proba = d[[c for c in d.columns if c.startswith("p") and c[1:].isdigit()]].to_numpy()
            b = boot(d.y.to_numpy(), proba, d.group_id.to_numpy())
            curves[(task, name)] = (d.y.to_numpy(), proba)
            cells = [name, f"{info['cv_objective']:.3f}"] + [f"{b[c][0]:.3f} ({b[c][1]:.2f}-{b[c][2]:.2f})" for c in COLS[task]]
            md.append("| " + " | ".join(cells) + " |")
            rows.append({"task": task, "model": name, "cv": info["cv_objective"],
                         **{c: b[c][0] for c in COLS[task]}, **{f"{c}_lo": b[c][1] for c in COLS[task]},
                         **{f"{c}_hi": b[c][2] for c in COLS[task]}})
        md.append("")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "results_table.csv", index=False)
    (OUT / "results_table.md").write_text("\n".join(md), encoding="utf-8")

    # graphs: grouped bars of guideline metrics per task
    for task in tab.task.unique():
        t = tab[(tab.task == task) & ~tab.model.str.contains(r"\+")]
        cols = ["accuracy", "precision", "recall", "f1"] + (["balanced_accuracy"] if task == "uci" else ["roc_auc"])
        fig, ax = plt.subplots(figsize=(9, 3.8))
        w = 0.8 / len(t)
        for i, (_, r) in enumerate(t.iterrows()):
            ax.bar(np.arange(len(cols)) + i * w, [r[c] for c in cols], w, label=r.model)
        ax.set_xticks(np.arange(len(cols)) + 0.4 - w / 2)
        ax.set_xticklabels([c.replace("_", " ") for c in cols])
        ax.set_ylim(0, 1)
        ax.set_title(f"{TITLES[task]}: test-set comparison")
        ax.legend(ncol=5, fontsize=8, loc="lower center")
        fig.tight_layout()
        fig.savefig(OUT / f"results_{task}_metrics.png", dpi=150)
        plt.close(fig)
        # confusion matrices
        names = list(t.model)
        fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.2))
        for ax, n in zip(np.atleast_1d(axes), names):
            y, p = curves[(task, n)]
            pred = p.argmax(1) if p.shape[1] > 2 else (p[:, 1] >= 0.5).astype(int)
            ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=C.TASKS[task]["classes"], ax=ax,
                                                    colorbar=False, xticks_rotation=30)
            ax.set_title(n, fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / f"results_{task}_confusion.png", dpi=130)
        plt.close(fig)
        if task != "uci":
            fig, ax = plt.subplots(figsize=(5, 4))
            for n in names:
                y, p = curves[(task, n)]
                pr, rc, _ = precision_recall_curve(y, p[:, 1])
                ax.plot(rc, pr, label=n)
            ax.axhline(y.mean(), color="k", ls=":", lw=1, label=f"prevalence {y.mean():.2f}")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title(f"{TITLES[task]}: precision-recall")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(OUT / f"results_{task}_pr.png", dpi=150)
            plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
