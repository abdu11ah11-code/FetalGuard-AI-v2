"""Phase 2, step 2: class-imbalance strategies and decision thresholds.

One model family (LightGBM, the best or joint-best family in step 1 and the one focal loss is
implemented for) with step 1's tuned hyper-parameters, trained four ways:
    none          no re-weighting
    class_weight  balanced class weights (step 1 default)
    smote         SMOTE oversampling of the training folds only (after median imputation)
    focal         focal loss, gamma = 2, alpha = balanced class weights (fetalguard/models/focal.py)

Decision rule, chosen on development out-of-fold predictions only:
    binary   Youden threshold (max sensitivity + specificity - 1); for CTU-UHB also the threshold
             giving a 15 % false-positive rate on the development set
    3-class  per-class probability weights (grid) that maximise development balanced accuracy

    python scripts/v2/phase2_step2_imbalance.py
Outputs reports/v2/phase2/step2_results.json, step2_table.md, step2_*.png
"""
from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.pipeline import make_pipeline as imb_pipeline  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,  # noqa: E402
                             recall_score, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard.models import classical as C  # noqa: E402
from fetalguard.models.focal import FocalLGBM  # noqa: E402
from fetalguard.paths import REPORTS, SEED  # noqa: E402

OUT = REPORTS / "phase2"
STRATEGIES = ["none", "class_weight", "smote", "focal"]
warnings.filterwarnings("ignore")


def make(strategy, params, k):
    p = dict(params)
    p.setdefault("subsample_freq", 1)
    if strategy == "none":
        return LGBMClassifier(n_jobs=8, random_state=SEED, verbose=-1, **p)
    if strategy == "class_weight":
        return LGBMClassifier(class_weight="balanced", n_jobs=8, random_state=SEED, verbose=-1, **p)
    if strategy == "smote":
        return imb_pipeline(SimpleImputer(strategy="median"), SMOTE(random_state=SEED, k_neighbors=5),
                            LGBMClassifier(n_jobs=8, random_state=SEED, verbose=-1, **p))
    if strategy == "focal":
        return FocalLGBM(gamma=2.0, **p)
    raise ValueError(strategy)


def predict(model, X):
    return model.predict_proba(X)


# --------------------------------------------------------------------------- decision rules
def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def thr_at_fpr(y, s, target=0.15):
    neg = np.sort(s[y == 0])
    return float(np.quantile(neg, 1 - target))


def class_weights_for_bacc(y, proba):
    grid = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6]
    best, best_w = -1, (1, 1, 1)
    for ws, wp in itertools.product(grid, grid):
        w = np.array([1, ws, wp])
        b = balanced_accuracy_score(y, (proba * w).argmax(1))
        if b > best:
            best, best_w = b, (1, ws, wp)
    return list(best_w)


def evaluate(y, proba, rule):
    k = proba.shape[1]
    if k > 2:
        pred = (proba * np.array(rule)).argmax(1)
        rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
        return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, average="macro", zero_division=0),
                "recall": recall_score(y, pred, average="macro", zero_division=0), "f1": f1_score(y, pred, average="macro"),
                "balanced_accuracy": balanced_accuracy_score(y, pred), "recall_suspect": rec[1],
                "recall_pathological": rec[2], "roc_auc": roc_auc_score(y, proba, multi_class="ovr")}
    pred = (proba[:, 1] >= rule).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "specificity": recall_score(y, pred, pos_label=0, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, proba[:, 1]), "threshold": rule,
            "n_pos_caught": int(((pred == 1) & (y == 1)).sum()), "n_pos": int((y == 1).sum()),
            "n_false_alarms": int(((pred == 1) & (y == 0)).sum())}


def bootstrap_ci(y, proba, groups, rule, keys, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ug))]
    s = {k: [] for k in keys}
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[idx])) < len(np.unique(y)):
            continue
        m = evaluate(y[idx], proba[idx], rule)
        for k in keys:
            s[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in s.items()}


def run(task, params):
    X, y, groups, sp = C.load_task(task)
    k = len(C.TASKS[task]["classes"])
    dev, test = (sp.split == "dev").to_numpy(), (sp.split == "test").to_numpy()
    Xd, yd, fd = X[dev].to_numpy(), y[dev], sp.fold[dev].to_numpy()
    Xt, yt, gt = X[test].to_numpy(), y[test], groups[test]
    out = {}
    for strat in STRATEGIES:
        oof = np.zeros((len(yd), k))
        for f in sorted(set(fd)):
            tr, va = fd != f, fd == f
            oof[va] = predict(make(strat, params, k).fit(Xd[tr], yd[tr]), Xd[va])
        pt = predict(make(strat, params, k).fit(Xd, yd), Xt)
        rules = {"default": [1, 1, 1] if k > 2 else 0.5}
        if k > 2:
            rules["tuned"] = class_weights_for_bacc(yd, oof)
        else:
            rules["tuned"] = youden(yd, oof[:, 1])
            if task == "ctu":
                rules["fpr15"] = thr_at_fpr(yd, oof[:, 1], 0.15)
        res = {"cv_oof": {r: evaluate(yd, oof, rule) for r, rule in rules.items()}, "rules": rules, "test": {}}
        keys = ["balanced_accuracy", "f1", "recall_pathological"] if k > 2 else ["balanced_accuracy", "recall", "specificity", "f1", "roc_auc"]
        for r, rule in rules.items():
            m = evaluate(yt, pt, rule)
            m["ci"] = bootstrap_ci(yt, pt, gt, rule, keys)
            res["test"][r] = m
        out[strat] = res
        main = res["test"]["tuned"]
        print(f"  {task} {strat:12s} CV bacc(tuned) {res['cv_oof']['tuned']['balanced_accuracy']:.3f}  "
              f"test bacc default {res['test']['default']['balanced_accuracy']:.3f} tuned {main['balanced_accuracy']:.3f}  "
              + (f"path recall {main['recall_pathological']:.3f}" if k > 2 else f"sens {main['recall']:.3f} spec {main['specificity']:.3f}"),
              flush=True)
    return out


def write_table(results):
    md = ["# Phase 2 step 2: imbalance strategies and decision thresholds (LightGBM)", "",
          "Same tuned LightGBM per task, trained four ways. `default` = argmax / 0.5 threshold; `tuned` = rule "
          "chosen on development out-of-fold predictions (class weights for UCI, Youden threshold for binary tasks); "
          "`fpr15` = threshold giving 15 % false positives on development data. Test values with 95 % grouped-bootstrap CI.", ""]
    for task, r in results.items():
        k3 = task == "uci"
        md += [f"## {task.upper()}", ""]
        if k3:
            md += ["| Strategy | Rule | CV bal. acc. | Test accuracy | Precision | Recall | F1 | Bal. acc. (CI) | Pathological recall (CI) | Suspect recall |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
        else:
            md += ["| Strategy | Rule | CV bal. acc. | Test accuracy | Precision | Recall / sensitivity (CI) | Specificity | F1 | Bal. acc. (CI) | ROC-AUC | Caught / positives | False alarms |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, v in r.items():
            for rule, m in v["test"].items():
                ci = m["ci"]
                cv = v["cv_oof"][rule]["balanced_accuracy"]
                if k3:
                    md.append(f"| {s} | {rule} | {cv:.3f} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                              f"{m['balanced_accuracy']:.3f} ({ci['balanced_accuracy'][0]:.2f}-{ci['balanced_accuracy'][1]:.2f}) | "
                              f"{m['recall_pathological']:.3f} ({ci['recall_pathological'][0]:.2f}-{ci['recall_pathological'][1]:.2f}) | {m['recall_suspect']:.3f} |")
                else:
                    md.append(f"| {s} | {rule} | {cv:.3f} | {m['accuracy']:.3f} | {m['precision']:.3f} | "
                              f"{m['recall']:.3f} ({ci['recall'][0]:.2f}-{ci['recall'][1]:.2f}) | {m['specificity']:.3f} | {m['f1']:.3f} | "
                              f"{m['balanced_accuracy']:.3f} ({ci['balanced_accuracy'][0]:.2f}-{ci['balanced_accuracy'][1]:.2f}) | {m['roc_auc']:.3f} | "
                              f"{m['n_pos_caught']} / {m['n_pos']} | {m['n_false_alarms']} |")
        md.append("")
    (OUT / "step2_table.md").write_text("\n".join(md), encoding="utf-8")
    return "\n".join(md)


def figures(results):
    tasks = list(results)
    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 3.8), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        r = results[task]
        metric = "recall_pathological" if task == "uci" else "recall"
        x = np.arange(len(STRATEGIES))
        for j, rule in enumerate(["default", "tuned"]):
            v = [r[s]["test"][rule][metric] for s in STRATEGIES]
            b = [r[s]["test"][rule]["balanced_accuracy"] for s in STRATEGIES]
            ax.bar(x + j * 0.2 - 0.3, v, 0.2, label=f"{'Pathological recall' if task == 'uci' else 'sensitivity'} ({rule})")
            ax.bar(x + j * 0.2 + 0.1, b, 0.2, label=f"balanced accuracy ({rule})", alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(STRATEGIES)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{task.upper()} (test)")
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "step2_imbalance.png", dpi=150)
    plt.close(fig)


def main():
    s1 = json.loads((OUT / "step1_results.json").read_text())
    results = {}
    for task in ("uci", "ctu", "jnu"):
        params = s1[task]["models"]["LightGBM"]["best_params"]
        print(f"== {task}", flush=True)
        results[task] = run(task, params)
        (OUT / "step2_results.json").write_text(json.dumps(results, indent=1, default=float))
    print(write_table(results))
    figures(results)


if __name__ == "__main__":
    main()
