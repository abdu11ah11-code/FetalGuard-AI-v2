"""Phase 2, step 1: classical models on features, tuned with Optuna, compared on the same test set.

Protocol (no information from the test set reaches tuning or model choice):
1. Optuna (TPE, fixed seed) tunes each model on the *dev* set with the saved grouped 5-fold CV
   (data/splits/*.csv). Objective: balanced accuracy for UCI 3-class, ROC-AUC for the binary tasks.
2. The best configuration is refitted on the whole dev set and scored once on the held-out test set,
   with 95 % grouped-bootstrap CIs. Out-of-fold dev predictions are kept for stacking (step 6).

    python scripts/v2/phase2_step1_classical.py [--tasks uci jnu ctu] [--models ...] [--trials 30]

Outputs: reports/v2/phase2/step1_results.json, step1_table.csv, step1_*.png;
         data/processed/v2/preds/<task>_<model>_{oof,test}.csv; models/v2/<task>_<model>.joblib (git-ignored)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import metrics  # noqa: E402
from fetalguard.models import classical as C  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, ROOT as R, SEED  # noqa: E402

OUT = REPORTS / "phase2"
PRED = PROCESSED / "preds"
MODEL_DIR = R / "models" / "v2"
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective_score(y, proba):
    m = metrics.compute(y, proba)
    return m["balanced_accuracy"] if proba.shape[1] > 2 else m["roc_auc"]


def cv_predict(name, params, X, y, folds, k):
    oof = np.zeros((len(y), k))
    for f in sorted(set(folds)):
        tr, va = folds != f, folds == f
        m = C.fit(C.build(name, params, k), name, X[tr], y[tr])
        oof[va] = C.scores(m, X[va])
    return oof


def tune(name, X, y, folds, groups, k, n_trials, max_rows=None):
    Xt, yt, ft = X, y, folds
    if max_rows and len(y) > max_rows:  # SVM on JNU: tune on a group-level subsample, fit on everything
        rng = np.random.default_rng(SEED)
        ug = np.unique(groups)
        keep = set(rng.choice(ug, int(len(ug) * max_rows / len(y)), replace=False))
        sel = np.array([g in keep for g in groups])
        Xt, yt, ft = X[sel], y[sel], folds[sel]

    def obj(trial):
        params = C.suggest(trial, name, k)
        return objective_score(yt, cv_predict(name, params, Xt, yt, ft, k))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=n_trials, show_progress_bar=False)
    return study


def run_task(task, models, n_trials, with_quality=False, tag=""):
    X, y, groups, sp = C.load_task(task, with_quality)
    k = len(C.TASKS[task]["classes"])
    dev, test = (sp.split == "dev").to_numpy(), (sp.split == "test").to_numpy()
    Xd, yd, fd, gd = X[dev].to_numpy(), y[dev], sp.fold[dev].to_numpy(), groups[dev]
    Xt, yt, gt = X[test].to_numpy(), y[test], groups[test]
    res = {"n_dev": int(dev.sum()), "n_test": int(test.sum()), "n_features": X.shape[1],
           "features": list(X.columns), "test_class_counts": np.bincount(yt).tolist(), "models": {}}
    for name in models:
        t0 = time.time()
        max_rows = 4000 if (name == "SVM" and task == "jnu") else None
        trials = n_trials if name not in ("SVM",) or task != "jnu" else max(10, n_trials // 2)
        study = tune(name, Xd, yd, fd, gd, k, trials, max_rows)
        best = {**study.best_params, **({"subsample_freq": 1} if name == "LightGBM" else {})}
        oof = cv_predict(name, best, Xd, yd, fd, k)
        model = C.fit(C.build(name, best, k), name, Xd, yd)
        pt = C.scores(model, Xt)
        ci = metrics.grouped_bootstrap(yt, pt, gt, n=1000)
        cv = metrics.compute(yd, oof)
        key = name + tag
        res["models"][key] = {"best_params": best, "cv_objective": study.best_value, "cv_oof": cv,
                              "test": ci, "seconds": round(time.time() - t0, 1), "trials": trials}
        PRED.mkdir(parents=True, exist_ok=True)
        cols = [f"p{c}" for c in range(k)]
        pd.DataFrame(oof, columns=cols).assign(record_id=sp.record_id[dev].to_numpy(), y=yd).to_csv(PRED / f"{task}_{key}_oof.csv", index=False)
        pd.DataFrame(pt, columns=cols).assign(record_id=sp.record_id[test].to_numpy(), y=yt).to_csv(PRED / f"{task}_{key}_test.csv", index=False)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "features": list(X.columns), "params": best}, MODEL_DIR / f"{task}_{key}.joblib")
        main = "balanced_accuracy" if k > 2 else "roc_auc"
        print(f"  {task:4s} {key:18s} CV {study.best_value:.3f}  test {main} {ci[main][0]:.3f} "
              f"[{ci[main][1]:.3f}, {ci[main][2]:.3f}]  ({time.time() - t0:.0f}s)", flush=True)
    return res


TABLE_METRICS = {
    "uci": ["balanced_accuracy", "macro_f1", "accuracy", "recall_pathological", "recall_suspect", "roc_auc_ovr"],
    "jnu": ["roc_auc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity", "f1"],
    "ctu": ["roc_auc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity", "sens_at_15fpr"],
}


def table(results):
    rows = []
    for task, r in results.items():
        for name, m in r["models"].items():
            row = {"dataset": task, "model": name, "cv_objective": round(m["cv_objective"], 3)}
            for k in TABLE_METRICS[task]:
                p, lo, hi = m["test"][k]
                row[k] = f"{p:.3f} [{lo:.3f}-{hi:.3f}]"
            rows.append(row)
    return pd.DataFrame(rows)


def figures(results):
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in ("uci", "jnu", "ctu") if t in results]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 3.8), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        key = "balanced_accuracy" if task == "uci" else "roc_auc"
        names = [n for n in results[task]["models"] if "+" not in n]
        v = np.array([results[task]["models"][n]["test"][key] for n in names])
        ax.bar(names, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=4, color="#3A6EA5")
        for i, x in enumerate(v[:, 0]):
            ax.text(i, 0.02, f"{x:.3f}", ha="center", color="white", fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(f"{task.upper()} test {key.replace('_', ' ')} (95% CI)")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(OUT / "step1_model_comparison.png", dpi=150)
    plt.close(fig)

    bins = [t for t in tasks if t != "uci"]
    if bins:
        fig, axes = plt.subplots(1, len(bins), figsize=(5 * len(bins), 4.4), squeeze=False)
        for ax, task in zip(axes[0], bins):
            for name in [n for n in results[task]["models"] if "+" not in n]:
                d = pd.read_csv(PRED / f"{task}_{name}_test.csv")
                fpr, tpr, _ = roc_curve(d.y, d.p1)
                ax.plot(fpr, tpr, label=f"{name} ({results[task]['models'][name]['test']['roc_auc'][0]:.3f})")
            ax.plot([0, 1], [0, 1], "k:", lw=1)
            ax.axvline(0.15, color="grey", ls="--", lw=0.8)
            ax.set_xlabel("False-positive rate")
            ax.set_ylabel("Sensitivity")
            ax.set_title(f"{task.upper()} test ROC")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "step1_roc.png", dpi=150)
        plt.close(fig)

    if "uci" in results:
        names = [n for n in results["uci"]["models"] if "+" not in n]
        best = max(names, key=lambda n: results["uci"]["models"][n]["test"]["balanced_accuracy"][0])
        d = pd.read_csv(PRED / f"uci_{best}_test.csv")
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ConfusionMatrixDisplay.from_predictions(d.y, d[["p0", "p1", "p2"]].to_numpy().argmax(1),
                                                display_labels=C.TASKS["uci"]["classes"], ax=ax, colorbar=False)
        ax.set_title(f"UCI test confusion matrix ({best})")
        fig.tight_layout()
        fig.savefig(OUT / "step1_uci_confusion.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["uci", "ctu", "jnu"])
    ap.add_argument("--models", nargs="*", default=C.MODELS)
    ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "step1_results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for task in a.tasks:
        print(f"== {task}", flush=True)
        r = run_task(task, a.models, a.trials)
        if task != "uci":  # quality confound check (Phase 1 finding), LightGBM only
            q = run_task(task, ["LightGBM"], a.trials, with_quality=True, tag="+quality")
            r["models"].update(q["models"])
        results[task] = r
        path.write_text(json.dumps(results, indent=1, default=float))
    tab = table(results)
    tab.to_csv(OUT / "step1_table.csv", index=False)
    figures(results)
    print(tab.to_string())


if __name__ == "__main__":
    main()
