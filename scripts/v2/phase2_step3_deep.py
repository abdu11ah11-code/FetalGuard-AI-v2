"""Phase 2, step 3: deep models on raw CTG traces (JNU-CTG and CTU-UHB; UCI has no raw signals).

Models: CNN1D, CNN-LSTM, Transformer (FHR + UC) and a multimodal CNN (FHR, UC and signal-quality
branches, after Petrozziello et al. 2019). Same splits as step 1: grouped 5-fold CV on the
development set gives out-of-fold predictions; the test set is scored with the mean of the 5 fold
models. CTU-UHB is small (32 development positives), so each fold is trained with 3 seeds and
averaged. The decision threshold is the Youden point of the development out-of-fold predictions.

    python scripts/v2/phase2_step3_deep.py [--tasks jnu ctu] [--models ...]
Outputs reports/v2/phase2/step3_results.json, step3_table.md, step3_*.png;
        data/processed/v2/preds/<task>_<model>_{oof,test}.csv (same format as step 1).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import metrics  # noqa: E402
from fetalguard.deep import data as D  # noqa: E402
from fetalguard.deep import models as M  # noqa: E402
from fetalguard.deep import train as TR  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS  # noqa: E402

OUT = REPORTS / "phase2"
PRED = PROCESSED / "preds"
warnings.filterwarnings("ignore")


def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def threshold_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
    tn, fp = int(((pred == 0) & (y == 0)).sum()), int(((pred == 1) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"threshold": thr, "accuracy": (tp + tn) / len(y), "precision": prec, "recall": rec,
            "specificity": tn / max(tn + fp, 1), "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "balanced_accuracy": (rec + tn / max(tn + fp, 1)) / 2, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def run(task, names):
    d = D.load_cache(task)
    X, y, g = d["X"].astype(np.float32), d["y"].astype(int), d["group_id"]
    dev, test = d["split"] == "dev", d["split"] == "test"
    folds = d["fold"]
    seeds = [0, 1, 2] if task == "ctu" else [0]
    max_epochs = 60 if task == "ctu" else 40
    res = {"n_dev": int(dev.sum()), "n_test": int(test.sum()), "device": str(TR.device()), "models": {}}
    for name in names:
        t0 = time.time()
        oof = np.zeros(dev.sum())
        test_pred = np.zeros(test.sum())
        Xd, yd, gd, fd = X[dev], y[dev], g[dev], folds[dev]
        Xt, yt, gt = X[test], y[test], g[test]
        info = []
        for f in range(5):
            tr, va = fd != f, fd == f
            pv, pt = 0, 0
            for s in seeds:
                model, inf = TR.fit(name, Xd[tr], yd[tr], gd[tr], seed=100 * f + s, max_epochs=max_epochs)
                sel = slice(0, inf["channels"])
                pv = pv + TR.predict(model, Xd[va][:, sel]) / len(seeds)
                pt = pt + TR.predict(model, Xt[:, sel]) / len(seeds)
                info.append({k: v for k, v in inf.items() if k != "history"})
            oof[va] = pv
            test_pred += pt / 5
            print(f"    {task} {name} fold {f}: es-auc {np.mean([i['best_es_auc'] for i in info[-len(seeds):]]):.3f}", flush=True)
        cv = metrics.compute(yd, np.c_[1 - oof, oof])
        test_ci = metrics.grouped_bootstrap(yt, np.c_[1 - test_pred, test_pred], gt, n=1000)
        thr = youden(yd, oof)
        res["models"][name] = {"cv_oof": cv, "test": test_ci, "threshold": thr,
                               "test_at_threshold": threshold_metrics(yt, test_pred, thr),
                               "params": sum(p.numel() for p in M.make(name)[0].parameters()),
                               "fold_info": info, "seconds": round(time.time() - t0, 1)}
        PRED.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"p0": 1 - oof, "p1": oof, "record_id": d["record_id"][dev], "y": yd}).to_csv(PRED / f"{task}_{name}_oof.csv", index=False)
        pd.DataFrame({"p0": 1 - test_pred, "p1": test_pred, "record_id": d["record_id"][test], "y": yt}).to_csv(PRED / f"{task}_{name}_test.csv", index=False)
        print(f"  {task} {name:14s} CV AUC {cv['roc_auc']:.3f}  test AUC {test_ci['roc_auc'][0]:.3f} "
              f"[{test_ci['roc_auc'][1]:.3f}, {test_ci['roc_auc'][2]:.3f}]  ({time.time() - t0:.0f}s)", flush=True)
    return res


def table(results, step1):
    md = ["# Phase 2 step 3: deep models on raw traces", "",
          "CV = grouped 5-fold out-of-fold ROC-AUC on the development set. Test = same held-out test set as step 1 "
          "(mean of the 5 fold models), 95 % grouped-bootstrap CI. Threshold = Youden point of the development "
          "out-of-fold predictions. Best classical model from step 1 shown for comparison.", ""]
    for task, r in results.items():
        md += [f"## {task.upper()} (test n = {r['n_test']})", "",
               "| Model | Params | CV ROC-AUC | Test ROC-AUC (CI) | Test PR-AUC | Accuracy | Precision | Recall | Specificity | F1 | Sens. at 15 % FPR |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, m in r["models"].items():
            t, a = m["test"], m["test_at_threshold"]
            md.append(f"| {name} | {m['params']:,} | {m['cv_oof']['roc_auc']:.3f} | {t['roc_auc'][0]:.3f} ({t['roc_auc'][1]:.2f}-{t['roc_auc'][2]:.2f}) | "
                      f"{t['pr_auc'][0]:.3f} | {a['accuracy']:.3f} | {a['precision']:.3f} | {a['recall']:.3f} | {a['specificity']:.3f} | {a['f1']:.3f} | {t['sens_at_15fpr'][0]:.3f} |")
        if task in step1:
            best = max(step1[task]["models"], key=lambda n: step1[task]["models"][n]["cv_objective"] if "+" not in n else -1)
            b = step1[task]["models"][best]
            md.append(f"| *{best} (step 1, features)* | - | {b['cv_objective']:.3f} | {b['test']['roc_auc'][0]:.3f} ({b['test']['roc_auc'][1]:.2f}-{b['test']['roc_auc'][2]:.2f}) | "
                      f"{b['test']['pr_auc'][0]:.3f} | - | - | - | - | - | {b['test']['sens_at_15fpr'][0]:.3f} |")
        md.append("")
    (OUT / "step3_table.md").write_text("\n".join(md), encoding="utf-8")
    return "\n".join(md)


def figures(results):
    tasks = list(results)
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 4.4), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for name in results[task]["models"]:
            dd = pd.read_csv(PRED / f"{task}_{name}_test.csv")
            fpr, tpr, _ = roc_curve(dd.y, dd.p1)
            ax.plot(fpr, tpr, label=f"{name} ({results[task]['models'][name]['test']['roc_auc'][0]:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_title(f"{task.upper()} test ROC, deep models")
        ax.set_xlabel("False-positive rate")
        ax.set_ylabel("Sensitivity")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "step3_roc.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["ctu", "jnu"])
    ap.add_argument("--models", nargs="*", default=list(M.MODELS))
    a = ap.parse_args()
    print("device:", TR.device(), torch.__version__, flush=True)
    path = OUT / "step3_results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for task in a.tasks:
        print(f"== {task}", flush=True)
        r = run(task, a.models)
        results.setdefault(task, {"models": {}}).update({k: v for k, v in r.items() if k != "models"})
        results[task]["models"].update(r["models"])
        path.write_text(json.dumps(results, indent=1, default=float))
    step1 = json.loads((OUT / "step1_results.json").read_text())
    print(table(results, step1))
    figures(results)


if __name__ == "__main__":
    main()
