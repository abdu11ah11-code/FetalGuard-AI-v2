"""Phase 2, step 6: ensembles and the final Phase 2 comparison.

Two ensemble types per task, both built only from development out-of-fold (OOF) predictions:
  mean-rank   binary tasks: average of the members' within-set rank-normalised scores (scale-free,
              needs no fit); 3-class UCI: average of the members' probabilities (soft vote), because
              per-class ranks cannot be compared across classes. Members = the 3 best single models
              by development CV.
  stacking    L2 logistic regression on the members' OOF scores (logits of the probabilities);
              members = all single models of the task. Its own development score is honest:
              the meta-model is cross-fitted over the same grouped folds (meta for fold k is fitted
              on the other 4 folds' OOF scores); the test prediction uses a meta fitted on all OOF rows.
Single models and ensembles are then compared:
  UCI, JNU   on the held-out test set (grouped-bootstrap CIs) and development CV
  CTU-UHB    on the pooled 552 deliveries (development OOF + test, Platt-recalibrated scores), with DeLong CIs and paired
             DeLong tests against XGBoost, following the robustness analysis (section IV-F);
             the 8-positive test set alone cannot rank models.

    python scripts/v2/phase2_step6_ensemble.py
Outputs reports/v2/phase2/step6_results.json, final_results.md, final_*.png
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,  # noqa: E402
                             recall_score, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import metrics, stats  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, SPLITS  # noqa: E402

OUT = REPORTS / "phase2"
PRED = PROCESSED / "preds"
warnings.filterwarnings("ignore")

SINGLE = {
    "uci": ["LogReg", "SVM", "RandomForest", "XGBoost", "LightGBM"],
    "jnu": ["LogReg", "SVM", "RandomForest", "XGBoost", "LightGBM", "CNN1D", "CNN-LSTM", "Transformer", "MultimodalCNN"],
    "ctu": ["LogReg", "SVM", "RandomForest", "XGBoost", "LightGBM", "CNN1D", "CNN-LSTM", "Transformer", "MultimodalCNN",
            "ssl-linear-probe", "ssl-fine-tune"],
}
SPLIT_FILE = {"uci": "uci.csv", "jnu": "jnu.csv", "ctu": "ctu_uhb.csv"}
FAMILY = {"LogReg": "classical", "SVM": "classical", "RandomForest": "classical", "XGBoost": "classical", "LightGBM": "classical"}


def load(task, name):
    """CTU-UHB uses the Platt-recalibrated scores (section IV-F) so dev and test sit on one scale."""
    suffix = "_platt" if task == "ctu" else ""
    o = pd.read_csv(PRED / f"{task}_{name}_oof{suffix}.csv")
    t = pd.read_csv(PRED / f"{task}_{name}_test{suffix}.csv")
    for d in (o, t):
        if "p0" not in d:
            d["p0"] = 1 - d["p1"]
    pc = sorted(c for c in o.columns if c.startswith("p") and c[1:].isdigit())
    return o, t, pc


def assemble(task):
    sp = pd.read_csv(SPLITS / SPLIT_FILE[task])[["record_id", "group_id", "fold"]]
    oofs, tests = {}, {}
    base_o = base_t = None
    for n in SINGLE[task]:
        o, t, pc = load(task, n)
        if base_o is None:
            base_o = o[["record_id", "y"]].merge(sp, on="record_id")
            base_t = t[["record_id", "y"]].merge(sp, on="record_id")
        oofs[n] = base_o[["record_id"]].merge(o, on="record_id")[pc].to_numpy()
        tests[n] = base_t[["record_id"]].merge(t, on="record_id")[pc].to_numpy()
    return base_o, base_t, oofs, tests


def score_main(y, p):
    return balanced_accuracy_score(y, p.argmax(1)) if p.shape[1] > 2 else roc_auc_score(y, p[:, 1])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stack_features(probs):
    return np.hstack([logit(p[:, 1:]) if p.shape[1] > 2 else logit(p[:, [1]]) for p in probs])


def stacking(base_o, oofs, tests, members, k):
    Xo = stack_features([oofs[m] for m in members])
    Xt = stack_features([tests[m] for m in members])
    y, f = base_o.y.to_numpy(), base_o.fold.to_numpy()
    meta = lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)  # noqa: E731
    oof = np.zeros((len(y), k))
    for fold in np.unique(f):
        m = meta().fit(Xo[f != fold], y[f != fold])
        oof[f == fold] = m.predict_proba(Xo[f == fold])
    full = meta().fit(Xo, y)
    coef = full.coef_
    return oof, full.predict_proba(Xt), {"members": members, "coef": coef.tolist()}


def mean_rank(oofs, tests, members, k):
    def rk(p):
        if k > 2:  # per-class ranks are not comparable across classes: average probabilities (soft vote)
            return p
        r = rankdata(p[:, 1]) / len(p)
        return np.c_[1 - r, r]
    oof = np.mean([rk(oofs[m]) for m in members], axis=0)
    tst = np.mean([rk(tests[m]) for m in members], axis=0)
    return oof, tst


def guideline(y, p, thr=None):
    k = p.shape[1]
    if k > 2:
        pred = p.argmax(1)
        rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
        return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, average="macro", zero_division=0),
                "recall": recall_score(y, pred, average="macro"), "f1": f1_score(y, pred, average="macro"),
                "balanced_accuracy": balanced_accuracy_score(y, pred), "recall_pathological": rec[2]}
    pred = (p[:, 1] >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "specificity": recall_score(y, pred, pos_label=0, zero_division=0), "balanced_accuracy": balanced_accuracy_score(y, pred)}


def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def run_task(task):
    base_o, base_t, oofs, tests = assemble(task)
    k = oofs[SINGLE[task][0]].shape[1]
    yo, yt = base_o.y.to_numpy(), base_t.y.to_numpy()
    cv = {n: score_main(yo, oofs[n]) for n in SINGLE[task]}
    top3 = sorted(cv, key=cv.get, reverse=True)[:3]
    preds = {n: (oofs[n], tests[n]) for n in SINGLE[task]}
    o, t = mean_rank(oofs, tests, top3, k)
    preds[f"Ensemble: {'soft vote' if k > 2 else 'mean-rank'} of top 3 ({', '.join(top3)})"] = (o, t)
    o, t, info = stacking(base_o, oofs, tests, SINGLE[task], k)
    preds["Ensemble: stacking (all models)"] = (o, t)
    res = {"top3": top3, "stacking": info, "models": {}}
    for n, (po, pt) in preds.items():
        r = {"cv": score_main(yo, po)}
        if task == "ctu":
            ya = np.r_[yo, yt]
            sa = np.r_[po[:, 1], pt[:, 1]]  # Platt-calibrated scores, one scale for dev and test
            auc, lo, hi = stats.delong_ci(ya, sa)
            r["pooled_auc"] = [auc, lo, hi]
            r["test_auc"] = float(roc_auc_score(yt, pt[:, 1]))
            r["_pooled_scores"] = sa
        else:
            ci = metrics.grouped_bootstrap(yt, pt, base_t.group_id.to_numpy(), n=1000)
            r["test"] = ci
            thr = youden(yo, po[:, 1]) if k == 2 else None
            r["test_guideline"] = guideline(yt, pt, thr)
        res["models"][n] = r
    if task == "ctu":
        ya = np.r_[yo, yt]
        ref = res["models"]["XGBoost"]["_pooled_scores"]
        for n, r in res["models"].items():
            if n != "XGBoost":
                r["delong_vs_xgboost"] = stats.delong_test(ya, r["_pooled_scores"], ref)
        for r in res["models"].values():
            r.pop("_pooled_scores")
    else:
        best_single = max(SINGLE[task], key=lambda n: cv[n])
        res["best_single_by_cv"] = best_single
        g = base_t.group_id.to_numpy()
        for n in [m for m in res["models"] if m.startswith("Ensemble")]:
            res["models"][n]["paired_vs_best_single"] = paired_boot(yt, preds[n][1], preds[best_single][1], g, k)
    return res


def paired_boot(y, a, b, groups, k, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    mem = [np.flatnonzero(inv == i) for i in range(len(ug))]
    f = (lambda yy, p: balanced_accuracy_score(yy, p.argmax(1))) if k > 2 else (lambda yy, p: roc_auc_score(yy, p[:, 1]))
    d = []
    for _ in range(n):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[idx])) < k:
            continue
        d.append(f(y[idx], a[idx]) - f(y[idx], b[idx]))
    return {"diff": float(f(y, a) - f(y, b)), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def write(results):
    md = ["# Phase 2 final results", "",
          "All models of steps 1-4 plus two ensembles, built from development out-of-fold predictions only. "
          "UCI and JNU-CTG: held-out test set, 95 % grouped-bootstrap CI; binary thresholds from the development Youden point. "
          "CTU-UHB: pooled 552 deliveries (development out-of-fold + test, Platt-recalibrated as in section IV-F), DeLong CI, "
          "paired DeLong test against XGBoost (section IV-F explains why the 8-positive test set alone cannot rank models).", ""]
    r = results["uci"]
    md += ["## UCI: Normal / Suspect / Pathological (test n = 425)", "",
           "| Model | CV bal. acc. | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Bal. acc. (95 % CI) | Pathological recall |",
           "|---|---|---|---|---|---|---|---|"]
    for n, m in r["models"].items():
        g, ci = m["test_guideline"], m["test"]["balanced_accuracy"]
        md.append(f"| {n} | {m['cv']:.3f} | {g['accuracy']:.3f} | {g['precision']:.3f} | {g['recall']:.3f} | {g['f1']:.3f} | "
                  f"{ci[0]:.3f} ({ci[1]:.2f}-{ci[2]:.2f}) | {g['recall_pathological']:.3f} |")
    md += [""] + [f"- {n}: test balanced accuracy vs best single model ({r['best_single_by_cv']}) {v['paired_vs_best_single']['diff']:+.3f} "
                  f"(95 % CI {v['paired_vs_best_single']['ci'][0]:+.3f} to {v['paired_vs_best_single']['ci'][1]:+.3f})"
                  for n, v in r["models"].items() if "paired_vs_best_single" in v]
    r = results["jnu"]
    md += ["", "## JNU-CTG: expert Normal vs Abnormal (test n = 4,154)", "",
           "| Model | CV ROC-AUC | ROC-AUC (95 % CI) | Accuracy | Precision | Recall | Specificity | F1 |",
           "|---|---|---|---|---|---|---|---|"]
    for n, m in r["models"].items():
        g, ci = m["test_guideline"], m["test"]["roc_auc"]
        md.append(f"| {n} | {m['cv']:.3f} | {ci[0]:.3f} ({ci[1]:.3f}-{ci[2]:.3f}) | {g['accuracy']:.3f} | {g['precision']:.3f} | "
                  f"{g['recall']:.3f} | {g['specificity']:.3f} | {g['f1']:.3f} |")
    md += [""] + [f"- {n}: test AUC vs best single model ({r['best_single_by_cv']}) {v['paired_vs_best_single']['diff']:+.3f} "
                  f"(95 % CI {v['paired_vs_best_single']['ci'][0]:+.3f} to {v['paired_vs_best_single']['ci'][1]:+.3f})"
                  for n, v in r["models"].items() if "paired_vs_best_single" in v]
    r = results["ctu"]
    md += ["", "## CTU-UHB: umbilical pH < 7.05 (552 deliveries, 40 acidaemic)", "",
           "| Model | CV ROC-AUC (dev) | Pooled ROC-AUC, 552 (95 % CI) | vs XGBoost: diff (p) | Test-only AUC (8 pos.) |",
           "|---|---|---|---|---|"]
    for n, m in sorted(r["models"].items(), key=lambda kv: -kv[1]["pooled_auc"][0]):
        d = m.get("delong_vs_xgboost")
        ds = f"{d['diff']:+.3f} (p = {d['p']:.2f})" if d else "-"
        md.append(f"| {n} | {m['cv']:.3f} | {m['pooled_auc'][0]:.3f} ({m['pooled_auc'][1]:.2f}-{m['pooled_auc'][2]:.2f}) | {ds} | {m['test_auc']:.3f} |")
    (OUT / "final_results.md").write_text("\n".join(md), encoding="utf-8")
    return "\n".join(md)


def figure(results):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    spec = [("uci", "test balanced accuracy", lambda m: m["test"]["balanced_accuracy"]),
            ("jnu", "test ROC-AUC", lambda m: m["test"]["roc_auc"]),
            ("ctu", "pooled ROC-AUC (552 deliveries)", lambda m: m["pooled_auc"])]
    for ax, (task, lab, get) in zip(axes, spec):
        items = sorted(results[task]["models"].items(), key=lambda kv: get(kv[1])[0])
        names = [n.split(" (")[0] for n, _ in items]
        v = np.array([get(m) for _, m in items])
        col = ["#C0392B" if n.startswith("Ensemble") else ("#3A6EA5" if FAMILY.get(n) == "classical" else "#4C9A6A") for n in names]
        ax.barh(names, v[:, 0], xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, capsize=3)
        for i, x in enumerate(v[:, 0]):
            ax.text(0.505, i, f"{x:.3f}", va="center", color="white", fontsize=8)
        ax.set_xlim(0.5, 1.0)
        ax.set_title(f"{task.upper()}: {lab}", fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Phase 2 final comparison (blue = classical, green = deep / transfer, red = ensemble; bars = 95 % CI)")
    fig.tight_layout()
    fig.savefig(OUT / "final_comparison.png", dpi=150)
    plt.close(fig)


def main():
    results = {}
    for task in ("uci", "jnu", "ctu"):
        print(f"== {task}", flush=True)
        results[task] = run_task(task)
    (OUT / "step6_results.json").write_text(json.dumps(results, indent=1, default=float))
    print(write(results))
    figure(results)


if __name__ == "__main__":
    main()
