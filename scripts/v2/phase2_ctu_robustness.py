"""Robustness of the CTU-UHB (pH < 7.05) results, which rest on only 8 acidaemic babies in the test set.

Three analyses, none of which changes or re-chooses a model on the test set:

A. Pooled out-of-sample evaluation. Every step 1-4 model already has out-of-fold predictions for the
   441 development deliveries and test predictions for the other 111. Pooling them scores each model on
   all 552 deliveries (40 acidaemic) instead of 111 (8). Reported: ROC-AUC with DeLong CI, PR-AUC,
   sensitivity at 15 % FPR, paired DeLong tests against XGBoost (best step 1 feature model) and against
   the CNN1D trained from scratch, calibration (Brier, ECE), and ROC-AUC by last-30-min signal quality.
B. Repeated nested cross-validation of the feature models on all 552 deliveries: 5 x stratified 5-fold
   (one recording per woman, so records are the groups); Optuna tuning (TPE, 15 trials, inner 3-fold)
   runs inside every outer training fold. This removes the dependence on one dev/test split.
C. Quality confound: the same nested CV for a model that sees *only* signal-quality columns, and for
   LightGBM with quality columns added. If quality alone predicts acidaemia, a model can score well
   without reading physiology (Phase 1 finding).

    python scripts/v2/phase2_ctu_robustness.py [--repeats 5] [--trials 15]

Outputs: reports/v2/phase2/ctu_robustness.json, ctu_robustness_table.md, ctu_robustness.png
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
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import metrics, stats  # noqa: E402
from fetalguard.models import classical as C  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, SEED  # noqa: E402

OUT = REPORTS / "phase2"
PRED = PROCESSED / "preds"
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

POOLED_MODELS = ["LogReg", "SVM", "RandomForest", "XGBoost", "LightGBM", "LightGBM+quality",
                 "CNN1D", "CNN-LSTM", "Transformer", "MultimodalCNN",
                 "supervised-linear-probe", "supervised-fine-tune", "ssl-linear-probe", "ssl-fine-tune"]
NESTED = {  # name -> (model family, feature set)
    "LogReg": ("LogReg", "figo"),
    "RandomForest": ("RandomForest", "figo"),
    "XGBoost": ("XGBoost", "figo"),
    "LightGBM": ("LightGBM", "figo"),
    "LightGBM+quality": ("LightGBM", "figo+quality"),
    "Quality only (LogReg)": ("LogReg", "quality"),
}
GRADES = ["good", "acceptable", "poor"]


# --------------------------------------------------------------------------- A. pooled predictions
def load_pooled(name, table):
    parts = [pd.read_csv(PRED / f"ctu_{name}_{s}.csv").assign(part=s) for s in ("oof", "test")]
    d = pd.concat(parts, ignore_index=True)
    return d.merge(table[["record_id", "last30_q_quality_grade"]], on="record_id", how="left")


def pooled_analysis(table):
    res, scores = {}, {}
    ref = None
    for name in POOLED_MODELS:
        if not (PRED / f"ctu_{name}_oof.csv").exists():
            print(f"  skip {name}: no saved predictions")
            continue
        d = load_pooled(name, table)
        if ref is None:
            ref = d[["record_id", "y"]]
        d = ref.merge(d, on=["record_id", "y"], how="left")
        assert d.p1.notna().all(), name
        y, p = d.y.to_numpy().astype(int), d.p1.to_numpy()
        scores[name] = p
        auc, lo, hi = stats.delong_ci(y, p)
        test = d.part == "test"
        by_grade = {}
        for g in GRADES:
            m = (d.last30_q_quality_grade == g).to_numpy()
            by_grade[g] = {"n": int(m.sum()), "pos": int(y[m].sum()),
                           "roc_auc": float(roc_auc_score(y[m], p[m])) if 0 < y[m].sum() < m.sum() else None}
        gm = d.last30_q_quality_grade.isin(["good", "acceptable"]).to_numpy()
        res[name] = {
            "n": int(len(y)), "positives": int(y.sum()),
            "roc_auc": [auc, lo, hi], "pr_auc": float(average_precision_score(y, p)),
            "sens_at_15fpr": metrics.sens_at_fpr(y, p, 0.15),
            "test_only_roc_auc": float(roc_auc_score(y[test], p[test])),
            "oof_only_roc_auc": float(roc_auc_score(y[~test], p[~test])),
            "calibration": stats.calibration(y, p, n_bins=8),
            "roc_auc_by_quality": by_grade,
            "roc_auc_good_or_acceptable": float(roc_auc_score(y[gm], p[gm])),
        }
    y = ref.y.to_numpy().astype(int)
    tst = load_pooled("XGBoost", table).set_index("record_id").loc[ref.record_id, "part"].to_numpy() == "test"
    for name in res:
        for base in ("XGBoost", "CNN1D"):
            if base in scores and name != base:
                res[name][f"delong_vs_{base}"] = stats.delong_test(y, scores[name], scores[base])
                res[name][f"delong_vs_{base}_test_only"] = stats.delong_test(y[tst], scores[name][tst], scores[base][tst])
    return res, scores, y


# --------------------------------------------------------------------------- B/C. repeated nested CV
def columns(fs):
    figo = C.feature_columns("ctu", with_quality=False)
    q = [f"last30_q_{c}" for c in C.QUALITY_COLS]
    return {"figo": figo, "figo+quality": figo + q, "quality": q}[fs]


def build1(family, params, seed=SEED):
    """Single-threaded model: the outer folds run in parallel processes instead."""
    m = C.build(family, params, 2, seed=seed)
    est = m.steps[-1][1] if hasattr(m, "steps") else m
    if "n_jobs" in est.get_params():
        est.set_params(n_jobs=1)
    return m


def inner_tune(family, X, y, trials, seed):
    folds = np.zeros(len(y), int)
    for i, (_, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y)):
        folds[va] = i

    def obj(trial):
        params = C.suggest(trial, family, 2)
        oof = np.zeros(len(y))
        for f in range(3):
            m = C.fit(build1(family, params), family, X[folds != f], y[folds != f])
            oof[folds == f] = C.scores(m, X[folds == f])[:, 1]
        return roc_auc_score(y, oof)

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=trials, show_progress_bar=False)
    return {**st.best_params, **({"subsample_freq": 1} if family == "LightGBM" else {})}


def outer_fold(family, X, y, tr, va, trials, seed):
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    params = inner_tune(family, X[tr], y[tr], trials, seed)
    m = C.fit(build1(family, params, seed), family, X[tr], y[tr])
    return C.scores(m, X[va])[:, 1]


def nested_cv(table, repeats, trials, jobs=-1):
    df = table[table.y_acidemia.notna()].reset_index(drop=True)
    y = df.y_acidemia.astype(int).to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    splits = list(rskf.split(np.zeros(len(y)), y))
    out = {}
    for name, (family, fs) in NESTED.items():
        t0 = time.time()
        X = df[columns(fs)].apply(pd.to_numeric, errors="coerce").astype(float).to_numpy()
        preds = np.zeros((repeats, len(y)))
        fold_preds = Parallel(n_jobs=jobs)(delayed(outer_fold)(family, X, y, tr, va, trials, SEED + i)
                                           for i, (tr, va) in enumerate(splits))
        for i, (_, va) in enumerate(splits):
            preds[i // 5, va] = fold_preds[i]
        aucs = [roc_auc_score(y, preds[r]) for r in range(repeats)]
        praucs = [average_precision_score(y, preds[r]) for r in range(repeats)]
        s15 = [metrics.sens_at_fpr(y, preds[r], 0.15) for r in range(repeats)]
        fold_aucs = [roc_auc_score(y[va], preds[i // 5, va]) for i, (_, va) in enumerate(splits)]
        mean_pred = preds.mean(0)
        out[name] = {
            "roc_auc_mean": float(np.mean(aucs)), "roc_auc_sd_repeats": float(np.std(aucs, ddof=1)) if repeats > 1 else 0.0,
            "roc_auc_per_repeat": aucs, "roc_auc_ci_repeat_avg": list(stats.delong_ci(y, mean_pred)),
            "fold_roc_auc_min": float(np.min(fold_aucs)), "fold_roc_auc_max": float(np.max(fold_aucs)),
            "pr_auc_mean": float(np.mean(praucs)), "sens_at_15fpr_mean": float(np.mean(s15)),
            "calibration": stats.calibration(y, mean_pred, n_bins=8),
            "seconds": round(time.time() - t0, 1),
        }
        out[name]["_pred"] = mean_pred
        print(f"  {name:24s} AUC {np.mean(aucs):.3f} ± {out[name]['roc_auc_sd_repeats']:.3f} "
              f"(fold range {np.min(fold_aucs):.2f}-{np.max(fold_aucs):.2f})  {time.time() - t0:.0f}s", flush=True)
    for name in out:
        if name != "XGBoost":
            out[name]["delong_vs_XGBoost"] = stats.delong_test(y, out[name]["_pred"], out["XGBoost"]["_pred"])
    return out, y


# --------------------------------------------------------------------------- report
def f3(x):
    return "-" if x is None else f"{x:.3f}"


def write_table(pooled, nested, n_pos, repeats, trials):
    L = ["# CTU-UHB robustness: all 552 deliveries instead of 8 test positives",
         "",
         "The step 1-4 CTU-UHB test set has 111 deliveries but only 8 acidaemic (pH < 7.05), so one",
         "misranked baby moves the test ROC-AUC by several points. The analyses below use every delivery.",
         "",
         f"## A. Pooled out-of-sample predictions (n = 552, {n_pos} acidaemic)",
         "",
         "Development out-of-fold predictions (441) + test predictions (111) of the saved models; no refitting.",
         "DeLong p = paired two-sided test on the same 552 deliveries. ECE = expected calibration error (8 equal-count bins).",
         "",
         "| Model | Pooled ROC-AUC (95 % CI) | Test-only AUC (8 pos.) | PR-AUC | Sens. at 15 % FPR | vs XGBoost: diff (p) | vs CNN1D: diff (p) | Brier | ECE |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, r in pooled.items():
        a = r["roc_auc"]
        dx = r.get("delong_vs_XGBoost")
        dc = r.get("delong_vs_CNN1D")
        L.append(f"| {name} | {a[0]:.3f} ({a[1]:.3f}-{a[2]:.3f}) | {r['test_only_roc_auc']:.3f} | {r['pr_auc']:.3f} | "
                 f"{r['sens_at_15fpr']:.3f} | {'-' if not dx else f'{dx['diff']:+.3f} ({dx['p']:.2f})'} | "
                 f"{'-' if not dc else f'{dc['diff']:+.3f} ({dc['p']:.2f})'} | "
                 f"{r['calibration']['brier']:.3f} | {r['calibration']['ece']:.3f} |")
    L += ["", "### ROC-AUC by last-30-min signal quality (pooled predictions)", "",
          "| Model | good | acceptable | poor | good + acceptable |", "|---|---|---|---|---|"]
    g0 = next(iter(pooled.values()))["roc_auc_by_quality"]
    L.insert(len(L) - 2, "Group sizes (acidaemic / all): " + ", ".join(f"{g} {g0[g]['pos']} / {g0[g]['n']}" for g in GRADES) + ".")
    L.insert(len(L) - 2, "")
    for name, r in pooled.items():
        q = r["roc_auc_by_quality"]
        L.append(f"| {name} | {f3(q['good']['roc_auc'])} | {f3(q['acceptable']['roc_auc'])} | {f3(q['poor']['roc_auc'])} | "
                 f"{r['roc_auc_good_or_acceptable']:.3f} |")
    if nested:
        L += ["", f"## B / C. Repeated nested cross-validation of feature models (n = 552, {repeats} x 5-fold)", "",
              f"Tuning (Optuna TPE, {trials} trials, inner 3-fold CV) runs inside every outer training fold, so no",
              "outer-fold record is ever used for tuning. Mean over repeats; DeLong test on repeat-averaged predictions.",
              "",
              "| Model | Features | ROC-AUC mean ± SD over repeats | 95 % CI (DeLong) | Single-fold range | PR-AUC | Sens. at 15 % FPR | vs XGBoost: diff (p) | ECE |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, r in nested.items():
            ci = r["roc_auc_ci_repeat_avg"]
            dx = r.get("delong_vs_XGBoost")
            L.append(f"| {name} | {NESTED[name][1]} | {r['roc_auc_mean']:.3f} ± {r['roc_auc_sd_repeats']:.3f} | "
                     f"{ci[1]:.3f}-{ci[2]:.3f} | {r['fold_roc_auc_min']:.2f}-{r['fold_roc_auc_max']:.2f} | "
                     f"{r['pr_auc_mean']:.3f} | {r['sens_at_15fpr_mean']:.3f} | "
                     f"{'-' if not dx else f'{dx['diff']:+.3f} ({dx['p']:.2f})'} | {r['calibration']['ece']:.3f} |")
    (OUT / "ctu_robustness_table.md").write_text("\n".join(L) + "\n")


def figure(pooled, scores, y, nested):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    names = list(pooled)
    v = np.array([pooled[n]["roc_auc"] for n in names])
    t = np.array([pooled[n]["test_only_roc_auc"] for n in names])
    ax = axes[0]
    yy = np.arange(len(names))[::-1]
    ax.errorbar(v[:, 0], yy, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color="#3A6EA5", capsize=3,
                label="pooled, 552 deliveries (40 acidaemic)")
    ax.scatter(t, yy, marker="x", color="#C0392B", label="test set only (8 acidaemic)", zorder=3)
    ax.axvline(0.5, color="grey", ls=":", lw=1)
    ax.set_yticks(yy, names, fontsize=8)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("ROC-AUC (95 % DeLong CI)")
    ax.set_title("CTU-UHB pH < 7.05: test-only vs pooled")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1]
    show = [n for n in ("XGBoost", "CNN1D", "ssl-linear-probe") if n in pooled]
    for n in show:
        c = pooled[n]["calibration"]["curve"]
        ax.plot([a for a, _, _ in c], [b for _, b, _ in c], "o-", label=f"{n} (ECE {pooled[n]['calibration']['ece']:.3f})")
    if nested and "Quality only (LogReg)" in nested:
        pass
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed acidaemia rate")
    ax.set_title("Reliability (pooled, 8 equal-count bins)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "ctu_robustness.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--skip-nested", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel outer folds")
    a = ap.parse_args()
    table = pd.read_csv(PROCESSED / "ctu_uhb_table.csv", low_memory=False)
    print("== A. pooled predictions", flush=True)
    pooled, scores, y = pooled_analysis(table)
    for n, r in pooled.items():
        print(f"  {n:24s} pooled AUC {r['roc_auc'][0]:.3f} [{r['roc_auc'][1]:.3f}, {r['roc_auc'][2]:.3f}]  "
              f"test-only {r['test_only_roc_auc']:.3f}  ECE {r['calibration']['ece']:.3f}")
    nested = None
    prev = OUT / "ctu_robustness.json"
    if a.skip_nested and prev.exists():  # keep the last nested-CV run instead of dropping it from the table
        old = json.loads(prev.read_text())
        nested = old.get("nested_cv") or None
        a.repeats, a.trials = old["settings"]["repeats"], old["settings"]["trials"]
    if not a.skip_nested:
        print("== B/C. repeated nested CV", flush=True)
        nested, _ = nested_cv(table, a.repeats, a.trials, a.jobs)
    write_table(pooled, nested, int(y.sum()), a.repeats, a.trials)
    figure(pooled, scores, y, nested)
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in (nested or {}).items()}
    (OUT / "ctu_robustness.json").write_text(json.dumps(
        {"pooled": pooled, "nested_cv": clean, "settings": {"repeats": a.repeats, "trials": a.trials}}, indent=1, default=float))
    print((OUT / "ctu_robustness_table.md").read_text())


if __name__ == "__main__":
    main()
