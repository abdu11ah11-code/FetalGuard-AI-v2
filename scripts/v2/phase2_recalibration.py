"""Recalibration of the binary models (CTU-UHB pH < 7.05 and JNU-CTG Normal / Abnormal).

The networks were trained with a positive-class weight of n_neg / n_pos, so their outputs overstate
risk (CTU-UHB ECE 0.30-0.39, ctu_robustness_table.md). Two standard fixes are fitted on development
out-of-fold predictions only:
  Platt     logistic regression on logit(score)  (monotone: ROC-AUC unchanged)
  isotonic  isotonic regression on the score      (monotone, step-wise; ties can move AUC slightly)
Development rows are recalibrated by cross-fitting (calibrator fitted on the other 4 folds); test rows
by a calibrator fitted on all development rows. Reported: Brier and ECE before / after, on the test set
and on all rows pooled. The test set is never used for fitting.

    python scripts/v2/phase2_recalibration.py

Outputs: reports/v2/phase2/recalibration.json, recalibration_table.md, recalibration.png;
         data/processed/v2/preds/ctu_<model>_{oof,test}_platt.csv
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
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import stats  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, SPLITS  # noqa: E402

OUT = REPORTS / "phase2"
PRED = PROCESSED / "preds"
SPLIT_FILES = {"ctu": "ctu_uhb.csv", "jnu": "jnu.csv"}
MODELS = {
    "ctu": ["LogReg", "SVM", "RandomForest", "XGBoost", "LightGBM", "CNN1D", "CNN-LSTM", "Transformer",
            "MultimodalCNN", "supervised-linear-probe", "supervised-fine-tune", "ssl-linear-probe", "ssl-fine-tune"],
    "jnu": ["LogReg", "SVM", "RandomForest", "XGBoost", "LightGBM", "CNN1D", "CNN-LSTM", "Transformer", "MultimodalCNN"],
}
EPS = 1e-6
warnings.filterwarnings("ignore", category=FutureWarning)


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt(s, y):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(s)[:, None], y)
    return lambda x: m.predict_proba(_logit(x)[:, None])[:, 1]


def fit_iso(s, y):
    m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
    return m.predict


def recalibrate(oof, yd, fd, test, fitter):
    out = np.zeros_like(oof)
    for f in np.unique(fd):
        out[fd == f] = fitter(oof[fd != f], yd[fd != f])(oof[fd == f])
    return out, fitter(oof, yd)(test)


def main():
    res, curves = {}, {}
    for task, models in MODELS.items():
        sp = pd.read_csv(SPLITS / SPLIT_FILES[task])[["record_id", "fold"]]
        res[task] = {}
        for name in models:
            if not (PRED / f"{task}_{name}_oof.csv").exists():
                continue
            o = pd.read_csv(PRED / f"{task}_{name}_oof.csv").merge(sp, on="record_id")
            t = pd.read_csv(PRED / f"{task}_{name}_test.csv")
            yd, yt = o.y.to_numpy().astype(int), t.y.to_numpy().astype(int)
            so, st = o.p1.to_numpy(), t.p1.to_numpy()
            r = {}
            for meth, fitter in (("raw", None), ("platt", fit_platt), ("isotonic", fit_iso)):
                po, pt = (so, st) if fitter is None else recalibrate(so, yd, o.fold.to_numpy(), st, fitter)
                cal_t = stats.calibration(yt, pt, n_bins=8 if task == "ctu" else 10)
                cal_all = stats.calibration(np.r_[yd, yt], np.r_[po, pt], n_bins=8 if task == "ctu" else 10)
                r[meth] = {"test_brier": cal_t["brier"], "test_ece": cal_t["ece"], "test_auc": float(roc_auc_score(yt, pt)),
                           "pooled_brier": cal_all["brier"], "pooled_ece": cal_all["ece"],
                           "pooled_mean_pred": cal_all["mean_predicted"], "observed_rate": cal_all["observed_rate"]}
                curves[(task, name, meth)] = cal_all["curve"]
                if meth == "platt" and task == "ctu":  # JNU files would add ~20 MB
                    pd.DataFrame({"record_id": o.record_id, "y": yd, "p1": po}).to_csv(PRED / f"{task}_{name}_oof_platt.csv", index=False)
                    pd.DataFrame({"record_id": t.record_id, "y": yt, "p1": pt}).to_csv(PRED / f"{task}_{name}_test_platt.csv", index=False)
            res[task][name] = r
            print(f"  {task} {name:24s} ECE pooled raw {r['raw']['pooled_ece']:.3f} -> Platt {r['platt']['pooled_ece']:.3f}"
                  f" / isotonic {r['isotonic']['pooled_ece']:.3f}", flush=True)
    (OUT / "recalibration.json").write_text(json.dumps(res, indent=1))

    L = ["# Recalibration of binary models (fitted on development out-of-fold predictions only)", "",
         "Pooled = all rows (development rows cross-fitted, test rows from a calibrator fitted on all development rows).",
         "ECE: 8 equal-count bins for CTU-UHB, 10 for JNU-CTG. Platt scaling keeps the ROC-AUC unchanged.", ""]
    for task in res:
        n = "CTU-UHB pH < 7.05 (552 deliveries, 40 acidaemic)" if task == "ctu" else "JNU-CTG Normal / Abnormal"
        L += [f"## {n}", "",
              "| Model | Mean predicted, raw (observed) | Pooled ECE raw | Platt | Isotonic | Test ECE raw | Platt | Isotonic | Test Brier raw | Platt |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in res[task].items():
            a, p, i = r["raw"], r["platt"], r["isotonic"]
            L.append(f"| {name} | {a['pooled_mean_pred']:.3f} ({a['observed_rate']:.3f}) | {a['pooled_ece']:.3f} | {p['pooled_ece']:.3f} | "
                     f"{i['pooled_ece']:.3f} | {a['test_ece']:.3f} | {p['test_ece']:.3f} | {i['test_ece']:.3f} | "
                     f"{a['test_brier']:.3f} | {p['test_brier']:.3f} |")
        L.append("")
    (OUT / "recalibration_table.md").write_text("\n".join(L))

    show = [m for m in ("XGBoost", "CNN1D", "Transformer", "ssl-linear-probe") if m in res.get("ctu", {})]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, meth in zip(axes, ("raw", "platt")):
        for m in show:
            c = curves[("ctu", m, meth)]
            ax.plot([a for a, _, _ in c], [b for _, b, _ in c], "o-", label=f"{m} (ECE {res['ctu'][m][meth]['pooled_ece']:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_xlim(0, 0.8)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed acidaemia rate")
        ax.set_title(f"CTU-UHB reliability, {'before' if meth == 'raw' else 'after Platt scaling'}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "recalibration.png", dpi=150)
    plt.close(fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
