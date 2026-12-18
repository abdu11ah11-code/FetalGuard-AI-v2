"""Phase 2, step 4: transfer learning from JNU-CTG to CTU-UHB (see fetalguard/deep/transfer.py).

    python scripts/v2/phase2_step4_transfer.py
Outputs reports/v2/phase2/step4_results.json, step4_table.md, step4_*.png;
        models/v2/pretrain_{supervised,ssl}.pt (git-ignored); CTU predictions in data/processed/v2/preds/.
"""
from __future__ import annotations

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
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import metrics  # noqa: E402
from fetalguard.deep import data as D  # noqa: E402
from fetalguard.deep import models as M  # noqa: E402
from fetalguard.deep import train as TR  # noqa: E402
from fetalguard.deep import transfer as TL  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, ROOT as R, SEED  # noqa: E402

OUT = REPORTS / "phase2"
PRED = PROCESSED / "preds"
MD = R / "models" / "v2"
warnings.filterwarnings("ignore")


def pretrain():
    j = D.load_cache("jnu")
    dev = j["split"] == "dev"
    X, y, g = j["X"][dev].astype(np.float32), j["y"][dev].astype(int), j["group_id"][dev]
    MD.mkdir(parents=True, exist_ok=True)
    info = {}
    p_sup, p_ssl = MD / "pretrain_supervised.pt", MD / "pretrain_ssl.pt"
    if not p_sup.exists():
        print("supervised pre-training on JNU dev...", flush=True)
        m, inf = TR.fit("CNN1D", X, y, g, seed=SEED, max_epochs=30)
        torch.save(m.cpu().state_dict(), p_sup)
        info["supervised"] = {k: v for k, v in inf.items() if k != "history"}
    if not p_ssl.exists():
        print("self-supervised (SimCLR) pre-training on JNU dev, labels unused...", flush=True)
        m, inf = TL.pretrain_ssl(X, epochs=40, seed=SEED)
        torch.save(m.state_dict(), p_ssl)
        info["ssl"] = inf
    out = {}
    for name, p in (("supervised", p_sup), ("ssl", p_ssl)):
        m = M.CNN1D(cin=2)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        out[name] = m
    return out, info, j


def jnu_probe(pre, j):
    """Linear probe on JNU itself: how much label information the frozen embeddings carry,
    with 100 %, 10 % and 1 % of the development labels (groups subsampled)."""
    dev, test = j["split"] == "dev", j["split"] == "test"
    res = {}
    rng = np.random.default_rng(SEED)
    ug = np.unique(j["group_id"][dev])
    for name, m in pre.items():
        Ed, Et = TL.embed(m, j["X"][dev]), TL.embed(m, j["X"][test])
        for frac in (1.0, 0.1, 0.01):
            keep = set(rng.choice(ug, max(2, int(frac * len(ug))), replace=False))
            sel = np.array([gg in keep for gg in j["group_id"][dev]])
            clf = TL.linear_probe(Ed[sel], j["y"][dev][sel])
            res[f"{name}_{int(frac * 100)}pct"] = float(roc_auc_score(j["y"][test], clf.predict_proba(Et)[:, 1]))
            print(f"  JNU linear probe {name} {frac:.0%} labels: test AUC {res[f'{name}_{int(frac * 100)}pct']:.3f}", flush=True)
    return res


def ctu_transfer(pre):
    c = D.load_cache("ctu")
    X, y, g, f = c["X"].astype(np.float32), c["y"].astype(int), c["group_id"], c["fold"]
    dev, test = c["split"] == "dev", c["split"] == "test"
    Xd, yd, gd, fd = X[dev], y[dev], g[dev], f[dev]
    Xt, yt, gt = X[test], y[test], g[test]
    res = {}
    for pname, m in pre.items():
        # linear probe
        Ed, Et = TL.embed(m, Xd), TL.embed(m, Xt)
        oof, pt = np.zeros(len(yd)), np.zeros(len(yt))
        for k in range(5):
            tr, va = fd != k, fd == k
            clf = TL.linear_probe(Ed[tr], yd[tr])
            oof[va] = clf.predict_proba(Ed[va])[:, 1]
            pt += clf.predict_proba(Et)[:, 1] / 5
        res[f"{pname}-linear-probe"] = (oof, pt)
        # fine-tune
        t0 = time.time()
        oof, pt = np.zeros(len(yd)), np.zeros(len(yt))
        for k in range(5):
            tr, va = fd != k, fd == k
            for s in range(3):
                model, _ = TL_fit(m, Xd[tr], yd[tr], gd[tr], seed=100 * k + s)
                oof[va] += TR.predict(model, Xd[va][:, :2]) / 3
                pt += TR.predict(model, Xt[:, :2]) / 15
        res[f"{pname}-fine-tune"] = (oof, pt)
        print(f"  CTU {pname}: LP CV AUC {roc_auc_score(yd, res[f'{pname}-linear-probe'][0]):.3f}, "
              f"FT CV AUC {roc_auc_score(yd, oof):.3f} ({time.time() - t0:.0f}s)", flush=True)
    out = {}
    for name, (oof, pt) in res.items():
        out[name] = {"cv_oof": metrics.compute(yd, np.c_[1 - oof, oof]),
                     "test": metrics.grouped_bootstrap(yt, np.c_[1 - pt, pt], gt, n=1000)}
        pd.DataFrame({"p0": 1 - oof, "p1": oof, "record_id": c["record_id"][dev], "y": yd}).to_csv(PRED / f"ctu_{name}_oof.csv", index=False)
        pd.DataFrame({"p0": 1 - pt, "p1": pt, "record_id": c["record_id"][test], "y": yt}).to_csv(PRED / f"ctu_{name}_test.csv", index=False)
    return out


def TL_fit(pre_model, X, y, g, seed):
    return TR.fit("CNN1D", X, y, g, seed=seed, max_epochs=60, lr=3e-4, init_model=TL.init_from(pre_model))


def paired_auc(a, b, task="ctu"):
    sp = pd.read_csv(Path(D.SPLITS) / "ctu_uhb.csv")[["record_id", "group_id"]]
    A = pd.read_csv(PRED / f"{task}_{a}_test.csv")
    B = pd.read_csv(PRED / f"{task}_{b}_test.csv")
    m = A.merge(B, on=["record_id", "y"], suffixes=("a", "b")).merge(sp, on="record_id")
    ug, inv = np.unique(m.group_id, return_inverse=True)
    rng = np.random.default_rng(0)
    d = []
    for _ in range(2000):
        idx = rng.integers(0, len(m), len(m))
        yy = m.y.to_numpy()[idx]
        if yy.min() == yy.max():
            continue
        d.append(roc_auc_score(yy, m.p1a.to_numpy()[idx]) - roc_auc_score(yy, m.p1b.to_numpy()[idx]))
    pt = roc_auc_score(m.y, m.p1a) - roc_auc_score(m.y, m.p1b)
    return {"diff": float(pt), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def main():
    print("device:", TR.device(), flush=True)
    pre, info, j = pretrain()
    probe = jnu_probe(pre, j)
    ctu = ctu_transfer(pre)
    s1 = json.loads((OUT / "step1_results.json").read_text())
    s3 = json.loads((OUT / "step3_results.json").read_text())
    ref = {"CNN1D from scratch (step 3)": s3["ctu"]["models"]["CNN1D"], "Transformer from scratch (step 3)": s3["ctu"]["models"]["Transformer"]}
    xgb = s1["ctu"]["models"]["XGBoost"]
    comparisons = {n: {"vs_scratch_CNN1D": paired_auc(n, "CNN1D"), "vs_XGBoost": paired_auc(n, "XGBoost")} for n in ctu}
    results = {"pretrain_info": info, "jnu_linear_probe_test_auc": probe, "ctu": ctu, "paired_test_auc": comparisons}
    (OUT / "step4_results.json").write_text(json.dumps(results, indent=1, default=float))

    md = ["# Phase 2 step 4: transfer learning JNU-CTG -> CTU-UHB (pH < 7.05)", "",
          "Encoder = CNN1D body. Pre-training on JNU-CTG development recordings only. CTU-UHB: same grouped 5-fold CV and "
          "test set as steps 1-3; fine-tuning averages 3 seeds per fold. Test AUC with 95 % grouped-bootstrap CI; "
          "paired differences from a 2,000-sample bootstrap of the 111 test deliveries.", "",
          "| Model | CV ROC-AUC | Test ROC-AUC (CI) | Test PR-AUC | Sens. at 15 % FPR | Test AUC diff vs CNN1D scratch (CI) | vs XGBoost (CI) |",
          "|---|---|---|---|---|---|---|"]
    for n, m in ctu.items():
        c = comparisons[n]
        md.append(f"| {n} | {m['cv_oof']['roc_auc']:.3f} | {m['test']['roc_auc'][0]:.3f} ({m['test']['roc_auc'][1]:.2f}-{m['test']['roc_auc'][2]:.2f}) | "
                  f"{m['test']['pr_auc'][0]:.3f} | {m['test']['sens_at_15fpr'][0]:.3f} | "
                  f"{c['vs_scratch_CNN1D']['diff']:+.3f} ({c['vs_scratch_CNN1D']['ci'][0]:+.2f} to {c['vs_scratch_CNN1D']['ci'][1]:+.2f}) | "
                  f"{c['vs_XGBoost']['diff']:+.3f} ({c['vs_XGBoost']['ci'][0]:+.2f} to {c['vs_XGBoost']['ci'][1]:+.2f}) |")
    for n, m in ref.items():
        md.append(f"| *{n}* | {m['cv_oof']['roc_auc']:.3f} | {m['test']['roc_auc'][0]:.3f} ({m['test']['roc_auc'][1]:.2f}-{m['test']['roc_auc'][2]:.2f}) | "
                  f"{m['test']['pr_auc'][0]:.3f} | {m['test']['sens_at_15fpr'][0]:.3f} | - | - |")
    md.append(f"| *XGBoost on features (step 1)* | {xgb['cv_objective']:.3f} | {xgb['test']['roc_auc'][0]:.3f} ({xgb['test']['roc_auc'][1]:.2f}-{xgb['test']['roc_auc'][2]:.2f}) | "
              f"{xgb['test']['pr_auc'][0]:.3f} | {xgb['test']['sens_at_15fpr'][0]:.3f} | - | - |")
    md += ["", "## Linear probe on JNU-CTG itself (frozen encoder, test AUC)", "",
           "| Encoder | 100 % labels | 10 % labels | 1 % labels |", "|---|---|---|---|"]
    for name in ("supervised", "ssl"):
        md.append(f"| {name} | {probe[f'{name}_100pct']:.3f} | {probe[f'{name}_10pct']:.3f} | {probe[f'{name}_1pct']:.3f} |")
    (OUT / "step4_table.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names = list(ctu) + ["CNN1D scratch", "Transformer scratch", "XGBoost features"]
    cv = [ctu[n]["cv_oof"]["roc_auc"] for n in ctu] + [ref["CNN1D from scratch (step 3)"]["cv_oof"]["roc_auc"],
                                                       ref["Transformer from scratch (step 3)"]["cv_oof"]["roc_auc"], xgb["cv_objective"]]
    ax.barh(names, cv, color=["#3A6EA5"] * len(ctu) + ["#999999"] * 3)
    for i, v in enumerate(cv):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.5, 0.85)
    ax.axvline(0.5, color="k", lw=0.5)
    ax.set_xlabel("CTU-UHB cross-validated ROC-AUC (pH < 7.05)")
    ax.set_title("Transfer from JNU-CTG vs training from scratch")
    fig.tight_layout()
    fig.savefig(OUT / "step4_transfer.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
