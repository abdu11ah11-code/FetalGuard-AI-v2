"""Phase 3: do the acidaemia models read the fetus, or the route of delivery?

    python scripts/v2/phase3_shortcut.py            # ~11 min on 4 CPU cores; needs the CTU-UHB download
    python scripts/v2/phase3_shortcut.py --report   # tables and figure again from saved predictions

1. Audit of the saved Phase 2 scores: how well each separates Caesarean from vaginal recordings, and its
   AUC for acidaemia when only babies with the same route of delivery are compared.
2. Retraining, same folds, seeds and hyper-parameters, on two versions of the input:
     file end        the last 30 min of the file (Phase 2 definition)
     monitored end   the 30 min before monitoring stopped (fetalguard/shortcut.py), trailing gap removed
3. Occlusion maps of the retrained Transformer (monitored end): each 2-min stretch of heart rate is replaced
   by a straight line and the change in the score is recorded. Every recording is explained only by
   models that did not train on it.

Outputs reports/v2/phase3/shortcut.{json,md,png}, saliency.png, data/processed/v2/phase3/*.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "v2")]

from fetalguard import shortcut, stats  # noqa: E402
from fetalguard.data import ctu_uhb  # noqa: E402
from fetalguard.models import classical as C  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, SPLITS  # noqa: E402

OUT, DATA = REPORTS / "phase3", PROCESSED / "phase3"
DEEP = ["Transformer", "CNN-LSTM"]
TREES = ["XGBoost", "LightGBM"]
OCC_S, OCC_STEP = 120, 60
warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- inputs
def _one(rid):
    from fetalguard.deep.data import trace_tensor
    from fetalguard.pipeline import process_record
    fhr, uc = ctu_uhb.read_record(rid.removeprefix("ctu_"))
    f, u, removed = shortcut.monitored_window(fhr, uc)
    row, _ = process_record(f, u)
    row.update(record_id=rid, trailing_gap_s=removed)
    return row, trace_tensor(f, u), trace_tensor(fhr, uc)


def build():
    meta = pd.read_csv(SPLITS / "ctu_uhb.csv")
    res = Parallel(n_jobs=4, batch_size=8)(delayed(_one)(r) for r in meta.record_id)
    tab = pd.DataFrame([r for r, _, _ in res])
    keep = ["record_id", "trailing_gap_s"] + [c.removeprefix("last30_") for c in C.feature_columns("ctu", True)]
    DATA.mkdir(parents=True, exist_ok=True)
    tab[keep].to_csv(DATA / "ctu_monitored_end_table.csv", index=False)
    return meta, tab, np.stack([t for _, t, _ in res]), np.stack([t for _, _, t in res])


# --------------------------------------------------------------------------- training
def _deep_job(name, X, y, g, fold, k, seed, occlude):
    import torch
    torch.set_num_threads(1)
    from fetalguard.deep import train as TR
    dev = fold >= 0
    tr, held = dev & (fold != k), ~(dev & (fold != k))
    model, info = TR.fit(name, X[tr], y[tr], g[tr], seed=100 * k + seed, max_epochs=60)
    c = slice(0, info["channels"])
    p = np.full(len(y), np.nan)
    p[held] = TR.predict(model, X[held][:, c])
    occ = occlusion(model, X[held][:, c]) if occlude else None
    return name, k, held, p, occ


def flatten(x, a, b):
    """FHR of x[a:b] replaced by a straight line between the levels just before and just after."""
    y = x.copy()
    lo = x[:, 0, max(a - 5, 0):a].mean(1) if a > 0 else x[:, 0, b:b + 5].mean(1)
    hi = x[:, 0, b:b + 5].mean(1) if b < x.shape[2] else lo
    y[:, 0, a:b] = np.linspace(lo, hi, b - a, axis=1)
    return y


def occlusion(model, X):
    from fetalguard.deep import train as TR
    lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))  # noqa: E731
    ref = lg(TR.predict(model, X))
    starts = range(0, X.shape[2] - OCC_S + 1, OCC_STEP)
    return np.stack([ref - lg(TR.predict(model, flatten(X, a, a + OCC_S))) for a in starts], 1)


def train_all(meta, tab, Xmon, Xfile):
    lab = pd.read_csv(PROCESSED / "ctu_uhb_table.csv", usecols=["record_id", "y_acidemia"])
    y = meta.merge(lab, on="record_id").y_acidemia.astype(int).to_numpy()
    fold, g = meta.fold.to_numpy(), meta.group_id.to_numpy()
    jobs = [(n, X, y, g, fold, k, s, v == "monitored end" and n == "Transformer")
            for v, X in (("file end", Xfile), ("monitored end", Xmon)) for n in DEEP for k in range(5) for s in range(3)]
    tags = [v for v in ("file end", "monitored end") for _ in range(len(DEEP) * 15)]
    res = Parallel(n_jobs=4, verbose=5)(delayed(_deep_job)(*j) for j in jobs)
    preds = {"record_id": meta.record_id, "y": y, "fold": fold}
    for v in ("file end", "monitored end"):
        for n in DEEP:
            P = np.array([r[3] for r, t in zip(res, tags) if t == v and r[0] == n])
            preds[f"{n} | {v}"] = np.nanmean(P, axis=0)  # dev: 3 seeds of its fold; test: all 15 models
    m = 1 + (1800 - OCC_S) // OCC_STEP
    acc, cnt = np.zeros((len(y), m)), np.zeros(len(y))
    for r in res:
        if r[4] is not None:
            acc[r[2]] += r[4]
            cnt[r[2]] += 1
    np.savez_compressed(DATA / "occlusion.npz", record_id=meta.record_id.to_numpy().astype(str), delta=(acc / cnt[:, None]).astype(np.float32))
    # trees: Phase 2 hyper-parameters, refit per fold; test rows from a refit on all development data
    s1 = json.loads((REPORTS / "phase2" / "step1_results.json").read_text())["ctu"]["models"]
    old = pd.read_csv(PROCESSED / "ctu_uhb_table.csv", low_memory=False)
    for v, src, pre in (("file end", old, "last30_"), ("monitored end", tab, "")):
        cols = [c.removeprefix("last30_") for c in C.feature_columns("ctu")]
        X = meta[["record_id"]].merge(src, on="record_id")[[pre + c for c in cols]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        for n in TREES:
            p = np.zeros(len(y))
            for k in range(-1, 5):
                te = fold == k
                tr = (fold >= 0) & ~te
                p[te] = C.fit(C.build(n, s1[n]["best_params"], 2), n, X[tr], y[tr]).predict_proba(X[te])[:, 1]
            preds[f"{n} | {v}"] = p
    preds = pd.DataFrame(preds)
    preds.to_csv(DATA / "shortcut_preds.csv", index=False)
    return preds


# --------------------------------------------------------------------------- analysis
def describe(y, s, cs):
    return {"auc": stats.delong_ci(y, s),
            "same_route_auc": stats.bootstrap_ci(stats.stratified_auc, y, s, cs, strata=cs),
            "vaginal_auc": stats.delong_ci(y[~cs], s[~cs]),
            "detects_caesarean_auc": stats.delong_ci(cs[y == 0].astype(int), s[y == 0])}


def analyse(preds):
    import phase3_evaluation as E
    base, P, _, names = E.ctu_frame()
    clin = pd.read_csv(PROCESSED / "ctu_uhb_table.csv", low_memory=False)[["record_id", "delivery_type", "last30_q_quality", "last30_q_fhr_missing_frac"]]
    d = base.merge(clin, on="record_id").merge(pd.read_csv(DATA / "ctu_monitored_end_table.csv", usecols=["record_id", "trailing_gap_s"]), on="record_id")
    y, cs = d.y.to_numpy(), (d.delivery_type == 2).to_numpy()
    honest = pd.read_csv(PROCESSED / "preds" / "ctu_ensemble_honest.csv").set_index("record_id").p1[d.record_id].to_numpy()
    r = {"cohort": {"caesarean": int(cs.sum()), "caesarean_acidaemic": int(y[cs].sum()), "vaginal": int((~cs).sum()),
                    "vaginal_acidaemic": int(y[~cs].sum()), "trailing_gap_median_s": {"caesarean": float(d.trailing_gap_s[cs].median()), "vaginal": float(d.trailing_gap_s[~cs].median())},
                    "auc_missing_signal_alone": stats.delong_ci(y, d.last30_q_fhr_missing_frac.to_numpy()),
                    "auc_route_alone": stats.delong_ci(y, cs.astype(float))}}
    r["phase2"] = {n: describe(y, s, cs) for n, s in {**P, "Top-3 ensemble (honest selection)": honest}.items()}
    p = base[["record_id"]].merge(preds, on="record_id")
    r["retrained"] = {c: describe(y, p[c].to_numpy(), cs) for c in p.columns if " | " in c}
    ens = {}
    for v in ("file end", "monitored end"):
        s = np.mean([rankdata(p[f"{n} | {v}"]) for n in ("Transformer", "XGBoost")], axis=0)
        ens[v] = s
        r["retrained"][f"Transformer + XGBoost | {v}"] = describe(y, s, cs)
    r["paired"] = {n: stats.delong_test(y, p[f"{n} | monitored end"].to_numpy(), p[f"{n} | file end"].to_numpy()) for n in DEEP + TREES}
    r["paired"]["Transformer + XGBoost"] = stats.delong_test(y, ens["monitored end"], ens["file end"])
    r["paired_caesarean"] = {n: stats.delong_test(cs[y == 0].astype(int), p[f"{n} | monitored end"].to_numpy()[y == 0], p[f"{n} | file end"].to_numpy()[y == 0]) for n in DEEP + TREES}
    r["reproduction"] = {n: float(spearmanr(P[n], p[f"{n} | file end"])[0]) for n in DEEP + TREES}
    # where does the Transformer look?
    o = np.load(DATA / "occlusion.npz")
    delta = pd.DataFrame(o["delta"], index=o["record_id"]).loc[d.record_id].to_numpy()
    share = np.abs(delta) / np.abs(delta).sum(1, keepdims=True)
    r["saliency"] = {"minutes_before_end": [float(30 - a - OCC_S / 120) for a in range(delta.shape[1])], "mean_abs": np.abs(delta).mean(0).tolist(),
                     "mean_signed_acid": delta[y == 1].mean(0).tolist(), "mean_signed_other": delta[y == 0].mean(0).tolist(),
                     "share_last_10min": float(share[:, -10:].sum(1).mean()), "share_first_10min": float(share[:, :10].sum(1).mean()),
                     **events_vs_saliency(d.record_id, delta)}
    return r


def events_vs_saliency(ids, delta):
    """Do influential stretches hold decelerations? Within-recording comparison, only recordings with both kinds."""
    from fetalguard.features import figo
    from fetalguard.signal.preprocess import preprocess
    withd, without, frac = [], [], []
    for rid, dv in zip(ids, delta):
        f, u, _ = shortcut.monitored_window(*ctu_uhb.read_record(rid.removeprefix("ctu_")))
        p = preprocess(f, u)
        _, ev, _ = figo.extract(p.fhr, p.uc, return_events=True)
        n = len(p.fhr)
        m = np.zeros(1800, bool)
        for e in ev:
            if e.kind == "deceleration":
                m[max(0, 1800 - (n - e.start) // 4):max(0, 1800 - (n - e.end) // 4)] = True
        has = np.array([m[a:a + OCC_S].mean() >= 0.25 for a in range(0, 1800 - OCC_S + 1, OCC_STEP)])
        if has.any() and (~has).any():
            withd.append(np.abs(dv[has]).mean())
            without.append(np.abs(dv[~has]).mean())
            frac.append(has.mean())
    withd, without = np.array(withd), np.array(without)
    from scipy.stats import wilcoxon
    return {"n_recordings_compared": len(withd), "abs_effect_with_decel": float(withd.mean()), "abs_effect_without_decel": float(without.mean()),
            "ratio_median": float(np.median(withd / without)), "wilcoxon_p": float(wilcoxon(withd, without).pvalue)}


# --------------------------------------------------------------------------- output
f3 = lambda c: f"{c[0]:.3f} ({c[1]:.2f}-{c[2]:.2f})"  # noqa: E731


pp = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"  # noqa: E731


def write(r):
    c = r["cohort"]
    head = ["| Model | ROC-AUC, all 552 | Same route of delivery only | Vaginal births only | Tells Caesarean from vaginal (healthy babies) |", "|---|---|---|---|---|"]
    row = lambda n, m: f"| {n} | {f3(m['auc'])} | {f3(m['same_route_auc'])} | {f3(m['vaginal_auc'])} | {f3(m['detects_caesarean_auc'])} |"  # noqa: E731
    md = ["# Phase 3: route of delivery as a hidden shortcut", "", "Generated by `scripts/v2/phase3_shortcut.py`. CTU-UHB, 552 deliveries, pH < 7.05.", "",
          f"Caesareans are {c['caesarean']} of 552 recordings but {c['caesarean_acidaemic']} of the {c['caesarean_acidaemic'] + c['vaginal_acidaemic']} acidaemic babies. "
          f"Monitoring stopped a median of {c['trailing_gap_median_s']['caesarean'] / 60:.1f} min before the end of a Caesarean file and "
          f"{c['trailing_gap_median_s']['vaginal']:.0f} s before the end of a vaginal one. The share of missing heart rate in the last 30 min, "
          f"used alone, reaches AUC {f3(c['auc_missing_signal_alone'])}; knowing only the route of delivery gives {f3(c['auc_route_alone'])}.", "",
          "## Saved Phase 2 models", "", *head]
    md += [row(n, m) for n, m in sorted(r["phase2"].items(), key=lambda kv: -kv[1]["same_route_auc"][0])]
    md += ["", "## Retrained with and without the trailing gap", "", *head] + [row(n.replace(" | ", ", "), m) for n, m in sorted(r["retrained"].items())]
    md += ["", "| Model | Change in AUC, monitored end minus file end | p | Change in telling Caesareans apart | p |", "|---|---|---|---|---|"]
    for n, d in r["paired"].items():
        q = r["paired_caesarean"].get(n)
        md.append(f"| {n} | {d['diff']:+.3f} ({d['ci_lo']:+.2f} to {d['ci_hi']:+.2f}) | {pp(d['p'])} | " + (f"{q['diff']:+.3f} | {pp(q['p'])} |" if q else "- | - |"))
    s = r["saliency"]
    md += ["", "Rank correlation of the retrained file-end models with the saved Phase 2 predictions: " + ", ".join(f"{n} {v:.2f}" for n, v in r["reproduction"].items()) + ".", "",
           "## Where the Transformer looks (monitored end)", "",
           f"The last 10 minutes carry {s['share_last_10min']:.0%} of the total effect and the first 10 minutes {s['share_first_10min']:.0%} (34% each if every minute mattered equally). "
           f"In {s['n_recordings_compared']} recordings with stretches of both kinds, flattening a stretch with a deceleration changes the score by "
           f"{s['abs_effect_with_decel']:.3f} log-odds on average against {s['abs_effect_without_decel']:.3f} without one (median ratio {s['ratio_median']:.2f}, Wilcoxon p = {s['wilcoxon_p']:.1e})."]
    (OUT / "shortcut.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return "\n".join(md)


def figure(r):
    BLUE, SOFT, INK = "#234bcc", "#9fb4ee", "#102338"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    items = sorted(r["phase2"].items(), key=lambda kv: kv[1]["auc"][0])
    names = {"ssl-linear-probe": "SimCLR linear probe", "ssl-fine-tune": "SimCLR fine-tuned", "MultimodalCNN": "Multimodal CNN", "CNN1D": "1D CNN", "LogReg": "Logistic regression", "RandomForest": "Random forest"}
    for i, (n, m) in enumerate(items):
        axes[0].plot([m["same_route_auc"][0], m["auc"][0]], [i, i], color="#d9e1e5", lw=3, zorder=1)
        axes[0].plot(m["auc"][0], i, "o", color=SOFT, ms=8, label="all births" if i == 0 else None)
        axes[0].plot(m["same_route_auc"][0], i, "o", color=BLUE, ms=8, label="same route of delivery only" if i == 0 else None)
        axes[1].barh(i, m["detects_caesarean_auc"][0] - .5, left=.5, color=SOFT, height=.6)
        axes[1].text(m["detects_caesarean_auc"][0] + .006, i, f"{m['detects_caesarean_auc'][0]:.2f}", va="center", fontsize=9, color=INK)
    axes[0].set_yticks(range(len(items)), [names.get(n, n) for n, _ in items], fontsize=9)
    axes[0].set_xlabel("ROC-AUC for acidaemia"); axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    axes[1].set_xlabel("ROC-AUC for telling Caesarean from vaginal births\n(healthy babies only; 0.5 = cannot tell)"); axes[1].set_xlim(.5, 1)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "shortcut.png", dpi=200); plt.close(fig)
    s = r["saliency"]
    fig, ax = plt.subplots(figsize=(7.2, 3))
    ax.bar(s["minutes_before_end"], s["mean_abs"], width=.85, color=BLUE)
    ax.invert_xaxis(); ax.set_xlabel("minutes before monitoring stopped"); ax.set_ylabel("mean change in score\n(log-odds)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "saliency.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    preds = pd.read_csv(DATA / "shortcut_preds.csv") if a.report else train_all(*build())
    r = analyse(preds)
    (OUT / "shortcut.json").write_text(json.dumps(r, indent=1, default=float))
    print(write(r))
    figure(r)


if __name__ == "__main__":
    main()
