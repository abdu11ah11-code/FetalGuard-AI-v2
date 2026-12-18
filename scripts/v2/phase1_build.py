"""Phase 1 build: load every available dataset, preprocess raw signals, extract features, make
grouped splits and write the dataset report.

    python scripts/v2/phase1_build.py [--only uci ctu jnu] [--jobs 8] [--jnu-limit N]

Outputs
    data/processed/v2/<name>_table.csv      metadata + harmonised labels + quality + features
    data/splits/<name>.csv                   record_id, group_id, split (dev/test), fold (0-4)
    reports/v2/phase1/summary.json           every number quoted in docs/v2/phase1_report.md
    reports/v2/phase1/*.png, *.csv           figures and tables
Datasets that are not downloaded are skipped with a message.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import labels, splits  # noqa: E402
from fetalguard.data import ctu_uhb, jnu, uci  # noqa: E402
from fetalguard.features.uci_compat import UCI_FEATURES  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, SEED  # noqa: E402
from fetalguard.pipeline import process_dataset  # noqa: E402

OUT = REPORTS / "phase1"
warnings.filterwarnings("ignore", category=RuntimeWarning)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 6)
    return o


def label_summary(df):
    out = {}
    for c in labels.LABEL_COLUMNS:
        s = df[c].dropna()
        if len(s):
            out[c] = {"n": int(len(s)), "counts": {int(k): int(v) for k, v in s.value_counts().sort_index().items()},
                      "positive_rate": float((s >= 1).mean()) if c != "y_ctg3" else None}
    return out


def missingness(df, cols):
    m = df[cols].isna().mean()
    return {k: float(v) for k, v in m[m > 0].sort_values(ascending=False).items()}


def describe(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return None
    return {"n": int(len(s)), "mean": float(s.mean()), "sd": float(s.std()), "min": float(s.min()),
            "q25": float(s.quantile(.25)), "median": float(s.median()), "q75": float(s.quantile(.75)), "max": float(s.max())}


def split_and_save(df, name, label_col):
    sp = splits.make_splits(df, label_col)
    splits.save(sp, name)
    tab = splits.summarise(sp, df, label_col)
    tab.to_csv(OUT / f"{name}_split_summary.csv")
    return sp, {"n_groups": int(sp.group_id.nunique()), "test_records": int((sp.split == "test").sum()),
                "test_groups": int(sp.loc[sp.split == "test", "group_id"].nunique()),
                "dev_records": int((sp.split == "dev").sum()), "label": label_col,
                "table": tab.reset_index().to_dict(orient="records")}


# --------------------------------------------------------------------------- UCI
def leakage_experiment(df, n_seeds=5):
    """Same model, same data: random row-level 5-fold CV (v1 style) vs exam-grouped 5-fold CV."""
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from xgboost import XGBClassifier

    X, y, g = df[UCI_FEATURES].to_numpy(), df["y_ctg3"].astype(int).to_numpy(), df["group_id"].to_numpy()
    res = {"random_row_cv": [], "exam_grouped_cv": []}
    for seed in range(n_seeds):
        for name, cv in (("random_row_cv", StratifiedKFold(5, shuffle=True, random_state=seed)),
                         ("exam_grouped_cv", StratifiedGroupKFold(5, shuffle=True, random_state=seed))):
            pred = np.zeros_like(y)
            for tr, te in cv.split(X, y, g):
                m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.9,
                                  colsample_bytree=0.9, random_state=seed, n_jobs=4, verbosity=0)
                m.fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            res[name].append({
                "accuracy": float((pred == y).mean()),
                "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "macro_f1": float(f1_score(y, pred, average="macro")),
                "recall_pathological": float(recall_score(y, pred, labels=[2], average="macro")),
                "recall_suspect": float(recall_score(y, pred, labels=[1], average="macro")),
            })
    summary = {}
    for k, runs in res.items():
        d = pd.DataFrame(runs)
        summary[k] = {m: {"mean": float(d[m].mean()), "sd": float(d[m].std())} for m in d.columns}
    return summary


def build_uci(summary):
    t = time.time()
    df = uci.load()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "uci_table.csv", index=False)
    seg = df.groupby("group_id").size()
    mixed = df.groupby("group_id")["NSP"].nunique()
    dups = uci.exact_duplicates(df)
    s = {
        "records": len(df), "exam_files": int(df.group_id.nunique()),
        "segments_per_exam": describe(seg),
        "exams_with_mixed_nsp": int((mixed > 1).sum()),
        "exact_duplicate_rows": int(len(dups)),
        "duplicate_sets_spanning_exams": int(dups.groupby(UCI_FEATURES + ["NSP"]).group_id.nunique().gt(1).sum()) if len(dups) else 0,
        "segment_duration_s": describe(df["duration_s"]),
        "exam_dates": [str(df.exam_date.min().date()), str(df.exam_date.max().date())],
        "nsp": {int(k): int(v) for k, v in df.NSP.value_counts().sort_index().items()},
        "morph_class": {int(k): int(v) for k, v in df.morph_class.value_counts().sort_index().items()},
        "feature_missingness": missingness(df, UCI_FEATURES),
        "labels": label_summary(df),
        "features": {c: describe(df[c]) for c in UCI_FEATURES},
    }
    _, s["splits"] = split_and_save(df, "uci", "y_ctg3")
    print("UCI leakage experiment...")
    s["leakage_experiment"] = leakage_experiment(df)
    summary["uci"] = s
    print(f"UCI done in {time.time() - t:.0f}s")
    return df


# --------------------------------------------------------------------------- raw-signal sets
def _raw_summary(df, feats, label_cols, extra_desc=()):
    q = feats
    s = {
        "records": len(df), "groups": int(df.group_id.nunique()),
        "recording_minutes": describe(df["duration_s"] / 60),
        "labels": label_summary(df),
        "quality": {
            "score": describe(q["q_quality"]),
            "grades": {k: int(v) for k, v in q["q_quality_grade"].value_counts().items()},
            "fhr_missing_frac": describe(q["q_fhr_missing_frac"]),
            "fhr_artifact_frac": describe(q["q_fhr_artifact_frac"]),
            "fhr_mhr_frac": describe(q["q_fhr_mhr_frac"]),
            "fhr_interp_frac": describe(q["q_fhr_interp_frac"]),
            "records_with_any_mhr_flag": int((q["q_fhr_mhr_frac"] > 0).sum()),
            "uc_quality": describe(q.get("q_uc_quality", pd.Series(dtype=float))),
        },
        "figo_rule_class": {str(k): int(v) for k, v in q["figo_rule_class"].value_counts(dropna=False).sort_index().items()},
        "figo_features": {c: describe(q[c]) for c in q.columns if c.startswith("figo_") and c not in ("figo_rule_class", "figo_rule_reasons")},
        "uci_features": {c: describe(q[f"uci_{c}"]) for c in UCI_FEATURES},
    }
    for c in extra_desc:
        if c in df:
            s.setdefault("clinical", {})[c] = describe(df[c])
    return s


def figo_vs_label(table, label_col, cls_col="figo_rule_class"):
    t = table.dropna(subset=[label_col, cls_col])
    if t.empty:
        return None
    ct = pd.crosstab(t[cls_col].astype(int), t[label_col].astype(int))
    rate = t.groupby(t[cls_col].astype(int))[label_col].mean()
    return {"crosstab": {int(i): {int(j): int(v) for j, v in r.items()} for i, r in ct.iterrows()},
            "positive_rate_by_class": {int(k): float(v) for k, v in rate.items()}}


def build_ctu(summary, jobs):
    try:
        meta = ctu_uhb.load()
    except FileNotFoundError as e:
        print(e)
        return None
    t = time.time()
    print(f"CTU-UHB: processing {len(meta)} recordings...")
    feats = process_dataset(meta, lambda rid: ctu_uhb.read_record(rid.removeprefix("ctu_")), 4.0,
                            windows=("all", "first30", "last30"), n_jobs=jobs, gest_col="gest_weeks")
    table = meta.merge(feats, on="record_id")
    table.to_csv(PROCESSED / "ctu_uhb_table.csv", index=False)
    s = _raw_summary(table, feats, labels.LABEL_COLUMNS,
                     extra_desc=("ph", "bdecf", "apgar1", "apgar5", "gest_weeks", "maternal_age", "stage2_min", "sig2birth_min"))
    s["clinical_missingness"] = missingness(meta, [c for c in ctu_uhb.CLINICAL.values() if c in meta])
    s["rec_type"] = {str(k): int(v) for k, v in meta["rec_type_name"].value_counts(dropna=False).items()}
    s["last30_quality"] = describe(feats["last30_q_quality"])
    s["last30_figo_rule_class"] = {str(k): int(v) for k, v in feats["last30_figo_rule_class"].value_counts(dropna=False).sort_index().items()}
    s["figo_rule_vs_acidemia_last30"] = figo_vs_label(table, "y_acidemia", "last30_figo_rule_class")
    _, s["splits"] = split_and_save(table, "ctu_uhb", "y_acidemia")
    summary["ctu_uhb"] = s
    print(f"CTU-UHB done in {time.time() - t:.0f}s")
    return table


def build_jnu(summary, jobs, limit=None):
    if not jnu.available():
        print("JNU-CTG not extracted yet: skipped (run scripts/v2/download_data.py jnu)")
        return None
    t = time.time()
    meta = jnu.load()
    if limit:
        meta = meta.sample(limit, random_state=SEED)
    print(f"JNU-CTG: processing {len(meta)} recordings...")
    feats = process_dataset(meta, jnu.read_record, 4.0, windows=("all",), n_jobs=jobs, verbose=1)
    keep = [c for c in meta.columns if not c.startswith(("F_", "U_", "FU_", "NetFea_"))]
    table = meta[keep].merge(feats, on="record_id")
    table.to_csv(PROCESSED / "jnu_table.csv", index=False)
    s = _raw_summary(table, feats, labels.LABEL_COLUMNS)
    s["group_key"] = str(meta["group_key"].iloc[0])
    s["recordings_per_group"] = describe(meta.groupby("group_id").size())
    s["metadata_columns"] = int(meta.shape[1])
    s["metadata_missingness_top20"] = dict(list(missingness(meta, list(meta.columns)).items())[:20])
    s["figo_rule_vs_expert"] = figo_vs_label(table, "y_ctg_abn")
    if not limit:
        _, s["splits"] = split_and_save(table, "jnu", "y_ctg_abn")
    s["limit"] = limit
    summary["jnu"] = s
    print(f"JNU done in {time.time() - t:.0f}s")
    return table, meta


# --------------------------------------------------------------------------- figures
def figures(uci_df, ctu_t, jnu_t):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    uci_df["NSP"].map({1: "Normal", 2: "Suspect", 3: "Pathological"}).value_counts().reindex(
        ["Normal", "Suspect", "Pathological"]).plot.bar(ax=ax[0], color=["#4C9A6A", "#E0A030", "#C0392B"])
    ax[0].set_title(f"UCI NSP (n={len(uci_df):,})")
    if ctu_t is not None:
        ax[1].hist(ctu_t["ph"].dropna(), bins=40, color="#3A6EA5")
        ax[1].axvline(7.05, color="k", ls="--", lw=1)
        ax[1].set_title(f"CTU-UHB umbilical pH (n={ctu_t.ph.notna().sum()})")
    if jnu_t is not None:
        jnu_t["y_ctg_abn"].map({0: "Normal", 1: "Abnormal"}).value_counts().plot.bar(ax=ax[2], color=["#4C9A6A", "#C0392B"])
        ax[2].set_title(f"JNU-CTG FIGO label (n={len(jnu_t):,})")
    else:
        ax[2].text(0.5, 0.5, "JNU-CTG not yet downloaded", ha="center")
        ax[2].axis("off")
    for a in ax:
        a.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(OUT / "labels.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, t in (("CTU-UHB", ctu_t), ("JNU-CTG", jnu_t)):
        if t is not None:
            ax[0].hist(t["q_quality"], bins=40, alpha=.6, label=name, density=True)
            ax[1].hist(t["duration_s"] / 60, bins=40, alpha=.6, label=name, density=True)
    ax[1].hist(uci_df["duration_s"] / 60, bins=40, alpha=.6, label="UCI segments", density=True)
    ax[0].axvline(0.85, color="k", ls="--", lw=1)
    ax[0].axvline(0.60, color="k", ls=":", lw=1)
    ax[0].set_title("Signal-quality score per recording")
    ax[1].set_title("Recording / segment length (min)")
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "quality_length.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["uci", "ctu", "jnu"])
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--jnu-limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = OUT / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary["label_mapping"] = labels.mapping_table().to_dict(orient="records")
    uci_df = build_uci(summary) if "uci" in a.only else uci.load()
    ctu_t = build_ctu(summary, a.jobs) if "ctu" in a.only else None
    jnu_res = build_jnu(summary, a.jobs, a.jnu_limit) if "jnu" in a.only else None
    if ctu_t is None and (PROCESSED / "ctu_uhb_table.csv").exists():
        ctu_t = pd.read_csv(PROCESSED / "ctu_uhb_table.csv")
    jnu_t = jnu_res[0] if jnu_res else (pd.read_csv(PROCESSED / "jnu_table.csv", low_memory=False)
                                        if (PROCESSED / "jnu_table.csv").exists() else None)
    figures(uci_df, ctu_t, jnu_t)
    path.write_text(json.dumps(_jsonable(summary), indent=1))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
