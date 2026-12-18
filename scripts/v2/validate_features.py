"""Phase 1 feature validation against the UCI definitions and the features JNU-CTG ships.

UCI has no raw signals, so a sample-by-sample check of our extractor against SisPorto is impossible.
What can be checked, and is reported:

1. Ground truth on synthetic traces (tests/test_v2_signal_features.py).
2. STV epoch calibration: SisPorto's "difference between adjacent signals" does not state the epoch.
   Candidate epochs are scored on the first 30 min of CTU-UHB (first stage of labour, accelerations
   and decelerations masked) by how close MSTV / ASTV medians come to UCI's; the chosen
   epoch is then checked on JNU-CTG (antepartum, like UCI), which was not used to choose it.
3. Distribution agreement of all 21 UCI features: UCI vs CTU-UHB (last 30 min) vs JNU-CTG, as
   medians, IQRs and the standardised median difference |median - median_UCI| / IQR_UCI.
4. Agreement with JNU-CTG's own 108 engineered features: for each of our features, the provided
   feature with the highest |Spearman rho| (an independent implementation of similar quantities).

    python scripts/v2/validate_features.py [--jnu-sample 3000]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard.data import ctu_uhb, jnu, uci  # noqa: E402
from fetalguard.features.uci_compat import UCI_FEATURES, mask_events, sisporto_stv  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS, SEED  # noqa: E402
from fetalguard.signal.preprocess import preprocess  # noqa: E402

OUT = REPORTS / "phase1"
EPOCHS = [0.25, 0.5, 1.0, 2.0, 2.5, 3.75]
warnings.filterwarnings("ignore", category=RuntimeWarning)


def stv_by_epoch(signals):
    rows = []
    for rid, fhr in signals:
        r = {"record_id": rid}
        for e in EPOCHS:
            r[f"ASTV_{e}"], r[f"MSTV_{e}"] = sisporto_stv(fhr, epoch_s=e)
        rows.append(r)
    return pd.DataFrame(rows)


def epoch_scores(tab, ref):
    out = {}
    for e in EPOCHS:
        dm = abs(tab[f"MSTV_{e}"].median() - ref["MSTV"].median()) / (ref["MSTV"].quantile(.75) - ref["MSTV"].quantile(.25))
        da = abs(tab[f"ASTV_{e}"].median() - ref["ASTV"].median()) / (ref["ASTV"].quantile(.75) - ref["ASTV"].quantile(.25))
        out[e] = {"MSTV_median": float(tab[f"MSTV_{e}"].median()), "ASTV_median": float(tab[f"ASTV_{e}"].median()),
                  "std_median_diff_MSTV": float(dm), "std_median_diff_ASTV": float(da), "score": float(dm + da)}
    return out


def dist_table(ref, others):
    rows = []
    for f in UCI_FEATURES:
        r = {"feature": f, "UCI_median": ref[f].median(), "UCI_IQR": f"{ref[f].quantile(.25):.3g}-{ref[f].quantile(.75):.3g}"}
        iqr = ref[f].quantile(.75) - ref[f].quantile(.25)
        for name, t in others.items():
            col = t[f"uci_{f}"] if f"uci_{f}" in t else t.get(f"last30_uci_{f}")
            if col is None or col.dropna().empty:
                continue
            r[f"{name}_median"] = col.median()
            r[f"{name}_IQR"] = f"{col.quantile(.25):.3g}-{col.quantile(.75):.3g}"
            r[f"{name}_std_diff"] = abs(col.median() - ref[f].median()) / iqr if iqr > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def jnu_agreement(table, meta):
    num = pd.api.types.is_numeric_dtype
    prov = [c for c in meta.columns if c.startswith(("F_", "U_", "FU_", "NetFea_")) and num(meta[c])]
    m = table[["record_id"] + [c for c in table.columns if c.startswith(("figo_", "uci_")) and num(table[c])]].merge(
        meta[["record_id"] + prov], on="record_id")
    rows = []
    for c in [c for c in m.columns if c.startswith(("figo_", "uci_"))]:
        if m[c].nunique() < 3:
            continue
        rho = m[prov].corrwith(m[c], method="spearman").abs().sort_values(ascending=False)
        rows.append({"ours": c, "best_provided": rho.index[0], "abs_spearman": float(rho.iloc[0]),
                     "second": rho.index[1], "abs_spearman_2": float(rho.iloc[1])})
    return pd.DataFrame(rows).sort_values("abs_spearman", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jnu-sample", type=int, default=3000)
    a = ap.parse_args()
    ref = uci.load()
    res = {}

    ctu_meta = ctu_uhb.load()
    sig = []
    for rid in ctu_meta["record_id"]:
        fhr, uc = ctu_uhb.read_record(rid.removeprefix("ctu_"))
        p = preprocess(fhr[: 30 * 60 * 4], uc[: 30 * 60 * 4])  # first 30 min: first stage, closest to UCI
        sig.append((rid, mask_events(p.fhr)))
    ctu_stv = stv_by_epoch(sig)
    res["stv_epoch_ctu"] = epoch_scores(ctu_stv, ref)
    best = min(res["stv_epoch_ctu"], key=lambda e: res["stv_epoch_ctu"][e]["score"])
    res["chosen_stv_epoch_s"] = best
    print("STV epoch scores on CTU-UHB:", json.dumps(res["stv_epoch_ctu"], indent=1), "\nchosen:", best)

    others = {}
    ctu_t = pd.read_csv(PROCESSED / "ctu_uhb_table.csv")
    for w in ("first30", "last30"):
        others[f"CTU_{w}"] = ctu_t[["record_id"] + [c for c in ctu_t.columns if c.startswith(f"{w}_uci_")]].rename(
            columns=lambda c, w=w: c.replace(f"{w}_", ""))
    if jnu.available():
        meta = jnu.load()
        sample = meta.sample(min(a.jnu_sample, len(meta)), random_state=SEED)
        js = []
        for rid in sample["record_id"]:
            fhr, uc = jnu.read_record(rid)
            js.append((rid, mask_events(preprocess(fhr, uc).fhr)))
        jnu_stv = stv_by_epoch(js)
        res["stv_epoch_jnu_check"] = epoch_scores(jnu_stv, ref)
        if (PROCESSED / "jnu_table.csv").exists():
            jt = pd.read_csv(PROCESSED / "jnu_table.csv", low_memory=False)
            others["JNU"] = jt
            agree = jnu_agreement(jt, meta)
            agree.to_csv(OUT / "jnu_provided_feature_agreement.csv", index=False)
            res["jnu_agreement_top"] = agree.head(25).to_dict(orient="records")
    tab = dist_table(ref, others)
    tab.to_csv(OUT / "uci_feature_distribution_comparison.csv", index=False)
    res["distribution_comparison"] = tab.round(4).to_dict(orient="records")
    (OUT / "feature_validation.json").write_text(json.dumps(res, indent=1, default=float))
    print(tab.to_string())


if __name__ == "__main__":
    main()
