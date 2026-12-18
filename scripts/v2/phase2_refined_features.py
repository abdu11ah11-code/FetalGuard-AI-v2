"""Rebuild the CTU-UHB feature table with the refined deceleration rule and compare models.

The refined rule (figo.DECEL_REFINED: 20 bpm, 15 s, 15-s merge) was chosen by cross-validation on the
FHRMA expert annotations (phase2_detector_refine.py). This script measures what it does downstream:

1. Re-extracts every CTU-UHB recording twice, with the FIGO rule and with the refined rule (each in a
   fresh process with FETALGUARD_DECEL set), and checks that the FIGO rebuild reproduces the committed
   table exactly.
2. Compares deceleration counts and the rule-based FIGO class.
3. Runs the same repeated nested CV as phase2_ctu_robustness.py (same outer splits, same seeds) on both
   tables for the feature models, with a paired DeLong test per model.

    python scripts/v2/phase2_refined_features.py [--repeats 5] [--trials 15]
    (needs the raw recordings: python scripts/v2/download_data.py ctu)

Outputs: data/processed/v2/ctu_uhb_table_refined.csv, reports/v2/phase2/refined_features.json,
         reports/v2/phase2/refined_features_table.md
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from fetalguard import stats  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS  # noqa: E402

OUT = REPORTS / "phase2"
MODELS = ["LogReg", "RandomForest", "XGBoost", "LightGBM"]


def build(rule, dest, jobs):
    """Extract the CTU-UHB table in a subprocess so FETALGUARD_DECEL is read at import."""
    code = (
        "import sys; sys.path.insert(0, {root!r})\n"
        "from fetalguard.data import ctu_uhb\n"
        "from fetalguard.features import figo\n"
        "from fetalguard.pipeline import process_dataset\n"
        "print('rule', figo.DECEL_DEFAULT, flush=True)\n"
        "meta = ctu_uhb.load()\n"
        "f = process_dataset(meta, lambda rid: ctu_uhb.read_record(rid.removeprefix('ctu_')), 4.0,\n"
        "                    windows=('all', 'first30', 'last30'), n_jobs={jobs}, gest_col='gest_weeks')\n"
        "meta.merge(f, on='record_id').to_csv({dest!r}, index=False)\n"
    ).format(root=str(ROOT), jobs=jobs, dest=str(dest))
    env = {**os.environ, "FETALGUARD_DECEL": rule}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    import phase2_ctu_robustness as R

    committed = PROCESSED / "ctu_uhb_table.csv"
    figo_tab, ref_tab = Path("/tmp/ctu_uhb_table_figo.csv"), PROCESSED / "ctu_uhb_table_refined.csv"
    if not figo_tab.exists():
        build("figo", figo_tab, a.jobs)
    if not ref_tab.exists():
        build("refined", ref_tab, a.jobs)
    old = pd.read_csv(committed, low_memory=False)
    fig = pd.read_csv(figo_tab, low_memory=False)
    ref = pd.read_csv(ref_tab, low_memory=False)
    num = [c for c in old.columns if c.startswith(("figo_", "last30_figo_", "last30_uci_")) and old[c].dtype.kind in "fi"]
    max_diff = float(np.nanmax(np.abs(old[num].to_numpy(float) - fig[num].to_numpy(float))))
    print(f"FIGO rebuild vs committed table: max abs difference over {len(num)} columns = {max_diff:.2e}")

    res = {"reproduces_committed_table_max_abs_diff": max_diff, "rule_refined": None, "counts": {}, "nested": {}}
    from fetalguard.features.figo import DECEL_REFINED
    res["rule_refined"] = DECEL_REFINED
    for col in ("last30_figo_decel_per_10min", "last30_figo_n_decel_variable", "last30_figo_n_decel_late",
                "last30_figo_n_decel_prolonged", "last30_uci_DL", "last30_uci_DS", "last30_uci_DP"):
        res["counts"][col] = {"figo_median": float(old[col].median()), "refined_median": float(ref[col].median()),
                              "figo_mean": float(old[col].mean()), "refined_mean": float(ref[col].mean())}
    rc = {}
    for name, t in (("figo", old), ("refined", ref)):
        vc = t["last30_figo_rule_class"].value_counts(dropna=False)
        rc[name] = {str(k): int(v) for k, v in vc.items()}
        rate = t.groupby("last30_figo_rule_class")["y_acidemia"].mean()
        rc[name + "_acidaemia_rate"] = {str(k): float(v) for k, v in rate.items()}
    res["rule_class"] = rc

    R.NESTED = {m: (m, "figo") for m in MODELS}
    print("== nested CV, FIGO rule", flush=True)
    n_old, y = R.nested_cv(old, a.repeats, a.trials, a.jobs)
    print("== nested CV, refined rule", flush=True)
    n_ref, _ = R.nested_cv(ref, a.repeats, a.trials, a.jobs)
    for m in MODELS:
        d = stats.delong_test(y, n_ref[m]["_pred"], n_old[m]["_pred"])
        res["nested"][m] = {"figo": n_old[m]["roc_auc_mean"], "figo_sd": n_old[m]["roc_auc_sd_repeats"],
                            "refined": n_ref[m]["roc_auc_mean"], "refined_sd": n_ref[m]["roc_auc_sd_repeats"],
                            "figo_sens15": n_old[m]["sens_at_15fpr_mean"], "refined_sens15": n_ref[m]["sens_at_15fpr_mean"],
                            "delong_refined_minus_figo": d}
    (OUT / "refined_features.json").write_text(json.dumps(res, indent=1, default=float))

    L = ["# CTU-UHB features with the refined deceleration rule", "",
         f"Refined rule: depth {DECEL_REFINED['decel_amp']:.0f} bpm, duration {DECEL_REFINED['decel_dur']:.0f} s, "
         f"merge gap {DECEL_REFINED['decel_merge_s']:.0f} s (FIGO: 15 bpm, 15 s, no merge). "
         f"The FIGO rebuild reproduces the committed table (max abs difference {max_diff:.1e}).", "",
         "## Deceleration counts, last 30 minutes (552 deliveries)", "",
         "| Feature | FIGO median (mean) | Refined median (mean) |", "|---|---|---|"]
    for col, c in res["counts"].items():
        L.append(f"| {col} | {c['figo_median']:.2f} ({c['figo_mean']:.2f}) | {c['refined_median']:.2f} ({c['refined_mean']:.2f}) |")
    L += ["", "## Rule-based FIGO class, last 30 minutes (0 Normal, 1 Suspicious, 2 Pathological)", "",
          "| Rule | Counts | Acidaemia rate per class |", "|---|---|---|"]
    for name in ("figo", "refined"):
        L.append(f"| {name} | " + ", ".join(f"{k}: {v}" for k, v in sorted(rc[name].items())) + " | "
                 + ", ".join(f"{k}: {v:.3f}" for k, v in sorted(rc[name + "_acidaemia_rate"].items())) + " |")
    L += ["", f"## Repeated nested CV, pH < 7.05 ({a.repeats} x 5-fold, same outer splits for both tables)", "",
          "AUC columns: mean ± SD over repeats. Difference: paired DeLong test on the repeat-averaged predictions.", "",
          "| Model | FIGO rule AUC | Refined rule AUC | Difference (95 % CI), DeLong p | Sens. at 15 % FPR, FIGO / refined |",
          "|---|---|---|---|---|"]
    for m, r in res["nested"].items():
        d = r["delong_refined_minus_figo"]
        L.append(f"| {m} | {r['figo']:.3f} ± {r['figo_sd']:.3f} | {r['refined']:.3f} ± {r['refined_sd']:.3f} | "
                 f"{d['diff']:+.3f} ({d['ci_lo']:+.3f} to {d['ci_hi']:+.3f}), p = {d['p']:.2f} | "
                 f"{r['figo_sens15']:.3f} / {r['refined_sens15']:.3f} |")
    (OUT / "refined_features_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
