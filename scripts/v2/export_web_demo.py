"""Export the data the web demo (web/) needs into web/public/data/.

    python scripts/v2/export_web_demo.py

- uci_model.json: the Phase 2 UCI LightGBM (best params from step 1, refit on development data), as plain
  trees so the browser can score new values without a server.
- uci_records.json: the 425 held-out UCI records with their measurements, expert label, model
  probabilities and per-feature contributions (TreeSHAP, LightGBM pred_contrib).
- ctu_records.json: the 552 CTU-UHB deliveries with outcome, key FIGO features and recalibrated scores
  of the final models (pooled: development out-of-fold + test).
- results.json: headline tables for UCI, JNU-CTG and CTU-UHB from reports/v2/phase2/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard.models import classical as C  # noqa: E402

OUT = ROOT / "web" / "public" / "data"
PRED = ROOT / "data" / "processed" / "v2" / "preds"
REP = ROOT / "reports" / "v2" / "phase2"


def r(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def export_uci():
    step1 = json.loads((REP / "step1_results.json").read_text())["uci"]
    params = step1["models"]["LightGBM"]["best_params"]
    X, y, groups, sp = C.load_task("uci")
    dev, test = (sp.split == "dev").to_numpy(), (sp.split == "test").to_numpy()
    model = C.fit(C.build("LightGBM", params, 3), "LightGBM", X[dev].to_numpy(), y[dev])
    booster = model.booster_
    Xt = X[test].to_numpy()
    proba = model.predict_proba(Xt)
    saved = pd.read_csv(PRED / "uci_LightGBM_test.csv")
    diff = np.abs(proba - saved[["p0", "p1", "p2"]].to_numpy()).max()
    print(f"UCI LightGBM refit vs saved Phase 2 test predictions: max |diff| = {diff:.2e}")

    dump = booster.dump_model()

    def node(n):
        if "leaf_value" in n:
            return float(f"{n['leaf_value']:.9g}")
        assert n["decision_type"] == "<=", n["decision_type"]
        return [n["split_feature"], float(n["threshold"]), int(bool(n.get("default_left", True))),
                node(n["left_child"]), node(n["right_child"])]

    trees = [node(t["tree_structure"]) for t in dump["tree_info"]]
    model_json = {"features": list(X.columns), "classes": ["Normal", "Suspect", "Pathological"],
                  "num_class": dump["num_class"], "trees": trees,
                  "note": "LightGBM multiclass, tree i adds to class i % 3, softmax of raw scores"}
    (OUT / "uci_model.json").write_text(json.dumps(model_json, separators=(",", ":"), allow_nan=False))

    contrib = booster.predict(Xt, pred_contrib=True).reshape(len(Xt), 3, X.shape[1] + 1)
    ids = sp.record_id[test].to_numpy()
    recs = []
    for i in range(len(Xt)):
        recs.append({"id": ids[i], "y": int(y[test][i]), "x": [float(f"{v:.6g}") for v in Xt[i]],
                     "p": [r(v) for v in proba[i]],
                     "shap": [[r(v, 4) for v in contrib[i, c]] for c in range(3)]})
    # feature ranges on development data, for input checks and the reference band (Normal-class IQR)
    Xd, yd = X[dev], y[dev]
    ranges = {f: {"min": r(Xd[f].min(), 3), "max": r(Xd[f].max(), 3),
                  "q1": r(Xd[f][yd == 0].quantile(0.25), 3), "q3": r(Xd[f][yd == 0].quantile(0.75), 3),
                  "median": r(Xd[f][yd == 0].median(), 3)} for f in X.columns}
    (OUT / "uci_records.json").write_text(json.dumps({"features": list(X.columns), "ranges": ranges,
                                                      "records": recs}, separators=(",", ":"), allow_nan=False))
    return proba, Xt


CTU_SHOW = {
    "last30_figo_baseline_bpm": "Baseline heart rate (bpm)",
    "last30_figo_stv_ms": "Short-term variability (ms)",
    "last30_figo_var_amp_median_bpm": "Variability amplitude (bpm)",
    "last30_figo_accel_per_10min": "Accelerations per 10 min",
    "last30_figo_decel_per_10min": "Decelerations per 10 min",
    "last30_figo_n_decel_late": "Late decelerations",
    "last30_figo_n_decel_prolonged": "Prolonged decelerations",
    "last30_figo_max_decel_depth_bpm": "Deepest deceleration (bpm)",
    "last30_figo_contractions_per_10min": "Contractions per 10 min",
}
CTU_MODELS = ["ssl-linear-probe", "Transformer", "XGBoost"]


def export_ctu():
    df = pd.read_csv(ROOT / "data" / "processed" / "v2" / "ctu_uhb_table.csv", low_memory=False)
    sp = pd.read_csv(ROOT / "data" / "splits" / "ctu_uhb.csv")[["record_id", "split"]]
    df = df.merge(sp, on="record_id")
    scores = {}
    for m in CTU_MODELS:
        p = pd.concat([pd.read_csv(PRED / f"ctu_{m}_oof_platt.csv"), pd.read_csv(PRED / f"ctu_{m}_test_platt.csv")])
        scores[m] = p.set_index("record_id")["p1"]
    # ensemble as in step 6: mean rank over the pooled set, shown as a 0-100 percentile
    ranks = pd.DataFrame({m: scores[m].rank(pct=True) for m in CTU_MODELS})
    ens = ranks.mean(axis=1).rank(pct=True)
    recs = []
    for _, row in df.iterrows():
        rid = row.record_id
        if rid not in ens.index:
            continue
        recs.append({"id": rid, "split": row.split, "ph": r(row.ph, 2), "y": int(row.y_acidemia),
                     "apgar5": r(row.apgar5, 0), "weeks": r(row.gest_weeks, 0), "type": None if pd.isna(row.rec_type_name) else row.rec_type_name,
                     "quality": None if pd.isna(row.q_quality_grade) else row.q_quality_grade, "figo": None if pd.isna(row.last30_figo_rule_class) else ["Normal", "Suspicious", "Pathological"][int(row.last30_figo_rule_class)],
                     "reasons": None if pd.isna(row.last30_figo_rule_reasons) else str(row.last30_figo_rule_reasons),
                     "f": {k: r(row[k], 2) for k in CTU_SHOW},
                     "p": {m: r(scores[m][rid], 4) for m in CTU_MODELS}, "rank": r(ens[rid], 4)})
    (OUT / "ctu_records.json").write_text(json.dumps({"features": CTU_SHOW, "models": CTU_MODELS,
                                                      "records": recs}, separators=(",", ":"), allow_nan=False))
    print(f"CTU-UHB: {len(recs)} deliveries, {sum(x['y'] for x in recs)} acidaemic")


def export_results():
    s6 = json.loads((REP / "step6_results.json").read_text())
    (OUT / "results_raw.json").write_text(json.dumps(s6, separators=(",", ":"), allow_nan=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    export_uci()
    export_ctu()
    export_results()


if __name__ == "__main__":
    main()
