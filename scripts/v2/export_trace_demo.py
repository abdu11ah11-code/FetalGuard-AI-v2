"""Export what the "Read a trace" page of the web demo needs (after phase3_shortcut.py).

    python scripts/v2/export_trace_demo.py

- web/public/data/trace_model.json: LightGBM on the 38 trace features of the 30 min before monitoring stopped,
  Phase 2 hyper-parameters, refit on all 552 CTU-UHB recordings, with the cross-validated score distribution
  used to turn a score into a rank.
- web/public/data/traces.json and web/public/traces/*.dat: example recordings (original PhysioNet files,
  ODC-By 1.0) with their outcome, their score from models that never saw them, and the occlusion map.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard.data import ctu_uhb  # noqa: E402
from fetalguard.models import classical as C  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS  # noqa: E402

WEB = ROOT / "web" / "public"
P3 = PROCESSED / "phase3"


def main():
    cols = [c.removeprefix("last30_") for c in C.feature_columns("ctu")]
    clin = pd.read_csv(PROCESSED / "ctu_uhb_table.csv", low_memory=False)
    d = (clin[["record_id", "y_acidemia", "ph", "apgar5", "gest_weeks", "delivery_type"]]
         .merge(pd.read_csv(P3 / "ctu_monitored_end_table.csv"), on="record_id")
         .merge(pd.read_csv(P3 / "shortcut_preds.csv")[["record_id", "LightGBM | monitored end"]].rename(columns={"LightGBM | monitored end": "score"}), on="record_id"))
    y = d.y_acidemia.astype(int).to_numpy()
    X = d[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    params = json.loads((REPORTS / "phase2" / "step1_results.json").read_text())["ctu"]["models"]["LightGBM"]["best_params"]
    dump = C.fit(C.build("LightGBM", params, 2), "LightGBM", X, y).booster_.dump_model()

    def node(n):
        if "leaf_value" in n:
            return float(f"{n['leaf_value']:.9g}")
        assert n["decision_type"] == "<="
        return [n["split_feature"], float(n["threshold"]), int(bool(n.get("default_left", True))), node(n["left_child"]), node(n["right_child"])]

    d["rank"] = d.score.rank(pct=True)
    fifth = np.minimum((d["rank"].to_numpy() * 5 - 1e-9).astype(int), 4)
    m = json.loads((REPORTS / "phase3" / "shortcut.json").read_text())["retrained"]["LightGBM | monitored end"]
    model = {"features": cols, "trees": [node(t["tree_structure"]) for t in dump["tree_info"]],
             "reference_scores": [round(float(v), 6) for v in np.quantile(d.score, np.linspace(0, 1, 101))],
             "acidaemia_by_fifth": [[int(y[fifth == k].sum()), int((fifth == k).sum())] for k in range(5)],
             "auc": m["auc"], "same_route_auc": m["same_route_auc"]}
    (WEB / "data" / "trace_model.json").write_text(json.dumps(model, separators=(",", ":"), allow_nan=False))
    print("acidaemia by fifth of the score:", model["acidaemia_by_fifth"])

    # Examples: hits and misses of both kinds, picked by rule. Scores spread over the range within each group.
    usable = d[d.q_quality >= 0.6]
    pick = []
    for outcome, route, k in ((1, 1, 4), (1, 2, 2), (0, 1, 5), (0, 2, 2)):
        g = usable[(usable.y_acidemia == outcome) & (usable.delivery_type == route)].sort_values("score", ascending=False)
        pick += [g.iloc[int(i)] for i in np.linspace(0, len(g) - 1, k)]
    pick.append(d.sort_values("q_quality").iloc[0])  # one the page must refuse to score
    occ = np.load(P3 / "occlusion.npz")
    occ = dict(zip(occ["record_id"], occ["delta"]))
    (WEB / "traces").mkdir(exist_ok=True)
    for f in (WEB / "traces").glob("*.dat"):
        f.unlink()
    out = []
    for r in pick:
        rid = r.record_id.removeprefix("ctu_")
        shutil.copy(ctu_uhb.data_dir() / f"{rid}.dat", WEB / "traces" / f"{rid}.dat")
        out.append({"id": rid, "y": int(r.y_acidemia), "ph": float(r.ph), "apgar5": int(r.apgar5), "weeks": int(r.gest_weeks),
                    "route": "Caesarean" if r.delivery_type == 2 else "vaginal birth", "rank": round(float(r["rank"]), 4),
                    "focus": [round(float(v), 4) for v in occ[r.record_id]]})
    out.sort(key=lambda e: e["id"])
    (WEB / "data" / "traces.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(len(out), "example recordings:", ", ".join(f"{e['id']} ({'acidaemia' if e['y'] else 'healthy'}, rank {e['rank']:.2f})" for e in out))


if __name__ == "__main__":
    main()
