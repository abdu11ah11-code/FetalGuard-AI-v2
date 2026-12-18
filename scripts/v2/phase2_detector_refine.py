"""Deceleration over-detection: cross-validated refinement against the FHRMA expert consensus.

Step 5 found 1,378 decelerations where the experts marked 907 (PPV 0.615). This script tries three
changes to the deceleration rule, on a small pre-declared grid:
  minimum depth (bpm)                15, 20
  minimum duration (s)               15, 20, 30
  merge runs split by a recovery     0, 15, 30, 60, 120 s
Because choosing the grid point on all 66 records would make the result in-sample, the choice is made
by 5-fold cross-validation over records, repeated 10 times: the grid point with the best pooled
deceleration F1 on the 4 training folds is scored on the held-out fold. The reported held-out numbers
therefore never come from a record used for the choice. The final setting (``DECEL_REFINED``) is the
grid point chosen on all 66 records, and the CV numbers are the honest estimate of how it generalises.

    python scripts/v2/phase2_detector_refine.py        (FHRMA data: scripts/v2/download_data.py fhrma)

Outputs: reports/v2/phase2/detector_refine.json, detector_refine_table.md
"""
from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from fetalguard.data import fhrma  # noqa: E402
from fetalguard.features import figo  # noqa: E402
from fetalguard.paths import REPORTS  # noqa: E402
from fetalguard.signal.preprocess import preprocess  # noqa: E402
from phase2_step5_fhrma import in_regions, match, match_one_to_one  # noqa: E402

OUT = REPORTS / "phase2"
GRID = list(itertools.product([15.0, 20.0], [15.0, 20.0, 30.0], [0.0, 15.0, 30.0, 60.0, 120.0]))
DEFAULT = (15.0, 15.0, 0.0)
warnings.filterwarnings("ignore")


def prepare():
    recs = []
    for ann in fhrma.load_annotations():
        fhr, toco = fhrma.record_fhr(ann)
        p = preprocess(fhr, toco)
        lb, base = figo.global_baseline(p.fhr)
        base = np.where(np.isnan(base), lb, base)
        recs.append({"ann": ann, "fhr": p.fhr, "base": base, "ctx": figo.detect_contractions(p.uc)})
    return recs


def counts(rec, setting, strict=True):
    amp, dur, merge = setting
    ev = figo.detect_events(rec["fhr"], rec["base"], contractions=rec["ctx"],
                            decel_amp=amp, decel_dur=dur, decel_merge_s=merge)
    dec = np.array([[e.start / 240, e.end / 240] for e in ev if e.kind == "deceleration"]).reshape(-1, 2)
    ann = rec["ann"]
    nta = ann["not_to_analyse"]
    e = ann["decelerations"]
    e, dec = e[~in_regions(e, nta)], dec[~in_regions(dec, nta)]
    return match_one_to_one(e, dec) if strict else match(e, dec)


def score(rows):
    s = {k: sum(r[k] for r in rows) for k in ("n_expert", "n_method", "matched_expert", "matched_method")}
    sens = s["matched_expert"] / max(s["n_expert"], 1)
    ppv = s["matched_method"] / max(s["n_method"], 1)
    return {**s, "sensitivity": sens, "ppv": ppv, "f1": 2 * sens * ppv / max(sens + ppv, 1e-12)}


def main():
    recs = prepare()
    table = {g: [counts(r, g) for r in recs] for g in GRID}  # strict one-to-one matching, used for the choice
    loose = {g: score([counts(r, g, strict=False) for r in recs]) for g in GRID}  # FHRMA overlap rule (step 5)
    full = {g: score(rows) for g, rows in table.items()}
    n = len(recs)
    cv_runs, chosen = [], []
    for rep in range(10):
        held_new, held_def = [], []
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(np.arange(n)):
            best = max(GRID, key=lambda g: score([table[g][i] for i in tr])["f1"])
            chosen.append(best)
            held_new += [table[best][i] for i in te]
            held_def += [table[DEFAULT][i] for i in te]
        cv_runs.append({"refined": score(held_new), "default": score(held_def)})
    final = max(GRID, key=lambda g: full[g]["f1"])
    agg = {k: {m: float(np.mean([r[k][m] for r in cv_runs])) for m in ("sensitivity", "ppv", "f1", "n_method")}
           for k in ("refined", "default")}
    agg["refined"]["f1_sd"] = float(np.std([r["refined"]["f1"] for r in cv_runs], ddof=1))
    from collections import Counter
    pick_counts = Counter(chosen)
    res = {"grid": [list(g) for g in GRID], "full_data": {str(g): v for g, v in full.items()},
           "full_data_fhrma_rule": {str(g): v for g, v in loose.items()},
           "cv_heldout_mean": agg, "chosen_in_cv": {str(k): v for k, v in pick_counts.items()},
           "final_setting": {"decel_amp": final[0], "decel_dur": final[1], "decel_merge_s": final[2]},
           "n_expert": full[DEFAULT]["n_expert"]}
    (OUT / "detector_refine.json").write_text(json.dumps(res, indent=1))

    d, r = agg["default"], agg["refined"]
    L = ["# Deceleration detector: cross-validated refinement against FHRMA (66 records)", "",
         "Choice of depth / duration / merge-gap by 5-fold CV over records, repeated 10 times; numbers are pooled",
         "over held-out folds only, then averaged over the 10 repeats. Matching is strict one-to-one (each expert and each",
         "detected event used once); step 5 used the FHRMA overlap rule, under which one long merged event can match",
         "several expert decelerations, so merging would be rewarded unfairly.", "",
         "| Rule | Decel. found (held-out) | Sensitivity | PPV | F1 |", "|---|---|---|---|---|",
         f"| FIGO default (15 bpm, 15 s, no merge) | {d['n_method']:.0f} | {d['sensitivity']:.3f} | {d['ppv']:.3f} | {d['f1']:.3f} |",
         f"| CV-chosen refinement | {r['n_method']:.0f} | {r['sensitivity']:.3f} | {r['ppv']:.3f} | {r['f1']:.3f} (SD {r['f1_sd']:.3f}) |",
         "", f"Expert decelerations: {res['n_expert']}. Setting chosen on all 66 records: depth {final[0]:.0f} bpm, "
         f"duration {final[1]:.0f} s, merge gap {final[2]:.0f} s (in-sample F1 {full[final]['f1']:.3f}, "
         f"{full[final]['n_method']} found).",
         "Grid points chosen across the 50 CV training sets: "
         + ", ".join(f"{k[0]:.0f}/{k[1]:.0f}/{k[2]:.0f}: {v}" for k, v in pick_counts.most_common()) + ".",
         "", "## All grid points on the 66 records (in-sample, for reference)", "",
         "| Depth (bpm) | Duration (s) | Merge gap (s) | Found | Sensitivity | PPV | F1 | F1, FHRMA overlap rule |", "|---|---|---|---|---|---|---|---|"]
    for g in GRID:
        s = full[g]
        L.append(f"| {g[0]:.0f} | {g[1]:.0f} | {g[2]:.0f} | {s['n_method']} | {s['sensitivity']:.3f} | {s['ppv']:.3f} | {s['f1']:.3f} | {loose[g]['f1']:.3f} |")
    (OUT / "detector_refine_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
