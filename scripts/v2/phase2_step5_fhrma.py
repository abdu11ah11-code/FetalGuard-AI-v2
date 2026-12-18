"""Phase 2, step 5: validate the baseline / acceleration / deceleration detector against the FHRMA
expert consensus (66 public training records), next to three published methods whose analyses the
FHRMA authors ship (Ayres-de-Campos = SisPorto, Wrobel, Maeda), all scored with the same code.

Metrics follow the FHRMA toolbox (statscompare.m, Houze de l'Aulnoit et al. 2019):
  baseline   RMSD (bpm), % of time differing by > 15 bpm, MADI (morphological analysis discordance
             index: squared baseline difference normalised by each analysis' local FHR-baseline
             distance, 1-min windows; lower is better)
  events     an expert event and a method event match when they overlap by more than 5 s at both
             ends; unmatched method accelerations within 15 s of an expert "overshoot" are neutral.
             Sensitivity = matched expert events / expert events; PPV = matched method events /
             method events; F1 = 2 PPV Sens / (PPV + Sens), pooled over records.
Samples with no signal and periods the experts marked "not to analyse" are excluded.

    python scripts/v2/download_data.py fhrma   (or the curl loop in docs) then
    python scripts/v2/phase2_step5_fhrma.py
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard.data import fhrma  # noqa: E402
from fetalguard.features import figo  # noqa: E402
from fetalguard.paths import REPORTS  # noqa: E402
from fetalguard.signal.preprocess import preprocess  # noqa: E402

OUT = REPORTS / "phase2"
METHODS = {"WMFB (Boudet 2019, best published)": "WMFB_orig.mat", "Ayres-de-Campos (SisPorto)": "A_std.mat",
           "Wrobel": "W_std.mat", "Maeda": "MD_std.mat"}
warnings.filterwarnings("ignore")


def ours(fhr, toco):
    p = preprocess(fhr, toco)
    lb, base = figo.global_baseline(p.fhr)
    base = np.where(np.isnan(base), lb, base)
    ctx = figo.detect_contractions(p.uc)
    ev = figo.detect_events(p.fhr, base, contractions=ctx)
    to_min = lambda e: [e.start / 240, e.end / 240]  # noqa: E731
    acc = np.array([to_min(e) for e in ev if e.kind == "acceleration"]).reshape(-1, 2)
    dec = np.array([to_min(e) for e in ev if e.kind == "deceleration"]).reshape(-1, 2)
    return {"baseline": base, "accelerations": acc, "decelerations": dec}


def madi(fhr_u, l1, l2):
    k = np.ones(240) / 240
    d1 = np.sqrt(np.convolve((l1 - fhr_u) ** 2, k)[240:-239]) + 3
    d2 = np.sqrt(np.convolve((l2 - fhr_u) ** 2, k)[240:-239]) + 3
    d = (l1[120:-120] - l2[120:-120]) ** 2
    n = min(len(d), len(d1), len(d2))
    return float(np.mean(d[:n] / (d1[:n] * d2[:n] + d[:n])))


def in_regions(ev, regions):
    if len(regions) == 0 or len(ev) == 0:
        return np.zeros(len(ev), bool)
    return np.array([any(a <= s and e <= b for a, b in regions) for s, e in ev])


def match(expert, method, overshoots=np.zeros((0, 2))):
    def overl(a, b):
        return b[1] > a[0] + 5 / 60 and b[0] + 5 / 60 < a[1]
    m_exp = sum(any(overl(e, m) for m in method) for e in expert)
    m_meth, neutral = 0, 0
    for m in method:
        if any(overl(e, m) for e in expert):
            m_meth += 1
        elif len(overshoots) and any(abs(m[0] - o[0]) < 15 / 60 and abs(m[1] - o[1]) < 15 / 60 for o in overshoots):
            neutral += 1
    return {"n_expert": len(expert), "n_method": len(method) - neutral, "matched_expert": m_exp, "matched_method": m_meth}


def match_one_to_one(expert, method):
    """Strict matching: each expert and each method event is used at most once (greedy, largest overlap
    first), with the same > 5 s overlap rule. A long merged event can then no longer match several expert
    decelerations, which the FHRMA overlap rule allows."""
    pairs = []
    for i, e in enumerate(expert):
        for j, m in enumerate(method):
            if m[1] > e[0] + 5 / 60 and m[0] + 5 / 60 < e[1]:
                pairs.append((min(e[1], m[1]) - max(e[0], m[0]), i, j))
    used_e, used_m = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_e and j not in used_m:
            used_e.add(i)
            used_m.add(j)
    return {"n_expert": len(expert), "n_method": len(method), "matched_expert": len(used_e), "matched_method": len(used_m)}


def evaluate(ann, ana, fhr):
    n = min(len(fhr), len(ann["baseline"]), len(ana["baseline"]))
    valid = fhr[:n] > 0
    nta = ann["not_to_analyse"]
    for a, b in nta:
        valid[int(round(a * 240)):int(round(b * 240))] = False
    l1, l2 = ann["baseline"][:n][valid], ana["baseline"][:n][valid]
    fu = fhr[:n][valid]
    res = {"rmsd": float(np.sqrt(np.mean((l1 - l2) ** 2))), "over15_pct": float(np.mean(np.abs(l1 - l2) > 15) * 100),
           "madi": madi(fu, l1, l2) if len(fu) > 600 else np.nan}
    for kind, ov in (("accelerations", ann["overshoots"]), ("decelerations", np.zeros((0, 2)))):
        e, m = ann[kind], ana[kind]
        e, m = e[~in_regions(e, nta)], m[~in_regions(m, nta)]
        res[kind] = match(e, m, ov)
        res[kind + "_strict"] = match_one_to_one(e, m)
    return res


def pooled(rows, kind):
    s = {k: sum(r[kind][k] for r in rows) for k in ("n_expert", "n_method", "matched_expert", "matched_method")}
    sens = s["matched_expert"] / max(s["n_expert"], 1)
    ppv = s["matched_method"] / max(s["n_method"], 1)
    return {**s, "sensitivity": sens, "ppv": ppv, "f1": 2 * sens * ppv / max(sens + ppv, 1e-12)}


def main():
    anns = fhrma.load_annotations()
    others = {name: fhrma.load_method(fhrma.FHRMA_DIR / "analyses" / f) for name, f in METHODS.items()}
    per = {name: [] for name in ["FetalGuard (ours)"] + list(METHODS)}
    example = None
    for ann in anns:
        fhr, toco = fhrma.record_fhr(ann)
        o = ours(fhr, toco)
        per["FetalGuard (ours)"].append(evaluate(ann, o, fhr))
        for name, mm in others.items():
            if ann["filename"] in mm:
                per[name].append(evaluate(ann, mm[ann["filename"]], fhr))
        if ann["filename"] == "train05.fhr":
            example = (fhr, ann, o, others["Ayres-de-Campos (SisPorto)"].get(ann["filename"]))
    summary = {}
    for name, rows in per.items():
        summary[name] = {"records": len(rows),
                         "baseline_rmsd_median": float(np.median([r["rmsd"] for r in rows])),
                         "baseline_over15_pct_median": float(np.median([r["over15_pct"] for r in rows])),
                         "madi_median_pct": float(np.nanmedian([r["madi"] for r in rows]) * 100),
                         "accelerations": pooled(rows, "accelerations"), "decelerations": pooled(rows, "decelerations"),
                         "accelerations_strict": pooled(rows, "accelerations_strict"),
                         "decelerations_strict": pooled(rows, "decelerations_strict")}
    (OUT / "step5_fhrma.json").write_text(json.dumps(summary, indent=1))
    md = ["# Phase 2 step 5: detector vs FHRMA expert consensus (66 training records)", "",
          "Same evaluation code for every method. Baseline: per-record median of RMSD, % time > 15 bpm apart and MADI "
          "(lower is better). Events: pooled over records; match = overlap > 5 s at both ends (FHRMA rule).", "",
          "| Method | Baseline RMSD (bpm) | Time > 15 bpm off (%) | MADI (%) | Accel. sens. | Accel. PPV | Accel. F1 | Decel. sens. | Decel. PPV | Decel. F1 | Found decel. | Accel. F1 strict | Decel. F1 strict |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        a, d = s["accelerations"], s["decelerations"]
        md.append(f"| {name} | {s['baseline_rmsd_median']:.2f} | {s['baseline_over15_pct_median']:.2f} | {s['madi_median_pct']:.2f} | "
                  f"{a['sensitivity']:.3f} | {a['ppv']:.3f} | {a['f1']:.3f} | {d['sensitivity']:.3f} | {d['ppv']:.3f} | {d['f1']:.3f} | "
                  f"{s['decelerations_strict']['n_method']} | {s['accelerations_strict']['f1']:.3f} | {s['decelerations_strict']['f1']:.3f} |")
    md += ["", "Strict = one-to-one matching (each expert and each detected event used at most once); the FHRMA overlap "
               "rule lets one long detected event match several expert events.",
           "", f"Expert events: {summary['FetalGuard (ours)']['accelerations']['n_expert']} accelerations, "
               f"{summary['FetalGuard (ours)']['decelerations']['n_expert']} decelerations."]
    (OUT / "step5_table.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    if example:
        fhr, ann, o, a = example
        t = np.arange(len(fhr)) / 240
        fig, ax = plt.subplots(figsize=(12, 3.6))
        f = fhr.astype(float).copy()
        f[f == 0] = np.nan
        ax.plot(t, f, color="#888", lw=0.6, label="FHR")
        n = len(ann["baseline"])
        ax.plot(np.arange(n) / 240, ann["baseline"], "k", lw=1.5, label="expert baseline")
        ax.plot(np.arange(len(o["baseline"])) / 240, o["baseline"], color="#C0392B", lw=1.2, label="FetalGuard baseline")
        for s, e in ann["decelerations"]:
            ax.axvspan(s, e, ymin=0, ymax=0.05, color="k")
        for s, e in o["decelerations"]:
            ax.axvspan(s, e, ymin=0.05, ymax=0.10, color="#C0392B")
        for s, e in ann["accelerations"]:
            ax.axvspan(s, e, ymin=0.95, ymax=1.0, color="k")
        for s, e in o["accelerations"]:
            ax.axvspan(s, e, ymin=0.90, ymax=0.95, color="#C0392B")
        ax.set_ylim(50, 210)
        ax.set_xlabel("minutes")
        ax.set_ylabel("bpm")
        ax.set_title("FHRMA train05: expert (black) vs FetalGuard (red); bars = decelerations (bottom) and accelerations (top)")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "step5_fhrma_example.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
