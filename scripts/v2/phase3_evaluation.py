"""Phase 3: does the evidence hold up? Uses saved Phase 2 predictions and feature tables only (~1 min, CPU).

    python scripts/v2/phase3_evaluation.py

A. Selection audit of the CTU-UHB top-3 ensemble. Phase 2 chose its three members on development data that
   is also part of the 552-delivery pooled estimate. Here the members are re-chosen for every held-out part
   (5 development folds + test) from the other development folds only. All comparisons with XGBoost get
   Holm-adjusted p-values.
B. Comparison with the FIGO guideline rules and single measurements at matched operating points.
C. Conformal prediction: per-class coverage and how often each final model gives a single answer.
D. Subgroups of CTU-UHB and other outcome definitions.
E. Cross-dataset test: a model of the expert label (UCI) applied unchanged to birth outcomes (CTU-UHB).

Outputs reports/v2/phase3/evaluation.json, evaluation.md, ensemble_audit.png, conformal.png, subgroups.png.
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
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

import phase2_step6_ensemble as S6  # noqa: E402
from fetalguard import conformal, metrics, stats  # noqa: E402
from fetalguard.models import classical as C  # noqa: E402
from fetalguard.paths import PROCESSED, REPORTS  # noqa: E402

OUT = REPORTS / "phase3"
warnings.filterwarnings("ignore")
rank01 = lambda s: rankdata(s) / len(s)  # noqa: E731


# --------------------------------------------------------------------------- shared CTU-UHB frame
def ctu_frame():
    base_o, base_t, oofs, tests = S6.assemble("ctu")
    names = S6.SINGLE["ctu"]
    base = pd.concat([base_o.assign(part=base_o.fold.astype(int)), base_t.assign(part=5)], ignore_index=True)
    # raw Platt scores for single models; within-set ranks (as in step 6) for averaging
    P = {n: np.r_[oofs[n][:, 1], tests[n][:, 1]] for n in names}
    R = {n: np.r_[rank01(oofs[n][:, 1]), rank01(tests[n][:, 1])] for n in names}
    return base, P, R, names


def selection_audit(base, P, R, names):
    y, part = base.y.to_numpy(), base.part.to_numpy()
    dev = part < 5
    top_all = sorted(names, key=lambda n: roc_auc_score(y[dev], P[n][dev]), reverse=True)[:3]
    fixed = np.mean([R[n] for n in top_all], axis=0)
    honest, chosen, single, single_chosen = np.zeros(len(y)), {}, np.zeros(len(y)), {}
    for k in range(6):
        sel = dev & (part != k)
        order = sorted(names, key=lambda n: roc_auc_score(y[sel], P[n][sel]), reverse=True)
        chosen[k], single_chosen[k] = order[:3], order[0]
        honest[part == k] = np.mean([R[n] for n in order[:3]], axis=0)[part == k]
        single[part == k] = R[order[0]][part == k]
    everyone = np.mean([R[n] for n in names], axis=0)
    cand = {f"Top-3 average, members fixed on all development data ({', '.join(top_all)})": fixed,
            "Top-3 average, members re-chosen without the scored part": honest,
            "Best single model, re-chosen without the scored part": single,
            "Average of all 11 models (no selection)": everyone}
    res = {"auc": {n: stats.delong_ci(y, s) for n, s in cand.items()},
           "vs_xgboost": {n: stats.delong_test(y, s, P["XGBoost"]) for n, s in cand.items()},
           "members_per_part": {("test" if k == 5 else f"fold {k}"): v for k, v in chosen.items()},
           "single_per_part": {("test" if k == 5 else f"fold {k}"): v for k, v in single_chosen.items()}}
    # Phase 2 compared 12 models with XGBoost; adjust that family.
    s6 = json.loads((REPORTS / "phase2" / "step6_results.json").read_text())["ctu"]["models"]
    fam = [(n, m["delong_vs_xgboost"]["diff"], m["delong_vs_xgboost"]["p"]) for n, m in s6.items() if "delong_vs_xgboost" in m]
    adj = stats.holm([p for _, _, p in fam])
    res["phase2_family_holm"] = {n: {"diff": d, "p": p, "p_holm": float(a)} for (n, d, p), a in zip(fam, adj)}
    return res, honest, fixed


# --------------------------------------------------------------------------- guideline and single measurements
def guideline(base, tab, score):
    df = base[["record_id"]].merge(tab, on="record_id")
    y = base.y.to_numpy()
    cls = df.last30_figo_rule_class.to_numpy()
    known = ~np.isnan(cls)
    out = {"n_without_class": int((~known).sum()), "acidaemic_without_class": int(y[~known].sum()), "rows": []}
    yk, sk = y[known], score[known]
    out["model_auc_same_cases"] = stats.delong_ci(yk, sk)
    out["figo_auc"] = stats.delong_ci(yk, cls[known])
    out["model_vs_figo"] = stats.delong_test(yk, sk, cls[known])
    for lab, flag in (("FIGO rules: Suspicious or worse", cls[known] >= 1), ("FIGO rules: Pathological", cls[known] >= 2)):
        n_flag = int(flag.sum())
        # the model raising exactly as many alarms (ties broken by order, scores are effectively unique)
        m = np.zeros(len(yk), bool)
        m[np.argsort(-sk, kind="stable")[:n_flag]] = True
        for name, f in ((lab, flag), (f"Model, same number of alarms ({n_flag})", m)):
            tp, fp = int((f & (yk == 1)).sum()), int((f & (yk == 0)).sum())
            out["rows"].append({"rule": name, "alarms": n_flag, "caught": tp, "positives": int(yk.sum()),
                                "sensitivity": tp / yk.sum(), "sens_ci": stats.wilson(tp, int(yk.sum())),
                                "specificity": 1 - fp / (yk == 0).sum(), "ppv": tp / max(n_flag, 1)})
    singles = {"Deceleration area": ("last30_figo_decel_area_bpm_min", 1), "Decelerations per 10 min": ("last30_figo_decel_per_10min", 1),
               "Deepest deceleration": ("last30_figo_max_decel_depth_bpm", 1), "Short-term variability (low = risk)": ("last30_figo_stv_ms", -1),
               "Baseline heart rate": ("last30_figo_baseline_bpm", 1)}
    out["single_measurements"] = {}
    for n, (c, sg) in singles.items():
        v = pd.to_numeric(df[c], errors="coerce").to_numpy() * sg
        k = ~np.isnan(v)
        out["single_measurements"][n] = {"n": int(k.sum()), "auc": stats.delong_ci(y[k], v[k])}
    pts = []
    for fpr in (0.10, 0.15, 0.20, 0.30, 0.40):
        thr = np.quantile(score[y == 0], 1 - fpr)
        tp = int((score[y == 1] > thr).sum())
        pts.append({"fpr": fpr, "caught": tp, "of": int(y.sum()), "ci": stats.wilson(tp, int(y.sum())), "ppv": tp / max(int((score > thr).sum()), 1)})
    out["operating_points"] = pts
    return out


# --------------------------------------------------------------------------- conformal
def conformal_all():
    out = {}
    for task, name in (("uci", "LightGBM"), ("jnu", "CNN1D"), ("ctu", "ssl-linear-probe")):
        o, t, pc = S6.load(task, name)
        po, pt, yo, yt = o[pc].to_numpy(), t[pc].to_numpy(), o.y.to_numpy(), t.y.to_numpy()
        res = {"model": name, "classes": C.TASKS[task]["classes"], "alpha": {}}
        for a in (0.05, 0.10, 0.20):
            r = {"test": conformal.summarise(conformal.predict_sets(pt, conformal.fit(po, yo, a)), yt)}
            if task == "ctu":  # 8 test positives: also rotate over the 6 parts of all 552
                sp = pd.read_csv(ROOT / "data" / "splits" / "ctu_uhb.csv")[["record_id", "fold"]]
                part = pd.concat([o, t]).merge(sp, on="record_id").fold.to_numpy()
                pa, ya = np.vstack([po, pt]), np.r_[yo, yt]
                sets = np.zeros(pa.shape, bool)
                for k in np.unique(part):
                    sets[part == k] = conformal.predict_sets(pa[part == k], conformal.fit(pa[part != k], ya[part != k], a))
                r["rotated_552"] = conformal.summarise(sets, ya)
            res["alpha"][str(a)] = r
        out[task] = res
    return out


# --------------------------------------------------------------------------- subgroups and other outcomes
def subgroups(base, tab, score):
    df = base[["record_id", "y"]].merge(tab, on="record_id")
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    groups = {
        "All deliveries": np.ones(len(df), bool),
        "Before 40 weeks": num("gest_weeks") < 40, "40 weeks or later": num("gest_weeks") >= 40,
        "First birth": num("parity") == 0, "Later birth": num("parity") >= 1,
        "Vaginal delivery": num("delivery_type") == 1, "Caesarean": num("delivery_type") == 2,
        "Ultrasound only": df.rec_type_name == "ultrasound", "Scalp electrode (any)": df.rec_type_name.astype(str).str.contains("FECG"),
        "Good signal": df.q_quality_grade == "good", "Acceptable signal": df.q_quality_grade == "acceptable",
        "Poor signal": df.q_quality_grade == "poor",
    }
    out = {}
    for n, m in groups.items():
        m = np.asarray(m, bool)
        yy, s = df.y.to_numpy()[m], score[m]
        r = {"n": int(m.sum()), "positives": int(yy.sum())}
        if yy.sum() >= 5:
            r["auc"] = stats.delong_ci(yy, s)
        out[n] = r
    outcomes = {"pH < 7.05 (training target)": df.y == 1, "pH < 7.10": num("ph") < 7.10, "pH < 7.15": num("ph") < 7.15,
                "Metabolic acidosis (pH < 7.05 and BDecf >= 12)": (num("ph") < 7.05) & (num("bdecf") >= 12),
                "Apgar at 5 min < 7": num("apgar5") < 7}
    oc = {}
    for n, t in outcomes.items():
        t = np.asarray(t, int)
        oc[n] = {"positives": int(t.sum()), "auc": stats.delong_ci(t, score)}
    return out, oc


# --------------------------------------------------------------------------- cross-dataset
def cross_dataset():
    """Train on UCI expert classes with the 16 columns that exist in both datasets; score CTU-UHB unchanged."""
    Xu, yu, gu, _ = C.load_task("uci")
    cols = C.REPRODUCIBLE_UCI
    params = json.loads((REPORTS / "phase2" / "step1_results.json").read_text())["uci"]["models"]["LightGBM"]["best_params"]
    m = C.fit(C.build("LightGBM", params, 3), "LightGBM", Xu[cols].to_numpy(), yu)
    df = pd.read_csv(PROCESSED / "ctu_uhb_table.csv", low_memory=False)
    y = df.y_acidemia.astype(int).to_numpy()
    out = {"columns": cols}
    for w, lab in (("last30_", "last 30 min"), ("first30_", "first 30 min")):
        c = [f"{w}uci_{k}" for k in cols]
        if not set(c) <= set(df.columns):
            continue
        X = df[c].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        ok = ~np.isnan(X).all(axis=1)
        p = m.predict_proba(X[ok])
        pred = p.argmax(1)
        out[lab] = {"n": int(ok.sum()), "positives": int(y[ok].sum()), "auc_p_not_normal": stats.delong_ci(y[ok], 1 - p[:, 0]),
                    "auc_p_pathological": stats.delong_ci(y[ok], p[:, 2]),
                    "predicted_share": [float((pred == k).mean()) for k in range(3)],
                    "acidaemia_rate_by_class": [float(y[ok][pred == k].mean()) if (pred == k).any() else None for k in range(3)],
                    "n_by_class": [int((pred == k).sum()) for k in range(3)]}
    # the same 16 columns inside UCI, grouped CV, so the drop is not caused by dropping columns
    sp = C.load_task("uci")[3]
    dev = (sp.split == "dev").to_numpy()
    mi = C.fit(C.build("LightGBM", params, 3), "LightGBM", Xu[cols].to_numpy()[dev], yu[dev])
    pi = mi.predict_proba(Xu[cols].to_numpy()[~dev])
    out["uci_test_same_columns"] = metrics.multiclass_metrics(yu[~dev], pi)
    return out


# --------------------------------------------------------------------------- output
f3 = lambda c: f"{c[0]:.3f} ({c[1]:.2f}-{c[2]:.2f})"  # noqa: E731
pp = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"  # noqa: E731


def write(r):
    a, g, cf = r["selection_audit"], r["guideline"], r["conformal"]
    md = ["# Phase 3 evaluation", "", "Generated by `scripts/v2/phase3_evaluation.py` from the saved Phase 2 predictions. "
          "CTU-UHB: 552 deliveries, 40 with cord pH < 7.05. Intervals are 95 %.", "",
          "## A. CTU-UHB ensemble with honest member selection", "",
          "| Combination | Pooled ROC-AUC | vs XGBoost | DeLong p |", "|---|---|---|---|"]
    for n, c in a["auc"].items():
        d = a["vs_xgboost"][n]
        md.append(f"| {n} | {f3(c)} | {d['diff']:+.3f} | {pp(d['p'])} |")
    md += ["", "Members chosen per scored part:", ""] + [f"- {k}: {', '.join(v)}" for k, v in a["members_per_part"].items()]
    md += ["", "The 12 Phase 2 comparisons with XGBoost, Holm-adjusted:", "", "| Model | Difference in AUC | p | Holm p |", "|---|---|---|---|"]
    md += [f"| {n} | {v['diff']:+.3f} | {pp(v['p'])} | {pp(v['p_holm'])} |" for n, v in sorted(a["phase2_family_holm"].items(), key=lambda kv: kv[1]["p"])]
    md += ["", "## B. Against the FIGO rules", "",
           f"{g['n_without_class']} deliveries ({g['acidaemic_without_class']} acidaemic) have no FIGO class because the baseline cannot be determined; "
           f"they are left out of this table. On the rest, model AUC {f3(g['model_auc_same_cases'])}, FIGO class AUC {f3(g['figo_auc'])}, "
           f"difference {g['model_vs_figo']['diff']:+.3f} (p {pp(g['model_vs_figo']['p'])}).", "",
           "| Rule | Alarms | Caught | Sensitivity | Specificity | PPV |", "|---|---|---|---|---|---|"]
    md += [f"| {x['rule']} | {x['alarms']} | {x['caught']} of {x['positives']} | {x['sensitivity']:.2f} ({x['sens_ci'][0]:.2f}-{x['sens_ci'][1]:.2f}) | {x['specificity']:.2f} | {x['ppv']:.3f} |" for x in g["rows"]]
    md += ["", "Single measurements used alone:", "", "| Measurement | n | ROC-AUC |", "|---|---|---|"]
    md += [f"| {n} | {v['n']} | {f3(v['auc'])} |" for n, v in g["single_measurements"].items()]
    md += ["", "Operating points of the model on all 552:", "", "| False-positive rate | Caught | Sensitivity 95 % CI | PPV |", "|---|---|---|---|"]
    md += [f"| {x['fpr']:.0%} | {x['caught']} of {x['of']} | {x['ci'][0]:.2f}-{x['ci'][1]:.2f} | {x['ppv']:.3f} |" for x in g["operating_points"]]
    md += ["", "## C. Conformal prediction", "", "| Dataset (model) | Target | Evaluated on | Coverage per class | One answer | Several | None | Accuracy when one answer |", "|---|---|---|---|---|---|---|---|"]
    for t, c in cf.items():
        for al, rr in c["alpha"].items():
            for where, s in rr.items():
                cov = ", ".join(f"{k} {v:.2f}" for k, v in zip(c["classes"], s["coverage_per_class"]))
                md.append(f"| {t.upper()} ({c['model']}) | {1 - float(al):.0%} | {where.replace('_', ' ')} | {cov} | {s['single']:.0%} | {s['multiple']:.0%} | {s['empty']:.0%} | "
                          + (f"{s['accuracy_when_single']:.3f} |" if s["accuracy_when_single"] is not None else "- |"))
    md += ["", "## D. Subgroups and other outcomes (CTU-UHB, honest ensemble)", "", "| Group | n | Acidaemic | ROC-AUC |", "|---|---|---|---|"]
    md += [f"| {n} | {v['n']} | {v['positives']} | {f3(v['auc']) if 'auc' in v else 'too few'} |" for n, v in r["subgroups"].items()]
    md += ["", "| Outcome | Positives | ROC-AUC |", "|---|---|---|"] + [f"| {n} | {v['positives']} | {f3(v['auc'])} |" for n, v in r["outcomes"].items()]
    x = r["cross_dataset"]
    md += ["", "## E. UCI expert-label model applied to CTU-UHB outcomes", "",
           f"Trained on all 2,126 UCI segments with the 16 shared columns. Inside UCI those columns reach balanced accuracy "
           f"{x['uci_test_same_columns']['balanced_accuracy']:.3f} on the held-out exams.", "",
           "| CTU-UHB window | n | AUC, P(not Normal) | AUC, P(Pathological) | Called Normal / Suspect / Pathological | Acidaemia rate in each |", "|---|---|---|---|---|---|"]
    for w in ("first 30 min", "last 30 min"):
        if w in x:
            v = x[w]
            md.append(f"| {w} | {v['n']} | {f3(v['auc_p_not_normal'])} | {f3(v['auc_p_pathological'])} | {' / '.join(map(str, v['n_by_class']))} | "
                      + " / ".join("-" if q is None else f"{q:.1%}" for q in v["acidaemia_rate_by_class"]) + " |")
    (OUT / "evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return "\n".join(md)


INK, BLUE, GREY, RED = "#102338", "#234bcc", "#8493a2", "#b3261e"


def forest(ax, rows, ref=None):
    for i, (lab, c, note) in enumerate(rows[::-1]):
        ax.plot(c[1:], [i, i], color=BLUE, lw=2)
        ax.plot(c[0], i, "o", color=BLUE, ms=7)
        ax.text(1.015, i, f"{c[0]:.2f}  {note}", va="center", fontsize=9, color=INK, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [r_[0] for r_ in rows[::-1]], fontsize=9)
    ax.axvline(0.5, color=GREY, lw=1, ls="--")
    if ref:
        ax.axvline(ref, color=GREY, lw=1)
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("ROC-AUC (95 % CI)")
    ax.spines[["top", "right"]].set_visible(False)


def figures(r, base, P):
    y = base.y.to_numpy()
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    a = list(r["selection_audit"]["auc"].values())
    forest(ax, [("XGBoost on features", stats.delong_ci(y, P["XGBoost"]), ""), ("Best single, re-chosen", a[2], ""),
                ("All 11 models averaged", a[3], ""), ("Top 3, re-chosen (honest)", a[1], ""), ("Top 3, fixed (Phase 2)", a[0], "")])
    fig.tight_layout(); fig.savefig(OUT / "ensemble_audit.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    forest(ax, [(n, v["auc"], f"({v['positives']} of {v['n']})") for n, v in r["subgroups"].items() if "auc" in v], r["subgroups"]["All deliveries"]["auc"][0])
    fig.tight_layout(); fig.savefig(OUT / "subgroups.png", dpi=200); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (t, c) in zip(axes, r["conformal"].items()):
        w = "rotated_552" if t == "ctu" else "test"
        al = ["0.05", "0.1", "0.2"]
        s = [c["alpha"][k][w] for k in al]
        one, many, none = ([q[k] * 100 for q in s] for k in ("single", "multiple", "empty"))
        x = range(3)
        ax.bar(x, one, color=BLUE, label="one answer", width=.62)
        ax.bar(x, many, bottom=one, color="#bfd1ff", label="unsure: refer", width=.62)
        ax.bar(x, none, bottom=np.add(one, many), color=GREY, label="matches no class", width=.62)
        for i, v in enumerate(one):
            ax.text(i, max(v / 2, 4), f"{v:.0f}%", ha="center", va="center", color="white" if v > 12 else INK, fontweight="bold")
        ax.set_xticks(x, ["95 %", "90 %", "80 %"]); ax.set_xlabel("requested coverage of each class")
        ax.set_title({"uci": "UCI, LightGBM", "jnu": "JNU-CTG, 1D CNN", "ctu": "CTU-UHB, SimCLR probe"}[t], fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of recordings")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(OUT / "conformal.png", dpi=200); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base, P, R, names = ctu_frame()
    tab = pd.read_csv(PROCESSED / "ctu_uhb_table.csv", low_memory=False)
    r = {}
    r["selection_audit"], honest, _ = selection_audit(base, P, R, names)
    r["guideline"] = guideline(base, tab, honest)
    r["conformal"] = conformal_all()
    r["subgroups"], r["outcomes"] = subgroups(base, tab, honest)
    r["cross_dataset"] = cross_dataset()
    (OUT / "evaluation.json").write_text(json.dumps(r, indent=1, default=float))
    base[["record_id", "y"]].assign(p1=honest).to_csv(PROCESSED / "preds" / "ctu_ensemble_honest.csv", index=False)
    print(write(r))
    figures(r, base, P)


if __name__ == "__main__":
    main()
