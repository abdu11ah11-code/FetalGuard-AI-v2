"""Figures of the term paper at their printed size (IEEE column, 3.39 in), from the saved Phase 3 reports.

    python scripts/v2/phase3_paper_figures.py     # ~10 s; Fig. 1 also needs the CTU-UHB download

Outputs docs/v2/paper/final/figures/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard import shortcut  # noqa: E402
from fetalguard.data import ctu_uhb  # noqa: E402
from fetalguard.paths import REPORTS  # noqa: E402
from fetalguard.signal.preprocess import preprocess  # noqa: E402

OUT = ROOT / "docs" / "v2" / "paper" / "final" / "figures"
W, BLUE, SOFT, INK, GREY = 3.39, "#234bcc", "#9fb4ee", "#102338", "#6b7a88"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6,
                     "ytick.major.width": .6, "savefig.dpi": 400})
NAMES = {"ssl-linear-probe": "SimCLR linear probe", "ssl-fine-tune": "SimCLR fine-tuned", "MultimodalCNN": "Multimodal CNN", "CNN1D": "1D CNN",
         "LogReg": "Logistic regression", "RandomForest": "Random forest", "Top-3 ensemble (honest selection)": "Top-3 ensemble"}


def save(fig, name):
    fig.tight_layout(pad=.3)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def windows(record="2008"):
    """One Caesarean recording with the usual window and the shortcut-free one."""
    fhr, uc = ctu_uhb.read_record(record)
    p = preprocess(fhr, uc)
    n, end = len(p.fhr), shortcut.last_monitored_end(p.fhr_code, p.fs)
    t = (np.arange(n) - n) / 240
    fig, ax = plt.subplots(figsize=(W, 1.95))
    ax.plot(t[::4], p.fhr[::4], color=INK, lw=.5)
    e = (end - n) / 240
    for a, b, yy, c, lab in [(-30, 0, 212, GREY, "last 30 min of the file"), (e - 30, e, 228, BLUE, "30 min before monitoring stopped")]:
        ax.annotate("", (a, yy), (b, yy), arrowprops={"arrowstyle": "<->", "color": c, "lw": 1}, annotation_clip=False)
        ax.text((a + b) / 2, yy + 2, lab, ha="center", va="bottom", color=c, fontsize=7.5)
    ax.axvspan(e, 0, color=GREY, alpha=.13, lw=0)
    ax.text(e / 2, 130, "no signal", ha="center", color=GREY)
    ax.set_xlim(-62, 1); ax.set_ylim(60, 242); ax.set_yticks([80, 120, 160, 200])
    ax.set_xlabel("minutes before the end of the file"); ax.set_xticks([-60, -45, -30, -15, 0], [60, 45, 30, 15, 0]); ax.set_ylabel("fetal heart rate (bpm)")
    save(fig, "fig1_windows")


def shortcut_figure(r):
    items = sorted(r["phase2"].items(), key=lambda kv: kv[1]["auc"][0])
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.75), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    for i, (_, m) in enumerate(items):
        a, s, c = m["auc"][0], m["same_route_auc"][0], m["detects_caesarean_auc"][0]
        axes[0].plot([s, a], [i, i], color="#cdd6dc", lw=1.8, zorder=1)
        axes[0].plot(a, i, "o", mfc="white", mec=BLUE, mew=1, ms=4.5, label="all births" if i == 0 else None)
        axes[0].plot(s, i, "o", color=BLUE, ms=4.5, label="same route" if i == 0 else None)
        axes[1].barh(i, c - .5, left=.5, color=SOFT, height=.62)
        axes[1].text(c - .01, i, f"{c:.2f}", va="center", ha="right", fontsize=7, color=INK)
    axes[0].set_yticks(range(len(items)), [NAMES.get(n, n) for n, _ in items], fontsize=7.5)
    axes[0].set_xlabel("AUC, acidaemia"); axes[0].set_xlim(.58, .83)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right", handletextpad=.1, borderpad=0)
    axes[1].set_xlabel("AUC, Caesarean\nvs vaginal"); axes[1].set_xlim(.5, .92)
    save(fig, "fig2_shortcut")


def conformal_figure(r):
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.75), sharey=True)
    for ax, (t, c) in zip(axes, r["conformal"].items()):
        s = [c["alpha"][k]["rotated_552" if t == "ctu" else "test"] for k in ("0.05", "0.1", "0.2")]
        one, many, none = ([q[k] * 100 for q in s] for k in ("single", "multiple", "empty"))
        ax.bar(range(3), one, color=BLUE, label="one answer", width=.7)
        ax.bar(range(3), many, bottom=one, color="#cfdafc", label="unsure", width=.7)
        ax.bar(range(3), none, bottom=np.add(one, many), color=GREY, label="no class fits", width=.7)
        for i, v in enumerate(one):
            ax.text(i, v / 2, f"{v:.0f}", ha="center", va="center", color="white", fontsize=7.5)
        ax.set_xticks(range(3), ["95", "90", "80"])
        ax.set_title({"uci": "UCI", "jnu": "JNU-CTG", "ctu": "CTU-UHB"}[t], fontsize=8)
    axes[0].set_ylabel("% of cases"); axes[1].set_xlabel("requested coverage (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=7.5, borderpad=0)
    fig.tight_layout(pad=.3, rect=(0, 0, 1, .9))
    fig.savefig(OUT / "fig3_conformal.png")
    plt.close(fig)


def subgroup_figure(r):
    rows = [(n, v) for n, v in r["subgroups"].items() if "auc" in v][::-1]
    fig, ax = plt.subplots(figsize=(W, 2.55))
    for i, (_, v) in enumerate(rows):
        a, lo, hi = v["auc"]
        ax.plot([max(lo, .35), hi], [i, i], color=BLUE, lw=1.1)
        ax.plot(a, i, "o", color=BLUE, ms=3.8)
        ax.text(1.02, i, f"{a:.2f} ({v['positives']}/{v['n']})", va="center", fontsize=7.2, transform=ax.get_yaxis_transform())
    ax.axvline(.5, color=GREY, lw=.7, ls="--")
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=7.5)
    ax.set_xlim(.35, 1); ax.set_xlabel("ROC-AUC with 95% CI")
    save(fig, "fig4_subgroups")


def occlusion_figure(r):
    s = r["saliency"]
    fig, ax = plt.subplots(figsize=(W, 1.5))
    ax.bar(s["minutes_before_end"], s["mean_abs"], width=.8, color=BLUE)
    ax.invert_xaxis(); ax.set_xlabel("minutes before monitoring stopped"); ax.set_ylabel("score change\n(log-odds)")
    save(fig, "fig5_occlusion")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sc, ev = (json.loads((REPORTS / "phase3" / f"{n}.json").read_text()) for n in ("shortcut", "evaluation"))
    windows(); shortcut_figure(sc); conformal_figure(ev); subgroup_figure(ev); occlusion_figure(sc)
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
