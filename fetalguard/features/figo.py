"""FIGO 2015 / NICE 2022 CTG features from a preprocessed 4 Hz FHR (and optional UC) trace.

Definitions (FIGO consensus guidelines on intrapartum fetal monitoring, Ayres-de-Campos et al. 2015;
NICE NG229, 2022; Dawes-Redman criteria for STV):

baseline   Mean FHR over stable 10-minute windows, excluding accelerations and decelerations,
           rounded to 5 bpm (FIGO) and also reported unrounded. Estimated iteratively: a 10-min
           moving median, then samples within +-10 bpm of it averaged per window, 3 passes. A window
           with < 2 min of stable signal has an indeterminate baseline (NICE).
acceleration  Abrupt rise >= 15 bpm above baseline lasting >= 15 s and < 10 min (>= 10 bpm / 10 s
           before 32 weeks). Event region = run where the 3-s smoothed deviation stays >= 5 bpm.
deceleration  Fall >= 15 bpm below baseline lasting >= 15 s. Typed as
           * prolonged   >= 3 min (FIGO; > 5 min is a pathological feature on its own)
           * variable    onset-to-nadir < 30 s (rapid, V-shaped)
           * late        gradual, nadir > 20 s after the peak of the matched contraction
           * early       gradual, nadir within 20 s of the contraction peak
           * unmatched   gradual, no contraction peak within 60 s of the nadir
contraction  UC rise >= 10 units above the 10-min resting tone (10th percentile) lasting 30 s to 4 min.
variability  Amplitude band per minute = max - min of the 1-s mean FHR, minutes overlapping an
           event excluded (FIGO "bandwidth"). Normal 5-25 bpm; reduced < 5 bpm; increased
           (saltatory) > 25 bpm. Reduced for > 50 min or increased for > 30 min is pathological.
STV        Dawes-Redman style: 3.75 s epochs (1/16 min), mean pulse interval in ms per epoch,
           mean absolute difference between successive epochs, epochs inside decelerations
           excluded. < 3 ms abnormal (Dawes-Redman), < 2.6 ms strongly associated with acidaemia.
LTV        Per-minute range of epoch pulse intervals in ms (Dawes-Redman long-term variation).
sinusoidal Regular oscillation of 5-15 bpm amplitude at 2-5 cycles/min for >= 30 min (checked in
           10-min windows by the fraction of band power at 2-5 cpm; heuristic).

``figo_class`` applies the FIGO 2015 three-tier rules to these features. It is a deterministic
re-implementation for analysis (auxiliary labels, explanations), not a substitute for an expert:
the rules need context (gestation, medication, clinical picture) that a trace alone does not carry.
"""
from __future__ import annotations

import os

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..signal.preprocess import FS, runs


# --------------------------------------------------------------------------- data classes
@dataclass
class Event:
    kind: str            # "acceleration" | "deceleration"
    start: int           # sample index
    end: int             # exclusive
    nadir_or_peak: int   # sample index of max |deviation|
    amplitude: float     # bpm (positive)
    duration_s: float
    subtype: str = ""    # deceleration type
    lag_s: float = float("nan")  # nadir minus matched contraction peak (s)


@dataclass
class Contraction:
    start: int
    end: int
    peak: int
    amplitude: float
    duration_s: float


# --------------------------------------------------------------------------- helpers
def _rmed(x, win):
    return pd.Series(x).rolling(int(win), center=True, min_periods=max(1, int(win) // 4)).median().to_numpy(copy=True)


def _rmean(x, win):
    return pd.Series(x).rolling(int(win), center=True, min_periods=1).mean().to_numpy(copy=True)


def baseline_curve(fhr, fs=FS, window_s=600, band=10.0, passes=3):
    """Return (curve, per-window table). curve is NaN where the baseline is indeterminate."""
    x = np.asarray(fhr, float)
    n = len(x)
    ref = _rmed(x, window_s * fs)
    w = int(window_s * fs)
    centres, values = [], []
    rows = []
    for _ in range(passes):
        stable = ~np.isnan(x) & (np.abs(x - ref) <= band)
        centres, values, rows = [], [], []
        for a in range(0, n, w // 2):  # 50 % overlapping windows
            b = min(a + w, n)
            if b - a < w // 2:
                break
            s = stable[a:b]
            ok = s.sum() >= 120 * fs  # >= 2 min of stable signal (NICE)
            v = float(np.mean(x[a:b][s])) if ok else float("nan")
            rows.append({"start_s": a / fs, "end_s": b / fs, "stable_s": s.sum() / fs, "baseline": v})
            centres.append((a + b) / 2)
            values.append(v)
        c, v = np.array(centres), np.array(values)
        good = ~np.isnan(v)
        if good.sum() == 0:
            return np.full(n, np.nan), pd.DataFrame(rows)
        ref = np.interp(np.arange(n), c[good], v[good])
    return ref, pd.DataFrame(rows)


def global_baseline(fhr, fs=FS):
    curve, table = baseline_curve(fhr, fs)
    vals = table["baseline"].dropna() if len(table) else pd.Series(dtype=float)
    if vals.empty:
        return float("nan"), curve
    return float(vals.median()), curve


def detect_contractions(uc, fs=FS, min_rise=10.0, min_s=30.0, max_s=240.0):
    if uc is None:
        return []
    x = np.asarray(uc, float)
    if np.all(np.isnan(x)):
        return []
    sm = _rmean(x, 10 * fs)
    tone = pd.Series(sm).rolling(int(600 * fs), center=True, min_periods=int(60 * fs)).quantile(0.1).to_numpy(copy=True)
    rise = sm - tone
    out = []
    for a, b in runs(np.nan_to_num(rise, nan=-1) >= min_rise / 2):
        dur = (b - a) / fs
        seg = rise[a:b]
        if np.nanmax(seg) < min_rise or not (min_s <= dur <= max_s):
            continue
        p = a + int(np.nanargmax(seg))
        out.append(Contraction(a, b, p, float(np.nanmax(seg)), dur))
    return out


# Deceleration rule chosen by repeated 5-fold CV over the 66 FHRMA records with strict one-to-one matching
# (reports/v2/phase2/detector_refine_table.md). It cuts over-detection (1,378 -> ~980 events vs 907 expert)
# at equal F1; opt-in, because the committed feature tables were built with the FIGO defaults.
DECEL_REFINED = {"decel_amp": 20.0, "decel_dur": 15.0, "decel_merge_s": 15.0}
DECEL_FIGO = {"decel_amp": 15.0, "decel_dur": 15.0, "decel_merge_s": 0.0}
# Rule used when a caller does not pass the deceleration parameters (feature extraction). Set the
# environment variable FETALGUARD_DECEL=refined before import to build features with the refined rule
# (inherited by joblib worker processes).
DECEL_DEFAULT = DECEL_REFINED if os.environ.get("FETALGUARD_DECEL", "").lower() == "refined" else DECEL_FIGO


def _merge_runs(rs, gap):
    """Join runs separated by fewer than ``gap`` samples (a brief partial recovery inside one event)."""
    out = []
    for a, b in rs:
        if out and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def detect_events(fhr, base, fs=FS, gest_weeks=None, contractions=(), decel_amp=None, decel_dur=None,
                  decel_merge_s=None):
    """Accelerations and decelerations relative to the baseline curve.

    ``decel_amp`` / ``decel_dur`` are the minimum depth (bpm) and duration (s). ``decel_merge_s`` > 0
    joins deceleration runs separated by a shorter partial recovery into one event. Arguments left as
    None take ``DECEL_DEFAULT``: the FIGO definitions (15 bpm, 15 s, no merge) unless FETALGUARD_DECEL=refined,
    which selects ``DECEL_REFINED`` (cross-validated on FHRMA, scripts/v2/phase2_detector_refine.py).
    """
    decel_amp = DECEL_DEFAULT["decel_amp"] if decel_amp is None else decel_amp
    decel_dur = DECEL_DEFAULT["decel_dur"] if decel_dur is None else decel_dur
    decel_merge_s = DECEL_DEFAULT["decel_merge_s"] if decel_merge_s is None else decel_merge_s
    x = np.asarray(fhr, float)
    dev = _rmean(x - base, 3 * fs)
    dev[np.isnan(x) | np.isnan(base)] = np.nan
    acc_amp, acc_dur = (10.0, 10.0) if (gest_weeks is not None and gest_weeks < 32) else (15.0, 15.0)
    events: list[Event] = []
    for sign, kind, amp_min, dur_min in ((+1, "acceleration", acc_amp, acc_dur),
                                         (-1, "deceleration", decel_amp, decel_dur)):
        d = sign * dev
        rs = runs(np.nan_to_num(d, nan=-1) >= 5.0)
        if kind == "deceleration" and decel_merge_s > 0:
            rs = _merge_runs(rs, int(round(decel_merge_s * fs)))
        for a, b in rs:
            dur = (b - a) / fs
            amp = float(np.nanmax(d[a:b]))
            if amp < amp_min or dur < dur_min:
                continue
            if kind == "acceleration" and dur >= 600:  # >= 10 min is a baseline change
                continue
            k = a + int(np.nanargmax(d[a:b]))
            events.append(Event(kind, a, b, k, amp, dur))
    peaks = np.array([c.peak for c in contractions]) if contractions else np.array([], int)
    for e in events:
        if e.kind != "deceleration":
            continue
        onset_to_nadir = (e.nadir_or_peak - e.start) / fs
        if peaks.size:
            j = int(np.argmin(np.abs(peaks - e.nadir_or_peak)))
            lag = (e.nadir_or_peak - peaks[j]) / fs
            e.lag_s = float(lag) if abs(lag) <= 60 else float("nan")
        if e.duration_s >= 180:
            e.subtype = "prolonged"
        elif onset_to_nadir < 30:
            e.subtype = "variable"
        elif np.isnan(e.lag_s):
            e.subtype = "unmatched"
        elif e.lag_s > 20:
            e.subtype = "late"
        else:
            e.subtype = "early"
    return sorted(events, key=lambda e: e.start)


def _event_mask(n, events):
    m = np.zeros(n, bool)
    for e in events:
        m[e.start:e.end] = True
    return m


def variability_bands(fhr, events, fs=FS):
    """Per-minute amplitude (bpm) of the 1-s mean FHR, minutes overlapping events excluded."""
    x = np.asarray(fhr, float)
    w = int(60 * fs)
    ev = _event_mask(len(x), events)
    amps = []
    for a in range(0, len(x) - w + 1, w):
        seg = x[a:a + w]
        if ev[a:a + w].any() or np.mean(np.isnan(seg)) > 0.5:
            amps.append(np.nan)
            continue
        sec = np.nanmean(seg[: (len(seg) // int(fs)) * int(fs)].reshape(-1, int(fs)), axis=1)
        amps.append(float(np.nanmax(sec) - np.nanmin(sec)))
    return np.array(amps)


def dawes_redman_stv_ltv(fhr, events, fs=FS):
    """(STV ms, LTV ms) on 3.75-s epochs of mean pulse interval, decelerations excluded."""
    x = np.asarray(fhr, float)
    e = int(round(3.75 * fs))
    n = len(x) // e
    if n < 32:
        return float("nan"), float("nan")
    dec = _event_mask(len(x), [v for v in events if v.kind == "deceleration"])
    blocks = x[: n * e].reshape(n, e)
    with np.errstate(all="ignore"):
        pi = np.nanmean(60000.0 / blocks, axis=1)  # pulse interval (ms)
    bad = (np.mean(np.isnan(blocks), axis=1) > 0.5) | dec[: n * e].reshape(n, e).any(axis=1)
    pi[bad] = np.nan
    stv_min, ltv_min = [], []
    for m in range(n // 16):
        p = pi[m * 16:(m + 1) * 16]
        d = np.abs(np.diff(p))
        if np.sum(~np.isnan(d)) >= 8:
            stv_min.append(np.nanmean(d))
        if np.sum(~np.isnan(p)) >= 8:
            ltv_min.append(np.nanmax(p) - np.nanmin(p))
    stv = float(np.mean(stv_min)) if stv_min else float("nan")
    ltv = float(np.mean(ltv_min)) if ltv_min else float("nan")
    return stv, ltv


def sinusoidal_minutes(fhr, base, fs=FS):
    """Minutes (in 10-min windows) that look sinusoidal: >= 60 % of 1-10 cpm power in 2-5 cpm and
    peak-to-trough 5-15 bpm. Heuristic, intended to flag traces for review."""
    x = np.asarray(fhr, float) - base
    w = int(600 * fs)
    total = 0.0
    for a in range(0, len(x) - w + 1, w):
        seg = x[a:a + w]
        if np.mean(np.isnan(seg)) > 0.1:
            continue
        seg = pd.Series(seg).interpolate(limit_direction="both").to_numpy(copy=True)
        seg = seg - seg.mean()
        f = np.fft.rfftfreq(len(seg), d=1 / fs) * 60  # cycles per minute
        p = np.abs(np.fft.rfft(seg)) ** 2
        band = p[(f >= 2) & (f <= 5)].sum()
        ref = p[(f >= 1) & (f <= 10)].sum()
        amp = np.percentile(seg, 95) - np.percentile(seg, 5)
        if ref > 0 and band / ref >= 0.6 and 5 <= amp <= 15:
            total += 10
    return total


# --------------------------------------------------------------------------- main API
def extract(fhr, uc=None, fs=FS, gest_weeks=None, return_events=False):
    """FIGO / NICE feature dict for one preprocessed trace (NaN = missing)."""
    x = np.asarray(fhr, float)
    dur_min = len(x) / fs / 60
    valid_min = np.sum(~np.isnan(x)) / fs / 60
    lb, base = global_baseline(x, fs)
    if np.isnan(lb):
        feats = {"duration_min": dur_min, "valid_min": valid_min, "baseline_bpm": np.nan}
        return (feats, [], []) if return_events else feats
    base = np.where(np.isnan(base), lb, base)
    ctx = detect_contractions(uc, fs)
    ev = detect_events(x, base, fs, gest_weeks, ctx)
    acc = [e for e in ev if e.kind == "acceleration"]
    dec = [e for e in ev if e.kind == "deceleration"]
    by = lambda t: [e for e in dec if e.subtype == t]  # noqa: E731
    amps = variability_bands(x, ev, fs)
    stv, ltv = dawes_redman_stv_ltv(x, ev, fs)
    per10 = 10.0 / max(valid_min, 1e-9)
    matched = [e for e in dec if not np.isnan(e.lag_s)]
    feats = {
        "duration_min": dur_min,
        "valid_min": valid_min,
        "baseline_bpm": lb,
        "baseline_figo_bpm": float(5 * np.round(lb / 5)),
        "baseline_sd_bpm": float(np.nanstd(base)),
        "n_accel": len(acc),
        "accel_per_10min": len(acc) * per10,
        "n_decel": len(dec),
        "decel_per_10min": len(dec) * per10,
        "n_decel_early": len(by("early")),
        "n_decel_late": len(by("late")),
        "n_decel_variable": len(by("variable")),
        "n_decel_prolonged": len(by("prolonged")),
        "n_decel_unmatched": len(by("unmatched")),
        "max_decel_depth_bpm": max((e.amplitude for e in dec), default=0.0),
        "max_decel_duration_s": max((e.duration_s for e in dec), default=0.0),
        "decel_area_bpm_min": float(sum(e.amplitude * e.duration_s / 60 / 2 for e in dec)),
        "n_contractions": len(ctx),
        "contractions_per_10min": len(ctx) * per10,
        "matched_decels_per_contraction": len(matched) / len(ctx) if ctx else 0.0,
        "var_amp_median_bpm": float(np.nanmedian(amps)) if np.any(~np.isnan(amps)) else np.nan,
        "var_reduced_min": float(np.nansum(amps < 5)),
        "var_increased_min": float(np.nansum(amps > 25)),
        "var_assessable_min": float(np.sum(~np.isnan(amps))),
        "var_normal_frac": float(np.mean((amps[~np.isnan(amps)] >= 5) & (amps[~np.isnan(amps)] <= 25))) if np.any(~np.isnan(amps)) else np.nan,
        "stv_ms": stv,
        "ltv_ms": ltv,
        "sinusoidal_min": sinusoidal_minutes(x, base, fs),
    }
    if return_events:
        return feats, ev, ctx
    return feats


# Minutes of abnormal variability needed before it counts as a *suspicious* feature. FIGO 2015 only
# gives pathological durations (> 50 min reduced, > 30 min increased); for the suspicious tier the
# NICE NG229 (2022) "non-reassuring" durations are used (reduced 30-50 min; increased 15-25 min ~ 15).
# Isolated minutes above 25 bpm are usually residual event edges, not saltatory variability.
SUSP_REDUCED_MIN = 30
SUSP_INCREASED_MIN = 15


def figo_class(f):
    """FIGO 2015 three-tier interpretation: 0 Normal, 1 Suspicious, 2 Pathological (NaN if no baseline).

    Returns (class, reasons) so the explanation layer can show *why*.
    """
    if f.get("baseline_bpm") is None or np.isnan(f.get("baseline_bpm", np.nan)):
        return np.nan, ["indeterminate baseline"]
    patho, susp = [], []
    lb = f["baseline_figo_bpm"]
    if lb < 100:
        patho.append(f"baseline {lb:.0f} bpm < 100")
    elif lb < 110 or lb > 160:
        susp.append(f"baseline {lb:.0f} bpm outside 110-160")
    if f["var_reduced_min"] > 50:
        patho.append(f"reduced variability for {f['var_reduced_min']:.0f} min (> 50)")
    elif f["var_reduced_min"] >= SUSP_REDUCED_MIN:
        susp.append(f"reduced variability for {f['var_reduced_min']:.0f} min")
    if f["var_increased_min"] > 30:
        patho.append(f"increased (saltatory) variability for {f['var_increased_min']:.0f} min (> 30)")
    elif f["var_increased_min"] >= SUSP_INCREASED_MIN:
        susp.append(f"increased variability for {f['var_increased_min']:.0f} min")
    if f["sinusoidal_min"] >= 30:
        patho.append(f"sinusoidal pattern for {f['sinusoidal_min']:.0f} min")
    if f["max_decel_duration_s"] > 300:
        patho.append("prolonged deceleration > 5 min")
    n_ctx = f["n_contractions"]
    rep_late = n_ctx > 0 and (f["n_decel_late"] + f["n_decel_prolonged"]) / n_ctx > 0.5 and f["valid_min"] >= 20
    rep_var = n_ctx > 0 and f["n_decel_variable"] / n_ctx > 0.5
    if rep_late:
        patho.append("repetitive late or prolonged decelerations (> 50 % of contractions)")
    elif rep_var:
        susp.append("repetitive variable decelerations")
    elif f["n_decel_late"] + f["n_decel_prolonged"] > 0:
        susp.append("non-repetitive late or prolonged deceleration(s)")
    if patho:
        return 2, patho + susp
    if susp:
        return 1, susp
    return 0, ["baseline 110-160, normal variability, no repetitive decelerations"]


def events_table(events):
    return pd.DataFrame([asdict(e) for e in events])
