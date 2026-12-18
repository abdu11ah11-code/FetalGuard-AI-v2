"""The 21 UCI / SisPorto 2.0 features computed from a preprocessed raw trace.

The UCI Cardiotocography table was produced by SisPorto 2.0, whose source is not public. The
definitions below follow the published SisPorto description (Ayres-de-Campos et al. 2000; summary in
the SisPorto validation literature):

LB        baseline (whole bpm)                       -> FIGO baseline estimate, unrounded to 5
AC        accelerations per second                   rise > 15 bpm for > 15 s
FM        fetal movements per second                 NOT AVAILABLE from FHR/UC -> NaN
UC        contractions per second
DL        light decelerations per second             fall > 15 bpm, duration < 120 s
DP        prolonged decelerations per second         120 s <= duration <= 300 s
DS        severe decelerations per second            duration > 300 s
ASTV      % of time with abnormal STV                |difference between adjacent signals| < 1 bpm
MSTV      mean STV (bpm)                             mean |difference between adjacent signals|
ALTV      % of time with abnormal LTV                range of a 60-s window centred on the point <= 5 bpm
MLTV      mean LTV (bpm)                             mean of that 60-s range
Width .. Tendency                                     1-bpm histogram of the valid FHR samples

v1's ``ml/ctg_features.py`` classified DS by depth (>= 45 bpm); SisPorto classes decelerations by
duration, which this module uses. "Adjacent signals" is ambiguous about the epoch length; it is a
parameter (``stv_epoch_s``) chosen in ``scripts/v2/validate_features.py`` by matching the UCI
distribution of MSTV/ASTV on CTU-UHB antepartum-like segments, and the choice is reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..signal.preprocess import FS
from . import figo

UCI_FEATURES = [
    "LB", "AC", "FM", "UC", "DL", "DS", "DP",
    "ASTV", "MSTV", "ALTV", "MLTV",
    "Width", "Min", "Max", "Nmax", "Nzeros",
    "Mode", "Mean", "Median", "Variance", "Tendency",
]
STV_EPOCH_S = 1.0


def _epoch_means(x, fs, epoch_s):
    k = max(1, int(round(epoch_s * fs)))
    n = len(x) // k
    with np.errstate(all="ignore"):
        return np.nanmean(x[: n * k].reshape(n, k), axis=1) if n else np.array([])


def sisporto_stv(fhr, fs=FS, epoch_s=STV_EPOCH_S):
    e = _epoch_means(np.asarray(fhr, float), fs, epoch_s)
    d = np.abs(np.diff(e))
    d = d[~np.isnan(d)]
    if d.size == 0:
        return np.nan, np.nan
    return float(100 * np.mean(d < 1.0)), float(np.mean(d))


def sisporto_ltv(fhr, fs=FS):
    x = pd.Series(np.asarray(fhr, float))
    w = int(60 * fs)
    rng = (x.rolling(w, center=True, min_periods=w // 2).max() - x.rolling(w, center=True, min_periods=w // 2).min()).to_numpy(copy=True)
    rng = rng[~np.isnan(rng) & ~np.isnan(x.to_numpy())]
    if rng.size == 0:
        return np.nan, np.nan
    return float(100 * np.mean(rng <= 5.0)), float(np.mean(rng))


def histogram(fhr):
    x = np.asarray(fhr, float)
    x = np.round(x[~np.isnan(x)])
    keys = ["Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency"]
    if x.size == 0:
        return {k: np.nan for k in keys}
    lo, hi = int(x.min()), int(x.max())
    counts = np.bincount((x - lo).astype(int), minlength=hi - lo + 1)
    sm = np.convolve(counts, np.ones(5) / 5, mode="same")
    thr = 0.01 * x.size
    peaks = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] >= thr]
    mode = float(lo + int(np.argmax(counts)))
    mean, median = float(np.mean(x)), float(np.median(x))
    gap = mean - mode
    return {
        "Width": float(hi - lo), "Min": float(lo), "Max": float(hi),
        "Nmax": float(max(len(peaks), 1)), "Nzeros": float(np.sum(counts == 0)),
        "Mode": mode, "Mean": mean, "Median": median, "Variance": float(np.var(x)),
        "Tendency": 0.0 if abs(gap) < 2 else float(np.sign(gap)),
    }


def mask_events(fhr, fs=FS):
    """FHR with accelerations and decelerations set to NaN (variability is assessed on baseline segments)."""
    x = np.asarray(fhr, float)
    lb, base = figo.global_baseline(x, fs)
    if np.isnan(lb):
        return x.copy()
    base = np.where(np.isnan(base), lb, base)
    ev = figo.detect_events(x, base, fs)
    y = x.copy()
    y[figo._event_mask(len(x), ev)] = np.nan
    return y


def extract(fhr, uc=None, fs=FS, stv_epoch_s=STV_EPOCH_S, exclude_events=True):
    x = np.asarray(fhr, float)
    seconds = max(np.sum(~np.isnan(x)) / fs, 1.0)  # rates per second of *valid* signal
    lb, base = figo.global_baseline(x, fs)
    out = {k: np.nan for k in UCI_FEATURES}
    if np.isnan(lb):
        return out
    base = np.where(np.isnan(base), lb, base)
    ctx = figo.detect_contractions(uc, fs)
    ev = figo.detect_events(x, base, fs, None, ctx)
    acc = [e for e in ev if e.kind == "acceleration"]
    dec = [e for e in ev if e.kind == "deceleration"]
    xv = x.copy()
    if exclude_events:
        xv[figo._event_mask(len(x), ev)] = np.nan
    astv, mstv = sisporto_stv(xv, fs, stv_epoch_s)
    altv, mltv = sisporto_ltv(xv, fs)
    out.update({
        "LB": float(np.round(lb)),
        "AC": len(acc) / seconds,
        "FM": np.nan,
        "UC": len(ctx) / seconds,
        "DL": sum(e.duration_s < 120 for e in dec) / seconds,
        "DP": sum(120 <= e.duration_s <= 300 for e in dec) / seconds,
        "DS": sum(e.duration_s > 300 for e in dec) / seconds,
        "ASTV": astv, "MSTV": mstv, "ALTV": altv, "MLTV": mltv,
    })
    out.update(histogram(x))
    return out
