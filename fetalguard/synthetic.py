"""Synthetic CTG traces with known ground truth, used to unit-test preprocessing and feature code.

They are NOT used for training or for any reported performance number.
"""
from __future__ import annotations

import numpy as np

FS = 4.0


def _bump(t, centre, width_s, amp):
    return amp * np.exp(-0.5 * ((t - centre) / (width_s / 2.355)) ** 2)  # width = FWHM


def make_trace(minutes=40, baseline=140.0, var_amp=10.0, accels=(), decels=(), contractions=(), seed=0, fs=FS):
    """Return (fhr, uc, t).

    accels / decels: sequences of (centre_s, fwhm_s, amplitude_bpm) (amplitude positive).
    contractions:    sequences of (peak_s, fwhm_s, amplitude).
    Variability: sum of slow sinusoids + white noise, giving ~``var_amp`` bpm minute bandwidth.
    """
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * fs)
    t = np.arange(n) / fs
    v = np.zeros(n)
    for f_cpm in (2.3, 3.7, 5.9):
        v += np.sin(2 * np.pi * f_cpm / 60 * t + rng.uniform(0, 2 * np.pi))
    v = v / np.ptp(v[: int(60 * fs)]) * var_amp * 0.8
    fhr = baseline + v + rng.normal(0, 0.6, n)
    for c, w, a in accels:
        fhr += _bump(t, c, w, a)
    for c, w, a in decels:
        fhr -= _bump(t, c, w, a)
    uc = 10 + rng.normal(0, 0.5, n)
    for c, w, a in contractions:
        uc += _bump(t, c, w, a)
    return fhr, uc, t


def add_artifacts(fhr, fs=FS, gaps=(), spikes=(), halving=(), mhr=()):
    """gaps: (start_s, dur_s) set to 0; spikes: sample-times set to +-40 bpm jumps for 1 s;
    halving: (start_s, dur_s) FHR/2; mhr: (start_s, dur_s, level_bpm) square plateaus."""
    x = np.array(fhr, float)
    for s, d in gaps:
        x[int(s * fs): int((s + d) * fs)] = 0
    for s in spikes:
        x[int(s * fs): int((s + 1) * fs)] += 40
    for s, d in halving:
        x[int(s * fs): int((s + d) * fs)] /= 2
    for s, d, lvl in mhr:
        a, b = int(s * fs), int((s + d) * fs)
        x[a:b] = lvl + np.random.default_rng(1).normal(0, 1.0, b - a)
    return x
