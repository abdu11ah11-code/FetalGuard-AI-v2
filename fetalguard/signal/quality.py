"""Per-segment signal-quality score.

For every window (default 60 s, also aggregated per recording) the score is the fraction of FHR
samples that are *measured and trusted*: not missing, not out of range, not a spike, not a
suspected maternal-heart-rate pick-up. Interpolated samples count half (they bridge <= 15 s gaps,
so they are plausible but not measured):

    q = mean(code == OK) + 0.5 * mean(code == INTERPOLATED)          in [0, 1]

Grades (configurable, documented so a reviewer can disagree with them):
    good        q >= 0.85
    acceptable  0.60 <= q < 0.85
    poor        q < 0.60     -> the dashboard shows a quality warning; Phase 3 reports results
                               stratified by grade.

The 0.85 / 0.60 cut-offs follow common practice of excluding traces with more than ~15-20 % and
~40-50 % signal loss respectively (e.g. Georgieva et al. 2013 used <= 50 % loss; Petrozziello et al.
2019 required a minimum of valid signal per window). They are engineering choices, not clinical
standards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocess import FS, INTERPOLATED, MHR_SUSPECT, MISSING, OK, OUT_OF_RANGE, SPIKE

GOOD, ACCEPTABLE = 0.85, 0.60


def grade(q):
    if q is None or np.isnan(q):
        return "poor"
    return "good" if q >= GOOD else "acceptable" if q >= ACCEPTABLE else "poor"


def _score(code):
    if len(code) == 0:
        return float("nan")
    return float(np.mean(code == OK) + 0.5 * np.mean(code == INTERPOLATED))


def segment_quality(fhr_code, fs=FS, window_s=60.0, uc_code=None):
    """DataFrame with one row per window: start/end seconds, score, grade and component fractions."""
    w = int(window_s * fs)
    rows = []
    for k, a in enumerate(range(0, len(fhr_code), w)):
        c = fhr_code[a:a + w]
        if len(c) < w // 2:
            break
        row = {
            "segment": k,
            "start_s": a / fs,
            "end_s": (a + len(c)) / fs,
            "quality": _score(c),
            "missing": float(np.mean(c == MISSING)),
            "out_of_range": float(np.mean(c == OUT_OF_RANGE)),
            "spike": float(np.mean(c == SPIKE)),
            "mhr_suspect": float(np.mean(c == MHR_SUSPECT)),
            "interpolated": float(np.mean(c == INTERPOLATED)),
        }
        if uc_code is not None:
            row["uc_quality"] = _score(uc_code[a:a + w])
        row["grade"] = grade(row["quality"])
        rows.append(row)
    return pd.DataFrame(rows)


def recording_quality(fhr_code, fs=FS, uc_code=None):
    """Recording-level summary used as model input (multimodal CNN) and for stratified reporting."""
    seg = segment_quality(fhr_code, fs, 60.0, uc_code)
    q = _score(fhr_code)
    good = (seg["quality"] >= GOOD).to_numpy() if len(seg) else np.array([], bool)
    longest = 0
    cur = 0
    for g in good:
        cur = cur + 1 if g else 0
        longest = max(longest, cur)
    out = {
        "quality": q,
        "quality_grade": grade(q),
        "fhr_missing_frac": float(np.mean(fhr_code == MISSING)),
        "fhr_artifact_frac": float(np.mean(np.isin(fhr_code, [OUT_OF_RANGE, SPIKE]))),
        "fhr_mhr_frac": float(np.mean(fhr_code == MHR_SUSPECT)),
        "fhr_interp_frac": float(np.mean(fhr_code == INTERPOLATED)),
        "good_minutes_frac": float(good.mean()) if len(good) else float("nan"),
        "longest_good_min": float(longest),
    }
    if uc_code is not None:
        out["uc_quality"] = _score(uc_code)
    return out
