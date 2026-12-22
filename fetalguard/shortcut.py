"""Windows of a CTU-UHB recording that do not reveal how the recording ended.

In CTU-UHB the signal is often lost before a Caesarean (the monitor comes off on the way to theatre), and
Caesareans hold 15 of the 40 acidaemic babies among only 46 recordings. "The last 30 minutes of the file"
therefore tells a model about the route of delivery through its trailing gap.

``last_monitored_end`` finds the end of the last minute that was really monitored, and
``monitored_window`` returns the 30 minutes before it, so the trailing gap is gone.
"""
from __future__ import annotations

import numpy as np

from .signal.preprocess import FS, INTERPOLATED, OK, preprocess

MIN_QUALITY = 0.60  # same cut-off as signal.quality.ACCEPTABLE


def last_monitored_end(code, fs=FS, min_quality=MIN_QUALITY):
    """Sample index (exclusive) where the last 60-s stretch with quality >= min_quality ends."""
    q = np.where(code == OK, 1.0, np.where(code == INTERPOLATED, 0.5, 0.0))
    w = int(60 * fs)
    if len(q) < w:
        return len(q)
    c = np.concatenate([[0.0], np.cumsum(q)])
    good = np.flatnonzero((c[w:] - c[:-w]) / w >= min_quality)
    if not good.size:
        return len(q)
    end = int(good[-1]) + w
    trusted = np.flatnonzero(q[:end] > 0)
    return int(trusted[-1]) + 1


def monitored_window(fhr_raw, uc_raw, fs=FS, minutes=30):
    """Raw FHR and UC of the last ``minutes`` before monitoring stopped, and seconds removed at the end."""
    p = preprocess(fhr_raw, uc_raw, fs_in=fs)
    end = last_monitored_end(p.fhr_code, p.fs)
    a = max(0, end - int(minutes * 60 * fs))
    return fhr_raw[a:end], (None if uc_raw is None else uc_raw[a:end]), (len(p.fhr) - end) / fs
