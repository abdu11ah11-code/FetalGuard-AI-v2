"""Raw FHR / UC preprocessing shared by every raw-signal dataset.

Pipeline (``preprocess_fhr``), each step recorded in a per-sample code array so later stages and the
dashboard can tell measured, repaired and rejected samples apart:

1. Resample to 4 Hz (``resample``).
2. Signal loss: zeros / NaN -> ``MISSING``.
3. Physiological range: FHR outside [50, 210] bpm -> ``OUT_OF_RANGE``.
4. Spikes and jumps: the classic rule used on CTU-UHB (Chudacek et al. 2014, after Bernardes 1991):
   a sample more than 25 bpm away from the previous accepted sample is rejected, and rejection
   continues until a *stable segment* (5 consecutive samples within 10 bpm of each other) starts.
   Rejected samples -> ``SPIKE``.
5. Maternal heart rate (MHR) confusion (``flag_mhr``): without a maternal channel this can only be
   heuristic. Two patterns are flagged as ``MHR_SUSPECT``:
   a. *Halving / doubling*: a stretch >= 5 s whose level is 0.5x or 2x the local baseline (+-7 %),
      the classic autocorrelation pick-up error of ultrasound monitors.
   b. *Abrupt level shift*: a stretch >= 20 s that is entered and left by a step of >= 20 bpm within
      1 s and sits 25-90 bpm below the local baseline in the 50-110 bpm band. A true deceleration
      enters and leaves gradually (FIGO: drop over >= 15 s), so a square step to a maternal-range
      value is the signature of the monitor locking onto the mother.
   The heuristic is unvalidated against a maternal reference (none of the three datasets has one)
   and is reported as such; by default flagged samples are masked, not repaired.
6. Gap filling: gaps (any rejected run) up to ``max_gap_s`` = 15 s are linearly interpolated
   (``INTERPOLATED``); longer gaps stay NaN so no model ever sees invented signal.

UC (``preprocess_uc``): zeros / NaN -> missing, values outside [0, 127] -> missing (toco range on
Philips / GE monitors), short gaps interpolated, light 2 s moving-average smoothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FS = 4.0
FHR_MIN, FHR_MAX = 50.0, 210.0
UC_MIN, UC_MAX = 0.0, 127.0
SPIKE_BPM = 25.0
STABLE_N, STABLE_BPM = 5, 10.0
MAX_GAP_S = 15.0

# per-sample status codes
OK, INTERPOLATED, MISSING, OUT_OF_RANGE, SPIKE, MHR_SUSPECT = 0, 1, 2, 3, 4, 5
CODE_NAMES = {OK: "ok", INTERPOLATED: "interpolated", MISSING: "missing",
              OUT_OF_RANGE: "out_of_range", SPIKE: "spike", MHR_SUSPECT: "mhr_suspect"}


@dataclass
class Preprocessed:
    fhr: np.ndarray            # cleaned FHR, NaN where no trustworthy value
    uc: np.ndarray | None      # cleaned UC (or None)
    fhr_code: np.ndarray       # per-sample status code (see CODE_NAMES)
    uc_code: np.ndarray | None
    fs: float = FS
    info: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.fhr) / self.fs


# --------------------------------------------------------------------------- helpers
def runs(mask):
    """(start, end) index pairs of consecutive True runs, end exclusive."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def resample(x, fs_in, fs_out=FS):
    """NaN-aware resampling. Integer down-sampling uses block nan-means; anything else uses linear
    interpolation on the time grid, with samples next to NaN kept NaN (no bridging of gaps)."""
    x = np.asarray(x, float)
    if fs_in == fs_out or x.size == 0:
        return x.copy()
    ratio = fs_in / fs_out
    if ratio > 1 and abs(ratio - round(ratio)) < 1e-9:
        k = int(round(ratio))
        n = len(x) // k
        blocks = x[: n * k].reshape(n, k)
        with np.errstate(all="ignore"):
            valid = np.sum(~np.isnan(blocks), axis=1)
            out = np.where(valid > 0, np.nansum(blocks, axis=1) / np.maximum(valid, 1), np.nan)
        return out
    t_in = np.arange(len(x)) / fs_in
    t_out = np.arange(int(np.floor(t_in[-1] * fs_out)) + 1) / fs_out
    good = ~np.isnan(x)
    if good.sum() < 2:
        return np.full(len(t_out), np.nan)
    y = np.interp(t_out, t_in[good], x[good])
    nearest = np.clip(np.round(t_out * fs_in).astype(int), 0, len(x) - 1)
    y[~good[nearest]] = np.nan
    return y


def _rolling_median(x, win):
    return pd.Series(x).rolling(int(win), center=True, min_periods=max(1, int(win) // 4)).median().to_numpy(copy=True)


def interpolate_short_gaps(x, fs=FS, max_gap_s=MAX_GAP_S):
    """Linear interpolation of interior NaN runs no longer than max_gap_s. Returns (y, filled_mask)."""
    x = np.asarray(x, float)
    y = x.copy()
    filled = np.zeros(len(x), bool)
    limit = int(round(max_gap_s * fs))
    for a, b in runs(np.isnan(x)):
        if a == 0 or b == len(x) or (b - a) > limit:
            continue
        y[a:b] = np.linspace(x[a - 1], x[b], b - a + 2)[1:-1]
        filled[a:b] = True
    return y, filled


# --------------------------------------------------------------------------- FHR
def remove_spikes(fhr, code):
    """Bernardes / Chudacek spike rule. Modifies ``code`` in place; returns FHR with spikes NaN."""
    x = fhr.copy()
    n = len(x)
    valid = ~np.isnan(x)
    # stable[i]: samples i..i+STABLE_N-1 all valid and within STABLE_BPM of their neighbours
    d = np.abs(np.diff(x))
    ok_step = np.concatenate([(d <= STABLE_BPM) & valid[:-1] & valid[1:], [False]])
    win = np.convolve(ok_step.astype(int), np.ones(STABLE_N - 1, int), mode="full")[STABLE_N - 2: STABLE_N - 2 + n]
    stable_start = (win == STABLE_N - 1) & valid

    i = int(np.argmax(stable_start)) if stable_start.any() else n
    # everything before the first stable segment is untrusted
    pre = np.arange(n) < i
    code[pre & valid & (code == OK)] = SPIKE
    x[pre] = np.nan
    last = x[i] if i < n else np.nan
    while i < n:
        if np.isnan(x[i]):
            i += 1
            continue
        if abs(x[i] - last) > SPIKE_BPM:
            # reject until the next stable segment
            j = i
            while j < n and not stable_start[j]:
                j += 1
            seg = slice(i, j)
            code[seg][~np.isnan(x[seg])] = SPIKE
            x[seg] = np.nan
            if j >= n:
                break
            i = j
        last = x[i]
        i += 1
    return x


def flag_mhr(fhr, code, fs=FS):
    """Heuristic maternal-heart-rate flags (see module docstring). Modifies ``code`` in place."""
    x = fhr
    if np.sum(~np.isnan(x)) < fs * 60:
        return x
    base = _rolling_median(x, 600 * fs)
    base = np.where(np.isnan(base), np.nanmedian(x), base)
    out = x.copy()

    # a. halving / doubling
    rel = x / base
    for factor in (0.5, 2.0):
        m = np.abs(rel - factor) <= 0.07 * factor
        for a, b in runs(np.nan_to_num(m, nan=False)):
            if (b - a) >= 5 * fs:
                code[a:b] = MHR_SUSPECT
                out[a:b] = np.nan

    # b. abrupt step into a maternal-range plateau
    low = (x >= 50) & (x <= 110) & ((base - x) >= 25) & ((base - x) <= 90)
    step = int(fs)  # 1 s
    for a, b in runs(np.nan_to_num(low, nan=False)):
        if (b - a) < 20 * fs:
            continue
        before = x[max(a - step, 0)]
        after = x[min(b - 1 + step, len(x) - 1)]
        enter = np.isnan(before) or (before - x[a]) >= 20
        leave = np.isnan(after) or (after - x[b - 1]) >= 20
        if enter and leave:
            code[a:b] = MHR_SUSPECT
            out[a:b] = np.nan
    return out


def preprocess_fhr(fhr_raw, fs_in=FS, fs_out=FS, max_gap_s=MAX_GAP_S, mask_mhr=True):
    """Return (fhr_clean, code) at fs_out. See module docstring for the steps."""
    x = resample(np.asarray(fhr_raw, float), fs_in, fs_out)
    code = np.full(len(x), OK, np.int8)
    miss = np.isnan(x) | (x <= 0)
    code[miss] = MISSING
    x[miss] = np.nan
    oor = (x < FHR_MIN) | (x > FHR_MAX)
    code[oor] = OUT_OF_RANGE
    x[oor] = np.nan
    x = remove_spikes(x, code)
    y = flag_mhr(x, code, fs_out)
    if mask_mhr:
        x = y
    x, filled = interpolate_short_gaps(x, fs_out, max_gap_s)
    code[filled] = INTERPOLATED
    return x, code


# --------------------------------------------------------------------------- UC
def preprocess_uc(uc_raw, fs_in=FS, fs_out=FS, max_gap_s=MAX_GAP_S):
    x = resample(np.asarray(uc_raw, float), fs_in, fs_out)
    code = np.full(len(x), OK, np.int8)
    miss = np.isnan(x) | (x == 0)
    code[miss] = MISSING
    x[miss] = np.nan
    oor = (x < UC_MIN) | (x > UC_MAX)
    code[oor] = OUT_OF_RANGE
    x[oor] = np.nan
    x, filled = interpolate_short_gaps(x, fs_out, max_gap_s)
    code[filled] = INTERPOLATED
    smooth = pd.Series(x).rolling(int(2 * fs_out), center=True, min_periods=1).mean().to_numpy(copy=True)
    smooth[np.isnan(x)] = np.nan
    return smooth, code


def preprocess(fhr_raw, uc_raw=None, fs_in=FS, fs_out=FS, max_gap_s=MAX_GAP_S, mask_mhr=True):
    fhr, fcode = preprocess_fhr(fhr_raw, fs_in, fs_out, max_gap_s, mask_mhr)
    uc = ucode = None
    if uc_raw is not None:
        uc, ucode = preprocess_uc(uc_raw, fs_in, fs_out, max_gap_s)
        n = min(len(fhr), len(uc))
        fhr, fcode, uc, ucode = fhr[:n], fcode[:n], uc[:n], ucode[:n]
    counts = {CODE_NAMES[k]: float(np.mean(fcode == k)) for k in CODE_NAMES}
    return Preprocessed(fhr, uc, fcode, ucode, fs_out, {"fhr_code_fraction": counts})
