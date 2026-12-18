"""Raw recording -> preprocessed signal -> quality + FIGO + UCI-compatible features.

``process_record`` is the single function used by the batch scripts, the API upload endpoint
(Phase 5) and the tests, so every consumer sees identical preprocessing.

Windows
    all      the whole recording
    first30  the first 30 minutes (CTU-UHB: first stage of labour; used to compare with UCI)
    last30   the final 30 minutes (CTU-UHB: the minutes closest to delivery, the usual analysis
             window in CTU-UHB studies, e.g. Spilka 2016, Petrozziello 2019)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import figo, uci_compat
from .signal import quality
from .signal.preprocess import FS, preprocess


def _window(arr, fs, window):
    if arr is None or window == "all":
        return arr
    if window == "last30":
        return arr[-int(30 * 60 * fs):]
    if window == "first30":
        return arr[: int(30 * 60 * fs)]
    raise ValueError(window)


def process_record(fhr_raw, uc_raw=None, fs_in=FS, gest_weeks=None, windows=("all",), stv_epoch_s=None):
    """Return (row dict, Preprocessed) for one recording."""
    pp = preprocess(fhr_raw, uc_raw, fs_in=fs_in)
    row = {}
    for w in windows:
        fhr = _window(pp.fhr, pp.fs, w)
        uc = _window(pp.uc, pp.fs, w)
        code = _window(pp.fhr_code, pp.fs, w)
        ucode = _window(pp.uc_code, pp.fs, w)
        q = quality.recording_quality(code, pp.fs, ucode)
        f = figo.extract(fhr, uc, pp.fs, gest_weeks)
        cls, reasons = figo.figo_class(f) if not np.isnan(f.get("baseline_bpm", np.nan)) else (np.nan, ["indeterminate baseline"])
        u = uci_compat.extract(fhr, uc, pp.fs, **({"stv_epoch_s": stv_epoch_s} if stv_epoch_s else {}))
        p = "" if w == "all" else f"{w}_"
        row.update({f"{p}q_{k}": v for k, v in q.items()})
        row.update({f"{p}figo_{k}": v for k, v in f.items()})
        row[f"{p}figo_rule_class"] = cls
        row[f"{p}figo_rule_reasons"] = "; ".join(reasons)
        row.update({f"{p}uci_{k}": v for k, v in u.items()})
    return row, pp


def process_dataset(meta, reader, fs_in=FS, windows=("all",), n_jobs=-1, gest_col=None, verbose=0):
    """Run ``process_record`` over every row of ``meta`` (needs record_id; reader(record_id) -> fhr, uc)."""
    from joblib import Parallel, delayed

    def one(rid, gw):
        fhr, uc = reader(rid)
        row, _ = process_record(fhr, uc, fs_in, gw, windows)
        row["record_id"] = rid
        return row

    gws = meta[gest_col].tolist() if gest_col and gest_col in meta else [None] * len(meta)
    rows = Parallel(n_jobs=n_jobs, batch_size=8, verbose=verbose)(
        delayed(one)(rid, gw if gw is None or not np.isnan(gw) else None) for rid, gw in zip(meta["record_id"], gws)
    )
    return pd.DataFrame(rows)
