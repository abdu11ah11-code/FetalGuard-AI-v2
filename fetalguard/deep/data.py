"""Raw-trace tensors for the deep models.

Every recording goes through the same Phase 1 preprocessing (fetalguard.signal.preprocess), then:
* window: JNU-CTG the full 30 min; CTU-UHB the last 30 min before delivery (decision 3);
* down-sampling 4 Hz -> 1 Hz by averaging (1,800 samples per channel); FHR variability above
  0.5 Hz is not used by the FIGO features either;
* channels
    0  FHR, (bpm - 140) / 25, missing -> 0 (= 140 bpm)
    1  UC,  (value - 20) / 25, missing -> 0
    2  quality: 1 measured, 0.5 interpolated, 0 missing / rejected (fraction within each second)
  The mask channel tells the network which values are real, so filling gaps with 0 is not
  mistaken for a flat trace.
Arrays are cached as float16 in data/processed/v2/signals_<task>.npz (git-ignored).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..paths import PROCESSED, SPLITS
from ..signal.preprocess import INTERPOLATED, OK, preprocess

T = 1800  # samples at 1 Hz = 30 min
FS = 4


def _to_1hz(x):
    n = len(x) // FS
    with np.errstate(all="ignore"):
        return np.nanmean(x[: n * FS].reshape(n, FS), axis=1)


def trace_tensor(fhr_raw, uc_raw, last=True):
    """(3, T) float32 array from raw 4 Hz FHR / UC."""
    p = preprocess(fhr_raw, uc_raw)
    seg = slice(-T * FS, None) if last else slice(0, T * FS)
    fhr, uc, code = p.fhr[seg], p.uc[seg], p.fhr_code[seg]
    q = np.where(code == OK, 1.0, np.where(code == INTERPOLATED, 0.5, 0.0))
    f1, u1, q1 = _to_1hz(fhr), _to_1hz(uc), _to_1hz(q)
    out = np.zeros((3, T), np.float32)
    n = min(T, len(f1))
    out[0, T - n:] = np.nan_to_num((f1[-n:] - 140) / 25, nan=0.0)
    out[1, T - n:] = np.nan_to_num((u1[-n:] - 20) / 25, nan=0.0)
    out[2, T - n:] = np.nan_to_num(q1[-n:], nan=0.0)
    return np.clip(out, -6, 6)


def build_cache(task, n_jobs=-1):
    from joblib import Parallel, delayed

    if task == "jnu":
        from ..data import jnu as ds
        reader = ds.read_record
        split = pd.read_csv(SPLITS / "jnu.csv")
        label = pd.read_csv(PROCESSED / "jnu_table.csv", usecols=["record_id", "y_ctg_abn"], low_memory=False)
        label = label.rename(columns={"y_ctg_abn": "y"})
    elif task == "ctu":
        from ..data import ctu_uhb as ds
        reader = lambda rid: ds.read_record(rid.removeprefix("ctu_"))  # noqa: E731
        split = pd.read_csv(SPLITS / "ctu_uhb.csv")
        label = pd.read_csv(PROCESSED / "ctu_uhb_table.csv", usecols=["record_id", "y_acidemia"]).rename(columns={"y_acidemia": "y"})
    else:
        raise ValueError(task)
    meta = split.merge(label, on="record_id").dropna(subset=["y"]).reset_index(drop=True)

    def one(rid):
        f, u = reader(rid)
        return trace_tensor(f, u, last=True)

    X = np.stack(Parallel(n_jobs=n_jobs, batch_size=32)(delayed(one)(r) for r in meta.record_id)).astype(np.float16)
    path = PROCESSED / f"signals_{task}.npz"
    np.savez_compressed(path, X=X, y=meta.y.astype(int).to_numpy(), record_id=meta.record_id.to_numpy(),
                        group_id=meta.group_id.to_numpy(), split=meta.split.to_numpy(), fold=meta.fold.to_numpy())
    return path


def load_cache(task):
    path = PROCESSED / f"signals_{task}.npz"
    if not path.exists():
        build_cache(task)
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}
