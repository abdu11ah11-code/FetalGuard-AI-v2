"""FHRMA morphological-analysis dataset (Boudet et al. 2019; github.com/utsb-fmm/FHRMA, GPL-3.0).

156 FHR recordings (4 Hz) with an expert-consensus baseline curve and acceleration / deceleration
intervals. The 90 test records have their annotations withheld by the authors (evaluation is done
on their side), so the 66 *training* records, whose annotations are public, are used. Our detector
is rule-based and was never fitted to them, so they are a fair external check.

File format (fhropen.m): uint32 timestamp, then 6-byte records: uint16 FHR1*4, uint16 FHR2*4, and
byte 5 of each record = TOCO*2. FHR used = max(FHR1, FHR2), with expert "unreliable" periods set to 0.
Event times in the annotation file are in minutes; the baseline is one value per 4 Hz sample.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..paths import EXTERNAL

FHRMA_DIR = EXTERNAL / "fhrma"
RAW_URL = "https://raw.githubusercontent.com/utsb-fmm/FHRMA/master/FHRMAdataset"


def read_fhr(path):
    b = Path(path).read_bytes()[4:]
    n = len(b) // 6
    u16 = np.frombuffer(b[: n * 6], dtype="<u2").reshape(n, 3)
    u8 = np.frombuffer(b[: n * 6], dtype=np.uint8).reshape(n, 6)
    return u16[:, 0] / 4.0, u16[:, 1] / 4.0, u8[:, 4] / 2.0


def load_annotations(path=None, training_only=True):
    import scipy.io as sio

    path = path or FHRMA_DIR / "analyses" / "expertAnalyses.mat"
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    out = []
    for r in d:
        if training_only and int(r.trainingData) != 1:
            continue
        out.append({
            "filename": str(r.filename),
            "baseline": np.atleast_1d(np.asarray(r.baseline, float)),
            "accelerations": np.asarray(r.accelerations, float).reshape(-1, 2),
            "decelerations": np.asarray(r.decelerations, float).reshape(-1, 2),
            "overshoots": np.asarray(r.overshoots, float).reshape(-1, 2),
            "unreliable": np.asarray(r.unreliableSignal, float).reshape(-1, 2),
            "not_to_analyse": np.asarray(r.notToAnalyse, float).reshape(-1, 2),
        })
    return out


def load_method(path):
    """Saved analyses of a published method (e.g. analyses/A_std.mat) keyed by filename."""
    import scipy.io as sio

    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    return {str(r.filename): {"baseline": np.atleast_1d(np.asarray(r.baseline, float)),
                              "accelerations": np.asarray(r.accelerations, float).reshape(-1, 2),
                              "decelerations": np.asarray(r.decelerations, float).reshape(-1, 2)} for r in d}


def record_fhr(ann, folder=None):
    """FHR as the FHRMA toolbox prepares it: max of the two channels, unreliable periods zeroed."""
    folder = folder or FHRMA_DIR / "traindata"
    f1, f2, toco = read_fhr(Path(folder) / ann["filename"])
    fhr = np.maximum(f1, f2)
    for a, b in ann["unreliable"]:
        fhr[int(round(a * 240)):int(round(b * 240))] = 0
    return fhr, toco
