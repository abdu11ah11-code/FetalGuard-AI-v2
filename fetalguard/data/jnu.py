"""JNU-CTG loader (Zenodo 21800730, CC BY 4.0): 20,769 antepartum 30-min recordings, 12,606 pregnancies.

Download / extraction live in ``ml/jnu_ctg.py`` (resumable, MD5-checked). This module maps the
metadata onto the common schema. The grouping key is the pregnancy: the first column found among
``GROUP_CANDIDATES`` (the archive documents ``patient_id`` as one id per pregnancy; a woman with two
pregnancies in the cohort would need a maternal id to group further, which the data does not carry,
and the report says so).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import labels
from ..paths import JNU_DIR, ROOT

sys.path.insert(0, str(ROOT / "ml"))
import jnu_ctg as _jnu  # noqa: E402

FS = 4.0
GROUP_CANDIDATES = ["pregnancy_id", "patient_id"]


def available(data_dir=JNU_DIR):
    return (Path(data_dir) / "metadata.csv").exists()


def read_record(record_id, data_dir=JNU_DIR):
    """Raw (fhr, uc) with 0 = signal loss, as stored."""
    return _jnu.load_waveform(record_id, data_dir, zeros_to_nan=False)


def load(data_dir=JNU_DIR):
    meta = _jnu.load_metadata(data_dir)
    gcol = next(c for c in GROUP_CANDIDATES if c in meta.columns)
    df = meta.copy()
    df.insert(0, "dataset", "JNU-CTG")
    df["record_id"] = df["record_id"].astype(str)
    df["group_id"] = "jnu_" + df[gcol].astype(str)
    df["group_key"] = gcol
    df["fs"] = FS
    df["duration_s"] = 7200 / FS
    lab = labels.from_outcomes(
        apgar1=df.get("apgar_1min"), apgar5=df.get("apgar_5min"), asphyxia=df.get("neonatal_asphyxia"),
        index=df.index,
    )
    y = pd.to_numeric(df[_jnu.LABEL_COL], errors="coerce")
    lab["y_ctg_abn"] = y.astype(float)
    for c in labels.LABEL_COLUMNS:
        df[c] = lab[c].to_numpy()
    return df


def waveform_lengths(df, data_dir=JNU_DIR, sample=None, seed=0):
    """Valid-sample statistics per recording (optionally on a random sample for speed)."""
    ids = df["record_id"].tolist()
    if sample and sample < len(ids):
        ids = list(np.random.default_rng(seed).choice(ids, sample, replace=False))
    rows = []
    for rid in ids:
        fhr, uc = read_record(rid, data_dir)
        rows.append({"record_id": rid, "n": len(fhr), "fhr_loss": float(np.mean(fhr <= 0)), "uc_loss": float(np.mean(uc <= 0))})
    return pd.DataFrame(rows)
