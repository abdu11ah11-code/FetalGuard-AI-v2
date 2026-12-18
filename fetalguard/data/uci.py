"""UCI Cardiotocography (= Kaggle "fetal_health") loader.

Two sources are joined:
* ``data/raw/fetal_health_kaggle.csv``: the 2,126 rows and 21 features v1 used (rates per second);
* ``data/external/uci_ctg/CTG.xls`` (UCI archive 193, sheet "Raw Data"): the same rows in the same
  order plus the source exam ``FileName``, exam ``Date``, segment start/end (``b``, ``e``), the
  10-class morphological ``CLASS`` and ``NSP``.

Several rows are segments of the same exam file, so the exam ``FileName`` is the grouping key for
splits. v1 split rows at random, which lets segments of one exam sit in train and test at once.
If CTG.xls is missing, the loader falls back to grouping identical feature vectors and warns.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .. import labels
from ..features.uci_compat import UCI_FEATURES
from ..paths import UCI_RAW_DIR, UCI_XLS

KAGGLE_CSV = UCI_RAW_DIR / "fetal_health_kaggle.csv"
UCI_CSV = UCI_RAW_DIR / "cardiotocography.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/193/cardiotocography.zip"

KAGGLE_TO_UCI = {
    "baseline value": "LB", "accelerations": "AC", "fetal_movement": "FM",
    "uterine_contractions": "UC", "light_decelerations": "DL", "severe_decelerations": "DS",
    "prolongued_decelerations": "DP", "abnormal_short_term_variability": "ASTV",
    "mean_value_of_short_term_variability": "MSTV",
    "percentage_of_time_with_abnormal_long_term_variability": "ALTV",
    "mean_value_of_long_term_variability": "MLTV", "histogram_width": "Width",
    "histogram_min": "Min", "histogram_max": "Max", "histogram_number_of_peaks": "Nmax",
    "histogram_number_of_zeroes": "Nzeros", "histogram_mode": "Mode", "histogram_mean": "Mean",
    "histogram_median": "Median", "histogram_variance": "Variance", "histogram_tendency": "Tendency",
}
MORPH_CLASSES = {1: "A calm sleep", 2: "B REM sleep", 3: "C calm vigilance", 4: "D active vigilance",
                 5: "SH shift pattern", 6: "AD accelerative/decelerative", 7: "DE decelerative",
                 8: "LD largely decelerative", 9: "FS flat-sinusoidal", 10: "SUSP suspect pattern"}


def load_xls(path=UCI_XLS):
    raw = pd.read_excel(path, sheet_name="Raw Data", engine="xlrd")
    raw = raw.dropna(subset=["FileName", "NSP"]).reset_index(drop=True)
    raw = raw[raw["FileName"].astype(str).str.strip() != ""]
    return raw.reset_index(drop=True)


def load(path_csv=KAGGLE_CSV, xls=UCI_XLS):
    """One row per CTG segment: record_id, group_id, dataset, 21 features, metadata, harmonised labels."""
    df = pd.read_csv(path_csv).rename(columns=KAGGLE_TO_UCI)
    df = df.rename(columns={"fetal_health": "NSP"})
    df.insert(0, "record_id", [f"uci_{i:04d}" for i in range(len(df))])
    df.insert(1, "dataset", "UCI")

    if xls is not None and xls.exists():
        raw = load_xls(xls)
        if len(raw) != len(df):
            raise ValueError(f"CTG.xls has {len(raw)} rows, CSV has {len(df)}")
        # verify the row order really matches before borrowing identifiers
        for col in ("LB", "ASTV", "ALTV", "Width", "Min", "Max"):
            if not np.allclose(raw[col].astype(float).to_numpy(), df[col].to_numpy()):
                raise ValueError(f"row order mismatch between CTG.xls and CSV on column {col}")
        if not (raw["NSP"].astype(int).to_numpy() == df["NSP"].astype(int).to_numpy()).all():
            raise ValueError("NSP mismatch between CTG.xls and CSV")
        df["file_name"] = raw["FileName"].astype(str).str.strip().to_numpy()
        df["exam_date"] = pd.to_datetime(raw["Date"], errors="coerce").to_numpy()
        df["seg_start"] = raw["b"].astype(float).to_numpy()
        df["seg_end"] = raw["e"].astype(float).to_numpy()
        df["duration_s"] = df["seg_end"] - df["seg_start"]  # b, e are seconds: AC_csv == AC_count / (e - b)
        for c in ("AC", "FM", "UC", "DL", "DS", "DP"):
            df[f"{c}_count"] = raw[c].astype(float).to_numpy()
        df["morph_class"] = raw["CLASS"].astype(int).to_numpy()
        df["group_id"] = "uci_" + df["file_name"]
    else:
        warnings.warn("CTG.xls not found: grouping UCI rows by identical feature vectors only. "
                      f"Download {UCI_ZIP_URL} into data/external/uci_ctg/ for exam-level grouping.")
        key = df[UCI_FEATURES].round(6).astype(str).agg("|".join, axis=1)
        df["group_id"] = "uci_dup_" + pd.factorize(key)[0].astype(str)
        df["duration_s"] = np.nan
    lab = labels.from_uci_nsp(df["NSP"])
    for c in labels.LABEL_COLUMNS:
        df[c] = lab[c].to_numpy()
    return df


def exact_duplicates(df):
    """Rows whose 21 features and label are identical to another row (leak risk in v1)."""
    cols = UCI_FEATURES + ["NSP"]
    return df[df.duplicated(cols, keep=False)].sort_values(cols)
