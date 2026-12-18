"""Explicit label mapping for all three datasets.

Every loader returns the same label columns; a dataset that cannot provide a label leaves it NaN,
so nothing is ever imputed or guessed.

Interpretation labels (what an expert read on the trace)
    y_ctg3        0 Normal, 1 Suspect, 2 Pathological         UCI NSP; FIGO rule-based for raw sets
    y_ctg_abn     0 Normal, 1 Abnormal (Suspect + Pathological) UCI NSP>=2; JNU figo_label
    y_ctg_path    0 not Pathological, 1 Pathological            UCI NSP==3

Outcome labels (what happened to the baby)
    y_acidemia    umbilical artery pH < 7.05                    CTU-UHB (Spilka/Georgieva convention)
    y_acidemia715 pH < 7.15 (sensitivity analysis)              CTU-UHB
    y_metabolic   pH < 7.05 and BDecf >= 12 mmol/l              CTU-UHB (metabolic acidosis)
    y_apgar1_low  Apgar 1 min < 7                               CTU-UHB, JNU
    y_apgar5_low  Apgar 5 min < 7                               CTU-UHB, JNU
    y_asphyxia    recorded neonatal asphyxia                    JNU
    y_adverse     any of acidemia / apgar5_low / asphyxia       composite, NaN only if all inputs NaN

Mapping UCI 3-class onto JNU 2-class assumes JNU "Abnormal" = FIGO Suspicious or Pathological.
That is how the JNU-CTG paper describes its binary label (to be confirmed against its
metadata dictionary once the archive is extracted), and the report states the assumption.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_COLUMNS = [
    "y_ctg3", "y_ctg_abn", "y_ctg_path",
    "y_acidemia", "y_acidemia715", "y_metabolic",
    "y_apgar1_low", "y_apgar5_low", "y_asphyxia", "y_adverse",
]
CTG3_NAMES = {0: "Normal", 1: "Suspect", 2: "Pathological"}

PH_ACIDEMIA = 7.05
PH_ACIDEMIA_ALT = 7.15
BDECF_METABOLIC = 12.0
APGAR_LOW = 7


def _thr(series, fn):
    s = pd.to_numeric(series, errors="coerce")
    return pd.Series(np.where(s.isna(), np.nan, fn(s).astype(float)), index=s.index)


def empty_labels(index):
    return pd.DataFrame({c: np.nan for c in LABEL_COLUMNS}, index=index)


def from_uci_nsp(nsp):
    """UCI NSP 1/2/3 -> label frame."""
    nsp = pd.to_numeric(pd.Series(nsp), errors="coerce")
    lab = empty_labels(nsp.index)
    lab["y_ctg3"] = nsp - 1
    lab["y_ctg_abn"] = (nsp >= 2).astype(float).where(nsp.notna())
    lab["y_ctg_path"] = (nsp == 3).astype(float).where(nsp.notna())
    return lab


def from_outcomes(ph=None, bdecf=None, apgar1=None, apgar5=None, asphyxia=None, index=None):
    """Outcome labels from clinical fields (any may be None)."""
    idx = index if index is not None else next(s.index for s in (ph, apgar5, apgar1, asphyxia) if s is not None)
    lab = empty_labels(idx)
    if ph is not None:
        lab["y_acidemia"] = _thr(ph, lambda s: s < PH_ACIDEMIA)
        lab["y_acidemia715"] = _thr(ph, lambda s: s < PH_ACIDEMIA_ALT)
        if bdecf is not None:
            p = pd.to_numeric(ph, errors="coerce")
            b = pd.to_numeric(bdecf, errors="coerce")
            lab["y_metabolic"] = np.where(p.isna() | b.isna(), np.nan, ((p < PH_ACIDEMIA) & (b >= BDECF_METABOLIC)).astype(float))
    if apgar1 is not None:
        lab["y_apgar1_low"] = _thr(apgar1, lambda s: s < APGAR_LOW)
    if apgar5 is not None:
        lab["y_apgar5_low"] = _thr(apgar5, lambda s: s < APGAR_LOW)
    if asphyxia is not None:
        lab["y_asphyxia"] = _thr(asphyxia, lambda s: s > 0)
    lab["y_adverse"] = composite_adverse(lab)
    return lab


def composite_adverse(lab):
    parts = lab[["y_acidemia", "y_apgar5_low", "y_asphyxia"]]
    any_pos = (parts == 1).any(axis=1)
    all_nan = parts.isna().all(axis=1)
    return np.where(all_nan, np.nan, any_pos.astype(float))


def mapping_table():
    """Human-readable mapping used in the Phase 1 report."""
    return pd.DataFrame([
        ("UCI", "NSP=1", "y_ctg3=0, y_ctg_abn=0, y_ctg_path=0"),
        ("UCI", "NSP=2", "y_ctg3=1, y_ctg_abn=1, y_ctg_path=0"),
        ("UCI", "NSP=3", "y_ctg3=2, y_ctg_abn=1, y_ctg_path=1"),
        ("JNU-CTG", "figo_label=0", "y_ctg_abn=0 (y_ctg3, y_ctg_path unknown -> NaN)"),
        ("JNU-CTG", "figo_label=1", "y_ctg_abn=1"),
        ("JNU-CTG", "apgar_1min / apgar_5min < 7", "y_apgar1_low / y_apgar5_low = 1"),
        ("JNU-CTG", "neonatal_asphyxia = 1", "y_asphyxia = 1"),
        ("CTU-UHB", "pH < 7.05", "y_acidemia = 1"),
        ("CTU-UHB", "pH < 7.15", "y_acidemia715 = 1"),
        ("CTU-UHB", "pH < 7.05 and BDecf >= 12", "y_metabolic = 1"),
        ("CTU-UHB", "Apgar1 / Apgar5 < 7", "y_apgar1_low / y_apgar5_low = 1"),
        ("CTU-UHB, JNU", "rule-based FIGO on raw trace", "figo_rule_class (auxiliary, never a target in evaluation)"),
    ], columns=["dataset", "source value", "harmonised label"])
