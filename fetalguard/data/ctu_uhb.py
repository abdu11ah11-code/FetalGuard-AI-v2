"""CTU-UHB Intrapartum Cardiotocography Database (PhysioNet, v1.0.0, ODC-By).

552 intrapartum recordings (Czech Technical University / University Hospital Brno), one per
delivery, FHR (bpm) and UC at 4 Hz, up to 90 minutes ending at most 30 minutes into second stage,
with umbilical-artery pH, BDecf, pCO2, BE, Apgar 1/5 and maternal / delivery data in the header.
Chudacek et al., BMC Pregnancy and Childbirth 2014; https://physionet.org/content/ctu-uhb-ctgdb/

Download (40 MB):  python scripts/v2/download_data.py ctu
The reader parses the WFDB header and the 16-bit signal file directly (format 16, gain 100), so the
``wfdb`` package is optional; when installed, ``tests`` cross-check the two readers.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .. import labels
from ..paths import CTU_DIR

ZIP_URL = ("https://physionet.org/static/published-projects/ctu-uhb-ctgdb/"
           "ctu-uhb-intrapartum-cardiotocography-database-1.0.0.zip")
ZIP_BYTES = 40_114_482
S3_URL = "https://physionet-open.s3.amazonaws.com/ctu-uhb-ctgdb/1.0.0/"  # same files, official open-data mirror
FS = 4.0

# header comment keys -> column names
CLINICAL = {
    "pH": "ph", "BDecf": "bdecf", "pCO2": "pco2", "BE": "be", "Apgar1": "apgar1", "Apgar5": "apgar5",
    "Gest. weeks": "gest_weeks", "Weight(g)": "birth_weight_g", "Sex": "sex", "Age": "maternal_age",
    "Gravidity": "gravidity", "Parity": "parity", "Diabetes": "diabetes", "Hypertension": "hypertension",
    "Preeclampsia": "preeclampsia", "Liq. praecox": "liq_praecox", "Pyrexia": "pyrexia",
    "Meconium": "meconium", "Presentation": "presentation", "Induced": "induced",
    "I.stage": "stage1_min", "NoProgress": "no_progress", "CK/KP": "ck_kp", "II.stage": "stage2_min",
    "Deliv. type": "delivery_type", "dbID": "db_id", "Rec. type": "rec_type",
    "Pos. II.st.": "pos_stage2", "Sig2Birth": "sig2birth_min",
}
REC_TYPE = {1: "ultrasound", 2: "scalp ECG (FECG)", 12: "mixed US then FECG"}


def data_dir(root=CTU_DIR):
    """Folder holding the .hea/.dat files (inside the extracted archive)."""
    root = Path(root)
    hits = sorted(root.rglob("1001.hea"))
    if not hits:
        raise FileNotFoundError(f"CTU-UHB not found under {root}. Run `python scripts/v2/download_data.py ctu`.")
    return hits[0].parent


def extract_zip(root=CTU_DIR):
    root = Path(root)
    z = root / "ctu-uhb.zip"
    with zipfile.ZipFile(z) as f:
        base = root.resolve()
        for m in f.infolist():
            t = (root / m.filename).resolve()
            if base not in t.parents and t != base:
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
        f.extractall(root)


def read_header(path):
    lines = Path(path).read_text().splitlines()
    rec, nsig, fs, nsamp = lines[0].split()[:4]
    sigs = []
    for ln in lines[1: 1 + int(nsig)]:
        p = ln.split()
        m = re.match(r"([\d.]+)(?:\((-?\d+)\))?", p[2])  # gain(baseline)/units
        adc_zero = int(p[4]) if len(p) > 4 else 0
        base = int(m.group(2)) if m.group(2) is not None else adc_zero  # WFDB: baseline defaults to ADC zero
        sigs.append({"file": p[0], "fmt": int(p[1]), "gain": float(m.group(1)), "baseline": base, "name": p[-1]})
    info = {}
    for ln in lines[1 + int(nsig):]:
        if not ln.startswith("#"):
            continue
        key, v = ln[1:14].strip(), ln[14:].strip()  # fixed-width "#Key<pad to 13>value"
        if key in CLINICAL:
            try:
                v = float(v)
            except ValueError:
                v = np.nan
            info[CLINICAL[key]] = v
    return {"record": rec, "nsig": int(nsig), "fs": float(fs), "n_samples": int(nsamp), "signals": sigs, "clinical": info}


def read_record(record, root=None):
    """Raw (fhr, uc) float arrays in bpm / toco units; 0 means signal loss (left as 0)."""
    d = data_dir(root or CTU_DIR)
    h = read_header(d / f"{record}.hea")
    raw = np.fromfile(d / h["signals"][0]["file"], dtype="<i2")
    raw = raw[: h["n_samples"] * h["nsig"]].reshape(-1, h["nsig"])
    out = {}
    for i, s in enumerate(h["signals"]):
        out[s["name"]] = (raw[:, i].astype(float) - s["baseline"]) / s["gain"]
    return out["FHR"], out["UC"]


def load(root=None):
    """Metadata + harmonised labels, one row per recording."""
    d = data_dir(root or CTU_DIR)
    rows = []
    for hea in sorted(d.glob("*.hea")):
        if not hea.stem.isdigit():
            continue
        h = read_header(hea)
        row = {"record_id": f"ctu_{h['record']}", "record": h["record"], "dataset": "CTU-UHB",
               "fs": h["fs"], "n_samples": h["n_samples"], "duration_s": h["n_samples"] / h["fs"]}
        row.update(h["clinical"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df["group_id"] = df["record_id"]  # one recording per delivery
    df["rec_type_name"] = df["rec_type"].map(REC_TYPE)
    lab = labels.from_outcomes(ph=df["ph"], bdecf=df["bdecf"], apgar1=df["apgar1"], apgar5=df["apgar5"], index=df.index)
    for c in labels.LABEL_COLUMNS:
        df[c] = lab[c]
    return df
