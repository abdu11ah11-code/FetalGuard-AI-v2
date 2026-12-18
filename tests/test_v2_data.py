"""Tests for v2 loaders, label mapping and grouped splits."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fetalguard import labels, splits
from fetalguard.data import ctu_uhb, uci
from fetalguard.paths import SPLITS, UCI_XLS


# --------------------------------------------------------------------------- labels
def test_uci_nsp_mapping():
    lab = labels.from_uci_nsp([1, 2, 3, np.nan])
    assert lab["y_ctg3"].tolist()[:3] == [0, 1, 2]
    assert lab["y_ctg_abn"].tolist()[:3] == [0, 1, 1]
    assert lab["y_ctg_path"].tolist()[:3] == [0, 0, 1]
    assert lab.iloc[3][["y_ctg3", "y_ctg_abn", "y_ctg_path"]].isna().all()


def test_outcome_thresholds_and_missing():
    ph = pd.Series([7.30, 7.04, 7.10, np.nan])
    bd = pd.Series([4.0, 13.0, 12.5, 5.0])
    ap5 = pd.Series([9, 6, 7, np.nan])
    lab = labels.from_outcomes(ph=ph, bdecf=bd, apgar5=ap5)
    assert lab["y_acidemia"].tolist()[:3] == [0, 1, 0]
    assert lab["y_acidemia715"].tolist()[:3] == [0, 1, 1]
    assert lab["y_metabolic"].tolist()[:3] == [0, 1, 0]   # 7.10 is not < 7.05 even with BDecf 12.5
    assert lab["y_apgar5_low"].tolist()[:3] == [0, 1, 0]  # Apgar 7 is not low
    assert np.isnan(lab.loc[3, "y_acidemia"])
    assert lab["y_adverse"].tolist()[:3] == [0, 1, 0]
    assert np.isnan(lab.loc[3, "y_adverse"])               # every input missing -> unknown, not 0


# --------------------------------------------------------------------------- splits
def _toy(n_groups=60, per=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        y = int(rng.random() < 0.3)
        for k in range(per):
            rows.append({"record_id": f"r{g}_{k}", "group_id": f"g{g}", "y": y})
    return pd.DataFrame(rows)


def test_make_splits_grouped_and_complete():
    df = _toy()
    sp = splits.make_splits(df, "y")
    assert len(sp) == len(df)
    assert splits.assert_no_leakage(sp)
    assert set(sp.loc[sp.split == "dev", "fold"]) == {0, 1, 2, 3, 4}
    assert (sp.loc[sp.split == "test", "fold"] == -1).all()
    assert 0.12 < (sp.split == "test").mean() < 0.28


def test_leakage_detected():
    df = _toy()
    sp = splits.make_splits(df, "y")
    bad = sp.copy()
    i = bad.index[bad.split == "dev"][0]
    g = bad.loc[i, "group_id"]
    bad.loc[(bad.group_id == g), "split"] = ["dev"] + ["test"] * (int((bad.group_id == g).sum()) - 1)
    with pytest.raises(splits.LeakageError):
        splits.assert_no_leakage(bad)


@pytest.mark.parametrize("name", ["uci", "ctu_uhb", "jnu"])
def test_saved_splits_have_no_leakage(name):
    p = SPLITS / f"{name}.csv"
    if not p.exists():
        pytest.skip(f"{p} not built")
    assert splits.assert_no_leakage(pd.read_csv(p))


# --------------------------------------------------------------------------- UCI
def test_uci_loader_exam_grouping():
    if not UCI_XLS.exists():
        pytest.skip("CTG.xls not downloaded")
    df = uci.load()
    assert len(df) == 2126
    assert df["group_id"].nunique() == 352
    # Kaggle per-second rates are the xls counts divided by the segment length in seconds
    assert np.allclose(df["AC_count"] / df["duration_s"], df["AC"], atol=6e-4)
    assert df["y_ctg3"].value_counts().to_dict() == {0: 1655, 1: 295, 2: 176}


# --------------------------------------------------------------------------- CTU-UHB reader
def _write_wfdb(folder: Path, rec="1001", n=400):
    fhr = (np.r_[np.full(n // 2, 140.25), np.zeros(n // 2)] * 100).astype("<i2")
    uc = (np.linspace(5, 60, n) * 100).astype("<i2")
    np.c_[fhr, uc].astype("<i2").tofile(folder / f"{rec}.dat")
    (folder / f"{rec}.hea").write_text(
        f"{rec} 2 4 {n}\n"
        f"{rec}.dat 16 100/bpm 12 0 14025 0 0 FHR\n"
        f"{rec}.dat 16 100/nd 12 0 500 0 0 UC\n"
        "#----- Additional parameters for record 1001\n"
        "#-- Outcome measures\n"
        "#pH           7.14\n"
        "#BDecf        8.14\n"
        "#Apgar1       6\n"
        "#Apgar5       8\n"
        "#Gest. weeks  37\n"
        "#Rec. type    1\n"
    )


def test_ctu_reader_and_header(tmp_path):
    _write_wfdb(tmp_path)
    fhr, uc = ctu_uhb.read_record("1001", tmp_path)
    assert fhr[0] == pytest.approx(140.25) and fhr[-1] == 0
    assert uc[-1] == pytest.approx(60, abs=0.01)
    df = ctu_uhb.load(tmp_path)
    r = df.iloc[0]
    assert r.ph == pytest.approx(7.14) and r.apgar1 == 6 and r.gest_weeks == 37
    assert r.y_acidemia == 0 and r.y_acidemia715 == 1 and r.y_apgar1_low == 1 and r.y_apgar5_low == 0
    assert r.duration_s == 100


def test_ctu_reader_matches_wfdb_package():
    wfdb = pytest.importorskip("wfdb")
    try:
        d = ctu_uhb.data_dir()
    except FileNotFoundError:
        pytest.skip("CTU-UHB not downloaded")
    rec = wfdb.rdrecord(str(d / "1001"))
    fhr, uc = ctu_uhb.read_record("1001")
    assert np.allclose(rec.p_signal[:, 0], fhr, equal_nan=True)
    assert np.allclose(rec.p_signal[:, 1], uc, equal_nan=True)


# --------------------------------------------------------------------------- FHRMA reader
def test_fhrma_reader_roundtrip(tmp_path):
    from fetalguard.data import fhrma
    n = 10
    rec = np.zeros((n, 6), np.uint8)
    u16 = rec.view("<u2").reshape(n, 3)
    u16[:, 0] = np.arange(n) * 4 + 560        # FHR1 = 140 + i bpm
    u16[:, 1] = 0
    rec[:, 4] = 40                             # TOCO = 20
    p = tmp_path / "x.fhr"
    p.write_bytes(b"\x00\x00\x00\x00" + rec.tobytes())
    f1, f2, toco = fhrma.read_fhr(p)
    assert f1[0] == 140 and f1[-1] == 149 and (f2 == 0).all() and (toco == 20).all()
