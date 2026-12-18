"""Ground-truth tests for v2 preprocessing, quality scoring and FIGO / UCI feature extraction."""
import numpy as np
import pytest

from fetalguard.features import figo, uci_compat
from fetalguard.pipeline import process_record
from fetalguard.signal import preprocess as pp
from fetalguard.signal import quality
from fetalguard.synthetic import add_artifacts, make_trace

FS = 4.0


def test_resample_integer_and_fractional():
    x = np.arange(80, dtype=float)
    y = pp.resample(x, 8, 4)
    assert len(y) == 40 and y[0] == pytest.approx(0.5)
    z = pp.resample(np.ones(40), 2, 4)
    assert np.allclose(z, 1) and len(z) == 79


def test_resample_keeps_gaps():
    x = np.ones(40)
    x[10:20] = np.nan
    y = pp.resample(x, 2, 4)
    assert np.isnan(y[25]) and not np.isnan(y[5])


def test_short_gap_interpolated_long_gap_kept():
    fhr, _, _ = make_trace(minutes=20, seed=1)
    raw = add_artifacts(fhr, gaps=[(100, 10), (400, 60)])
    x, code = pp.preprocess_fhr(raw)
    assert not np.isnan(x[int(105 * FS)])
    assert code[int(105 * FS)] == pp.INTERPOLATED
    assert np.isnan(x[int(430 * FS)])
    assert code[int(430 * FS)] == pp.MISSING


def test_spikes_removed():
    fhr, _, _ = make_trace(minutes=20, seed=2)
    raw = add_artifacts(fhr, spikes=[200, 500, 800])
    x, code = pp.preprocess_fhr(raw)
    for s in (200, 500, 800):
        seg = slice(int(s * FS), int((s + 1) * FS))
        assert np.all(np.isin(code[seg], [pp.SPIKE, pp.INTERPOLATED]))
        assert np.nanmax(np.abs(x[seg] - fhr[seg])) < 10


def test_halving_and_mhr_plateau_flagged():
    fhr, _, _ = make_trace(minutes=30, baseline=145, seed=3)
    raw = add_artifacts(fhr, halving=[(600, 20)], mhr=[(1200, 60, 85)])
    _, code = pp.preprocess_fhr(raw)
    assert np.mean(code[int(605 * FS): int(615 * FS)] == pp.MHR_SUSPECT) > 0.8
    assert np.mean(code[int(1210 * FS): int(1250 * FS)] == pp.MHR_SUSPECT) > 0.8


def test_true_deceleration_not_flagged_as_mhr():
    fhr, _, _ = make_trace(minutes=30, baseline=140, decels=[(900, 60, 40)], seed=4)
    _, code = pp.preprocess_fhr(fhr)
    assert np.mean(code[int(880 * FS): int(920 * FS)] == pp.MHR_SUSPECT) == 0


def test_quality_score_reflects_loss():
    fhr, uc, _ = make_trace(minutes=20, seed=5)
    clean = pp.preprocess(fhr, uc)
    lossy = pp.preprocess(add_artifacts(fhr, gaps=[(0, 400)]), uc)
    q_clean = quality.recording_quality(clean.fhr_code)
    q_lossy = quality.recording_quality(lossy.fhr_code)
    assert q_clean["quality"] > 0.95 and q_clean["quality_grade"] == "good"
    assert q_lossy["quality"] < 0.75
    seg = quality.segment_quality(lossy.fhr_code)
    assert seg.loc[0, "grade"] == "poor" and seg.iloc[-1]["grade"] == "good"


def test_baseline_recovered():
    fhr, _, _ = make_trace(minutes=30, baseline=133, accels=[(400, 40, 25)], decels=[(1200, 40, 30)], seed=6)
    lb, _ = figo.global_baseline(fhr)
    assert abs(lb - 133) <= 2


def test_accelerations_and_decelerations_counted_and_typed():
    ctx = [(300 + 180 * i, 60, 40) for i in range(8)]
    late = [(p + 35, 70, 25) for p, _, _ in ctx[:4]]              # nadir 35 s after contraction peak
    accels = [(1500, 40, 25), (1700, 40, 25)]
    fhr, uc, _ = make_trace(minutes=40, baseline=140, accels=accels, decels=late, contractions=ctx, seed=7)
    f, ev, cx = figo.extract(fhr, uc, return_events=True)
    assert f["n_accel"] == 2
    assert f["n_decel"] == 4
    assert f["n_contractions"] == 8
    assert f["n_decel_late"] >= 3


def test_variable_and_prolonged_typing():
    fhr, uc, _ = make_trace(minutes=40, baseline=140, decels=[(600, 30, 40), (1500, 260, 40)], seed=8)
    fhr[int(585 * FS): int(600 * FS)] = np.linspace(140, 100, int(15 * FS))  # sharp V onset
    _, ev, _ = figo.extract(fhr, uc, return_events=True)
    kinds = sorted(e.subtype for e in ev if e.kind == "deceleration")
    assert "prolonged" in kinds and "variable" in kinds


def test_reduced_variability_and_figo_class():
    flat, uc, _ = make_trace(minutes=70, baseline=140, var_amp=2.0, seed=9)
    f = figo.extract(flat, uc)
    assert f["var_reduced_min"] > 50
    cls, reasons = figo.figo_class(f)
    assert cls == 2 and any("reduced variability" in r for r in reasons)
    normal, uc2, _ = make_trace(minutes=40, baseline=140, var_amp=12.0, accels=[(600, 40, 25)], seed=10)
    cls2, _ = figo.figo_class(figo.extract(normal, uc2))
    assert cls2 == 0


def test_bradycardia_pathological():
    fhr, uc, _ = make_trace(minutes=40, baseline=92, seed=11)
    cls, reasons = figo.figo_class(figo.extract(fhr, uc))
    assert cls == 2 and "baseline" in reasons[0]


def test_dawes_redman_stv_scales_with_variability():
    lo, _, _ = make_trace(minutes=30, var_amp=2, seed=12)
    hi, _, _ = make_trace(minutes=30, var_amp=15, seed=12)
    assert figo.extract(lo)["stv_ms"] < figo.extract(hi)["stv_ms"]


def test_uci_compat_columns_and_units():
    fhr, uc, _ = make_trace(minutes=40, baseline=138, accels=[(600, 40, 25)], decels=[(1400, 200, 35)], seed=13)
    u = uci_compat.extract(fhr, uc)
    assert list(u) == uci_compat.UCI_FEATURES
    assert u["LB"] == pytest.approx(138, abs=2)
    assert u["AC"] == pytest.approx(1 / (40 * 60), rel=0.05)
    assert u["DP"] > 0 and u["DL"] == 0 and u["DS"] == 0   # 200 s FWHM -> 120-300 s = prolonged (SisPorto)
    assert np.isnan(u["FM"])
    assert 0 <= u["ASTV"] <= 100 and 0 <= u["ALTV"] <= 100
    assert u["Min"] <= u["Mode"] <= u["Max"]


def test_process_record_end_to_end_with_windows():
    fhr, uc, _ = make_trace(minutes=60, seed=14)
    row, p = process_record(add_artifacts(fhr, gaps=[(100, 5)]), uc, windows=("all", "last30"))
    assert row["q_quality"] > 0.9
    assert "last30_figo_baseline_bpm" in row and "uci_LB" in row
    assert row["figo_rule_class"] in (0, 1, 2)


def test_process_record_resamples_8hz():
    fhr, uc, _ = make_trace(minutes=20, fs=8.0, seed=15)
    row, p = process_record(fhr, uc, fs_in=8.0)
    assert p.fs == 4.0 and len(p.fhr) == 20 * 60 * 4
    assert row["figo_baseline_bpm"] == pytest.approx(140, abs=2)


def test_decel_merge_joins_split_deceleration():
    import numpy as np
    from fetalguard.features import figo
    fs = 4
    fhr = np.full(fs * 600, 140.0)
    fhr[fs * 100:fs * 130] = 115.0   # 30 s dip
    fhr[fs * 136:fs * 166] = 115.0   # second dip after a 6 s partial recovery
    base = np.full_like(fhr, 140.0)
    dec = lambda **k: [e for e in figo.detect_events(fhr, base, **k) if e.kind == "deceleration"]  # noqa: E731
    assert len(dec()) == 2
    merged = dec(decel_merge_s=15)
    assert len(merged) == 1 and merged[0].duration_s > 60
    assert dec(decel_amp=30) == []
    assert len(dec(**figo.DECEL_REFINED)) == 1


def test_feature_extraction_uses_figo_rule_by_default():
    import os
    from fetalguard.features import figo
    if os.environ.get("FETALGUARD_DECEL", "").lower() != "refined":
        assert figo.DECEL_DEFAULT == figo.DECEL_FIGO
