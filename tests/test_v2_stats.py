import numpy as np
from sklearn.metrics import roc_auc_score

from fetalguard.stats import calibration, delong_ci, delong_test


def _data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s1 = y + rng.normal(0, 1.0, n)
    s2 = y + rng.normal(0, 2.0, n)
    return y, s1, s2


def test_delong_auc_matches_sklearn_with_ties():
    y, s1, _ = _data()
    s1 = np.round(s1, 1)  # force ties
    auc, lo, hi = delong_ci(y, s1)
    assert abs(auc - roc_auc_score(y, s1)) < 1e-12
    assert lo < auc < hi


def test_delong_identical_scores_not_significant():
    y, s1, _ = _data(1)
    r = delong_test(y, s1, s1)
    assert r["diff"] == 0 and r["p"] == 1.0


def test_delong_detects_clear_difference():
    y, s1, s2 = _data(2, n=600)
    r = delong_test(y, s1, s2)
    assert r["diff"] > 0 and r["p"] < 0.05 and r["ci_lo"] > 0


def test_delong_against_reference_value():
    # Hand-checked small case: AUCs 0.75 / 0.5 (pROC gives the same AUCs)
    y = np.array([0, 0, 1, 1])
    r = delong_test(y, np.array([0.1, 0.4, 0.35, 0.8]), np.array([0.5, 0.5, 0.5, 0.5]))
    assert abs(r["auc1"] - 0.75) < 1e-12 and abs(r["auc2"] - 0.5) < 1e-12


def test_calibration_perfect_and_biased():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert calibration(y, p)["ece"] < 0.02
    biased = calibration(y, np.clip(p + 0.3, 0, 1))
    assert biased["ece"] > 0.2 and biased["mean_predicted"] > biased["observed_rate"]
