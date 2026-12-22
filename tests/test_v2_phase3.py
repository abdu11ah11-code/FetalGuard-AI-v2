"""Phase 3 helpers: conformal sets, multiple-comparison tools and the shortcut-free window."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from fetalguard import conformal
from fetalguard.shortcut import last_monitored_end, monitored_window
from fetalguard.signal.preprocess import FS, MISSING, OK
from fetalguard.stats import bootstrap_ci, holm, stratified_auc, wilson

HZ = int(FS)


def _proba(rng, n):
    y = rng.choice(3, n, p=[0.75, 0.15, 0.10])
    z = rng.normal(0, 1, (n, 3))
    z[np.arange(n), y] += 1.5
    e = np.exp(z)
    return e / e.sum(1, keepdims=True), y


def test_conformal_covers_every_class_on_new_data():
    rng = np.random.default_rng(0)
    q = conformal.fit(*_proba(rng, 6000), alpha=0.1)
    p, y = _proba(rng, 6000)
    s = conformal.summarise(conformal.predict_sets(p, q), y)
    assert all(abs(c - 0.9) < 0.03 for c in s["coverage_per_class"])
    assert s["single"] + s["multiple"] + s["empty"] == pytest.approx(1)


def test_conformal_never_rules_out_a_class_it_has_too_few_cases_of():
    p = np.array([[0.9, 0.1]] * 50 + [[0.4, 0.6]] * 3)
    q = conformal.fit(p, [0] * 50 + [1] * 3, alpha=0.05)
    assert np.isinf(q[1]) and conformal.predict_sets([[1.0, 0.0]], q)[0, 1]


def test_holm_known_values_and_order():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_wilson_matches_published_example():
    lo, hi = wilson(26, 40)
    assert (round(lo, 2), round(hi, 2)) == (0.50, 0.78)


def test_stratified_auc_ignores_a_score_that_only_knows_the_stratum():
    rng = np.random.default_rng(1)
    strata = rng.integers(0, 2, 4000)
    y = (rng.random(4000) < np.where(strata, 0.6, 0.1)).astype(int)
    s = strata + rng.normal(0, 0.01, 4000)
    assert roc_auc_score(y, s) > 0.7
    assert abs(stratified_auc(y, s, strata) - 0.5) < 0.04


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(0, 1, 300)
    lo, hi = bootstrap_ci(roc_auc_score, y, s, n=200)[-2:]
    assert lo < roc_auc_score(y, s) < hi


def test_last_monitored_end_skips_a_trailing_gap():
    code = np.full(40 * 60 * HZ, OK)
    code[30 * 60 * HZ:] = MISSING
    assert last_monitored_end(code) == 30 * 60 * HZ


def test_monitored_window_is_the_same_with_or_without_a_trailing_gap():
    rng = np.random.default_rng(3)
    fhr = 140 + 5 * np.sin(np.arange(45 * 60 * HZ) / 50) + rng.normal(0, 1, 45 * 60 * HZ)
    gap = np.concatenate([fhr, np.zeros(12 * 60 * HZ)])
    w, _, removed = monitored_window(gap, None)
    w0, _, removed0 = monitored_window(fhr, None)
    assert np.array_equal(w, w0) and len(w) == 30 * 60 * HZ
    assert removed0 < 1 and abs(removed - 12 * 60) < 1
