"""Tests for Phase 2 model code: focal loss, metrics and the classical model factory."""
import numpy as np
import pytest
from sklearn.datasets import make_classification

from fetalguard import metrics
from fetalguard.models import classical as C
from fetalguard.models.focal import FocalLGBM, _softmax, make_objective


class _D:
    def __init__(self, y):
        self.y = np.asarray(y, float)

    def get_label(self):
        return self.y


def test_focal_gamma0_equals_weighted_cross_entropy_gradient():
    y = np.array([0, 1, 2, 0, 2])
    obj, k = make_objective(y, gamma=0.0)
    z = np.random.default_rng(0).normal(size=(5, 3))
    g, h = obj(z, _D(y))
    alpha = len(y) / (3 * np.bincount(y))
    expect = alpha[y][:, None] * (_softmax(z) - np.eye(3)[y])
    assert np.allclose(g, expect, atol=1e-6)
    assert (h > 0).all()


def test_focal_downweights_easy_examples():
    y = np.array([1, 1])
    obj, _ = make_objective(np.array([0, 1]), gamma=2.0)
    g, _ = obj(np.array([4.0, 0.1]), _D(y))  # binary raw logits: confident vs uncertain positive
    assert abs(g[0]) < abs(g[1]) / 10


@pytest.mark.parametrize("n_classes,weights", [(2, [0.9]), (3, [0.8, 0.13])])
def test_focal_lgbm_learns(n_classes, weights):
    X, y = make_classification(1500, 8, n_informative=5, n_classes=n_classes, weights=weights, random_state=0)
    m = FocalLGBM(gamma=2.0, n_estimators=100, learning_rate=0.1, num_leaves=15).fit(X[:1000], y[:1000])
    p = m.predict_proba(X[1000:])
    assert p.shape == (500, n_classes) and np.allclose(p.sum(1), 1)
    auc = metrics.compute(y[1000:], p)["roc_auc" if n_classes == 2 else "roc_auc_ovr"]
    assert auc > 0.85


def test_metrics_binary_and_bootstrap():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    s = np.clip(y * 0.4 + rng.normal(0.3, 0.2, 400), 0, 1)
    p = np.c_[1 - s, s]
    m = metrics.compute(y, p)
    assert 0.8 < m["roc_auc"] <= 1 and 0 <= m["sens_at_15fpr"] <= 1
    ci = metrics.grouped_bootstrap(y, p, np.arange(400) // 2, n=200)
    lo, hi = ci["roc_auc"][1], ci["roc_auc"][2]
    assert lo <= m["roc_auc"] <= hi


def test_sens_at_fpr_perfect_and_random():
    y = np.r_[np.zeros(100), np.ones(100)]
    assert metrics.sens_at_fpr(y, y) == pytest.approx(1.0)
    assert metrics.sens_at_fpr(y, np.zeros(200)) <= 0.15 + 1e-9


@pytest.mark.parametrize("name", C.MODELS)
def test_classical_factory_fits(name):
    X, y = make_classification(300, 6, n_classes=3, n_informative=4, random_state=0)
    X[::17, 2] = np.nan
    params = {"LogReg": {"C": 1.0}, "SVM": {"C": 1.0, "gamma": 0.1}, "RandomForest": {"n_estimators": 50, "max_depth": 5,
              "min_samples_leaf": 2, "max_features": 0.5}, "XGBoost": {"n_estimators": 50, "max_depth": 3},
              "LightGBM": {"n_estimators": 50, "num_leaves": 7}}[name]
    m = C.fit(C.build(name, params, 3), name, X, y)
    p = C.scores(m, X)
    assert p.shape == (300, 3) and np.allclose(p.sum(1), 1, atol=1e-6)


def test_feature_sets_exclude_unreproducible_uci_columns():
    cols = C.feature_columns("jnu")
    for bad in ("MLTV", "Variance", "Nmax", "Nzeros", "FM"):
        assert f"uci_{bad}" not in cols
    assert all(c.startswith("last30_") for c in C.feature_columns("ctu"))
    assert not any("q_" in c for c in C.feature_columns("ctu"))
