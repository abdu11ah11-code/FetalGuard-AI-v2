"""Focal loss (Lin et al. 2017) as a LightGBM custom objective, binary and multiclass.

    FL(p_y) = -alpha_y * (1 - p_y)^gamma * log(p_y)

with p the softmax (multiclass) or sigmoid (binary) of the raw scores. alpha is the balanced class
weight (n / (k * n_c)), so focal loss is compared on top of the same class weighting.
Gradient and Hessian with respect to each raw score are taken by central finite differences of the
per-row loss. That is exact to O(eps^2), vectorised, and avoids error-prone closed forms; the
Hessian is floored at a small positive value as LightGBM requires.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-3


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _loss(z, y, alpha, gamma):
    """z: (n, k) logits (k=1 means binary with an implicit 0 logit)."""
    if z.shape[1] == 1:
        z = np.c_[np.zeros(len(z)), z[:, 0]]
    p = np.clip(_softmax(z)[np.arange(len(y)), y], 1e-12, 1.0)
    return -alpha[y] * (1 - p) ** gamma * np.log(p)


def make_objective(y_train, gamma=2.0):
    y_train = np.asarray(y_train, int)
    k = int(y_train.max()) + 1
    counts = np.bincount(y_train, minlength=k)
    alpha = len(y_train) / (k * np.maximum(counts, 1))

    def objective(raw, data):
        """lgb.train calling convention: (raw scores, Dataset)."""
        y = np.asarray(data.get_label(), int)
        z = np.asarray(raw, float)
        z = z.reshape(len(y), -1)
        g = np.zeros_like(z)
        h = np.zeros_like(z)
        base = _loss(z, y, alpha, gamma)
        for j in range(z.shape[1]):
            zp, zm = z.copy(), z.copy()
            zp[:, j] += EPS
            zm[:, j] -= EPS
            lp, lm = _loss(zp, y, alpha, gamma), _loss(zm, y, alpha, gamma)
            g[:, j] = (lp - lm) / (2 * EPS)
            h[:, j] = (lp - 2 * base + lm) / EPS ** 2
        h = np.maximum(h, 1e-6)
        if z.shape[1] == 1:
            return g[:, 0], h[:, 0]
        return g, h

    return objective, k


def raw_to_proba(raw, k):
    raw = np.asarray(raw, float)
    if k == 2:
        p1 = 1 / (1 + np.exp(-raw.reshape(-1)))
        return np.c_[1 - p1, p1]
    return _softmax(raw.reshape(len(raw), k))


class FocalLGBM:
    """Minimal estimator: LightGBM with focal loss, returns calibrated-shape probabilities."""

    def __init__(self, gamma=2.0, **params):
        self.gamma = gamma
        self.params = params

    def fit(self, X, y):
        import lightgbm as lgb

        obj, self.k = make_objective(y, self.gamma)
        p = {k: v for k, v in self.params.items() if k not in ("class_weight",)}
        n_est = p.pop("n_estimators", 300)
        lr = p.pop("learning_rate", 0.05)
        booster_params = {"objective": obj, "learning_rate": lr, "verbose": -1, "seed": 42,
                          "num_class": self.k if self.k > 2 else 1, **p}
        if "subsample" in booster_params:
            booster_params["bagging_fraction"] = booster_params.pop("subsample")
            booster_params["bagging_freq"] = booster_params.pop("subsample_freq", 1)
        if "colsample_bytree" in booster_params:
            booster_params["feature_fraction"] = booster_params.pop("colsample_bytree")
        if "min_child_samples" in booster_params:
            booster_params["min_data_in_leaf"] = booster_params.pop("min_child_samples")
        # start from the log-odds / log-priors so early trees are not spent on the intercept
        counts = np.bincount(np.asarray(y, int), minlength=self.k) + 1
        if self.k == 2:
            init = np.full(len(y), np.log(counts[1] / counts[0]))
        else:
            init = np.tile(np.log(counts / counts.sum()), (len(y), 1))
        ds = lgb.Dataset(X, label=y, init_score=init, free_raw_data=False)
        self.booster = lgb.train(booster_params, ds, num_boost_round=n_est)
        self.init = init[0]
        return self

    def predict_proba(self, X):
        raw = self.booster.predict(X, raw_score=True)
        raw = np.asarray(raw, float)
        if self.k > 2:
            raw = raw.reshape(len(X), self.k) + self.init
        else:
            raw = raw + self.init
        return raw_to_proba(raw, self.k)
