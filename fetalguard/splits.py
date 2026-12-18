"""Grouped splits: no pregnancy / patient / source exam ever appears on both sides.

``make_splits`` assigns every record to
    * a held-out test set (``test_size`` of the *groups*, stratified on the label), and
    * one of ``n_folds`` cross-validation folds inside the remaining development set,
using ``StratifiedGroupKFold`` so class balance is kept as far as the grouping allows.
The result is a DataFrame (record_id, group_id, split, fold) saved under data/splits/ and loaded
by every later phase, so all models see exactly the same partitions.

``assert_no_leakage`` is called after every split and in the test-suite.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .paths import SEED, SPLITS


class LeakageError(AssertionError):
    pass


def make_splits(df, label_col, group_col="group_id", id_col="record_id", n_folds=5, test_size=0.2, seed=SEED):
    d = df[[id_col, group_col, label_col]].copy()
    y = d[label_col].fillna(-1).astype(int).to_numpy()
    g = d[group_col].astype(str).to_numpy()

    # 1) held-out test: take the fold(s) of a StratifiedGroupKFold closest to test_size
    k = max(2, int(round(1 / test_size)))
    outer = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(outer.split(np.zeros(len(d)), y, g))
    d["split"] = "dev"
    d.iloc[test_idx, d.columns.get_loc("split")] = "test"

    # 2) CV folds inside dev
    d["fold"] = -1
    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, va) in enumerate(inner.split(np.zeros(len(dev_idx)), y[dev_idx], g[dev_idx])):
        d.iloc[dev_idx[va], d.columns.get_loc("fold")] = f
    assert_no_leakage(d, group_col)
    return d[[id_col, group_col, "split", "fold"]]


def assert_no_leakage(splits, group_col="group_id"):
    """Raise LeakageError if a group is in both dev and test, or in two CV folds."""
    s = splits
    both = set(s.loc[s.split == "test", group_col]) & set(s.loc[s.split == "dev", group_col])
    if both:
        raise LeakageError(f"{len(both)} groups in both dev and test, e.g. {sorted(both)[:3]}")
    dev = s[s.split == "dev"]
    multi = dev.groupby(group_col)["fold"].nunique()
    if (multi > 1).any():
        raise LeakageError(f"{int((multi > 1).sum())} groups span several CV folds")
    return True


def summarise(splits, labels, label_col):
    m = splits.merge(labels[["record_id", label_col]], on="record_id")
    m["part"] = np.where(m.split == "test", "test", "fold " + m.fold.astype(str))
    tab = pd.crosstab(m.part, m[label_col].fillna(-1).astype(int), margins=True)
    tab["groups"] = m.groupby("part")["group_id"].nunique().reindex(tab.index).fillna(m.group_id.nunique()).astype(int)
    return tab


def save(splits, name, out_dir=SPLITS):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.csv"
    splits.to_csv(p, index=False)
    return p


def load(name, out_dir=SPLITS):
    return pd.read_csv(Path(out_dir) / f"{name}.csv")
