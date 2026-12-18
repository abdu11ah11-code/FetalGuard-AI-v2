"""Classical feature models for Phase 2, step 1.

Tasks (Phase 1 decision 1)
    uci   3-class NSP (Normal / Suspect / Pathological), all 21 UCI features (UCI-only model)
    jnu   expert FIGO Normal vs Abnormal, raw-signal features
    ctu   umbilical-artery pH < 7.05, raw-signal features of the last 30 minutes (decision 3)

Raw-signal feature set = FIGO / NICE features + the UCI columns that reproduce from raw signals
(decision 2 drops MLTV, Variance, Nmax, Nzeros and FM). Signal-quality columns are left out of the
main models because quality is confounded with the label (Phase 1 report); a "+quality" variant
measures that effect.

Models: logistic regression, SVM (RBF), random forest, XGBoost, LightGBM. All use balanced class
weights (step 2 compares imbalance strategies). Missing values are median-imputed inside the
pipeline (fitted on training folds only); LR and SVM also standardise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from ..features.uci_compat import UCI_FEATURES
from ..paths import PROCESSED, SEED, SPLITS

REPRODUCIBLE_UCI = ["LB", "AC", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV",
                    "Width", "Min", "Max", "Mode", "Mean", "Median", "Tendency"]
FIGO_COLS = [
    "baseline_bpm", "baseline_sd_bpm", "accel_per_10min", "decel_per_10min",
    "n_decel_early", "n_decel_late", "n_decel_variable", "n_decel_prolonged", "n_decel_unmatched",
    "max_decel_depth_bpm", "max_decel_duration_s", "decel_area_bpm_min", "contractions_per_10min",
    "matched_decels_per_contraction", "var_amp_median_bpm", "var_reduced_min", "var_increased_min",
    "var_normal_frac", "stv_ms", "ltv_ms", "sinusoidal_min", "rule_class",
]
QUALITY_COLS = ["quality", "fhr_missing_frac", "fhr_mhr_frac", "fhr_interp_frac", "uc_quality"]
MODELS = ["LogReg", "SVM", "RandomForest", "XGBoost", "LightGBM"]

TASKS = {
    "uci": {"table": "uci_table.csv", "split": "uci.csv", "label": "y_ctg3", "classes": ["Normal", "Suspect", "Pathological"]},
    "jnu": {"table": "jnu_table.csv", "split": "jnu.csv", "label": "y_ctg_abn", "classes": ["Normal", "Abnormal"]},
    "ctu": {"table": "ctu_uhb_table.csv", "split": "ctu_uhb.csv", "label": "y_acidemia", "classes": ["pH>=7.05", "pH<7.05"]},
}


def feature_columns(task, with_quality=False):
    if task == "uci":
        return list(UCI_FEATURES)
    p = "last30_" if task == "ctu" else ""
    cols = [f"{p}figo_{c}" for c in FIGO_COLS] + [f"{p}uci_{c}" for c in REPRODUCIBLE_UCI]
    if with_quality:
        cols += [f"{p}q_{c}" for c in QUALITY_COLS]
    return cols


def load_task(task, with_quality=False):
    """Return X, y, groups, split frame (aligned) for a task; rows without a label are dropped."""
    t = TASKS[task]
    df = pd.read_csv(PROCESSED / t["table"], low_memory=False)
    sp = pd.read_csv(SPLITS / t["split"])
    df = df.merge(sp[["record_id", "split", "fold"]], on="record_id")
    df = df[df[t["label"]].notna()].reset_index(drop=True)
    cols = feature_columns(task, with_quality)
    X = df[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    y = df[t["label"]].astype(int).to_numpy()
    return X, y, df["group_id"].to_numpy(), df[["record_id", "group_id", "split", "fold"]]


# --------------------------------------------------------------------------- search spaces
def suggest(trial, name, n_classes):
    if name == "LogReg":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if name == "SVM":
        return {"C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                "gamma": trial.suggest_float("gamma", 1e-4, 1e0, log=True)}
    if name == "RandomForest":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
                "max_depth": trial.suggest_int("max_depth", 4, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                "max_features": trial.suggest_float("max_features", 0.2, 1.0)}
    if name == "XGBoost":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "LightGBM":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
                "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    raise ValueError(name)


def build(name, params, n_classes, seed=SEED):
    imp = SimpleImputer(strategy="median")
    if name == "LogReg":
        return make_pipeline(imp, StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000, **params))
    if name == "SVM":
        return make_pipeline(imp, StandardScaler(), SVC(class_weight="balanced", probability=False, random_state=seed, **params))
    if name == "RandomForest":
        return make_pipeline(imp, RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=seed, **params))
    if name == "XGBoost":
        from xgboost import XGBClassifier
        obj = {"objective": "multi:softprob"} if n_classes > 2 else {"objective": "binary:logistic"}
        return XGBClassifier(tree_method="hist", n_jobs=8, random_state=seed, verbosity=0, **obj, **params)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(class_weight="balanced", n_jobs=8, random_state=seed, verbose=-1, **params)
    raise ValueError(name)


def fit(model, name, X, y):
    if name == "XGBoost":  # no class_weight argument: use balanced sample weights
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model


def scores(model, X):
    """Continuous scores: probabilities (n, k) when available, else a softmax of the SVM decision function."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    d = model.decision_function(X)
    if d.ndim == 1:
        p1 = 1 / (1 + np.exp(-d))
        return np.c_[1 - p1, p1]
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
