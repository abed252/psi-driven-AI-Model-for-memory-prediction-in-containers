"""OOM classifiers and rule baselines on the tabular window features.

Learned: logistic regression, random forest, XGBoost — one model per
horizon, class-weighted for the rare positives, tuned on validation PR-AUC
over a small grid that is IDENTICAL for every feature set (pre-registered),
then isotonic-calibrated on validation.

Rules (no training; threshold chosen on validation like every model):
  usage_rule   usage_ratio (last)
  ttl_rule     time until (usage + swap) reaches (limit + swap capacity) by
               linear extrapolation of the window slope; score = -TTL
  psi_rule     PSI some avg10 (last)
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from psi_memory.dataset.features import AGGREGATES
from psi_memory.dataset.signals import feature_set_signals

LEARNED = ("lr", "rf", "xgb")
RULES = ("usage_rule", "ttl_rule", "psi_rule")

GRIDS = {
    "lr": [{"C": 0.1}, {"C": 1.0}],
    "rf": [{"min_samples_leaf": 5, "max_depth": None},
           {"min_samples_leaf": 20, "max_depth": 12}],
    "xgb": [{"max_depth": 3, "n_estimators": 300}, {"max_depth": 6, "n_estimators": 300}],
}


def feature_columns(feature_set: str, normalized: bool = False) -> list[str]:
    return [f"{s}__{a}" for s in feature_set_signals(feature_set, normalized)
            for a in AGGREGATES]


N_JOBS = int(os.environ.get("PSI_N_JOBS", "8"))


def make_classifier(name: str, params: dict, seed: int, pos_weight: float):
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LogisticRegression(
            C=params["C"], class_weight="balanced", max_iter=3000))
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                      n_jobs=N_JOBS, random_state=seed, **params)
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=pos_weight, n_jobs=N_JOBS, random_state=seed,
                             eval_metric="aucpr", verbosity=0, **params)
    raise ValueError(f"unknown classifier {name!r}")


def _clean(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)


class FittedModel:
    """A trained classifier + calibrator for one (feature set, horizon)."""

    def __init__(self, name, model, calibrator, columns, params):
        self.name, self.model, self.calibrator = name, model, calibrator
        self.columns, self.params = columns, params

    def raw_score(self, frame: pd.DataFrame) -> np.ndarray:
        X = _clean(frame[self.columns].to_numpy(dtype=float))
        return self.model.predict_proba(X)[:, 1]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.raw_score(frame)
        return self.calibrator.predict(raw) if self.calibrator is not None else raw


def fit_learned(name: str, train: pd.DataFrame, val: pd.DataFrame, label: str,
                columns: list[str], seed: int) -> FittedModel:
    from sklearn.metrics import average_precision_score

    tr = train[train[label] >= 0]
    va = val[val[label] >= 0]
    y_tr, y_va = tr[label].to_numpy(int), va[label].to_numpy(int)
    X_tr = _clean(tr[columns].to_numpy(dtype=float))
    X_va = _clean(va[columns].to_numpy(dtype=float))
    pos_weight = (len(y_tr) - y_tr.sum()) / max(1, y_tr.sum())
    best = None
    for params in GRIDS[name]:
        model = make_classifier(name, params, seed, pos_weight)
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_va)[:, 1]
        score = average_precision_score(y_va, p) if 0 < y_va.sum() < len(y_va) else 0.0
        if best is None or score > best[0]:
            best = (score, params, model, p)
    _, params, model, p_val = best
    calibrator = None
    if 0 < y_va.sum() < len(y_va):
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(p_val, y_va)
    return FittedModel(name, model, calibrator, columns, params)


def oof_folds(frame: pd.DataFrame, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped (config cell), scenario-stratified folds over a train+val frame."""
    from sklearn.model_selection import StratifiedGroupKFold

    groups = frame["config_cell"].to_numpy()
    strata = frame["scenario"].astype(str).to_numpy()
    n_folds = max(2, min(n_folds, len(set(groups))))
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(frame)), strata, groups))


def fit_learned_oof(name: str, trainval: pd.DataFrame, label: str, columns: list[str],
                    seed: int, n_folds: int = 5) -> tuple[FittedModel, np.ndarray]:
    """Nested validation (D38): out-of-fold scores over train+val select the
    grid point and fit the calibrator; the final model is refit on all of
    train+val. Returns (final model, OOF raw scores aligned to trainval)."""
    from sklearn.metrics import average_precision_score

    y = trainval[label].to_numpy(int)
    X = _clean(trainval[columns].to_numpy(dtype=float))
    folds = oof_folds(trainval, n_folds, seed)
    best = None
    for params in GRIDS[name]:
        oof = np.full(len(trainval), np.nan)
        for fit_idx, pred_idx in folds:
            keep = fit_idx[y[fit_idx] >= 0]
            if len(set(y[keep])) < 2:
                continue
            pos_weight = (len(keep) - y[keep].sum()) / max(1, y[keep].sum())
            model = make_classifier(name, params, seed, pos_weight)
            model.fit(X[keep], y[keep])
            oof[pred_idx] = model.predict_proba(X[pred_idx])[:, 1]
        labeled = (y >= 0) & np.isfinite(oof)
        score = (average_precision_score(y[labeled], oof[labeled])
                 if labeled.any() and 0 < y[labeled].sum() < labeled.sum() else 0.0)
        if best is None or score > best[0]:
            best = (score, params, oof)
    _, params, oof = best
    keep = y >= 0
    pos_weight = (keep.sum() - y[keep].sum()) / max(1, y[keep].sum())
    final = make_classifier(name, params, seed, pos_weight)
    final.fit(X[keep], y[keep])
    labeled = keep & np.isfinite(oof)
    calibrator = None
    if labeled.any() and 0 < y[labeled].sum() < labeled.sum():
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(oof[labeled], y[labeled])
    return FittedModel(name, final, calibrator, columns, params), np.nan_to_num(oof, nan=0.0)


def rule_score(name: str, frame: pd.DataFrame) -> np.ndarray:
    if name == "usage_rule":
        return frame["usage_ratio__last"].to_numpy(float)
    if name == "psi_rule":
        return frame["psi_some_avg10__last"].to_numpy(float)
    if name == "ttl_rule":
        swap_cap = np.where(frame["swap_on"].astype(bool), 1.0, 0.0)  # swap = 1x limit
        level = frame["usage_ratio__last"] + frame["swap_frac__last"]
        slope = frame["usage_ratio__slope"] + frame["swap_frac__slope"]
        remaining = (1.0 + swap_cap) - level
        ttl = np.where(slope > 1e-6, remaining / np.maximum(slope, 1e-6), 1e6)
        return -np.clip(ttl, 0.0, 1e6)
    raise ValueError(f"unknown rule {name!r}")

