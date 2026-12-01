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
                                      n_jobs=-1, random_state=seed, **params)
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=pos_weight, n_jobs=8, random_state=seed,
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

