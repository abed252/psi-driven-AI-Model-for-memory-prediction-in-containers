"""Export OOM-warning scorers as controller policy artifacts (E6).

A policy artifact is a joblib dict {scorer, tau_high, tau_low, ...}. The
scorer is fitted on one partition's training runs, calibrated on its
validation runs, and its alarm threshold is chosen on validation at the
pre-registered false-alarm budget — exactly the offline protocol — so the
closed loop runs the same operating point that was evaluated offline.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd

from psi_memory.models import oom_metrics as om
from psi_memory.models.classifiers import RULES, feature_columns, fit_learned_oof, rule_score
from psi_memory.models.oom_ablation import OomDataset, split_frames


class RuleScorer:
    def __init__(self, name: str):
        self.name = name

    def predict(self, frame):
        return rule_score(self.name, frame)


class RawScorer:
    """Alarm on the raw classifier score, the scale tau was chosen on."""

    def __init__(self, fitted):
        self.fitted = fitted

    def predict(self, frame):
        return self.fitted.raw_score(frame)


def export_policy(dataset_dir: Path, model: str, feature_set: str, horizon: int,
                  out_path: Path, partition: int = 0, seed: int = 0,
                  budget_per_h: float = om.FA_BUDGET_PER_H, normalized: bool = False) -> dict:
    ds = OomDataset(dataset_dir)
    train, val, _ = split_frames(ds, "standard", partition, include_test=False)
    pool = pd.concat([train, val])
    label = f"y_oom_{horizon}"
    if model in RULES:
        scorer = RuleScorer(model)
        pool_score = scorer.predict(pool)
    else:
        fitted, pool_score = fit_learned_oof(model, pool, label,
                                             feature_columns(feature_set, normalized), seed)
        scorer = RawScorer(fitted)
    groups = ds.groups(pool, pool_score)
    # The controller acts on any alarm, so the operating point uses the
    # overlap rule (D37); the threshold comes from out-of-fold scores (D38).
    tau = om.select_threshold(groups, horizon, budget_per_h, rule="overlap")
    summary, _ = om.event_level(groups, tau, horizon, rule="overlap")
    artifact = {"scorer": scorer, "tau_high": tau,
                "tau_low": tau / 2 if model not in RULES else tau * 0.95,
                "model": model, "feature_set": feature_set, "horizon": horizon,
                "normalized": normalized,
                "partition": partition, "seed": seed, "dataset": str(dataset_dir),
                "val_event_summary": summary,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    return {k: v for k, v in artifact.items() if k != "scorer"}
