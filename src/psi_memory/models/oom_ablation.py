"""PSI ablation harness for OOM early warning (experiments E1-E5, E7).

One experiment = a split scheme x models x feature sets x horizons x
partitions x seeds. For every combination the model is fit on the training
runs, tuned and calibrated on the validation runs, its alarm threshold is
chosen on validation (<= FA budget per hour), and it is scored on the
evaluation runs. Per-run event counts are kept so feature sets can later be
compared with a *paired* run-level bootstrap.

Split schemes:
  standard     partition k: train / val / eval=val (or test, behind include_test)
  heldout      partition k train / val; eval = the held-out-limit runs
  lolo:<MiB>   leave-one-limit-out: train/val = partition k minus that limit;
               eval = every run at that limit (incl. its test/val runs)
  cross_app:<A>  train/val = partition k restricted to app A; eval = all
                 non-held-out runs of the other app(s)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from psi_memory.models import oom_metrics as om
from psi_memory.models.classifiers import LEARNED, RULES, feature_columns, fit_learned, rule_score

log = logging.getLogger(__name__)
SEED_FREE = set(RULES) | {"lr"}  # deterministic given the data


class OomDataset:
    def __init__(self, dataset_dir: Path):
        self.dir = dataset_dir
        self.meta = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
        self.table = pd.read_csv(dataset_dir / "tabular.csv", low_memory=False)
        events = pd.read_csv(dataset_dir / "events.csv")
        events = events[(events["attribution"] == "memcg_target") & events["confirmed"]]
        self.events = {r: g["t_mono"].tolist() for r, g in events.groupby("run_id")}
        self.horizons = [int(h) for h in self.meta["window_config"]["horizons_s"]]
        self._seq = None

    @property
    def sequences(self):
        if self._seq is None:
            data = np.load(self.dir / "sequences.npz", allow_pickle=True)
            self._seq = (data["X"], data["y"], [str(s) for s in data["signals"]])
        return self._seq

    def groups(self, frame: pd.DataFrame, score: np.ndarray):
        out = []
        for run_id, idx in frame.groupby("run_id").indices.items():
            out.append((run_id, frame["end_mono"].to_numpy()[idx], score[idx],
                        self.events.get(run_id, [])))
        return out


def split_frames(ds: OomDataset, scheme: str, partition: int, include_test: bool):
    t = ds.table
    split = t[f"split_p{partition}"]
    train, val = t[split == "train"], t[split == "val"]
    if scheme == "standard":
        evaluation = t[split == ("test" if include_test else "val")]
    elif scheme == "heldout":
        evaluation = t[split == "heldout"]
    elif scheme.startswith("lolo:"):
        limit = float(scheme.split(":")[1])
        train, val = train[train["limit_mib"] != limit], val[val["limit_mib"] != limit]
        evaluation = t[(t["limit_mib"] == limit) & (split != "heldout")]
    elif scheme.startswith("cross_app:"):
        app = scheme.split(":")[1]
        train, val = train[train["app"] == app], val[val["app"] == app]
        evaluation = t[(t["app"] != app) & (split != "heldout")]
    else:
        raise ValueError(f"unknown split scheme {scheme!r}")
    return train, val, evaluation


def evaluate_scores(ds, frame, score, label, tau, horizon, probabilistic,
                    with_curves: bool = False):
    groups = ds.groups(frame, score)
    summary, counts = om.event_level(groups, tau, horizon)
    apps = dict(zip(frame["run_id"], frame["app"]))
    per_app = {}
    for app in sorted(set(apps.values())):
        per_app[app] = om.aggregate([c for c in counts if apps[c.run_id] == app])
    out = {"event": summary, "per_app": per_app,
           "window": om.window_level(frame[label].to_numpy(), score, tau, probabilistic),
           "counts": om.counts_to_dict(counts), "run_apps": apps}
    if with_curves:
        out["curve"] = om.detection_curve(groups, horizon, n_points=30)
        if probabilistic:
            out["reliability"] = om.reliability(frame[label].to_numpy(), score)
    return out


def run_experiment(dataset_dir: Path, spec: dict, out_path: Path,
                   include_test: bool = False) -> dict:
    ds = OomDataset(dataset_dir)
    horizons = spec.get("horizons", ds.horizons)
    models = spec.get("models", list(RULES) + list(LEARNED) + ["gru"])
    feature_sets = spec.get("feature_sets", ["U", "C", "CP", "P"])
    partitions = spec.get("partitions", list(range(5)))
    seeds = spec.get("seeds", [0, 1, 2])
    normalized = bool(spec.get("normalized", False))
    scheme = spec.get("scheme", "standard")
    budget = float(spec.get("fa_budget_per_h", om.FA_BUDGET_PER_H))
    results = []
    started = time.time()

    for partition in partitions:
        train, val, evaluation = split_frames(ds, scheme, partition, include_test)
        if evaluation.empty or train.empty:
            log.warning("partition %d: empty split for scheme %s", partition, scheme)
            continue
        for seed in seeds:
            for model in models:
                if model in SEED_FREE and seed != seeds[0]:
                    continue
                sets = ["-"] if model in RULES else feature_sets
                for fs in sets:
                    gru = None
                    if model == "gru":
                        gru = _fit_gru(ds, train, val, fs, normalized, seed, horizons)
                    for h_index, horizon in enumerate(horizons):
                        label = f"y_oom_{horizon}"
                        row = _one(ds, model, fs, normalized, label, horizon, h_index,
                                   train, val, evaluation, seed, budget, gru)
                        row.update(partition=partition, seed=seed, scheme=scheme)
                        results.append(row)
                        log.info("%s p%d s%d %s/%s H=%d: eval recall %.3f FA/h %.2f PR-AUC %.3f",
                                 scheme, partition, seed, model, fs, horizon,
                                 row["eval"]["event"]["recall"],
                                 row["eval"]["event"]["fa_per_h"],
                                 row["eval"]["window"].get("pr_auc", float("nan")))
    report = {"experiment": spec.get("name", scheme), "spec": spec,
              "dataset": str(dataset_dir), "include_test": include_test,
              "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "runtime_s": time.time() - started, "results": results}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, default=float), encoding="utf-8")
    log.info("experiment %s: %d results -> %s", report["experiment"], len(results), out_path)
    return report


def _fit_gru(ds, train, val, fs, normalized, seed, horizons):
    from psi_memory.models.oom_sequence import fit_gru

    X, y, signals = ds.sequences
    h_cols = [ds.horizons.index(h) for h in horizons]
    return fit_gru(X, y[:, h_cols], train.index.to_numpy(), val.index.to_numpy(),
                   signals, fs, normalized, seed, horizons)


def _one(ds, model, fs, normalized, label, horizon, h_index, train, val, evaluation,
         seed, budget, gru):
    probabilistic = model not in RULES
    params = None
    if model in RULES:
        def score(frame):
            return rule_score(model, frame)
    elif model == "gru":
        X = ds.sequences[0]

        def score(frame):
            return gru.predict(X[frame.index.to_numpy()], h_index)
    else:
        fitted = fit_learned(model, train, val, label,
                             feature_columns(fs, normalized), seed)
        params = fitted.params
        score = fitted.predict
    val_score = score(val)
    tau = om.select_threshold(ds.groups(val, val_score), horizon, budget)
    eval_score = score(evaluation)
    return {
        "model": model, "feature_set": fs, "normalized": normalized,
        "horizon": horizon, "tau": tau, "params": params,
        "val": {k: v for k, v in evaluate_scores(ds, val, val_score, label, tau, horizon,
                                                 probabilistic).items() if k != "counts"},
        "eval": evaluate_scores(ds, evaluation, eval_score, label, tau, horizon,
                                probabilistic, with_curves=(horizon == 30)),
    }


def _mean(values) -> float:
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def summarize(report: dict, baseline_fs: str = "C", treatment_fs: str = "CP",
              n_boot: int = 2000) -> dict:
    """Mean metrics per (model, fs, horizon) + paired C vs CP comparisons."""
    rows = report["results"]
    table = []
    keys = sorted({(r["model"], r["feature_set"], r["horizon"]) for r in rows})
    for model, fs, horizon in keys:
        sel = [r for r in rows if (r["model"], r["feature_set"], r["horizon"])
               == (model, fs, horizon)]
        counts = [c for r in sel for c in om.counts_from_dict(r["eval"]["counts"])]
        pooled = om.aggregate(counts)
        table.append({
            "model": model, "feature_set": fs, "horizon": horizon, "replicates": len(sel),
            **{f"eval_{k}": v for k, v in pooled.items()},
            "eval_pr_auc_mean": _mean(r["eval"]["window"].get("pr_auc") for r in sel),
            "eval_brier_mean": _mean(r["eval"]["window"].get("brier") for r in sel),
            "eval_ece_mean": _mean(r["eval"]["window"].get("ece") for r in sel),
        })
    comparisons = []
    for model in sorted({r["model"] for r in rows if r["feature_set"] == baseline_fs}):
        for horizon in sorted({r["horizon"] for r in rows}):
            a = sorted((r for r in rows if (r["model"], r["feature_set"], r["horizon"])
                        == (model, baseline_fs, horizon)),
                       key=lambda r: (r["partition"], r["seed"]))
            b = sorted((r for r in rows if (r["model"], r["feature_set"], r["horizon"])
                        == (model, treatment_fs, horizon)),
                       key=lambda r: (r["partition"], r["seed"]))
            if not a or len(a) != len(b):
                continue
            for scope in ["all"] + sorted({k for r in a for k in r["eval"]["per_app"]}):
                ca, cb = [], []
                for ra, rb in zip(a, b):
                    run_apps = ra["eval"]["run_apps"]
                    ca.append([c for c in om.counts_from_dict(ra["eval"]["counts"])
                               if scope == "all" or run_apps[c.run_id] == scope])
                    cb.append([c for c in om.counts_from_dict(rb["eval"]["counts"])
                               if scope == "all" or run_apps[c.run_id] == scope])
                result = om.paired_bootstrap(ca, cb, n_boot=n_boot)
                comparisons.append({"model": model, "horizon": horizon, "scope": scope,
                                    "baseline": baseline_fs, "treatment": treatment_fs,
                                    **result, "verdict": om.verdict(result["delta_recall_ci"])})
    return {"experiment": report["experiment"], "table": table, "comparisons": comparisons}
