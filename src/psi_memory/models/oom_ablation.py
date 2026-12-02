"""PSI ablation harness for OOM early warning (experiments E1-E5, E7).

One experiment = a split scheme x models x feature sets x horizons x
partitions x seeds. For every combination the model's grid point, alarm
threshold (<= FA budget per hour) and calibrator are chosen from grouped
out-of-fold scores over the train+val runs (nested validation, D38); the
model is then refit on train+val and scored once on the evaluation runs.
Per-run event counts are kept so feature sets can later be compared with a
*paired* run-level (cluster) bootstrap.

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
from psi_memory.models.classifiers import (
    LEARNED,
    RULES,
    feature_columns,
    fit_learned_oof,
    rule_score,
)

log = logging.getLogger(__name__)
SEED_FREE = set(RULES) | {"lr"}  # deterministic given the data
BUDGET_SWEEP = (2.0, 5.0, 10.0, 20.0)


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


def evaluate_scores(ds, frame, score, label, taus: dict, horizon, probabilistic,
                    with_curves: bool = False, prob=None):
    """Event metrics under every detection rule (each with its own tau).

    `score` drives alarms (raw model score: calibration is monotone, and
    isotonic ties would only coarsen the threshold grid); `prob` (calibrated)
    feeds the probabilistic metrics.
    """
    groups = ds.groups(frame, score)
    apps = dict(zip(frame["run_id"], frame["app"]))
    window = om.window_level(frame[label].to_numpy(), score, taus["strict"], False)
    if probabilistic and prob is not None:
        calibrated = om.window_level(frame[label].to_numpy(), prob, 0.5, True)
        window.update(brier=calibrated["brier"], ece=calibrated["ece"])
    out = {"run_apps": apps, "window": window}
    for rule in om.DETECTION_RULES:
        summary, counts = om.event_level(groups, taus[rule], horizon, rule)
        per_app = {app: om.aggregate([c for c in counts if apps[c.run_id] == app])
                   for app in sorted(set(apps.values()))}
        suffix = "" if rule == "strict" else f"_{rule}"
        out[f"event{suffix}"] = summary
        out[f"per_app{suffix}"] = per_app
        out[f"counts{suffix}"] = om.counts_to_dict(counts)
        if with_curves:
            out[f"curve{suffix}"] = om.detection_curve(groups, horizon, 30, rule)
    if with_curves and probabilistic and prob is not None:
        out["reliability"] = om.reliability(frame[label].to_numpy(), prob)
    return out


def run_experiment(dataset_dir: Path, spec: dict, out_path: Path,
                   include_test: bool = False) -> dict:
    ds = OomDataset(dataset_dir)
    horizons = spec.get("horizons", ds.horizons)
    models = spec.get("models", list(RULES) + list(LEARNED) + ["gru"])
    feature_sets = spec.get("feature_sets", ["U", "C", "CP", "P"])
    partitions = spec.get("partitions", list(range(5)))
    seeds = spec.get("seeds", [0, 1, 2])
    seeds_by_model = spec.get("seeds_by_model", {})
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
        # Nested validation (D38): models, thresholds and calibration come from
        # out-of-fold scores over `pool`; in development mode (eval = val) the
        # pool is train only so that val stays out-of-sample.
        dev_mode = scheme == "standard" and not include_test
        pool = train if dev_mode else pd.concat([train, val])
        for seed in seeds:
            for model in models:
                if model in SEED_FREE and seed != seeds[0]:
                    continue
                if seed not in seeds_by_model.get(model, seeds):
                    continue
                sets = ["-"] if model in RULES else feature_sets
                for fs in sets:
                    gru = None
                    if model == "gru":
                        gru = _fit_gru(ds, pool, fs, normalized, seed, horizons)
                    for h_index, horizon in enumerate(horizons):
                        label = f"y_oom_{horizon}"
                        row = _one(ds, model, fs, normalized, label, horizon, h_index,
                                   pool, evaluation, seed, budget, gru)
                        row.update(partition=partition, seed=seed, scheme=scheme)
                        results.append(row)
                        log.info("%s p%d s%d %s/%s H=%d: recall %.3f (overlap %.3f) "
                                 "FA/h %.2f PR-AUC %.3f", scheme, partition, seed, model,
                                 fs, horizon, row["eval"]["event"]["recall"],
                                 row["eval"]["event_overlap"]["recall"],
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


def _fit_gru(ds, pool, fs, normalized, seed, horizons):
    from psi_memory.models.oom_sequence import fit_gru_oof

    X, y, signals = ds.sequences
    h_cols = [ds.horizons.index(h) for h in horizons]
    return fit_gru_oof(X, y[:, h_cols], pool, signals, fs, normalized, seed, horizons)


def _one(ds, model, fs, normalized, label, horizon, h_index, pool, evaluation,
         seed, budget, gru):
    probabilistic = model not in RULES
    params = None
    prob = None
    if model in RULES:
        def score(frame):
            return rule_score(model, frame)
        pool_score = score(pool)
    elif model == "gru":
        fitted_gru, oof = gru
        X = ds.sequences[0]

        def score(frame):
            return fitted_gru.raw(X[frame.index.to_numpy()])[:, h_index]

        def prob(frame):
            return fitted_gru.predict(X[frame.index.to_numpy()], h_index)
        pool_score = oof[:, h_index]
    else:
        fitted, pool_score = fit_learned_oof(model, pool, label,
                                             feature_columns(fs, normalized), seed)
        params = fitted.params
        score, prob = fitted.raw_score, fitted.predict
    pool_groups = ds.groups(pool, pool_score)
    taus = {rule: om.select_threshold(pool_groups, horizon, budget, rule=rule)
            for rule in om.DETECTION_RULES}
    eval_score = score(evaluation)
    oof_eval = evaluate_scores(ds, pool, pool_score, label, taus, horizon, False)
    eval_groups = ds.groups(evaluation, eval_score)
    # Post-hoc secondary (D39): recall across false-alarm budgets, overlap rule,
    # each threshold again chosen on the out-of-fold pool.
    sweep = []
    for b in BUDGET_SWEEP:
        tau_b = om.select_threshold(pool_groups, horizon, b, rule="overlap")
        summary, counts = om.event_level(eval_groups, tau_b, horizon, "overlap")
        sweep.append({"budget_per_h": b, "tau": tau_b, **summary,
                      "counts": om.counts_to_dict(counts)})
    evaluated = evaluate_scores(ds, evaluation, eval_score, label, taus, horizon,
                                probabilistic, with_curves=(horizon == 30),
                                prob=prob(evaluation) if prob else None)
    evaluated["budget_sweep"] = sweep
    labeled = evaluation[label].to_numpy() >= 0
    evaluated["windows"] = {"run_id": evaluation["run_id"].to_numpy()[labeled].tolist(),
                            "y": evaluation[label].to_numpy()[labeled].astype(int).tolist(),
                            "score": np.round(np.nan_to_num(eval_score[labeled], nan=0.0,
                                                            posinf=1e6, neginf=-1e6), 6
                                              ).tolist()}
    return {
        "model": model, "feature_set": fs, "normalized": normalized,
        "horizon": horizon, "tau": taus["strict"], "taus": taus, "params": params,
        "oof": {k: v for k, v in oof_eval.items()
                if not k.startswith("counts") and k != "run_apps"},
        "eval": evaluated,
    }


def _mean(values) -> float:
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def summarize(report: dict, baseline_fs: str = "C", treatment_fs: str = "CP",
              n_boot: int = 2000) -> dict:
    """Pooled metrics per (model, fs, horizon) + paired C vs CP comparisons,
    under every detection rule ("strict" = pre-registered, "overlap" = D37)."""
    rows = report["results"]
    table = []
    keys = sorted({(r["model"], r["feature_set"], r["horizon"]) for r in rows})
    for model, fs, horizon in keys:
        sel = [r for r in rows if (r["model"], r["feature_set"], r["horizon"])
               == (model, fs, horizon)]
        entry = {"model": model, "feature_set": fs, "horizon": horizon,
                 "replicates": len(sel)}
        for rule in om.DETECTION_RULES:
            suffix = "" if rule == "strict" else f"_{rule}"
            counts = [c for r in sel for c in om.counts_from_dict(r["eval"][f"counts{suffix}"])]
            entry.update({f"eval_{k}{suffix}": v for k, v in om.aggregate(counts).items()})
        entry.update({
            "eval_pr_auc_mean": _mean(r["eval"]["window"].get("pr_auc") for r in sel),
            "eval_roc_auc_mean": _mean(r["eval"]["window"].get("roc_auc") for r in sel),
            "eval_brier_mean": _mean(r["eval"]["window"].get("brier") for r in sel),
            "eval_ece_mean": _mean(r["eval"]["window"].get("ece") for r in sel),
        })
        table.append(entry)
    comparisons, pr_auc_comparisons = [], []
    for model in sorted({r["model"] for r in rows if r["feature_set"] == baseline_fs}):
        for horizon in sorted({r["horizon"] for r in rows}):
            def pick(fs):
                return sorted((r for r in rows if (r["model"], r["feature_set"], r["horizon"])
                               == (model, fs, horizon)),
                              key=lambda r: (r["partition"], r["seed"]))
            rows_a, rows_b = pick(baseline_fs), pick(treatment_fs)
            if not rows_a or len(rows_a) != len(rows_b):
                continue
            scopes = ["all"] + sorted({k for r in rows_a for k in r["eval"]["per_app"]})
            for rule in om.DETECTION_RULES:
                suffix = "" if rule == "strict" else f"_{rule}"
                for scope in scopes:
                    ca, cb = [], []
                    for ra, rb in zip(rows_a, rows_b):
                        run_apps = ra["eval"]["run_apps"]
                        keep = (lambda c, apps=run_apps:
                                scope == "all" or apps[c.run_id] == scope)
                        ca.append([c for c in om.counts_from_dict(ra["eval"][f"counts{suffix}"])
                                   if keep(c)])
                        cb.append([c for c in om.counts_from_dict(rb["eval"][f"counts{suffix}"])
                                   if keep(c)])
                    result = om.paired_bootstrap(ca, cb, n_boot=n_boot)
                    comparisons.append({
                        "model": model, "horizon": horizon, "scope": scope, "rule": rule,
                        "baseline": baseline_fs, "treatment": treatment_fs, **result,
                        "verdict": om.verdict(result["delta_recall_ci"])})
            # Post-hoc secondary (D39): budget sweep and window-level PR-AUC.
            for i, budget in enumerate(BUDGET_SWEEP):
                ca = [om.counts_from_dict(r["eval"]["budget_sweep"][i]["counts"])
                      for r in rows_a]
                cb = [om.counts_from_dict(r["eval"]["budget_sweep"][i]["counts"])
                      for r in rows_b]
                result = om.paired_bootstrap(ca, cb, n_boot=n_boot)
                comparisons.append({
                    "model": model, "horizon": horizon, "scope": "all",
                    "rule": f"overlap@{budget:g}/h", "baseline": baseline_fs,
                    "treatment": treatment_fs, **result,
                    "verdict": om.verdict(result["delta_recall_ci"])})
            pr = om.paired_pr_auc_bootstrap([r["eval"]["windows"] for r in rows_a],
                                            [r["eval"]["windows"] for r in rows_b],
                                            n_boot=min(n_boot, 300))
            lo, hi = pr["delta_pr_auc_ci"]
            pr_auc_comparisons.append({
                "model": model, "horizon": horizon, "baseline": baseline_fs,
                "treatment": treatment_fs, **pr,
                "verdict": ("PSI improves PR-AUC" if lo > 0 else
                            "PSI lowers PR-AUC" if hi < 0 else "no evidence")})
    sweep_table = []
    for model, fs, horizon in keys:
        sel = [r for r in rows if (r["model"], r["feature_set"], r["horizon"])
               == (model, fs, horizon)]
        for i, budget in enumerate(BUDGET_SWEEP):
            counts = [c for r in sel
                      for c in om.counts_from_dict(r["eval"]["budget_sweep"][i]["counts"])]
            agg = om.aggregate(counts)
            sweep_table.append({"model": model, "feature_set": fs, "horizon": horizon,
                                "budget_per_h": budget, "recall": agg["recall"],
                                "fa_per_h": agg["fa_per_h"],
                                "lead_median_s": agg["lead_median_s"]})
    return {"experiment": report["experiment"], "table": table, "comparisons": comparisons,
            "budget_sweep": sweep_table, "pr_auc_comparisons": pr_auc_comparisons}
