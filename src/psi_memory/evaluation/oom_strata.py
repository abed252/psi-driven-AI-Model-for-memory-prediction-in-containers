"""E7 — where (if anywhere) does PSI help? Stratified analysis of stored results.

Uses the per-run event counts of an experiment report (no refitting) and the
dataset's run metadata to compare feature sets C and C+P within strata:
swap on/off, application x scenario (memory mechanism), and observed run
class (false alarms on normal vs pressure runs).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from psi_memory.models import oom_metrics as om


def run_metadata(dataset_dir: Path) -> pd.DataFrame:
    table = pd.read_csv(dataset_dir / "tabular.csv", usecols=[
        "run_id", "app", "scenario", "swap_on", "limit_mib", "observed_class"])
    return table.drop_duplicates("run_id").set_index("run_id")


def _pairs(report: dict, model: str, horizon: int, rule_key: str):
    def pick(fs):
        return sorted((r for r in report["results"] if r["model"] == model
                       and r["feature_set"] == fs and r["horizon"] == horizon),
                      key=lambda r: (r["partition"], r["seed"]))
    a, b = pick("C"), pick("CP")
    return [(om.counts_from_dict(ra["eval"][rule_key]), om.counts_from_dict(rb["eval"][rule_key]))
            for ra, rb in zip(a, b)]


def stratified(report: dict, dataset_dir: Path, model: str = "xgb", horizon: int = 30,
               n_boot: int = 1000) -> list[dict]:
    meta = run_metadata(dataset_dir)
    strata = {
        "swap": lambda r: f"swap={'on' if meta.at[r, 'swap_on'] else 'off'}",
        "mechanism": lambda r: f"{meta.at[r, 'app']}:{meta.at[r, 'scenario']}",
        "run_class": lambda r: f"class={meta.at[r, 'observed_class']}",
    }
    rows = []
    for rule, key in (("strict", "counts"), ("overlap", "counts_overlap")):
        pairs = _pairs(report, model, horizon, key)
        if not pairs:
            continue
        for kind, label_of in strata.items():
            labels = sorted({label_of(c.run_id) for a, _ in pairs for c in a})
            for label in labels:
                ca = [[c for c in a if label_of(c.run_id) == label] for a, _ in pairs]
                cb = [[c for c in b if label_of(c.run_id) == label] for _, b in pairs]
                agg_a = om.aggregate([c for rep in ca for c in rep])
                agg_b = om.aggregate([c for rep in cb for c in rep])
                boot = om.paired_bootstrap(ca, cb, n_boot=n_boot)
                rows.append({"model": model, "horizon": horizon, "rule": rule,
                             "stratum": kind, "value": label,
                             "events": agg_a["events"],
                             "recall_C": agg_a["recall"], "recall_CP": agg_b["recall"],
                             "fa_per_h_C": agg_a["fa_per_h"], "fa_per_h_CP": agg_b["fa_per_h"],
                             "delta_recall": boot["delta_recall"],
                             "delta_recall_ci": boot["delta_recall_ci"],
                             "delta_fa_per_h_ci": boot["delta_fa_per_h_ci"],
                             "n_runs": boot["n_runs"]})
    return rows


def write_strata(report_path: Path, dataset_dir: Path, out_path: Path,
                 models=("xgb", "gru"), horizons=(10, 30, 60)) -> list[dict]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = []
    for model in models:
        for horizon in horizons:
            rows.extend(stratified(report, dataset_dir, model, horizon))
    out_path.write_text(json.dumps({"experiment": "E7_strata", "source": report_path.name,
                                    "rows": rows}, indent=2, default=float), encoding="utf-8")
    return rows
