"""v2 dataset builder: raw application runs -> OOM-labeled windows.

Output directory (data/processed/<name>/):
  tabular.csv       keys + aggregate features for every v2 signal + labels
                    y_oom_<h> (1 / 0 / -1 censored) + tte_s + split_p<k>
  sequences.npz     X (n, H, d) float32, y (n, n_h) int8, run_id, end_t, signals
  events.csv        one row per attributed OOM event (all kinds, for audit)
  dataset.json      provenance: label rules, feature sets, splits, counts
  data_quality.json gate report (the dataset is not written on failure)

Runs whose attribution is invalid (global OOM, unconfirmed event) are
excluded and counted, per the pre-registration.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from psi_memory.dataset.builder import code_version
from psi_memory.dataset.features import AGGREGATES, _aggregate
from psi_memory.dataset.loader import load_run
from psi_memory.dataset.oom_labels import CENSORED, OomWindowConfig, label_windows
from psi_memory.dataset.quality import QualityReport
from psi_memory.dataset.signals import (
    FEATURE_SETS,
    FORBIDDEN_FEATURE_TOKENS,
    OOM_SIGNALS,
    compute_oom_signals,
    is_forbidden,
)
from psi_memory.dataset.splits import assign_grouped_splits, validate_group_purity

log = logging.getLogger(__name__)

KEY_COLUMNS = ["run_id", "app", "scenario", "workload", "config_cell", "limit_mib",
               "swap_on", "observed_class", "intended_class", "repeat_index",
               "window_end_t", "end_mono"]


def size_to_mib(text: str) -> float:
    text = str(text).strip().lower()
    units = {"k": 1 / 1024, "m": 1.0, "g": 1024.0}
    if text[-1] in units:
        return float(text[:-1]) * units[text[-1]]
    return float(text) / (1024 * 1024)


def discover_v2_runs(raw_dirs: list[Path]) -> list[Path]:
    runs = []
    for raw_dir in raw_dirs:
        for d in sorted(raw_dir.iterdir()):
            if (d / "meta.json").exists():
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                if "attribution" in meta:
                    runs.append(d)
    return runs


def target_event_monos(meta: dict) -> list[float]:
    return [e["t_mono"] for e in meta["attribution"]["events"]
            if e["attribution"] == "memcg_target" and e["confirmed"]]


def build_run(run_dir: Path, cfg: OomWindowConfig) -> tuple[pd.DataFrame, np.ndarray, dict]:
    run = load_run(run_dir)
    meta = run.meta
    signals = compute_oom_signals(run)
    labels = label_windows(signals["mono"].to_numpy(), target_event_monos(meta), cfg)
    matrix = signals[OOM_SIGNALS].to_numpy(dtype=np.float32)
    H = cfg.history_samples
    keep, seqs = [], []
    nan_windows = 0
    for i, end in enumerate(labels.end_index):
        window = matrix[end - H + 1:end + 1]
        if np.isnan(window).any():
            nan_windows += 1
            continue
        keep.append(i)
        seqs.append(window)
    keep = np.asarray(keep, dtype=int)
    sequences = (np.stack(seqs) if seqs
                 else np.empty((0, H, len(OOM_SIGNALS)), dtype=np.float32))
    t0 = float(signals["mono"].iloc[0])
    table = pd.DataFrame(_aggregate(sequences, cfg.interval_s),
                         columns=[f"{s}__{a}" for s in OOM_SIGNALS for a in AGGREGATES])
    keys = {
        "run_id": meta["run_id"], "app": meta.get("app"),
        "scenario": meta.get("scenario"), "workload": meta["workload"],
        "config_cell": meta["config_cell"],
        "limit_mib": size_to_mib(meta["memory_limit"]),
        "swap_on": size_to_mib(meta["memory_swap"]) > size_to_mib(meta["memory_limit"]),
        "observed_class": meta["observed_class"],
        "intended_class": meta.get("intended_class"),
        "repeat_index": meta["spec"].get("repeat_index", 0),
    }
    for position, (key, value) in enumerate(keys.items()):
        table.insert(position, key, value)
    table.insert(len(keys), "window_end_t", labels.end_mono[keep] - t0)
    table.insert(len(keys) + 1, "end_mono", labels.end_mono[keep])
    for j, h in enumerate(cfg.horizons_s):
        table[f"y_oom_{int(h)}"] = labels.y[keep, j]
    table["tte_s"] = labels.tte_s[keep]
    counts = {"windows": int(len(keep)), "nan_windows": nan_windows,
              **{k: v for k, v in labels.excluded.items()}}
    return table, sequences, counts


def build_oom_dataset(raw_dirs: list[Path], out_dir: Path, config: dict) -> bool:
    cfg = OomWindowConfig(**{**config.get("window", {}),
                             "horizons_s": tuple(config.get("horizons_s", (10, 30, 60)))})
    split_cfg = config["splits"]
    heldout_limits = {size_to_mib(x) for x in split_cfg.get("heldout_limits", [])}
    out_dir.mkdir(parents=True, exist_ok=True)
    report = QualityReport()

    tables, sequences, per_run, excluded_runs, event_rows = [], [], {}, {}, []
    for run_dir in discover_v2_runs([Path(d) for d in raw_dirs]):
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        if config.get("apps") and meta.get("app") not in config["apps"]:
            continue
        t0 = None
        for idx, event in enumerate(meta["attribution"]["events"]):
            event_rows.append({"run_id": meta["run_id"], "event_idx": idx,
                               "t_mono": event["t_mono"], **{k: event[k] for k in (
                                   "attribution", "confirmed", "victim_comm",
                                   "ts_spread_s", "n_kills")},
                               "sources": "+".join(event["sources"])})
        invalid = meta["attribution"].get("invalid_reason")
        if meta.get("loadgen_exit_code") not in (0, None):
            invalid = invalid or f"loadgen_exit_{meta['loadgen_exit_code']}"
        if invalid:
            excluded_runs[meta["run_id"]] = invalid
            continue
        table, seq, counts = build_run(run_dir, cfg)
        per_run[meta["run_id"]] = {"app": meta.get("app"), "scenario": meta.get("scenario"),
                                   "observed_class": meta["observed_class"],
                                   "n_events": len(target_event_monos(meta)), **counts}
        if len(table):
            tables.append(table)
            sequences.append(seq)
        del t0
    if not tables:
        raise ValueError("no windows produced from any run")
    table = pd.concat(tables, ignore_index=True)
    X = np.concatenate(sequences).astype(np.float32)

    runs = table.drop_duplicates("run_id")
    group_of = dict(zip(runs["run_id"], runs["config_cell"]))
    heldout = {r for r, lim in zip(runs["run_id"], runs["limit_mib"]) if lim in heldout_limits}
    items = [(r, group_of[r], f"{a}|{s}") for r, a, s in
             zip(runs["run_id"], runs["app"], runs["scenario"])]
    partitions = []
    for k in range(int(split_cfg.get("partitions", 5))):
        assignment = assign_grouped_splits(items, split_cfg["fractions"],
                                           split_cfg["seed"], partition=k, heldout=heldout)
        validate_group_purity(assignment, group_of)
        partitions.append(assignment)
        run_split = {rid: split for split, rids in assignment.items() for rid in rids}
        table[f"split_p{k}"] = table["run_id"].map(run_split)

    # Quality gates.
    feature_cols = [c for c in table.columns if "__" in c]
    leaked = [c for c in feature_cols if is_forbidden(c.split("__")[0])]
    report.add("no_forbidden_features", "critical", not leaked, f"forbidden: {leaked}")
    for k in range(len(partitions)):
        train = table[table[f"split_p{k}"] == "train"]
        n_pos = int((train["y_oom_30"] == 1).sum())
        report.add(f"train_positives_p{k}", "critical", n_pos > 0,
                   f"{n_pos} positive H=30 windows in train")
    n_events = sum(r["n_events"] for r in per_run.values())
    report.add("confirmed_events", "warning", n_events >= 30,
               f"{n_events} confirmed target OOM events in {len(per_run)} runs")
    report.add("excluded_runs", "warning", len(excluded_runs) <= 0.1 * max(1, len(per_run)),
               f"{len(excluded_runs)} runs excluded: {excluded_runs}")
    (out_dir / "data_quality.json").write_text(json.dumps(report.to_dict(), indent=2),
                                               encoding="utf-8")
    if not report.ok:
        log.error("critical data-quality gates FAILED — dataset not written")
        return False

    table.to_csv(out_dir / "tabular.csv", index=False)
    np.savez_compressed(out_dir / "sequences.npz", X=X,
                        y=table[[f"y_oom_{int(h)}" for h in cfg.horizons_s]].to_numpy(np.int8),
                        run_id=table["run_id"].to_numpy(), end_t=table["end_mono"].to_numpy(),
                        signals=np.array(OOM_SIGNALS))
    pd.DataFrame(event_rows).to_csv(out_dir / "events.csv", index=False)
    (out_dir / "splits.json").write_text(json.dumps(
        {"seed": split_cfg["seed"], "fractions": split_cfg["fractions"],
         "group_key": "config_cell", "heldout_limits_mib": sorted(heldout_limits),
         "partitions": partitions}, indent=2), encoding="utf-8")
    label_counts = {}
    for h in cfg.horizons_s:
        col = f"y_oom_{int(h)}"
        label_counts[col] = {"pos": int((table[col] == 1).sum()),
                             "neg": int((table[col] == 0).sum()),
                             "censored": int((table[col] == CENSORED).sum())}
    meta = {
        "name": out_dir.name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "target": "oom", "raw_dirs": [str(d) for d in raw_dirs],
        "label_rule": ("y_oom_h(t)=1 iff a confirmed memcg_target OOM occurs in (t, t+h]; "
                       "windows in [e, e+cooldown) excluded; -1 = censored"),
        "window_config": asdict(cfg),
        "signals": OOM_SIGNALS, "aggregates": AGGREGATES,
        "feature_sets": FEATURE_SETS,
        "forbidden_tokens": list(FORBIDDEN_FEATURE_TOKENS),
        "runs": per_run, "excluded_runs": excluded_runs,
        "n_windows": int(len(table)), "label_counts": label_counts,
        "class_counts": runs["observed_class"].value_counts().to_dict(),
        "code_version": code_version(), "config": config,
    }
    (out_dir / "dataset.json").write_text(json.dumps(meta, indent=2, default=str),
                                          encoding="utf-8")
    log.info("oom dataset %s: %d windows from %d runs (%d events); labels %s",
             out_dir.name, len(table), len(per_run), n_events, label_counts)
    return True
