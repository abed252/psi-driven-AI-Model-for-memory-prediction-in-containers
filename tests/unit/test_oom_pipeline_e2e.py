"""Synthetic end-to-end check of the v2 pipeline (no Docker):
raw runs -> OOM dataset -> experiment -> summary -> policy artifact."""

import json

import numpy as np
import pytest

from psi_memory.dataset.oom_builder import build_oom_dataset
from psi_memory.models.oom_ablation import run_experiment, summarize
from psi_memory.models.oom_policy import export_policy

MIB = 1024 * 1024


def write_run(raw, run_id, app, scenario, limit, swap, repeat, oom, rng):
    n = 160
    run_dir = raw / run_id
    run_dir.mkdir(parents=True)
    samples, events = [], []
    event_t = 1000.0 + 140.5 if oom else None
    for i in range(n):
        t = 1000.0 + i
        if event_t and t > event_t:
            break
        frac = 0.3 + (0.7 * i / 140 if oom else 0.05 * rng.random())
        pressure = max(0.0, (i - 100) * 0.4) if oom else 0.0
        current = int(min(frac, 1.0) * limit * MIB)
        samples.append({
            "type": "sample", "mono": t, "wall": t, "current": current,
            "max": limit * MIB, "high": "max", "swap_current": 0,
            "swap_max": limit * MIB if swap else 0,
            "pressure": {"some": {"avg10": pressure, "avg60": pressure / 2, "avg300": 0.0,
                                  "total": int(i * pressure * 1000)},
                         "full": {"avg10": pressure / 2, "avg60": 0.0, "avg300": 0.0,
                                  "total": int(i * pressure * 500)}},
            "events_local": {"max": i if frac > 0.95 else 0, "high": 0, "oom": 0, "oom_kill": 0},
            "stat": {"anon": current, "file": 0, "pgscan": i, "pgsteal": i, "pgmajfault": 0,
                     "workingset_refault_anon": 0, "workingset_refault_file": 0},
            "missing": [],
        })
    if oom:
        events.append({"t_mono": event_t, "attribution": "memcg_target", "confirmed": True,
                       "sources": ["docker", "kernel", "sampler"], "ts_spread_s": 0.1,
                       "n_kills": 1, "victim_pid": 1, "victim_comm": app,
                       "constraint": "CONSTRAINT_MEMCG", "oom_memcg": "x"})
    (run_dir / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    meta = {"run_id": run_id, "workload": f"{app}_{scenario}", "app": app,
            "scenario": scenario, "intended_class": "oom" if oom else "normal",
            "config_cell": f"{app}|{scenario}|{limit}m|{swap}",
            "memory_limit": f"{limit}m", "memory_swap": f"{limit * (2 if swap else 1)}m",
            "observed_class": "oom" if oom else "normal",
            "spec": {"repeat_index": repeat},
            "attribution": {"events": events, "invalid_reason": None,
                            "n_confirmed_target": len(events)}}
    (run_dir / "meta.json").write_text(json.dumps(meta))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("oom")
    raw = root / "raw"
    rng = np.random.default_rng(0)
    for app in ("redis", "postgres"):
        for scenario, oom in (("grow", True), ("flat", False)):
            for limit in (256, 512, 1024, 768):
                for swap in (False, True):
                    for repeat in range(2):
                        write_run(raw, f"{app}-{scenario}-{limit}-{swap}-{repeat}", app,
                                  scenario, limit, swap, repeat, oom, rng)
    out = root / "ds"
    config = {"window": {"history_samples": 30, "interval_s": 1.0, "cooldown_s": 60.0},
              "horizons_s": [10, 30, 60],
              "splits": {"seed": 1, "fractions": {"train": 0.6, "val": 0.2, "test": 0.2},
                         "partitions": 2, "heldout_limits": ["768m"]}}
    assert build_oom_dataset([raw], out, config)
    return out


def test_dataset_files_and_heldout(dataset):
    meta = json.loads((dataset / "dataset.json").read_text())
    assert meta["label_counts"]["y_oom_30"]["pos"] > 0
    splits = json.loads((dataset / "splits.json").read_text())
    held = splits["partitions"][0]["heldout"]
    assert held and all("-768-" in r for r in held)


@pytest.mark.parametrize("scheme", ["standard", "heldout", "lolo:512", "cross_app:redis"])
def test_experiment_and_summary(dataset, tmp_path, scheme):
    models = ["ttl_rule", "psi_rule", "lr", "xgb"] + (["gru"] if scheme == "standard" else [])
    spec = {"name": "t", "scheme": scheme, "models": models,
            "feature_sets": ["C", "CP"], "horizons": [10, 30], "partitions": [0, 1],
            "seeds": [0], "normalized": scheme != "standard"}
    report = run_experiment(dataset, spec, tmp_path / "r.json")
    assert report["results"]
    xgb = [r for r in report["results"] if r["model"] == "xgb" and r["horizon"] == 30]
    assert all(r["eval"]["event"]["events"] > 0 for r in xgb)
    # The synthetic OOMs are announced by a steady ramp: models must catch them.
    # (lolo/cross_app validation sets here are too short for the FA budget.)
    if scheme in ("standard", "heldout"):
        assert np.mean([r["eval"]["event"]["recall"] for r in xgb]) > 0.5
    summary = summarize(report, n_boot=50)
    assert {c["scope"] for c in summary["comparisons"]} >= {"all"}


def test_policy_export(dataset, tmp_path):
    info = export_policy(dataset, "xgb", "CP", 30, tmp_path / "p.joblib")
    assert np.isfinite(info["tau_high"])
    rule = export_policy(dataset, "usage_rule", "-", 30, tmp_path / "u.joblib")
    assert rule["tau_high"] <= 1.0
