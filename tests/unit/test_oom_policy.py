"""OOM-risk controller policy + online/offline v2 feature parity."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from psi_memory.controller.policies import OomRiskPolicy, make_policy
from psi_memory.controller.window import SignalWindow
from psi_memory.dataset.loader import load_run
from psi_memory.dataset.signals import OOM_SIGNALS, compute_oom_signals

MIB = 1024 * 1024


def raw_sample(i: int, rng) -> dict:
    current = (100 + 3 * i + rng.uniform(-1, 1)) * MIB
    return {
        "type": "sample", "mono": 1000.0 + i, "wall": 2e9 + i,
        "current": int(current), "max": 256 * MIB, "high": "max",
        "swap_current": int(i * 0.5 * MIB), "swap_max": 256 * MIB,
        "pressure": {"some": {"avg10": i * 0.1, "avg60": i * 0.05, "avg300": 0.0,
                              "total": i * 1500},
                     "full": {"avg10": i * 0.05, "avg60": 0.0, "avg300": 0.0,
                              "total": i * 700}},
        "events": {"max": i * 2, "high": 0, "oom": 0, "oom_kill": 0},
        "events_local": {"max": i * 2, "high": 0, "oom": 0, "oom_kill": 0},
        "stat": {"anon": int(current * 0.9), "file": int(current * 0.1),
                 "pgscan": i * 40, "pgsteal": i * 30, "pgmajfault": i,
                 "workingset_refault_anon": i * 5, "workingset_refault_file": i * 3},
        "missing": [],
    }


def test_online_oom_signals_match_offline(tmp_path):
    rng = np.random.default_rng(1)
    samples = [raw_sample(i, rng) for i in range(45)]
    run_dir = tmp_path / "run-1"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(json.dumps({"run_id": "run-1", "workload": "x"}))
    (run_dir / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    offline = compute_oom_signals(load_run(run_dir))[OOM_SIGNALS].to_numpy(np.float32)

    window = SignalWindow(30)
    for sample in samples:
        window.push(sample)
    np.testing.assert_allclose(window.oom_matrix(), offline[-30:], rtol=1e-6, atol=1e-6)


class ThresholdScorer:
    """Scores 1.0 while usage_ratio is above a level, else 0.0."""

    def __init__(self, level):
        self.level = level

    def predict(self, frame: pd.DataFrame):
        return (frame["usage_ratio__last"].to_numpy() > self.level).astype(float)


def make_window(samples):
    window = SignalWindow(30)
    for sample in samples:
        window.push(sample)
    return window


@pytest.fixture()
def artifact(tmp_path):
    path = tmp_path / "policy.joblib"
    joblib.dump({"scorer": ThresholdScorer(0.8), "tau_high": 0.5, "tau_low": 0.25}, path)
    return path


def test_policy_boosts_on_alarm_within_budget(artifact):
    rng = np.random.default_rng(0)
    policy = make_policy("oom_risk", {"oom_risk": {"cooldown_s": 30}}, artifact)
    assert isinstance(policy, OomRiskPolicy)
    samples = [raw_sample(i, rng) for i in range(31)]
    for s in samples:
        s["current"] = 250 * MIB     # ratio ~0.98 -> alarm
    window = make_window(samples)
    values = [policy.propose(window).value_mib for _ in range(5)]
    assert values[:2] == [256 + 64, 256 + 128]
    assert max(values) == 256 * 1.5           # budget cap


def test_policy_holds_then_decays_after_cooldown(artifact):
    rng = np.random.default_rng(0)
    policy = make_policy("oom_risk", {"oom_risk": {"cooldown_s": 30}}, artifact)
    hot = [raw_sample(i, rng) for i in range(31)]
    for s in hot:
        s["current"] = 250 * MIB
    assert policy.propose(make_window(hot)).value_mib == 320
    calm = [raw_sample(i, rng) for i in range(31)]
    for s in calm:
        s["current"] = 100 * MIB
        s["mono"] += 10                          # 10 s after the alarm: hold
    assert policy.propose(make_window(calm)).value_mib == 320
    for s in calm:
        s["mono"] += 30                          # past cooldown: one decay step
    assert policy.propose(make_window(calm)).value_mib == 256
