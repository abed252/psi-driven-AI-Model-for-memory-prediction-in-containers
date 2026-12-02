"""Event-level OOM warning metrics on hand-computed toy cases."""

import numpy as np
import pytest

from psi_memory.models import oom_metrics as m

T = np.arange(0.0, 100.0)            # one window per second


def score_with_alarms(*spans):
    s = np.zeros_like(T)
    for a, b in spans:
        s[(T >= a) & (T <= b)] = 1.0
    return s


def test_episodes_merge_small_gaps():
    alarm = np.zeros_like(T, dtype=bool)
    alarm[[10, 11, 13, 20, 21]] = True
    assert m.episodes(T, alarm) == [(10.0, 13.0), (20.0, 21.0)]


def test_detection_lead_and_no_false_alarm():
    counts = m.run_counts("r", T, score_with_alarms((70, 95)), [99.5], tau=0.5,
                          horizon_s=30)
    assert (counts.events, counts.detected, counts.false_alarms) == (1, 1, 0)
    assert counts.lead_times == [29.5]


def test_too_late_alarm_is_a_miss_but_not_a_false_alarm():
    counts = m.run_counts("r", T, score_with_alarms((97, 99)), [99.5], tau=0.5,
                          horizon_s=30)
    assert counts.detected == 0 and counts.false_alarms == 0


def test_too_early_alarm_is_both_false_alarm_and_miss():
    # Pre-registered strict rule: the episode must START within [e-H, e-5].
    counts = m.run_counts("r", T, score_with_alarms((50, 99)), [99.5], tau=0.5,
                          horizon_s=30)
    assert counts.detected == 0 and counts.false_alarms == 1


def test_overlap_rule_credits_early_continuous_alarm():
    # Deviation D37: an alarm running since e-50 is a detection, not a FA.
    counts = m.run_counts("r", T, score_with_alarms((50, 99)), [99.5], tau=0.5,
                          horizon_s=30, rule="overlap")
    assert (counts.detected, counts.false_alarms) == (1, 0)
    assert counts.lead_times == [49.5]


def test_overlap_rule_still_flags_alarms_far_from_events():
    counts = m.run_counts("r", T, score_with_alarms((10, 20), (80, 99)), [99.5],
                          tau=0.5, horizon_s=30, rule="overlap")
    assert (counts.detected, counts.false_alarms) == (1, 1)


def test_alarm_without_event_counts_per_hour():
    counts = m.run_counts("r", T, score_with_alarms((10, 12), (40, 41)), [], tau=0.5,
                          horizon_s=30)
    summary = m.aggregate([counts])
    assert summary["false_alarms"] == 2
    assert summary["fa_per_h"] == pytest.approx(2 / (100 / 3600))


def test_event_without_windows_before_it_is_not_evaluable():
    counts = m.run_counts("r", T[50:], np.zeros(50), [52.0], tau=0.5, horizon_s=30)
    assert counts.events == 0 and counts.non_evaluable == 1


def test_select_threshold_respects_budget():
    rng = np.random.default_rng(0)
    groups = []
    for i in range(20):
        noise = rng.uniform(0, 0.5, size=T.size)
        events = [99.5] if i % 2 == 0 else []
        if events:
            noise[(T >= 75)] = 0.9
        groups.append((f"r{i}", T, noise, events))
    tau = m.select_threshold(groups, horizon_s=30, budget_per_h=2.0)
    summary, _ = m.event_level(groups, tau, 30)
    assert summary["fa_per_h"] <= 2.0
    assert summary["recall"] == 1.0
    assert 0.5 <= tau <= 0.9


def test_window_level_metrics_ignore_censored():
    y = np.array([1, 0, -1, 1, 0])
    p = np.array([0.9, 0.2, 0.99, 0.6, 0.4])
    out = m.window_level(y, p, tau=0.5)
    assert out["n"] == 4 and out["positives"] == 2
    assert out["pr_auc"] == 1.0 and out["precision"] == 1.0 and out["recall"] == 1.0
    assert out["brier"] == pytest.approx(np.mean([0.01, 0.04, 0.16, 0.16]))


def test_paired_bootstrap_identical_models_give_zero():
    counts = [m.RunCounts(f"r{i}", 1, i % 2, 0, 0.1, [10.0], 0) for i in range(10)]
    result = m.paired_bootstrap([counts], [counts], n_boot=200)
    assert result["delta_recall"] == 0.0
    assert result["delta_recall_ci"] == [0.0, 0.0]
    assert m.verdict(result["delta_recall_ci"]) == "no evidence of benefit"


def test_bootstrap_clusters_runs_repeated_across_replicates():
    # The same 6 runs in 5 replicates must count as 6 clusters, not 30 rows.
    a = [m.RunCounts(f"r{i}", 1, i % 2, 0, 0.1, [], 0) for i in range(6)]
    b = [m.RunCounts(f"r{i}", 1, 1, 0, 0.1, [10.0], 0) for i in range(6)]
    result = m.paired_bootstrap([a] * 5, [b] * 5, n_boot=300)
    assert result["n_runs"] == 6
    single = m.paired_bootstrap([a], [b], n_boot=300)
    assert result["delta_recall"] == single["delta_recall"] == 0.5
    width = np.diff(result["delta_recall_ci"])[0]
    assert width == pytest.approx(np.diff(single["delta_recall_ci"])[0], abs=0.15)


def test_paired_bootstrap_detects_clear_improvement():
    a = [m.RunCounts(f"r{i}", 1, 0, 0, 0.1, [], 0) for i in range(30)]
    b = [m.RunCounts(f"r{i}", 1, 1, 0, 0.1, [10.0], 0) for i in range(30)]
    result = m.paired_bootstrap([a], [b], n_boot=200)
    assert result["delta_recall"] == 1.0
    assert m.verdict(result["delta_recall_ci"]) == "PSI adds predictive information"
