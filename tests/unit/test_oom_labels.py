"""Multi-horizon OOM labels: hand-checked edge cases (no Docker)."""

import numpy as np

from psi_memory.dataset.oom_labels import CENSORED, OomWindowConfig, label_windows

CFG = OomWindowConfig(history_samples=5, horizons_s=(10.0, 30.0), cooldown_s=20.0)


def by_end(labels):
    return {float(t): tuple(row) for t, row in zip(labels.end_mono, labels.y)}


def test_run_ending_in_oom_keeps_pre_event_positives():
    mono = np.arange(0.0, 50.0)            # samples t=0..49, OOM at 49.5
    labels = label_windows(mono, [49.5], CFG)
    rows = by_end(labels)
    assert rows[49.0] == (1, 1)            # last window: event 0.5 s ahead
    assert rows[39.0] == (0, 1)            # 10.5 s ahead: only in the 30 s horizon
    assert rows[40.0] == (1, 1)
    assert rows[19.0] == (0, 0)            # 30.5 s ahead: negative for both
    assert CENSORED not in labels.y        # an event-ended run is never censored here
    assert labels.tte_s[-1] == 0.5


def test_first_window_needs_full_history():
    labels = label_windows(np.arange(0.0, 50.0), [], CFG)
    assert labels.end_mono[0] == 4.0       # H = 5 samples


def test_no_event_run_censors_only_the_tail():
    labels = label_windows(np.arange(0.0, 100.0), [], CFG)
    rows = by_end(labels)
    assert rows[89.0] == (0, CENSORED)     # 89 + 30 > 99
    assert rows[69.0] == (0, 0)
    assert rows[95.0] == (CENSORED, CENSORED)
    assert labels.excluded["censored"] == {"h10": 10, "h30": 30}


def test_post_event_windows_excluded_and_next_event_labeled():
    mono = np.arange(0.0, 200.0)
    labels = label_windows(mono, [60.5, 150.5], CFG)
    ends = set(labels.end_mono.tolist())
    assert not any(61.0 <= t < 80.5 for t in ends)   # cooldown after first event
    assert 81.0 in ends
    rows = by_end(labels)
    assert rows[81.0] == (0, 0)            # 69.5 s before the second event
    assert rows[125.0] == (0, 1)
    assert rows[145.0] == (1, 1)
    assert labels.excluded["post_event"] == 20 + 20


def test_gap_in_history_excludes_window():
    mono = np.concatenate([np.arange(0.0, 20.0), np.arange(25.0, 60.0)])
    labels = label_windows(mono, [], CFG)
    ends = set(labels.end_mono.tolist())
    assert 19.0 in ends and 25.0 not in ends and 28.0 not in ends
    assert 29.0 in ends                    # history 25..29 is gap-free again
    assert labels.excluded["gap"] == 4


def test_event_exactly_at_horizon_boundary_is_positive():
    labels = label_windows(np.arange(0.0, 60.0), [40.0], CFG)
    rows = by_end(labels)
    assert rows[30.0] == (1, 1)            # t + 10 == e  (interval is (t, t+h])
    assert rows[10.0] == (0, 1)
    assert 40.0 not in by_end(labels)      # window at the event time is post-event
