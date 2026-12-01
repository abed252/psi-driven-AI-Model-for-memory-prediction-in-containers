"""No label source may leak into any v2 feature set (D30)."""

import pytest

from psi_memory.dataset.signals import (
    FEATURE_SETS,
    OOM_SIGNALS,
    P_SIGNALS,
    U_ABS_SIGNALS,
    feature_set_signals,
    is_forbidden,
)


@pytest.mark.parametrize("name", sorted(FEATURE_SETS))
@pytest.mark.parametrize("normalized", [False, True])
def test_no_forbidden_tokens(name, normalized):
    for signal in feature_set_signals(name, normalized):
        assert not is_forbidden(signal), signal


def test_forbidden_matcher_catches_label_sources():
    for bad in ("ev_oom_delta", "oom_kill", "loadgen_ops", "run_id", "elapsed_s"):
        assert is_forbidden(bad), bad
    assert not is_forbidden("headroom_frac")


def test_sets_nest_and_differ_only_by_psi():
    assert set(FEATURE_SETS["U"]) < set(FEATURE_SETS["C"])
    assert set(FEATURE_SETS["CP"]) - set(FEATURE_SETS["C"]) == set(P_SIGNALS)
    assert not set(FEATURE_SETS["C"]) & set(P_SIGNALS)


def test_normalized_sets_drop_absolute_mib():
    for name in FEATURE_SETS:
        assert not set(feature_set_signals(name, normalized=True)) & set(U_ABS_SIGNALS)


def test_every_signal_is_computed():
    for name in FEATURE_SETS:
        assert set(FEATURE_SETS[name]) <= set(OOM_SIGNALS)
