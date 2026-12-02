"""Grouped (configuration-cell) splits, D31."""

import pytest

from psi_memory.dataset.splits import assign_grouped_splits, validate_group_purity

FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}


def make_runs():
    runs = []
    for app in ("redis", "postgres"):
        for scenario in ("A", "B"):
            for limit in ("256m", "512m", "1024m", "768m"):
                for swap in ("off", "on"):
                    cell = f"{app}|{scenario}|{limit}|{swap}"
                    for repeat in range(2):
                        runs.append((f"{cell}#{repeat}", cell, f"{app}|{scenario}"))
    return runs


def heldout_ids(runs):
    return {r for r, cell, _ in runs if "|768m|" in cell}


def test_repeats_of_a_cell_share_a_split():
    runs = make_runs()
    assignment = assign_grouped_splits(runs, FRACTIONS, seed=7, heldout=heldout_ids(runs))
    validate_group_purity(assignment, {r: c for r, c, _ in runs})


def test_heldout_runs_never_in_train_val_test():
    runs = make_runs()
    held = heldout_ids(runs)
    assignment = assign_grouped_splits(runs, FRACTIONS, seed=7, heldout=held)
    assert set(assignment["heldout"]) == held
    for split in ("train", "val", "test"):
        assert not held & set(assignment[split])


def test_every_stratum_appears_in_every_split():
    runs = make_runs()
    assignment = assign_grouped_splits(runs, FRACTIONS, seed=7, heldout=heldout_ids(runs))
    for split in ("train", "val", "test"):
        strata = {r.split("|")[0] + r.split("|")[1] for r in assignment[split]}
        assert len(strata) == 4, split


def test_partitions_differ_but_are_deterministic():
    runs = make_runs()
    a0 = assign_grouped_splits(runs, FRACTIONS, seed=7, partition=0)
    a0_again = assign_grouped_splits(runs, FRACTIONS, seed=7, partition=0)
    a1 = assign_grouped_splits(runs, FRACTIONS, seed=7, partition=1)
    assert a0 == a0_again
    assert a0["test"] != a1["test"]


def test_group_purity_detects_leakage():
    with pytest.raises(ValueError, match="LEAKAGE"):
        validate_group_purity({"train": ["a#0"], "test": ["a#1"]},
                              {"a#0": "a", "a#1": "a"})
