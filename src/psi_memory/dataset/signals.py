"""Per-timestep signals derived from raw samples, split into two groups.

The ablation contract: NO_PSI_SIGNALS contains only information a
conventional usage-based system has (proposal's "memory features");
PSI_SIGNALS contains only memory.pressure-derived information. The
with-PSI feature set is exactly the without-PSI set plus PSI columns —
nothing else may differ.
"""

from __future__ import annotations

import pandas as pd

from psi_memory.dataset.loader import MIB, RunFrame

NO_PSI_SIGNALS = [
    "current_mib",        # memory.current
    "limit_mib",          # memory.max (NaN if unlimited)
    "usage_ratio",        # current / limit
    "delta_current_mib",  # per-step usage change
    "swap_mib",           # memory.swap.current
    "delta_swap_mib",
    "anon_mib",           # memory.stat anon
    "file_mib",           # memory.stat file (page cache)
]

PSI_SIGNALS = [
    "psi_some_avg10", "psi_some_avg60", "psi_some_avg300",
    "psi_full_avg10", "psi_full_avg60", "psi_full_avg300",
    "psi_some_stall_ms",  # delta of cumulative some total, ms per step
    "psi_full_stall_ms",
]

ALL_SIGNALS = NO_PSI_SIGNALS + PSI_SIGNALS


def compute_signals(run: RunFrame) -> pd.DataFrame:
    """Signal matrix for one run: columns ALL_SIGNALS + t, one row per sample."""
    df = run.df
    out = pd.DataFrame({"t": df["t"]})
    out["current_mib"] = df["current"] / MIB
    out["limit_mib"] = df["limit"] / MIB
    out["usage_ratio"] = df["current"] / df["limit"]
    out["delta_current_mib"] = out["current_mib"].diff().fillna(0.0)
    out["swap_mib"] = df["swap_current"] / MIB
    out["delta_swap_mib"] = out["swap_mib"].diff().fillna(0.0)
    out["anon_mib"] = df["stat_anon"] / MIB
    out["file_mib"] = df["stat_file"] / MIB
    for kind in ("some", "full"):
        for horizon in ("avg10", "avg60", "avg300"):
            out[f"psi_{kind}_{horizon}"] = df[f"psi_{kind}_{horizon}"]
        # Cumulative µs of stall -> ms accumulated since the previous sample.
        out[f"psi_{kind}_stall_ms"] = (
            df[f"psi_{kind}_total"].diff().fillna(0.0) / 1000.0
        )
    return out


# --- v2 OOM study signal groups (D30, docs/PREREGISTRATION.md) -------------
# Absolute-MiB signals are dropped for cross-limit / cross-app transfer
# (the "normalized" feature variants); every other signal is scale-free.

U_ABS_SIGNALS = ["current_mib", "limit_mib", "swap_mib", "anon_mib", "file_mib",
                 "delta_current_mib", "delta_swap_mib"]
U_NORM_SIGNALS = ["usage_ratio", "headroom_frac", "swap_frac", "anon_frac",
                  "file_frac", "delta_current_frac", "delta_swap_frac"]
C_EXTRA_SIGNALS = ["ev_max_delta", "ev_high_delta", "pgscan_frac", "pgsteal_frac",
                   "refault_anon_frac", "refault_file_frac", "pgmajfault_delta"]
P_SIGNALS = PSI_SIGNALS
OOM_SIGNALS = U_ABS_SIGNALS + U_NORM_SIGNALS + C_EXTRA_SIGNALS + P_SIGNALS

FEATURE_SETS = {
    "U": U_ABS_SIGNALS + U_NORM_SIGNALS,
    "C": U_ABS_SIGNALS + U_NORM_SIGNALS + C_EXTRA_SIGNALS,
    "CP": U_ABS_SIGNALS + U_NORM_SIGNALS + C_EXTRA_SIGNALS + P_SIGNALS,
    "P": ["limit_mib", "usage_ratio"] + P_SIGNALS,
}
# Label sources (and anything derived from them) must never be features.
# Matched against the "_"-separated words of a signal name.
FORBIDDEN_FEATURE_TOKENS = ("oom", "kill", "loadgen", "run", "config", "cell",
                            "elapsed", "since")
PAGE = 4096


def is_forbidden(signal: str) -> bool:
    return bool(set(signal.split("_")) & set(FORBIDDEN_FEATURE_TOKENS))


def feature_set_signals(name: str, normalized: bool = False) -> list[str]:
    signals = FEATURE_SETS[name]
    if normalized:
        signals = [s for s in signals if s not in U_ABS_SIGNALS]
    return signals


def compute_oom_signals(run: RunFrame) -> pd.DataFrame:
    """Per-sample v2 signal matrix: columns OOM_SIGNALS + t + mono."""
    df = run.df
    base = compute_signals(run)
    limit = df["limit"]
    out = pd.DataFrame({"t": df["t"], "mono": df["mono"]})
    for name in U_ABS_SIGNALS + P_SIGNALS:
        out[name] = base[name]
    out["usage_ratio"] = base["usage_ratio"]
    out["headroom_frac"] = (limit - df["current"]) / limit
    out["swap_frac"] = df["swap_current"] / limit
    out["anon_frac"] = df["stat_anon"] / limit
    out["file_frac"] = df["stat_file"] / limit
    out["delta_current_frac"] = df["current"].diff().fillna(0.0) / limit
    out["delta_swap_frac"] = df["swap_current"].diff().fillna(0.0) / limit

    def delta(column: str) -> pd.Series:
        # Counters only grow; a negative step would be a counter reset.
        return df[column].diff().fillna(0.0).clip(lower=0.0)

    out["ev_max_delta"] = delta("evl_max")
    out["ev_high_delta"] = delta("evl_high")
    out["pgscan_frac"] = delta("stat_pgscan") * PAGE / limit
    out["pgsteal_frac"] = delta("stat_pgsteal") * PAGE / limit
    out["refault_anon_frac"] = delta("stat_workingset_refault_anon") * PAGE / limit
    out["refault_file_frac"] = delta("stat_workingset_refault_file") * PAGE / limit
    out["pgmajfault_delta"] = delta("stat_pgmajfault")
    return out
