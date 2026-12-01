"""E0 feasibility gate: can we create, observe, and attribute real OOM kills?

Reads every run under a data directory (meta.json with attribution, plus
samples.jsonl) and checks the pre-registered gate:
  1. >= 5/6 intended-OOM runs of each scenario OOM, time-to-OOM within +-25 %
     of that scenario/config's median;
  2. every target OOM is confirmed by >= 2 channels;
  3. intended-pressure runs show memory.events:max growth without an OOM;
  4. no sampler gap > 2.5 s in the 90 s before an event;
  5. zero global OOMs.
Writes a JSON report and one pre-event plot per OOM run.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

GAP_LIMIT_S = 2.5
PRE_EVENT_S = 90.0


def _samples(run_dir: Path) -> list[dict]:
    rows = []
    for line in (run_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("type") == "sample":
            rows.append(record)
    return rows


def run_summary(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    attribution = meta.get("attribution", {})
    samples = _samples(run_dir)
    start = meta.get("load_started_mono") or (samples[0]["mono"] if samples else 0.0)
    events = [e for e in attribution.get("events", [])
              if e["attribution"] == "memcg_target"]
    first = events[0] if events else None
    max_gap_before = None
    if first and samples:
        monos = [s["mono"] for s in samples
                 if first["t_mono"] - PRE_EVENT_S <= s["mono"] <= first["t_mono"]]
        gaps = [b - a for a, b in zip(monos, monos[1:])]
        max_gap_before = max(gaps) if gaps else None
    return {
        "run_id": meta["run_id"],
        "scenario": meta.get("scenario") or meta["workload"],
        "config_cell": meta.get("config_cell"),
        "intended_class": meta.get("intended_class"),
        "observed_class": meta.get("observed_class"),
        "memory_limit": meta["memory_limit"], "memory_swap": meta["memory_swap"],
        "n_target_events": len(events),
        "n_confirmed": attribution.get("n_confirmed_target", 0),
        "all_confirmed": all(e["confirmed"] for e in events),
        "sources_first": first["sources"] if first else None,
        "ts_spread_first_s": first["ts_spread_s"] if first else None,
        "victim_first": first["victim_comm"] if first else None,
        "time_to_oom_s": (first["t_mono"] - start) if first else None,
        "max_gap_before_event_s": max_gap_before,
        "seconds_with_max_growth": attribution.get("seconds_with_max_growth"),
        "global_oom_kills": attribution.get("global_oom_kills", 0),
        "invalid_reason": attribution.get("invalid_reason"),
        "peak_psi_some_avg10": max(((s.get("pressure") or {}).get("some", {})
                                    .get("avg10", 0.0) for s in samples), default=0.0),
    }


def evaluate_gate(runs: list[dict]) -> dict:
    checks = []
    by_cell: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        if run["intended_class"] == "oom":
            by_cell[run["config_cell"]].append(run)
    oom_runs = [r for cell in by_cell.values() for r in cell]
    n_oom = sum(1 for r in oom_runs if r["observed_class"] == "oom")
    checks.append({"name": "oom_reproducible",
                   "passed": bool(oom_runs) and n_oom >= len(oom_runs) - 1,
                   "details": f"{n_oom}/{len(oom_runs)} intended-OOM runs OOMed"})
    spreads = []
    for cell, cell_runs in by_cell.items():
        times = [r["time_to_oom_s"] for r in cell_runs if r["time_to_oom_s"] is not None]
        if len(times) >= 2:
            median = statistics.median(times)
            spreads.append(max(abs(t - median) / median for t in times))
    checks.append({"name": "time_to_oom_within_25pct",
                   "passed": bool(spreads) and max(spreads) <= 0.25,
                   "details": f"max relative deviation per cell: "
                              f"{[round(s, 3) for s in spreads]}"})
    unconfirmed = [r["run_id"] for r in runs if r["n_target_events"] and not r["all_confirmed"]]
    checks.append({"name": "all_events_confirmed", "passed": not unconfirmed,
                   "details": f"unconfirmed: {unconfirmed}"})
    pressure = [r for r in runs if r["intended_class"] == "pressure"]
    ok_pressure = [r for r in pressure if r["observed_class"] == "pressure"]
    checks.append({"name": "pressure_without_oom",
                   "passed": bool(pressure) and len(ok_pressure) == len(pressure),
                   "details": f"{len(ok_pressure)}/{len(pressure)} intended-pressure runs "
                              f"had >= 30 s of max growth and no OOM"})
    gappy = [r["run_id"] for r in runs if (r["max_gap_before_event_s"] or 0) > GAP_LIMIT_S]
    checks.append({"name": "no_gaps_before_events", "passed": not gappy,
                   "details": f"runs with gaps > {GAP_LIMIT_S}s: {gappy}"})
    global_runs = [r["run_id"] for r in runs if r["global_oom_kills"]]
    checks.append({"name": "no_global_oom", "passed": not global_runs,
                   "details": f"runs with global OOM: {global_runs}"})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def plot_pre_event(run_dir: Path, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    samples = _samples(run_dir)
    t0 = samples[0]["mono"]
    t = [s["mono"] - t0 for s in samples]
    mib = 1024 * 1024
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax1.plot(t, [s["current"] / mib for s in samples], label="memory.current")
    ax1.plot(t, [(s.get("swap_current") or 0) / mib for s in samples], label="swap")
    ax1.plot(t, [s["max"] / mib if isinstance(s["max"], int) else float("nan")
                 for s in samples], "--", label="memory.max")
    ax1.set_ylabel("MiB")
    ax1.legend(loc="upper left", fontsize=8)
    psi = [((s.get("pressure") or {}).get("some") or {}) for s in samples]
    ax2.plot(t, [p.get("avg10", 0) for p in psi], label="PSI some avg10")
    full = [((s.get("pressure") or {}).get("full") or {}) for s in samples]
    ax2.plot(t, [p.get("avg10", 0) for p in full], label="PSI full avg10")
    ax2.set_ylabel("%")
    ax2.set_xlabel("s since collection start")
    ax2.legend(loc="upper left", fontsize=8)
    for event in meta.get("attribution", {}).get("events", []):
        for ax in (ax1, ax2):
            ax.axvline(event["t_mono"] - t0, color="red", alpha=0.6)
    fig.suptitle(f"{meta['run_id']} ({meta['memory_limit']}/{meta['memory_swap']})",
                 fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def feasibility_report(data_dir: Path, report_path: Path, plots_dir: Path) -> dict:
    run_dirs = sorted(d for d in data_dir.iterdir() if (d / "meta.json").exists())
    runs = [run_summary(d) for d in run_dirs]
    for run_dir, run in zip(run_dirs, runs):
        if run["n_target_events"] or run["intended_class"] == "pressure":
            plot_pre_event(run_dir, plots_dir / f"{run['run_id']}.png")
    report = {"data_dir": str(data_dir), "n_runs": len(runs),
              "gate": evaluate_gate(runs), "runs": runs}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
